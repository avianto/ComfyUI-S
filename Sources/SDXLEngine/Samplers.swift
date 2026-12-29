// Schedulers and samplers for SDXL (eps prediction, discrete 1000-step sigma table),
// following ComfyUI's k-diffusion implementations as used by SDMLX.

import Foundation
import MLX
import MLXRandom

public enum SDXLSampling {
    /// Menus of the SDMLX KSamplers: the SDMLX Suite's list plus the most used newer names
    public static let samplers = ["euler", "euler_ancestral", "heun", "dpmpp_2m", "lcm", "er_sde", "res_multistep",
                                  "dpmpp_sde", "dpmpp_2m_sde", "uni_pc", "res_2m", "res_2s"]
    public static let schedulers = ["normal", "karras", "exponential", "sgm_uniform", "simple", "beta", "beta57", "bong_tangent"]
    /// Menus of the Sampler-Zoo node; the _gpu names (same result here) are only in ComfyUI's own KSampler
    public static let allSamplers = SamplerCatalog.samplers.filter { !$0.hasSuffix("_gpu") }
    public static let allSchedulers = schedulers + Schedules.shared.filter { !schedulers.contains($0) }
}

/// The model's discrete noise levels and Comfy's conversions between sigma and timestep.
struct DiscreteSigmas {
    let table: [Float]  // 1000 sigmas, ascending
    let logTable: [Double]

    init(table: [Float]) {
        self.table = table
        self.logTable = table.map { log(Double($0)) }
    }

    var sigmaMin: Double { Double(table.first!) }
    var sigmaMax: Double { Double(table.last!) }

    /// Comfy ModelSamplingDiscrete.sigma(t): interpolate log-sigma at a fractional timestep.
    func sigma(_ t: Double) -> Double {
        let t = min(max(t, 0), Double(table.count - 1))
        let lo = Int(floor(t)), hi = min(lo + 1, table.count - 1)
        let w = t - Double(lo)
        return exp((1 - w) * logTable[lo] + w * logTable[hi])
    }

    /// Comfy ModelSamplingDiscrete.timestep(sigma): index of the nearest log-sigma.
    func timestep(_ sigma: Double) -> Int {
        let ls = log(sigma)
        var best = 0
        var bestD = Double.infinity
        for (i, l) in logTable.enumerated() {
            let d = abs(ls - l)
            if d < bestD { bestD = d; best = i }
        }
        return best
    }

    func schedule(_ name: String, steps: Int) throws -> [Double] {
        guard steps > 0 else { return [] }
        switch name {
        case "simple":
            let ss = Double(table.count) / Double(steps)
            return (0 ..< steps).map { Double(table[table.count - 1 - Int(Double($0) * ss)]) } + [0]
        case "normal", "sgm_uniform":
            let sgm = name == "sgm_uniform"
            let start = Double(timestep(sigmaMax)), end = Double(timestep(sigmaMin))
            let n = sgm ? steps + 1 : steps
            var ts: [Double] = (0 ..< n).map { n == 1 ? start : start + (end - start) * Double($0) / Double(n - 1) }
            if sgm { ts.removeLast() }
            return ts.map { sigma($0) } + [0]
        default:
            if let s = Schedules.curve(name, steps: steps, table: table.map(Double.init)) { return s }
            throw SDXLError.unsupported("Unsupported scheduler \(name)")
        }
    }
}

/// Runs one sampler over a sigma curve. `denoise(x, sigma)` returns the CFG-combined x0 prediction (fp32).
/// `noise()` draws a fresh standard normal sample shaped like x. `step(i, x0)` is called after every model call
/// (progress, preview, cancel) and throws to stop.
/// `model.flow`: rectified-flow models (ComfyUI CONST model sampling: x = (1 − σ)·x0 + σ·noise); the ancestral, SDE and LCM
/// samplers then use ComfyUI's CONST variants. `model.firstSigmaForSNR` replaces σ = 1 for log-SNR samplers (percent_to_sigma(1e-4)).
func runSampler(
    _ name: String, x xStart: MLXArray, sigmas sigmasIn: [Double],
    denoise: (MLXArray, Double) -> MLXArray, noise: () -> MLXArray,
    step: (Int, MLXArray) throws -> Void, model: SamplerModel
) throws -> MLXArray {
    let flow = model.flow, firstSigmaForSNR = model.firstSigmaForSNR
    var x = xStart
    var sigmas = sigmasIn
    let n = sigmas.count - 1
    func f(_ v: Double) -> MLXArray { MLXArray(Float(v)) }

    func ancestral(_ s: Double, _ sNext: Double, eta: Double = 1) -> (down: Double, up: Double) {
        if sNext == 0 || eta == 0 { return (sNext, 0) }
        let up = min(sNext, eta * sqrt(sNext * sNext * (s * s - sNext * sNext) / (s * s)))
        return (sqrt(sNext * sNext - up * up), up)
    }

    switch name {
    case "euler":
        for i in 0 ..< n {
            let den = denoise(x, sigmas[i])
            let d = (x - den) / f(sigmas[i])
            x = x + d * f(sigmas[i + 1] - sigmas[i])
            eval(x)
            try step(i, den)
        }

    case "euler_ancestral" where flow:
        // sample_euler_ancestral_RF, eta = 1
        for i in 0 ..< n {
            let s = sigmas[i], sNext = sigmas[i + 1]
            let den = denoise(x, s)
            if sNext == 0 {
                x = den
            } else {
                let sigmaDown = sNext * (sNext / s)
                let alphaNext = 1 - sNext, alphaDown = 1 - sigmaDown
                let renoise = sqrt(max(0, sNext * sNext - sigmaDown * sigmaDown * alphaNext * alphaNext / (alphaDown * alphaDown)))
                let ratio = sigmaDown / s
                x = x * f(ratio) + den * f(1 - ratio)
                x = x * f(alphaNext / alphaDown) + noise() * f(renoise)
            }
            eval(x)
            try step(i, den)
        }

    case "euler_ancestral":
        for i in 0 ..< n {
            let den = denoise(x, sigmas[i])
            let (down, up) = ancestral(sigmas[i], sigmas[i + 1])
            let d = (x - den) / f(sigmas[i])
            x = x + d * f(down - sigmas[i])
            if sigmas[i + 1] > 0 { x = x + noise() * f(up) }
            eval(x)
            try step(i, den)
        }

    case "heun":
        for i in 0 ..< n {
            let s = sigmas[i], sNext = sigmas[i + 1]
            let den = denoise(x, s)
            let d = (x - den) / f(s)
            let dt = sNext - s
            if sNext == 0 {
                x = x + d * f(dt)
            } else {
                let x2 = x + d * f(dt)
                let den2 = denoise(x2, sNext)
                let d2 = (x2 - den2) / f(sNext)
                x = x + (d + d2) / 2 * f(dt)
            }
            eval(x)
            try step(i, den)
        }

    case "dpmpp_2m":
        var oldDen: MLXArray?
        for i in 0 ..< n {
            let s = sigmas[i], sNext = sigmas[i + 1]
            let den = denoise(x, s)
            if sNext == 0 {
                x = den
            } else {
                let t = -log(s), tNext = -log(sNext)
                let h = tNext - t
                if let old = oldDen {
                    let hLast = t - (-log(sigmas[i - 1]))
                    let r = hLast / h
                    let denD = den * f(1 + 1 / (2 * r)) - old * f(1 / (2 * r))
                    x = x * f(sNext / s) - denD * f(expm1(-h))
                } else {
                    x = x * f(sNext / s) - den * f(expm1(-h))
                }
            }
            oldDen = den
            eval(x)
            try step(i, den)
        }

    case "lcm":
        for i in 0 ..< n {
            let den = denoise(x, sigmas[i])
            x = den
            if sigmas[i + 1] > 0 {
                // noise_scaling: eps σ·n + x0, CONST σ·n + (1 − σ)·x0
                x = flow ? x * f(1 - sigmas[i + 1]) + noise() * f(sigmas[i + 1]) : x + noise() * f(sigmas[i + 1])
            }
            eval(x)
            try step(i, den)
        }

    case "er_sde":
        // VP ER-SDE-Solver-3. er_lambda = σ/α: eps models α = 1, λ = σ; flow (CONST) α = 1 − σ, λ = σ/(1 − σ).
        func scaler(_ v: Double) -> Double { v * (exp(pow(v, 0.3)) + 10) }
        if flow, sigmas[0] >= 1, let first = firstSigmaForSNR { sigmas[0] = first }
        let lambdas = sigmas.map { flow ? ($0 >= 1 ? Double.infinity : $0 / (1 - $0)) : $0 }
        let points = 200.0
        var oldDen: MLXArray?
        var oldDenD: MLXArray?
        for i in 0 ..< n {
            let den = denoise(x, sigmas[i])
            let stage = min(3, i + 1)
            if sigmas[i + 1] == 0 {
                x = den
            } else {
                let ls = lambdas[i], lt = lambdas[i + 1]
                let alphaS = flow ? 1 - sigmas[i] : 1, alphaT = flow ? 1 - sigmas[i + 1] : 1
                let r = scaler(lt) / scaler(ls)
                x = x * f(alphaT / alphaS * r) + den * f(alphaT * (1 - r))
                if stage >= 2, let old = oldDen {
                    let dt = lt - ls
                    let stepSize = -dt / points
                    var s = 0.0, su = 0.0
                    for k in 0 ..< Int(points) {
                        let pos = lt + Double(k) * stepSize
                        s += 1 / scaler(pos)
                        su += (pos - ls) / scaler(pos)
                    }
                    s *= stepSize
                    su *= stepSize
                    let denD = (den - old) / f(ls - lambdas[i - 1])
                    x = x + denD * f(alphaT * (dt + s * scaler(lt)))
                    if stage >= 3, let oldD = oldDenD {
                        let denU = (denD - oldD) / f((ls - lambdas[i - 2]) / 2)
                        x = x + denU * f(alphaT * (dt * dt / 2 + su * scaler(lt)))
                    }
                    oldDenD = denD
                }
                let amp = lt * lt - ls * ls * r * r
                if amp > 0 { x = x + noise() * f(alphaT * sqrt(amp)) }
            }
            oldDen = den
            eval(x)
            try step(i, den)
        }

    case "res_multistep":
        var oldDen: MLXArray?
        for i in 0 ..< n {
            let s = sigmas[i], sNext = sigmas[i + 1]
            let den = denoise(x, s)
            if sNext == 0 || oldDen == nil {
                let d = (x - den) / f(s)
                x = x + d * f(sNext - s)
            } else {
                // eta = 0: old_sigma_down equals the previous sigma
                let t = -log(s), tNext = -log(sNext), tPrev = -log(sigmas[i - 1])
                let h = tNext - t
                let c2 = (tPrev - t) / h
                let phi1 = expm1(-h) / (-h)
                let phi2 = (phi1 - 1) / (-h)
                var b1 = phi1 - phi2 / c2, b2 = phi2 / c2
                if !b1.isFinite { b1 = 0 }
                if !b2.isFinite { b2 = 0 }
                x = x * f(exp(-h)) + (den * f(b1) + oldDen! * f(b2)) * f(h)
            }
            oldDen = den
            eval(x)
            try step(i, den)
        }

    default:
        if let out = try runMoreSamplers(name, x: x, sigmas: sigmas, denoise: denoise, noise: noise, step: step, model: model) { return out }
        throw SDXLError.unsupported("Unsupported sampler \(name)")
    }
    return x
}
