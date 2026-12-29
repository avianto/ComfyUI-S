// The wider sampler set of ComfyUI (k-diffusion family, CFG++, SDE, multistep, UniPC, SEEDS, SA-Solver). `runSampler`
// (Samplers.swift) hands every name it does not know to `runMoreSamplers`; the RES4LYF names are in ResSamplers.swift.
// Tools/sampler-tests: compare.py checks them against ComfyUI and RES4LYF, convergence.py against the exact solution.

import Foundation
import MLX

/// What a sampler needs to know about the model besides the denoiser.
struct SamplerModel {
    /// Rectified flow (ComfyUI CONST: x = (1 − σ)·x0 + σ·noise) instead of eps prediction (x = x0 + σ·noise)
    var flow = false
    /// Replaces σ = 1 where a sampler works in log-SNR (percent_to_sigma(1e-4))
    var firstSigmaForSNR: Double? = nil
    /// Ends of the model's sigma table
    var sigmaMin = 0.0291675
    var sigmaMax = 14.614642
    /// ComfyUI percent_to_sigma (SA-Solver adds noise between 20 % and 80 %)
    var percentToSigma: (Double) -> Double = { 1 - $0 }
    /// Height and width axes of the latent (RES4LYF normalizes its noise per channel)
    var spatialAxes = [2, 3]
    /// The unconditional x0 of the last denoise call (CFG++ samplers); nil without CFG
    var uncond: () -> MLXArray? = { nil }

    /// half log-SNR log(α/σ) and back
    func lambda(_ s: Double) -> Double { flow ? log((1 - s) / s) : -log(s) }
    func sigma(_ l: Double) -> Double { flow ? 1 / (1 + exp(l)) : exp(-l) }
    func alpha(_ s: Double) -> Double { flow ? 1 - s : 1 }

    func offsetFirst(_ sigmas: [Double]) -> [Double] {
        guard flow, sigmas.count > 1, sigmas[0] >= 1, let first = firstSigmaForSNR else { return sigmas }
        return [first] + sigmas.dropFirst()
    }
}

public enum SamplerCatalog {
    /// Samplers the engine runs, in menu order (the first seven are the SDMLX Suite's list)
    public static let samplers = [
        "euler", "euler_ancestral", "heun", "dpmpp_2m", "lcm", "er_sde", "res_multistep",
        "euler_cfg_pp", "euler_ancestral_cfg_pp", "heunpp2", "exp_heun_2_x0", "exp_heun_2_x0_sde", "dpm_2", "dpm_2_ancestral", "lms",
        "dpmpp_2s_ancestral", "dpmpp_2s_ancestral_cfg_pp", "dpmpp_sde", "dpmpp_sde_gpu", "dpmpp_2m_cfg_pp", "dpmpp_2m_sde",
        "dpmpp_2m_sde_gpu", "dpmpp_2m_sde_heun", "dpmpp_2m_sde_heun_gpu", "dpmpp_3m_sde", "dpmpp_3m_sde_gpu", "ddpm", "ipndm",
        "ipndm_v", "deis", "cfgpp_ud10_ab", "res_multistep_cfg_pp", "res_multistep_ancestral", "res_multistep_ancestral_cfg_pp",
        "gradient_estimation", "gradient_estimation_cfg_pp", "seeds_2", "seeds_3", "sa_solver", "sa_solver_pece",
        "ddim", "uni_pc", "uni_pc_bh2",
    ] + resSamplers

    /// The sampler names RES4LYF adds to ComfyUI's KSampler
    public static let resSamplers = [
        "res_2m", "res_3m", "res_2s", "res_3s", "res_2m_ode", "res_3m_ode", "res_2s_ode", "res_3s_ode",
        "deis_2m", "deis_3m", "deis_2m_ode", "deis_3m_ode",
    ]
    public static let resSchedulers = ["bong_tangent", "beta57"]

    /// CFG++ needs the unconditional prediction, also at CFG 1
    static func needsUncond(_ name: String) -> Bool { name.hasSuffix("_cfg_pp") || name == "cfgpp_ud10_ab" }

    /// ComfyUI's KSampler computes one step more for these and drops the second last sigma.
    static let discardPenultimate: Set<String> = ["dpm_2", "dpm_2_ancestral", "uni_pc", "uni_pc_bh2"]

    /// The curve ComfyUI's KSampler uses for a sampler: `make(steps)` is the plain schedule.
    public static func kSamplerCurve<T>(_ sampler: String, steps: Int, make: (Int) throws -> [T]) rethrows -> [T] {
        guard discardPenultimate.contains(sampler) else { return try make(steps) }
        var s = try make(steps + 1)
        if s.count > 2 { s.remove(at: s.count - 2) }
        return s
    }

    /// Model calls per step (for the speed shown in the log)
    public static func callsPerStep(_ name: String) -> Int {
        switch name {
        case "seeds_3", "res_3s", "res_3s_ode": return 3
        case "heun", "dpm_2", "dpm_2_ancestral", "dpmpp_2s_ancestral", "dpmpp_2s_ancestral_cfg_pp", "dpmpp_sde", "dpmpp_sde_gpu",
             "seeds_2", "exp_heun_2_x0", "exp_heun_2_x0_sde", "sa_solver_pece", "res_2s", "res_2s_ode": return 2
        default: return 1
        }
    }
}

/// Solves the small linear system A·x = b (Gauss with pivoting).
func solveLinear(_ aIn: [[Double]], _ bIn: [Double]) -> [Double] {
    var a = aIn, b = bIn
    let n = b.count
    for c in 0 ..< n {
        let p = (c ..< n).max { abs(a[$0][c]) < abs(a[$1][c]) }!
        a.swapAt(c, p); b.swapAt(c, p)
        for r in c + 1 ..< max(n, c + 1) {
            let f = a[r][c] / a[c][c]
            for k in c ..< n { a[r][k] -= f * a[c][k] }
            b[r] -= f * b[c]
        }
    }
    var x = [Double](repeating: 0, count: n)
    for r in (0 ..< n).reversed() {
        x[r] = (b[r] - (r + 1 ..< max(n, r + 1)).reduce(0) { $0 + a[r][$1] * x[$1] }) / a[r][r]
    }
    return x
}

/// Σ cᵢ·aᵢ
func weighted(_ terms: [(Double, MLXArray)]) -> MLXArray {
    var sum = terms[0].1 * Float(terms[0].0)
    for (c, a) in terms.dropFirst() { sum = sum + a * Float(c) }
    return sum
}

/// Returns nil when the name is unknown. Parameters as in `runSampler`.
func runMoreSamplers(
    _ name: String, x xStart: MLXArray, sigmas: [Double], denoise: (MLXArray, Double) -> MLXArray, noise: () -> MLXArray,
    step: (Int, MLXArray) throws -> Void, model: SamplerModel
) throws -> MLXArray? {
    let n = sigmas.count - 1
    var x = xStart

    /// One step of a single- or multistep method: `body(i, σ, σnext, x0)` returns the next x.
    func loop(_ sigmas: [Double], _ body: (Int, Double, Double, MLXArray) -> MLXArray) throws -> MLXArray {
        for i in 0 ..< n {
            let den = denoise(x, sigmas[i])
            x = body(i, sigmas[i], sigmas[i + 1], den)
            eval(x)
            try step(i, den)
        }
        return x
    }
    /// k-diffusion get_ancestral_step; `from` may be infinite
    func ancestral(_ from: Double, _ to: Double, _ eta: Double) -> (down: Double, up: Double) {
        if eta == 0 { return (to, 0) }
        let up = min(to, eta * to * max(0, 1 - (to / from) * (to / from)).squareRoot())
        return (max(0, to * to - up * up).squareRoot(), up)
    }
    /// Ancestral step of a flow model (eta = 1): σdown, signal scale and noise after it
    func flowAncestral(_ s: Double, _ next: Double) -> (down: Double, scale: Double, up: Double) {
        let down = next * (next / s), scale = (1 - next) / (1 - down)
        return (down, scale, max(0, next * next - down * down * scale * scale).squareRoot())
    }
    func slope(_ x: MLXArray, _ s: Double, _ den: MLXArray) -> MLXArray { (x - den) / Float(s) }
    func uncond(_ den: MLXArray) -> MLXArray { model.uncond() ?? den }

    switch name {
    case "ddim":
        return try runSampler("euler", x: x, sigmas: sigmas, denoise: denoise, noise: noise, step: step, model: model)

    // MARK: CFG++
    case "euler_cfg_pp", "euler_ancestral_cfg_pp":
        let eta = name == "euler_cfg_pp" ? 0.0 : 1.0
        return try loop(sigmas) { _, s, next, den in
            if next == 0 { return den }
            let aS = model.alpha(s), aT = model.alpha(next)
            let d = (x - uncond(den) * Float(aS)) / Float(s)
            let (down, up) = ancestral(s / aS, next / aT, eta)
            let y = den * Float(aT) + d * Float(aT * down)
            return eta > 0 ? y + noise() * Float(aT * up) : y
        }

    case "dpmpp_2s_ancestral_cfg_pp":
        return try loop(sigmas) { _, s, next, den in
            let u = uncond(den)
            let (down, up) = ancestral(s, next, 1)
            var y: MLXArray
            if down == 0 {
                y = den
            } else {
                let h = log(s / down), shifted = x + (den - u)
                let mid = shifted * Float(exp(-h / 2)) - den * Float(expm1(-h / 2))
                let den2 = denoise(mid, s * exp(-h / 2))
                // ComfyUI takes the unconditional x0 of the second call here
                y = (x + (den - uncond(den2))) * Float(down / s) - den2 * Float(expm1(-h))
            }
            return next > 0 ? y + noise() * Float(up) : y
        }

    case "dpmpp_2m_cfg_pp":
        var old: MLXArray?
        return try loop(sigmas) { i, s, next, den in
            let u = uncond(den), ratio = next / s
            var y = den + (x - u) * Float(ratio)
            if let old, next > 0 {
                let r = log(sigmas[i - 1] / s) / log(s / next)
                y = y - (den - old) * Float((ratio - 1) / (2 * r))
            }
            old = u
            return y
        }

    case "cfgpp_ud10_ab":
        // CFG++ Euler, a quarter Adams-Bashforth 2, last step extrapolated to σ = 0
        var oldSlope: MLXArray?, oldU: MLXArray?, oldDen: MLXArray?
        return try loop(sigmas) { i, s, next, den in
            let aS = model.alpha(s), aT = next > 0 ? model.alpha(next) : 1
            let u = (x - uncond(den) * Float(aS)) / Float(s)
            let dt = next - s
            var ud = u
            if let oldU { ud = u + (u - oldU) * Float(0.1 * dt / (s - sigmas[i - 1])) }
            let euler = den * Float(aT) + ud * Float(next) - x
            let d = euler / Float(dt)
            var move = euler
            if let oldSlope {
                let w = dt * dt / (2 * (sigmas[i - 1] - s))  // AB2 weight of the previous slope
                move = euler + (d * Float(dt - w) + oldSlope * Float(w) - euler) * Float(0.25)
            }
            var y = x + move
            if next == 0, let oldDen { y = den - (den - oldDen) * Float(s / (s - sigmas[i - 1])) }
            (oldSlope, oldU, oldDen) = (d, u, den)
            return y
        }

    // MARK: Heun++, DPM2, LMS, iPNDM, DEIS (slopes in σ)
    case "heunpp2":
        return try loop(sigmas) { i, s, next, den in
            let d = slope(x, s, den), dt = next - s
            if i == n - 1 { return x + d * Float(dt) }
            let x2 = x + d * Float(dt)
            let d2 = slope(x2, next, denoise(x2, next))
            if i == n - 2 {
                let w2 = next / (2 * sigmas[0])
                return x + (d * Float(1 - w2) + d2 * Float(w2)) * Float(dt)
            }
            let after = sigmas[i + 2], x3 = x2 + d2 * Float(after - next)
            let d3 = slope(x3, after, denoise(x3, after))
            let w2 = next / (3 * sigmas[0]), w3 = after / (3 * sigmas[0])
            return x + weighted([(1 - w2 - w3, d), (w2, d2), (w3, d3)]) * Float(dt)
        }

    case "dpm_2", "dpm_2_ancestral":
        let stochastic = name == "dpm_2_ancestral"
        return try loop(sigmas) { _, s, next, den in
            var down = next, scale = 1.0, up = 0.0
            if stochastic {
                if model.flow { (down, scale, up) = flowAncestral(s, next) } else { (down, up) = ancestral(s, next, 1) }
            }
            let d = slope(x, s, den)
            if down == 0 { return x + d * Float(down - s) }
            let mid = (s * down).squareRoot()
            let x2 = x + d * Float(mid - s)
            let y = x + slope(x2, mid, denoise(x2, mid)) * Float(down - s)
            return stochastic ? y * Float(scale) + noise() * Float(up) : y
        }

    case "lms":
        var ds: [MLXArray] = []
        return try loop(sigmas) { i, s, next, den in
            ds.insert(slope(x, s, den), at: 0)
            if ds.count > 4 { ds.removeLast() }
            if next == 0 { return den }
            let w = adamsWeights(nodes: (0 ..< ds.count).map { sigmas[i - $0] }, from: s, to: next)
            return x + weighted(Array(zip(w, ds)))
        }

    case "ipndm":
        let table: [[Double]] = [[1], [1.5, -0.5], [23 / 12, -16 / 12, 5 / 12], [55 / 24, -59 / 24, 37 / 24, -9 / 24]]
        var ds: [MLXArray] = []
        return try loop(sigmas) { _, s, next, den in
            ds.insert(slope(x, s, den), at: 0)
            if ds.count > 4 { ds.removeLast() }
            if next == 0 { return den }
            return x + weighted(Array(zip(table[ds.count - 1].map { $0 * (next - s) }, ds)))
        }

    case "ipndm_v":
        var ds: [MLXArray] = []
        return try loop(sigmas) { i, s, next, den in
            ds.insert(slope(x, s, den), at: 0)
            if ds.count > 4 { ds.removeLast() }
            if next == 0 { return den }
            let w = ipndmVariableWeights(sigmas, i, order: ds.count).map { $0 * (next - s) }
            return x + weighted(Array(zip(w, ds)))
        }

    case "deis":
        let time = DeisTime()
        var ds: [MLXArray] = []
        return try loop(sigmas) { i, s, next, den in
            ds.insert(slope(x, s, den), at: 0)
            if ds.count > 3 { ds.removeLast() }
            if next <= 0 || ds.count == 1 { return x + ds[0] * Float(next - s) }
            let w = time.weights(nodes: (0 ..< ds.count).map { sigmas[i - $0] }, to: next)
            return x + weighted(Array(zip(w, ds)))
        }

    case "gradient_estimation", "gradient_estimation_cfg_pp":
        let pp = name.hasSuffix("_cfg_pp")
        var old: MLXArray?
        return try loop(sigmas) { _, s, next, den in
            let d = slope(x, s, pp ? uncond(den) : den)
            defer { old = d }
            if next == 0 { return den }
            let y = pp ? den + d * Float(next) : x + d * Float(next - s)
            return old.map { y + (d - $0) * Float(next - s) } ?? y
        }

    case "ddpm":
        return try loop(sigmas) { _, s, next, den in
            let cum = 1 / (s * s + 1), cumNext = 1 / (next * next + 1), a = cum / cumNext
            let vp = x / Float((1 + s * s).squareRoot())
            let pull = Float((1 - a) / (1 - cum).squareRoot()), grow = Float((1 / a).squareRoot())
            var y: MLXArray = (vp - slope(x, s, den) * pull) * grow
            if next > 0 {
                let variance: Double = (1 - a) * (1 - cumNext) / (1 - cum)
                y = (y + noise() * Float(variance.squareRoot())) * Float((1 + next * next).squareRoot())
            }
            return y
        }

    // MARK: DPM-Solver++ with noise
    case "dpmpp_2s_ancestral":
        return try loop(sigmas) { _, s, next, den in
            if next == 0 { return den }
            if model.flow {
                let (down, scale, up) = flowAncestral(s, next)
                let mid = s == 1 ? 0.9999 : model.sigma((model.lambda(s) + model.lambda(down)) / 2)
                let x2 = x * Float(mid / s) + den * Float(1 - mid / s)
                let y = x * Float(down / s) + denoise(x2, mid) * Float(1 - down / s)
                return y * Float(scale) + noise() * Float(up)
            }
            let (down, up) = ancestral(s, next, 1)
            if down == 0 { return den + noise() * Float(up) }
            let h = log(s / down), mid = s * exp(-h / 2)
            let x2 = x * Float(mid / s) - den * Float(expm1(-h / 2))
            return x * Float(down / s) - denoise(x2, mid) * Float(expm1(-h)) + noise() * Float(up)
        }

    case "dpmpp_sde", "dpmpp_sde_gpu":
        let sig = model.offsetFirst(sigmas)
        return try loop(sig) { _, s, next, den in
            if next == 0 { return den }
            let l0 = model.lambda(s), l1 = model.lambda(next), mid = model.sigma((l0 + l1) / 2)
            let aS = model.alpha(s), aM = model.alpha(mid), aT = model.alpha(next)
            func part(_ to: Double, _ aTo: Double, _ den: MLXArray, _ n: MLXArray) -> MLXArray {
                let (down, up) = ancestral(exp(-l0), exp(-to), 1)
                let h = -log(down) - l0
                return x * Float(aTo / aS * exp(-h)) - den * Float(aTo * expm1(-h)) + n * Float(aTo * up)
            }
            // both noises come from one Brownian path over [σ, σnext]
            let n1 = noise(), n2 = noise()
            let den2 = denoise(part((l0 + l1) / 2, aM, den, n1), mid)
            let path = (n1 * Float((s - mid).squareRoot()) + n2 * Float((mid - next).squareRoot())) / Float((s - next).squareRoot())
            return part(l1, aT, den2, path)
        }

    case "dpmpp_2m_sde", "dpmpp_2m_sde_gpu", "dpmpp_2m_sde_heun", "dpmpp_2m_sde_heun_gpu":
        let heun = name.contains("heun")
        let sig = model.offsetFirst(sigmas)
        var old: MLXArray?, hLast = 0.0
        return try loop(sig) { _, s, next, den in
            defer { old = den }
            if next == 0 { return den }
            let h = model.lambda(next) - model.lambda(s), aT = model.alpha(next), e = -expm1(-2 * h)
            var y = x * Float(next / s * exp(-h)) + den * Float(aT * e)
            if let old {
                let c = heun ? e / (-2 * h) + 1 : 0.5 * e
                y = y + (den - old) * Float(aT * c * h / hLast)
            }
            hLast = h
            return y + noise() * Float(next * e.squareRoot())
        }

    case "dpmpp_3m_sde", "dpmpp_3m_sde_gpu":
        let sig = model.offsetFirst(sigmas)
        var d1: MLXArray?, d2: MLXArray?, h1 = 0.0, h2 = 0.0
        return try loop(sig) { _, s, next, den in
            defer { d2 = d1; d1 = den }
            if next == 0 { return den }
            let h = model.lambda(next) - model.lambda(s), aT = model.alpha(next), e = -expm1(-2 * h), he = 2 * h
            var y = x * Float(next / s * exp(-h)) + den * Float(aT * e)
            let phi2 = 1 - e / he, phi3 = phi2 / he - 0.5
            if let a = d1, let b = d2 {
                let r0 = h1 / h, r1 = h2 / h
                let g0 = (den - a) / Float(r0), g1 = (a - b) / Float(r1)
                let first = g0 + (g0 - g1) * Float(r0 / (r0 + r1)), second = (g0 - g1) / Float(r0 + r1)
                y = y + first * Float(aT * phi2) - second * Float(aT * phi3)
            } else if let a = d1 {
                y = y + (den - a) * Float(aT * phi2 * h / h1)
            }
            (h2, h1) = (h1, h)
            return y + noise() * Float(next * e.squareRoot())
        }

    // MARK: RES multistep variants (the plain one is in runSampler)
    case "res_multistep_cfg_pp", "res_multistep_ancestral", "res_multistep_ancestral_cfg_pp":
        let pp = name.hasSuffix("_cfg_pp"), eta = name.contains("ancestral") ? 1.0 : 0.0
        var old: MLXArray?, oldDown = 0.0
        return try loop(sigmas) { i, s, next, den in
            let u = pp ? uncond(den) : den
            let (down, up) = ancestral(s, next, eta)
            var y: MLXArray
            if let old, down > 0 {
                let h = log(s / down), c2 = log(oldDown / sigmas[i - 1]) / h
                let p1 = expm1(-h) / -h, p2 = (p1 - 1) / -h
                var b1 = p1 - p2 / c2, b2 = p2 / c2
                if !b1.isFinite { b1 = 0 }
                if !b2.isFinite { b2 = 0 }
                y = (x + (den - u)) * Float(exp(-h)) + weighted([(h * b1, u), (h * b2, old)])
            } else {
                y = den + slope(x, s, u) * Float(down)
            }
            if up > 0 { y = y + noise() * Float(up) }
            (old, oldDown) = (u, down)
            return y
        }

    // MARK: SEEDS / exponential Heun
    case "seeds_2", "exp_heun_2_x0", "exp_heun_2_x0_sde":
        let eta = name == "exp_heun_2_x0" ? 0.0 : 1.0
        let r = name == "seeds_2" ? 0.5 : 1.0
        let sig = model.offsetFirst(sigmas)
        return try loop(sig) { _, s, next, den in
            if next == 0 { return den }
            let l0 = model.lambda(s), h = model.lambda(next) - l0, he = h * (1 + eta)
            let mid = r == 1 ? next : model.sigma(l0 + r * h)
            var x2 = x * Float(mid / s * exp(-r * h * eta)) - den * Float(model.alpha(mid) * expm1(-r * he))
            var path: MLXArray?
            if eta > 0 {
                path = noise() * Float((-expm1(-2 * r * h * eta)).squareRoot())
                x2 = x2 + path! * Float(mid)
            }
            let den2 = denoise(x2, mid)
            let aT = model.alpha(next), p1 = expm1(-he)
            // phi_1: average of both predictions; phi_2: second-order weights
            let b2 = name == "seeds_2" ? p1 / (2 * r) : (p1 + he) / -he / r
            var y = x * Float(next / s * exp(-h * eta)) - weighted([(aT * (p1 - b2), den), (aT * b2, den2)])
            if let path {
                let f = (r - 1) * h * eta
                y = y + (path * Float(exp(f)) + noise() * Float(max(0, -expm1(2 * f)).squareRoot())) * Float(next)
            }
            return y
        }

    case "seeds_3":
        let r1 = 1.0 / 3, r2 = 2.0 / 3
        let sig = model.offsetFirst(sigmas)
        return try loop(sig) { _, s, next, den in
            if next == 0 { return den }
            let l0 = model.lambda(s), h = model.lambda(next) - l0
            let m1 = model.sigma(l0 + r1 * h), m2 = model.sigma(l0 + r2 * h)
            func phi2(_ v: Double) -> Double { (expm1(v) - v) / v }
            func carry(_ path: MLXArray, _ f: Double) -> MLXArray {
                path * Float(exp(f)) + noise() * Float((-expm1(2 * f)).squareRoot())
            }
            var path = noise() * Float((-expm1(-2 * r1 * h)).squareRoot())
            let x2 = x * Float(m1 / s * exp(-r1 * h)) - den * Float(model.alpha(m1) * expm1(-2 * r1 * h)) + path * Float(m1)
            let den2 = denoise(x2, m1)
            let a2 = r2 / r1 * phi2(-2 * r2 * h), a1 = expm1(-2 * r2 * h) - a2, aM = model.alpha(m2)
            path = carry(path, (r1 - r2) * h)
            let x3 = x * Float(m2 / s * exp(-r2 * h)) - weighted([(aM * a1, den), (aM * a2, den2)]) + path * Float(m2)
            let den3 = denoise(x3, m2)
            let b3 = phi2(-2 * h) / r2, b1 = expm1(-2 * h) - b3, aT = model.alpha(next)
            path = carry(path, (r2 - 1) * h)
            return x * Float(next / s * exp(-h)) - weighted([(aT * b1, den), (aT * b3, den3)]) + path * Float(next)
        }

    case "sa_solver", "sa_solver_pece":
        return try saSolver(x, sigmas: model.offsetFirst(sigmas), pece: name == "sa_solver_pece", denoise: denoise, noise: noise,
                            step: step, model: model)

    case "uni_pc", "uni_pc_bh2":
        return try uniPC(x, sigmas: sigmas, bh2: name == "uni_pc_bh2", denoise: denoise, step: step)

    default:
        if let (kind, order, eta) = resSamplerKind(name) {
            return try resSampler(kind, order: order, eta: eta, x: x, sigmas: sigmas, denoise: denoise, noise: noise, step: step, model: model)
        }
        return nil
    }
}

// MARK: - Multistep weights

/// ∫ of the Lagrange basis polynomials over [from, to] (Gauss-Legendre, exact up to degree 7)
func adamsWeights(nodes: [Double], from a: Double, to b: Double) -> [Double] {
    let gauss = [(0.8611363115940526, 0.3478548451374538), (0.3399810435848563, 0.6521451548625461)]
    let middle = (a + b) / 2, half = (b - a) / 2
    var out = [Double](repeating: 0, count: nodes.count)
    for (t, w) in gauss {
        for j in nodes.indices {
            out[j] += half * w * (lagrange(nodes, j, middle + half * t) + lagrange(nodes, j, middle - half * t))
        }
    }
    return out
}

func lagrange(_ nodes: [Double], _ j: Int, _ t: Double) -> Double {
    nodes.indices.reduce(1.0) { $1 == j ? $0 : $0 * (t - nodes[$1]) / (nodes[j] - nodes[$1]) }
}

/// Variable-step iPNDM coefficients as used by ComfyUI's ipndm_v (from zju-pi/diff-sampler, Apache 2.0)
private func ipndmVariableWeights(_ t: [Double], _ i: Int, order: Int) -> [Double] {
    if order == 1 { return [1] }
    let h = t[i + 1] - t[i], h1 = t[i] - t[i - 1]
    let base = [(2 + h / h1) / 2, -(h / h1) / 2]
    if order == 2 { return base }
    let h2 = t[i - 1] - t[i - 2]
    let a = (1 - h / (3 * (h + h1)) * (h * (h + h1)) / (h1 * (h1 + h2))) / 2
    let q = h1 / h2
    let third = [base[0] + a, base[1] - (1 + q) * a, a * q]
    if order == 3 { return third }
    let h3 = t[i - 2] - t[i - 3]
    let left = (1 - h / (3 * (h + h1))) / 2 + (1 - h / (2 * (h + h1))) * h / (6 * (h + h1 + h2))
    let b = left * (h * (h + h1) * (h + h1 + h2)) / (h1 * (h1 + h2) * (h1 + h2 + h3))
    let p = h1 * (h1 + h2) / (h2 * (h2 + h3))
    return [third[0] + b, third[1] - (1 + q + p) * b, third[2] + (q + p * (1 + h2 / h3)) * b, -b * p * q]
}

/// DEIS works in the time of a VP diffusion with EDM's σ range; ComfyUI integrates its weights with 10000 points.
private struct DeisTime {
    let betaMin: Double, betaD: Double
    init() {
        let eps = 1e-3, low = log(0.002 * 0.002 + 1), high = log(80.0 * 80 + 1)
        betaD = 2 * (low / eps - high) / (eps - 1)
        betaMin = high - 0.5 * betaD
    }
    func time(_ s: Double) -> Double { ((betaMin * betaMin + 2 * betaD * log(s * s + 1)).squareRoot() - betaMin) / betaD }

    func weights(nodes: [Double], to: Double) -> [Double] {
        let t = nodes.map(time), end = time(to), count = 10000
        var sums = [Double](repeating: 0, count: t.count)
        for k in 0 ..< count {
            let tau = t[0] + (end - t[0]) * Double(k) / Double(count - 1)
            let alpha = exp(-0.5 * tau * tau * betaD - tau * betaMin)
            let f = 0.5 * (tau * betaD + betaMin) / (alpha * (1 - alpha)).squareRoot()
            for j in t.indices { sums[j] += f * lagrange(t, j, tau) }
        }
        return sums.map { $0 * (end - t[0]) / Double(count) }
    }
}

// MARK: - SA-Solver (arXiv 2309.05019): predictor order 3, corrector order 4

private func saSolver(_ xStart: MLXArray, sigmas: [Double], pece: Bool, denoise: (MLXArray, Double) -> MLXArray, noise: () -> MLXArray,
                      step: (Int, MLXArray) throws -> Void, model: SamplerModel) throws -> MLXArray {
    let n = sigmas.count - 1
    let lambdas = sigmas.map { $0 > 0 ? model.lambda($0) : .infinity }
    let from = model.percentToSigma(0.2), to = model.percentToSigma(0.8)

    /// Weights of the predictions at `nodes` for the step l0 -> l1
    func weights(_ nodes: [Double], _ l0: Double, _ l1: Double, tau: Double, alpha: Double) -> [Double] {
        let m = 1 + tau * tau, decay = exp(-m * (l1 - l0))
        // m·∫ e^{m(λ−l1)} λᵖ dλ by parts
        var moments: [Double] = []
        for p in nodes.indices {
            let edge = pow(l1, Double(p)) - pow(l0, Double(p)) * decay
            moments.append(p == 0 ? edge : edge - Double(p) / m * moments[p - 1])
        }
        let rows = nodes.indices.map { p in nodes.map { pow($0, Double(p)) } }
        return solveLinear(rows, moments).map { $0 * alpha }
    }

    var x = xStart, predicted = xStart
    var history: [MLXArray] = []
    var h = 0.0, tau = 0.0
    var lastNoise: MLXArray?
    let lowerAtEnd = sigmas[n] == 0
    for i in 0 ..< n {
        var den = denoise(predicted, sigmas[i])
        let shown = den
        history.append(den)
        if history.count > 4 { history.removeFirst() }
        var pOrder = min(3, history.count)
        var cOrder = i == 0 || (sigmas[i + 1] == 0 && !pece) ? 0 : min(4, history.count)
        if lowerAtEnd {
            pOrder = min(pOrder, n - 1 - i)
            cOrder = min(cOrder, n - i)
        }
        if cOrder == 0 {
            x = predicted
        } else {
            let w = weights(Array(lambdas[i - cOrder + 1 ... i]), lambdas[i - 1], lambdas[i], tau: tau, alpha: model.alpha(sigmas[i]))
            x = x * Float(sigmas[i] / sigmas[i - 1] * exp(-tau * tau * h)) + weighted(Array(zip(w, history.suffix(cOrder))))
            if tau > 0, let lastNoise { x = x + lastNoise }
            if pece {
                den = denoise(x, sigmas[i])
                history[history.count - 1] = den
            }
        }
        if sigmas[i + 1] == 0 {
            predicted = den
        } else {
            tau = sigmas[i + 1] <= from && sigmas[i + 1] >= to ? 1 : 0
            h = lambdas[i + 1] - lambdas[i]
            let w = weights(Array(lambdas[i - pOrder + 1 ... i]), lambdas[i], lambdas[i + 1], tau: tau, alpha: model.alpha(sigmas[i + 1]))
            predicted = x * Float(sigmas[i + 1] / sigmas[i] * exp(-tau * tau * h)) + weighted(Array(zip(w, history.suffix(pOrder))))
            if tau > 0 {
                lastNoise = noise() * Float(sigmas[i + 1] * (-expm1(-2 * tau * tau * h)).squareRoot())
                predicted = predicted + lastNoise!
            }
        }
        eval(x, predicted)
        try step(i, shown)
    }
    return predicted
}

// MARK: - UniPC (arXiv 2302.04867), order 3, data prediction, B(h) variants

private func uniPC(_ xStart: MLXArray, sigmas sigmasIn: [Double], bh2: Bool, denoise: (MLXArray, Double) -> MLXArray,
                   step: (Int, MLXArray) throws -> Void) throws -> MLXArray {
    var sigmas = sigmasIn
    let n = sigmas.count - 1
    if sigmas[n] == 0 { sigmas[n] = 0.001 }
    let order = min(3, n - 1)
    var x = xStart
    var den = denoise(x, sigmas[0])
    eval(den)
    try step(0, den)
    if n == 1 { return den }
    var past: [(sigma: Double, den: MLXArray)] = [(sigmas[0], den)]

    /// One update to σ = sigmas[k]; returns the new x and, with the corrector, the prediction there.
    func update(_ k: Int, order p: Int, correct: Bool) -> (MLXArray, MLXArray?) {
        let (s0, m0) = past[past.count - 1], s = sigmas[k]
        let hh = log(s / s0)  // −h
        let phi1 = expm1(hh), bh = bh2 ? phi1 : hh
        var rks: [Double] = [], diffs: [MLXArray] = []
        for j in 1 ..< max(p, 1) {
            let (sj, mj) = past[past.count - 1 - j]
            let rk = log(s0 / sj) / -hh
            rks.append(rk)
            diffs.append((mj - m0) / Float(rk))
        }
        rks.append(1)
        var b: [Double] = [], phi = phi1 / hh - 1, factorial = 1.0
        for j in 1 ... p {
            b.append(phi * factorial / bh)
            factorial *= Double(j + 1)
            phi = phi / hh - 1 / factorial
        }
        let rows = (0 ..< p).map { e in rks.map { pow($0, Double(e)) } }
        let base = x * Float(s / s0) - m0 * Float(phi1)
        var y = base
        if !diffs.isEmpty {
            let rho = p == 2 ? [0.5] : solveLinear(rows.dropLast().map { Array($0.dropLast()) }, Array(b.dropLast()))
            y = base - weighted(Array(zip(rho.map { $0 * bh }, diffs)))
        }
        guard correct else { return (y, nil) }
        let new = denoise(y, s)
        let rho = p == 1 ? [0.5] : solveLinear(rows, b)
        return (base - weighted(Array(zip(rho.map { $0 * bh }, diffs + [new - m0]))), new)
    }

    for k in 1 ... n {
        let last = k == n
        let p = k < order ? k : min(order, n + 1 - k)
        let (y, new) = update(k, order: p, correct: !last)
        x = y
        eval(x)
        if let new {
            den = new
            past.append((sigmas[k], new))
            if past.count > order { past.removeFirst() }
            try step(k, new)
        }
    }
    return x
}
