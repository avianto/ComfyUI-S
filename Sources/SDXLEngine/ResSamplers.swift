// The sampler names RES4LYF adds to ComfyUI's KSampler: res_2s/3s (exponential Runge-Kutta, arXiv 2308.02157), res_2m/3m
// (the same with past predictions as stages) and deis_2m/3m (polynomial multistep in σ, arXiv 2204.13902). The plain
// names add fresh noise at every step and stage (strength 0.5), the _ode names do not.
// Own implementation of the methods with RES4LYF's default settings, not its code (that has a licence with extra
// terms); Tools/sampler-tests/convergence.py checks the _ode names.

import Foundation
import MLX

enum ResKind { case resSingle, resMulti, deis }

func resSamplerKind(_ name: String) -> (ResKind, order: Int, eta: Double)? {
    guard SamplerCatalog.resSamplers.contains(name) else { return nil }
    let parts = name.split(separator: "_"), stages = parts[1]
    let kind: ResKind = parts[0] == "deis" ? .deis : stages.hasSuffix("s") ? .resSingle : .resMulti
    return (kind, Int(String(stages.first!))!, parts.count > 2 ? 0 : 0.5)
}

/// A Runge-Kutta step. `nodes` and `a` describe the stages computed now, `b` weighs their predictions and then the
/// recycled ones of earlier steps.
private struct Tableau {
    var exponential = true
    var nodes: [Double] = [0]
    var a: [[Double]] = [[]]
    var b: [Double]
}

/// φⱼ(z) = (eᶻ − Σ_{k<j} zᵏ/k!) / zʲ, as a series near 0
private func phi(_ j: Int, _ z: Double) -> Double {
    if abs(z) < 0.5 {
        var term = 1.0, sum = 0.0
        for k in 1 ... j { term /= Double(k) }
        for k in 1 ... 20 { sum += term; term *= z / Double(j + k) }
        return sum
    }
    var v = exp(z), factorial = 1.0
    for k in 0 ..< j {
        v = (v - 1 / factorial) / z
        factorial *= Double(k + 1)
    }
    return v
}

/// Second and third order exponential weights for the nodes c (negative nodes = earlier steps)
private func resWeights(_ h: Double, _ c: [Double]) -> (a: [[Double]], b: [Double]) {
    let p1 = phi(1, -h), p2 = phi(2, -h)
    func first(_ c: Double) -> Double { c * phi(1, -h * c) }
    if c.count == 2 { return ([[], [first(c[1])]], [p1 - p2 / c[1], p2 / c[1]]) }
    let (c2, c3) = (c[1], c[2])
    let g = (3 * c3 * c3 * c3 - 2 * c3) / (c2 * (2 - 3 * c2))
    let a32 = g * c2 * phi(2, -h * c2) + c3 * c3 / c2 * phi(2, -h * c3)
    let b3 = p2 / (g * c2 + c3), b2 = g * b3
    return ([[], [first(c2)], [first(c3) - a32, a32]], [p1 - b2 - b3, b2, b3])
}

private func tableau(_ kind: ResKind, _ order: Int, _ i: Int, _ s: [Double]) -> Tableau {
    if kind == .deis {
        // starts with Ralston's Runge-Kutta steps until enough predictions are there
        if i <= order {
            return order == 2 ? Tableau(exponential: false, nodes: [0, 2 / 3], a: [[], [2 / 3]], b: [1 / 4, 3 / 4])
                : Tableau(exponential: false, nodes: [0, 1 / 2, 3 / 4], a: [[], [1 / 2], [0, 3 / 4]], b: [2 / 9, 1 / 3, 4 / 9])
        }
        let w = adamsWeights(nodes: (0 ..< order).map { s[i - $0] }, from: s[i], to: s[i + 1])
        return Tableau(exponential: false, b: w.map { $0 / (s[i + 1] - s[i]) })
    }
    let h = log(s[i] / s[i + 1])
    if kind == .resMulti {
        if h >= 1, s[i] < 0.1 { return Tableau(b: [phi(1, -h)]) }  // large last step at low noise: first order
        if h < 1, i >= order {
            return Tableau(b: resWeights(h, (0 ..< order).map { -log(s[i - $0] / s[i]) / h }).b)
        }
    }
    let c = order == 2 ? [0, 0.5] : [0, 0.5, 1]
    let (a, b) = resWeights(h, c)
    return Tableau(nodes: c, a: a, b: b)
}

func resSampler(_ kind: ResKind, order: Int, eta: Double, x xStart: MLXArray, sigmas sigmasIn: [Double],
                denoise: (MLXArray, Double) -> MLXArray, noise: () -> MLXArray,
                step: (Int, MLXArray) throws -> Void, model: SamplerModel) throws -> MLXArray {
    // The solver runs down to the model's smallest σ; the rest is a straight line to 0.
    var s: [Double] = []
    for v in sigmasIn where v != s.last { s.append(v) }
    let toZero = s.last == 0 && s.count > 1
    if toZero {
        let i = s.count - 2
        if s[i] < model.sigmaMin { s[i] = model.sigmaMin } else if s[i] - model.sigmaMin > 1e-4 { s.insert(model.sigmaMin, at: i + 1) }
    }
    let n = toZero ? s.count - 2 : s.count - 1
    var x = xStart
    var past: [MLXArray] = []  // first prediction of each step, newest first
    var lastSlope: MLXArray?

    /// Replaces part of the noise of `y` (at σ `to`, reached from x0 at σ `from`) by fresh noise.
    func renoise(_ y: MLXArray, _ x0: MLXArray, _ from: Double, _ to: Double) -> MLXArray {
        let up = to * eta, rest = (to * to - up * up).squareRoot()
        let signal = model.flow ? model.sigmaMax - to + rest : 1
        let slope = (x0 - y) / Float(from - to)
        let clean = x0 - slope * Float(from)
        let raw = noise()
        let centred = raw - raw.mean(axes: model.spatialAxes, keepDims: true)
        let unit = centred / std(raw, axes: model.spatialAxes, keepDims: true, ddof: 1)
        return clean * Float(signal) + slope * Float(rest) + unit * Float(up)
    }

    for i in 0 ..< n {
        let from = s[i], to = s[i + 1]
        let t = tableau(kind, order, i, s)
        let h = t.exponential ? log(from / to) : to - from
        func sigma(_ c: Double) -> Double { c == 0 ? from : c == 1 ? to : t.exponential ? from * exp(-h * c) : from + h * c }
        var x0 = x, xs = x
        var dens: [MLXArray] = []
        /// x0 + h·Σ wⱼ·kⱼ with k = D − x0 (exponential) or the slope (x0 − D)/σ, both taken from x0
        func advance(_ w: [Double], _ d: [MLXArray]) -> MLXArray {
            let f = t.exponential ? h : -h / from
            return x0 * Float(1 - f * w.reduce(0, +)) + weighted(zip(w, d).map { (f * $0, $1) })
        }
        for r in t.nodes.indices {
            dens.append(denoise(xs, sigma(t.nodes[r])))
            guard r + 1 < t.nodes.count else { break }
            let next = sigma(t.nodes[r + 1]), w = t.a[r + 1]
            xs = advance(w, dens)
            if eta > 0, next > 0 {
                xs = renoise(xs, x0, from, next)
                // "Bongmath": move x0 so that the stage with the new noise lies on its path (100 fixed-point steps)
                if sigma(t.nodes[r]) > model.sigmaMin, h < model.sigmaMax / 2, from > 0.03 {
                    let f = t.exponential ? h : -h / from, q = f * w.reduce(0, +), q100 = pow(q, 100)
                    let target = xs - weighted(zip(w, dens).map { (f * $0, $1) })
                    x0 = x0 * Float(q100) + target * Float((1 - q100) / (1 - q))
                }
            }
            eval(xs, x0)
        }
        let y = advance(t.b, dens + past)
        lastSlope = (x0 - y) / Float(from - to)
        x = eta > 0 && to > 0 ? renoise(y, x0, from, to) : y
        past = [dens[0]] + past.prefix(2)
        eval(x, lastSlope!)
        try step(min(i, sigmasIn.count - 2), dens[0])
    }
    guard toZero else { return x }
    guard let lastSlope else { return denoise(x, s[0]) }
    let out = x - lastSlope * Float(model.sigmaMin)
    if n < sigmasIn.count - 1 {
        eval(out)
        try step(sigmasIn.count - 2, out)
    }
    return out
}
