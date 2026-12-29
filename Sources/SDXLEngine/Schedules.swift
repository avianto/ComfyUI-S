// Noise schedules shared by all model families: ComfyUI's beta, linear_quadratic, kl_optimal, ddim_uniform, karras and
// exponential, plus the two schedules the RES4LYF node pack adds to ComfyUI (beta57, bong_tangent).
// Written from the formulas; Tools/sampler-tests/convergence.py checks beta and beta57 against SciPy.

import Foundation

public enum Schedules {
    /// Schedules every family can compute from its sigma table
    public static let shared = ["karras", "exponential", "beta", "beta57", "bong_tangent", "linear_quadratic", "kl_optimal", "ddim_uniform"]

    /// `table`: the model's sigmas, ascending (ComfyUI model_sampling.sigmas). Returns nil for unknown names.
    public static func curve(_ name: String, steps: Int, table: [Double]) -> [Double]? {
        guard steps > 0, let low = table.first, let high = table.last else { return nil }
        switch name {
        case "karras":
            let rho = 7.0, a = pow(high, 1 / rho), b = pow(low, 1 / rho)
            return ramp(steps).map { pow(a + $0 * (b - a), rho) } + [0]
        case "exponential":
            return ramp(steps).map { exp(log(high) + $0 * (log(low) - log(high))) } + [0]
        case "kl_optimal":
            return ramp(steps).map { tan($0 * atan(low) + (1 - $0) * atan(high)) } + [0]
        case "beta": return betaCurve(steps, table: table, alpha: 0.6, beta: 0.6)
        case "beta57": return betaCurve(steps, table: table, alpha: 0.5, beta: 0.7)
        case "ddim_uniform":
            var ascending: [Double] = []
            var n = steps
            if abs(table[min(1, table.count - 1)]) <= 1e-5 { n += 1 } else { ascending = [0] }
            for i in stride(from: 1, to: table.count, by: max(table.count / n, 1)) { ascending.append(table[i]) }
            return ascending.reversed()
        case "linear_quadratic": return linearQuadratic(steps).map { $0 * high }
        case "bong_tangent": return bongTangent(steps)
        default: return nil
        }
    }

    /// 0 ... 1 in n points
    private static func ramp(_ n: Int) -> [Double] { (0 ..< n).map { n == 1 ? 0 : Double($0) / Double(n - 1) } }

    /// Timesteps at equal probability steps of a Beta(alpha, beta) distribution (arXiv 2407.12173). Steps that fall on
    /// the same table entry are merged, so very high step counts give a few steps less, as in ComfyUI.
    private static func betaCurve(_ steps: Int, table: [Double], alpha: Double, beta: Double) -> [Double] {
        var out: [Double] = []
        var last = -1
        for i in 0 ..< steps {
            let t = betaQuantile(1 - Double(i) / Double(steps), alpha, beta) * Double(table.count - 1)
            let index = Int(t.rounded(.toNearestOrEven))
            if index != last { out.append(table[index]) }
            last = index
        }
        return out + [0]
    }

    /// First half of the steps linear down to 1 - 0.025, then quadratic to 0 (Mochi)
    private static func linearQuadratic(_ steps: Int) -> [Double] {
        if steps == 1 { return [1, 0] }
        let threshold = 0.025, n = Double(steps), lin = Double(steps / 2), quad = n - lin
        let diff = lin - threshold * n
        let a = diff / (lin * quad * quad)
        let b = threshold / lin - 2 * diff / (quad * quad)
        let c = a * lin * lin
        return (0 ..< steps).map { i in
            let x = Double(i)
            return 1 - (i < steps / 2 ? x * threshold / lin : a * x * x + b * x + c)
        } + [0]
    }

    /// Two arctangent slopes, 1 -> 0.5 and 0.5 -> 0, joined at 60 % of the steps. The values are absolute (1 ... 0), made
    /// for flow models.
    private static func bongTangent(_ stepsIn: Int) -> [Double] {
        if stepsIn == 1 { return [1, 0] }
        let steps = stepsIn + 2
        let pivot = Int(Double(steps) * 0.6)
        let first = Int((Double(steps) * 0.6 + Double(steps) * 0.6) / 2)
        let slope = 0.2 / (Double(steps) / 40)
        func slopePart(_ n: Int, pivot: Int, from: Double, to: Double) -> [Double] {
            let raw = (0 ..< n).map { atan(-slope * Double($0 - pivot)) }
            guard let top = raw.first, let bottom = raw.last, top != bottom else { return [from] }
            return raw.map { ($0 - bottom) / (top - bottom) * (from - to) + to }
        }
        return slopePart(first, pivot: pivot, from: 1, to: 0.5).dropLast()
            + slopePart(steps - first, pivot: pivot - first, from: 0.5, to: 0)
    }

    // MARK: Beta distribution

    /// Inverse of the regularized incomplete beta function (bisection on the monotone CDF)
    static func betaQuantile(_ p: Double, _ a: Double, _ b: Double) -> Double {
        if p <= 0 { return 0 }
        if p >= 1 { return 1 }
        var lo = 0.0, hi = 1.0
        for _ in 0 ..< 200 {
            let mid = (lo + hi) / 2
            if mid == lo || mid == hi { break }
            if betaCDF(mid, a, b) < p { lo = mid } else { hi = mid }
        }
        return (lo + hi) / 2
    }

    static func betaCDF(_ x: Double, _ a: Double, _ b: Double) -> Double {
        if x <= 0 { return 0 }
        if x >= 1 { return 1 }
        let front = exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log1p(-x))
        return x < (a + 1) / (a + b + 2) ? front * betaFraction(x, a, b) / a : 1 - front * betaFraction(1 - x, b, a) / b
    }

    /// Continued fraction of the incomplete beta function (modified Lentz)
    private static func betaFraction(_ x: Double, _ a: Double, _ b: Double) -> Double {
        let tiny = 1e-300
        func safe(_ v: Double) -> Double { abs(v) < tiny ? tiny : v }
        var c = 1.0, d = 1 / safe(1 - (a + b) * x / (a + 1)), h = d
        for m in 1 ... 500 {
            let k = Double(m)
            let even = k * (b - k) * x / ((a + 2 * k - 1) * (a + 2 * k))
            d = 1 / safe(1 + even * d); c = safe(1 + even / c); h *= d * c
            let odd = -(a + k) * (a + b + k) * x / ((a + 2 * k) * (a + 2 * k + 1))
            d = 1 / safe(1 + odd * d); c = safe(1 + odd / c)
            let change = d * c
            h *= change
            if abs(change - 1) < 1e-15 { break }
        }
        return h
    }
}
