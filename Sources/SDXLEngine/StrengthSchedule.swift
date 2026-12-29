// SDMLX's scheduler (node SDMLX_LoraSchedule): a strength that changes over the sampling steps. Used by LoRAs,
// ControlNets and IP-Adapters. Percent = step index / (steps − 1), like the Suite.

import Foundation

public struct StrengthSchedule: Hashable, Sendable {
    public static let modes = ["blend in", "blend out", "bell"]
    public static let curves = ["linear", "progressive", "progressive fast", "degressive", "degressive fast", "s-curve", "positive", "negative"]

    public let mode: String, curve: String
    public let minimum: Double, maximum: Double
    public let start: Double, end: Double

    /// Unknown or unsuitable curves fall back to the first one of the mode; swapped limits are put in order.
    public init(mode: String, curve: String, minimum: Double, maximum: Double, start: Double = 0, end: Double = 1) {
        let m = Self.modes.contains(mode) ? mode : "blend in"
        let allowed = ["blend in": ["linear", "progressive", "progressive fast", "s-curve"],
                       "blend out": ["linear", "degressive", "degressive fast", "s-curve"], "bell": ["positive", "negative"]][m]!
        self.mode = m
        self.curve = allowed.contains(curve) ? curve : allowed[0]
        self.minimum = min(minimum, maximum)
        self.maximum = max(minimum, maximum)
        self.start = start
        self.end = end
    }

    private static func degressive(_ p: Double) -> Double { 1 - (exp(4 * (1 - p)) - 1) / (exp(4) - 1) }
    private static func fastDegressive(_ p: Double) -> Double { (1 - exp(-8 * p)) / (1 - exp(-8)) }
    private static func sCurve(_ p: Double) -> Double {
        p < 0.5 ? 0.5 * (exp(4 * p * 2) - 1) / (exp(4) - 1) : 0.5 + 0.5 * degressive((p - 0.5) * 2)
    }

    func curveValue(_ progress: Double) -> Double {
        let p = min(max(progress, 0), 1)
        if mode == "bell" { return curve == "negative" ? 1 - sin(.pi * p) : sin(.pi * p) }
        let v: Double
        switch curve {
        // the Suite uses the same rising curves for "progressive" and "degressive"
        case "progressive", "degressive": v = Self.degressive(p)
        case "progressive fast", "degressive fast": v = Self.fastDegressive(p)
        case "s-curve": v = Self.sCurve(p)
        default: v = p
        }
        return mode == "blend out" ? 1 - v : v
    }

    /// Strength at `percent` (0…1) of the sampling; 0 outside start…end.
    public func strength(at percent: Double) -> Double {
        guard end > start, percent >= start, percent <= end else { return 0 }
        return minimum + (maximum - minimum) * curveValue((percent - start) / (end - start))
    }
}

/// When an adapter is active and how strong it is.
public struct AdapterTiming {
    public var strength: Double
    public var start: Double, end: Double
    public var schedule: StrengthSchedule?
    /// true: start/end are ComfyUI percentages of the noise schedule (sigmas); false: SDMLX percentages of the steps
    public var bySigma: Bool

    public init(strength: Double, start: Double = 0, end: Double = 1, schedule: StrengthSchedule? = nil, bySigma: Bool = false) {
        self.strength = strength; self.start = start; self.end = end; self.schedule = schedule; self.bySigma = bySigma
    }

    /// `percentToSigma` is only asked for 0 < percent < 1.
    func strength(percent: Double, sigma: Double, percentToSigma: (Double) -> Double) -> Double {
        if let schedule { return schedule.strength(at: percent) }
        if bySigma {
            let from = start <= 0 ? .infinity : start >= 1 ? 0 : percentToSigma(start)
            let to = end <= 0 ? .infinity : end >= 1 ? 0 : percentToSigma(end)
            return sigma <= from && sigma >= to ? strength : 0
        }
        guard end > start, percent >= start, percent <= end else { return 0 }
        return strength
    }
}
