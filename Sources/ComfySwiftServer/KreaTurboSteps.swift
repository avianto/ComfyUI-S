import Foundation
import SDXLEngine

/// Opt in manually since Turbo and Raw may have identical tensor layouts.
/// The same plan drives logging and the sampler, including every tile.
struct KreaTurboSteps {
    enum Mode: String, CaseIterable {
        case standard = "Standard"
        case fixed = "Turbo Fixed"
        case adaptive = "Turbo Adaptive"
    }

    static let key = "krea2_mode"
    static let total = 8
    let mode: Mode
    let count: Int
    let denoise: Double

    init?(_ inputs: [String: Any]) {
        guard flowInput(inputs, "mlx_model")?.model.family == "krea2" else { return nil }
        // 0.5.18 API prompts used a Boolean. An explicit new mode takes precedence.
        if let name = stringInput(inputs, Self.key) {
            guard let selected = Mode(rawValue: name), selected != .standard else { return nil }
            mode = selected
        } else {
            guard asBool(inputs[Self.key] ?? inputs["krea2_turbo_fixed_steps"]) == true else { return nil }
            mode = .fixed
        }
        let d = asDouble(inputs["denoise"]) ?? 1
        denoise = d.isFinite ? min(1, max(0, d)) : 0
        if denoise == 0 { count = 0 }
        else if mode == .fixed { count = max(1, Int((denoise * Double(Self.total)).rounded())) }
        else { count = min(100, max(1, asInt(inputs["steps"]) ?? Self.total)) }
    }

    func sigmas(_ model: FlowImageModel) throws -> [Float] {
        guard count > 0 else { return [0] }
        if mode == .fixed {
            let grid = try model.sigmas("simple", steps: Self.total, shift: nil)
            return Array(grid.suffix(count + 1))
        }
        // Match the ordinary Simple starting sigma, including integer rounding.
        // At tiny denoise the entire suffix is below one 1/10000 table interval.
        let full = Int(min(Double(count) * 10000, Double(count) / denoise))
        let start = try model.sigmas("simple", steps: full, shift: nil)[full - count]
        guard count > 1 else { return [start, 0] }
        // As in the M1 trials: seven equal intervals to half sigma for 8 steps,
        // then one final jump to zero. Generalize to the selected step count.
        return (0..<count).map { start * (1 - Float($0) / Float(2 * (count - 1))) } + [0]
    }

    static func install(on node: inout NodeDef) {
        let detailer = node.name == "SDMLX_InpaintDetailer"
        let hint = "For Krea 2 Turbo. Leave Standard selected for Raw. "
            + "Turbo Fixed uses the last part of the 8-step schedule (0.15 runs 1 step, 0.25 runs 2). "
            + "Turbo Adaptive keeps your step count and removes half the noise in the last step. "
            + "Both use Euler and override the scheduler and Sampler Zoo. CFG stays adjustable. "
            + (detailer ? "A single step uses the soft mask directly." : "Both skip extra detail_steps.")
        node.optional.append((key, [Mode.allCases.map { $0.rawValue }, ["default": Mode.standard.rawValue, "tooltip": hint]]))
        let run = node.run
        node.run = { inputs, ctx in
            guard let plan = KreaTurboSteps(inputs), plan.count > 0, let ref = flowInput(inputs, "mlx_model") else {
                return try run(inputs, ctx)
            }
            var sampling = inputs
            sampling["__sigmas"] = Value.sigmas(try plan.sigmas(ref.model))
            sampling["steps"] = plan.count
            sampling["sampler_name"] = "euler"
            sampling["scheduler"] = plan.mode == .fixed ? "simple" : "turbo_adaptive"
            sampling.removeValue(forKey: "sampler_zoo")
            if detailer {
                // A single binary differential pass would discard every grey pixel.
                if plan.count == 1 { sampling["soft_mask_strength"] = 0.0 }
            } else {
                sampling["detail_steps"] = 0
            }
            return try run(sampling, ctx)
        }
    }
}
