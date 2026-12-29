// Run-time additions to the SDXL UNet that change from step to step: IP-Adapter attention and LoRAs with a schedule.
// Inside a compiled step the arrays arrive as inputs; UNetAdapters hands them to the layers while the graph is built.

import Foundation
import MLX
import MLXNN

/// All access is on the execution thread.
enum UNetAdapters {
    struct Attention {
        let scaling: IPAdapterPatch.Scaling
        /// Image keys and values by cross attention number
        let kv: [Int: (k: MLXArray, v: MLXArray)]
        /// Weight per attention block (11 in SDXL)
        let weights: MLXArray
    }
    nonisolated(unsafe) static var attentions: [Attention] = []
    /// Current strength of every scheduled LoRA
    nonisolated(unsafe) static var loraScales: MLXArray?

    static func with<R>(attentions a: [Attention], loraScales s: MLXArray?, _ body: () -> R) -> R {
        attentions = a
        loraScales = s
        defer { attentions = []; loraScales = nil }
        return body()
    }
}

/// Cross attention that can add the image tokens of IP-Adapters.
final class AdapterAttention: MultiHeadAttention {
    var moduleIndex = -1
    var transformerIndex = -1

    override func callAsFunction(_ queries: MLXArray, keys: MLXArray, values: MLXArray, mask: MLXArray? = nil) -> MLXArray {
        let active = moduleIndex < 0 ? [] : UNetAdapters.attentions.filter { $0.kv[moduleIndex] != nil }
        if active.isEmpty { return super.callAsFunction(queries, keys: keys, values: values, mask: mask) }

        func heads(_ x: MLXArray) -> MLXArray { x.reshaped(x.dim(0), x.dim(1), numHeads, -1).transposed(0, 2, 1, 3) }
        let q = heads(queryProjection(queries))
        let scale = sqrt(1 / Float(q.dim(-1)))
        func attend(_ k: MLXArray, _ v: MLXArray, _ mask: MLXArray?) -> MLXArray {
            let m: MLXFast.ScaledDotProductAttentionMaskMode = if let mask { .array(mask) } else { .none }
            return MLXFast.scaledDotProductAttention(queries: q, keys: heads(k), values: heads(v), scale: scale, mask: m)
        }
        var out = attend(keyProjection(keys), valueProjection(values), mask)
        for a in active {
            var (k, v) = a.kv[moduleIndex]!
            var w = a.weights[transformerIndex].asType(q.dtype)
            if a.scaling == .kvPenalty || a.scaling == .kMeanVPenalty { w = w * (Float(k.dim(-1)) / 1280) }
            switch a.scaling {
            case .vOnly:
                out = out + attend(k, v, nil) * w
            case .kv, .kvPenalty:
                k = k * w
                v = v * w
                out = out + attend(k, v, nil)
            case .kMeanVPenalty:
                let mean = v.mean(axis: 1, keepDims: true)
                k = k * w
                v = (v - mean) + mean * w
                out = out + attend(k, v, nil)
            }
        }
        return outProjection(out.transposed(0, 2, 1, 3).flattened(start: -2, end: -1))
    }
}

/// One scheduled LoRA on one layer: y += scales[index] · base · up(down(x))
struct ScheduledLoRATerm {
    let index: Int
    let down: MLXArray, up: MLXArray
}

final class ScheduledLinear: Linear {
    var terms: [ScheduledLoRATerm] = []
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        var y = super.callAsFunction(x)
        guard let s = UNetAdapters.loraScales else { return y }
        for t in terms { y = y + matmul(matmul(x, t.down.T), t.up.T) * s[t.index].asType(x.dtype) }
        return y
    }
}

final class ScheduledConv2d: LowMemConv2d {
    var terms: [ScheduledLoRATerm] = []
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        var y = super.callAsFunction(x)
        guard let s = UNetAdapters.loraScales else { return y }
        for t in terms {
            let d = conv2d(x, t.down, stride: .init(stride), padding: .init(padding))
            y = y + matmul(d, t.up.T) * s[t.index].asType(x.dtype)
        }
        return y
    }
}

extension SDXLModel {
    /// Puts LoRAs with a schedule on the UNet's layers. Their strength is set for every step while sampling.
    func installScheduledLoRAs(_ set: [LoRASpec]) throws {
        if set == scheduledLoRAs { return }
        var modules = Dictionary(uniqueKeysWithValues: unet.namedModules())
        for m in modules.values {
            (m as? ScheduledLinear)?.terms = []
            (m as? ScheduledConv2d)?.terms = []
        }
        scheduledLoRAs = []
        resetCompiledSteps()
        for (i, spec) in set.enumerated() {
            var matched = 0, unmatched = 0
            for (name, m) in try readLoRA(spec) {
                guard let down = m.down, let up = m.up else { continue }
                var base = name, part = m.splitIndex
                if let hash = name.firstIndex(of: "#") {
                    base = String(name[..<hash])
                    part = Int(name[name.index(after: hash)...])
                }
                if base.hasPrefix("lora_te") { continue }  // the schedule only concerns the UNet
                guard let targets = unetTargets[base] else { unmatched += 1; continue }
                let rank = down.dim(0), factor = (m.alpha ?? Float(rank)) / Float(rank)
                let u = up.reshaped(up.dim(0), -1).asType(.float32) * factor
                var chosen: [(LoRATarget, MLXArray)] = []
                if let part { if part < targets.count { chosen = [(targets[part], u)] } } else {
                    let rows = u.dim(0) / targets.count
                    chosen = targets.map { ($0, targets.count == 1 ? u : u[($0.part * rows) ..< (($0.part + 1) * rows)]) }
                }
                for (t, u) in chosen {
                    let path = String(t.key.dropLast(".weight".count))
                    guard let layer = modules[path], let dot = path.lastIndex(of: "."), let parent = modules[String(path[..<dot])] else {
                        unmatched += 1; continue
                    }
                    let child = String(path[path.index(after: dot)...])
                    func replace(_ new: Module) throws {
                        try parent.update(modules: ModuleChildren(values: [child: .value(new)]), verify: .none)
                        modules[path] = new
                    }
                    if let l = layer as? Linear {
                        let d = down.reshaped(rank, -1)
                        guard d.dim(1) == l.weight.dim(1), u.dim(0) == l.weight.dim(0), u.dim(1) == rank else { unmatched += 1; continue }
                        let s = try (l as? ScheduledLinear) ?? {
                            let n = ScheduledLinear(weight: l.weight, bias: l.bias)
                            try replace(n)
                            return n
                        }()
                        s.terms.append(.init(index: i, down: d.asType(dType), up: u.asType(dType)))
                    } else if let c = layer as? Conv2d, down.ndim == 4 {
                        let d = m.mlxLayout ? down : contiguous(down.transposed(0, 2, 3, 1))
                        guard d.shape.dropFirst() == c.weight.shape.dropFirst(), u.dim(0) == c.weight.dim(0), u.dim(1) == rank else { unmatched += 1; continue }
                        let s = try (c as? ScheduledConv2d) ?? {
                            let n = ScheduledConv2d(inputChannels: c.weight.dim(3), outputChannels: c.weight.dim(0),
                                                    kernelSize: .init((c.weight.dim(1), c.weight.dim(2))), stride: .init(c.stride), padding: .init(c.padding))
                            try n.update(parameters: c.parameters(), verify: .none)
                            try replace(n)
                            return n
                        }()
                        s.terms.append(.init(index: i, down: d.asType(dType), up: u.asType(dType)))
                    } else { unmatched += 1; continue }
                    matched += 1
                }
            }
            if matched == 0 {
                try installScheduledLoRAs([])
                throw SDXLError.unsupported("Incompatible SDXL LoRA: \(URL(fileURLWithPath: spec.path).lastPathComponent)")
            }
            print("Scheduled LoRA: \(URL(fileURLWithPath: spec.path).lastPathComponent), \(matched) layers, \(unmatched) unmatched")
        }
        let arrays = modules.values.flatMap { m in ((m as? ScheduledLinear)?.terms ?? (m as? ScheduledConv2d)?.terms ?? []).flatMap { [$0.down, $0.up] } }
        eval(arrays)
        scheduledLoRAs = set
    }
}
