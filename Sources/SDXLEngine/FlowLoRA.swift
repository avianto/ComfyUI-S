// LoRA for the flow image models, applied at run time as x·Aᵀ·Bᵀ·scale next to the base
// weight. Works the same for BF16, INT8 and GGUF weights and never changes the stored weights.

import Foundation
import MLX
import MLXNN

/// One value shared by all projections of a scheduled LoRA. MLX captures the
/// current Float when the operation is constructed, even if it runs later.
final class FlowLoRAStrength {
    let curve: StrengthSchedule
    private(set) var value: Float
    init(_ curve: StrengthSchedule) {
        self.curve = curve
        value = Float(curve.strength(at: 0))
    }

    func update(_ percent: Double) -> Bool {
        let next = Float(curve.strength(at: percent))
        guard next != value else { return false }
        value = next
        return true
    }
}

/// A direct weight adjustment uses the same schedule as its adapter, without rank or alpha scaling.
struct FlowNormDelta {
    let vector: MLXArray
    let scale: Float
    let envelope: FlowLoRAStrength?
    var strength: Float { scale * (envelope?.value ?? 1) }
}

/// Owned by one installed adapter stack. No shared mutable sampler state.
final class FlowLoRATimeline {
    private var strengths: [FlowLoRAStrength] = []

    func read(_ spec: LoRASpec, peftMetadata: Bool = false,
              normDelta: ((String, FlowNormDelta) throws -> Void)? = nil) throws -> [String: [LoRAPair]] {
        let strength = spec.schedule.map(FlowLoRAStrength.init)
        let data = try FlowLoRA.read(spec, peftMetadata: peftMetadata) { name, vector in
            try normDelta?(name, FlowNormDelta(vector: vector, scale: spec.strength, envelope: strength))
        }
        guard let strength else { return data }
        strengths.append(strength)
        return data.mapValues { pairs in
            pairs.map { pair in
                var p = pair
                p.envelope = strength
                return p
            }
        }
    }

    func readAll(_ specs: [LoRASpec], peftMetadata: Bool = false,
                 normDelta: ((String, FlowNormDelta) throws -> Void)? = nil) throws -> [String: [LoRAPair]] {
        var data: [String: [LoRAPair]] = [:]
        for spec in specs {
            for (key, pairs) in try read(spec, peftMetadata: peftMetadata, normDelta: normDelta) {
                data[key, default: []] += pairs
            }
        }
        return data
    }

    func update(step: Int, steps: Int) -> Bool {
        guard !strengths.isEmpty else { return false }
        let percent = Double(step) / Double(max(1, steps - 1))
        var changed = false
        for strength in strengths {
            if strength.update(percent) { changed = true }
        }
        return changed
    }
}

protocol ScheduledFlowModel: AnyObject {
    var loraTimeline: FlowLoRATimeline { get }
    func invalidateLoRACaches()
}

extension ScheduledFlowModel {
    func invalidateLoRACaches() {}
}

/// One adapter on one linear layer: low rank (B·A) or LyCORIS LoKr (kron(w1, w2)), with optional output row
/// selection (fused weights split into parts) and placement (a part inside a fused weight).
public struct LoRAPair {
    enum Kind { case lowRank(a: MLXArray, b: MLXArray), kron(w1: MLXArray, w2: MLXArray) }
    let kind: Kind
    public let scale: Float
    fileprivate var envelope: FlowLoRAStrength?
    private var currentScale: Float { envelope.map { scale * $0.value } ?? scale }
    fileprivate var mergeOnce: Bool {
        if case .kron = kind { return envelope == nil }
        return false
    }
    var outRows: Range<Int>? = nil
    var place: (offset: Int, total: Int)? = nil

    init(a: MLXArray, b: MLXArray, scale: Float) { kind = .lowRank(a: a, b: b); self.scale = scale }
    init(kronW1: MLXArray, w2: MLXArray, scale: Float) { kind = .kron(w1: kronW1, w2: w2); self.scale = scale }

    var outDim: Int {
        if let r = outRows { return r.count }
        switch kind {
        case .lowRank(_, let b): return b.dim(0)
        case .kron(let w1, let w2): return w1.dim(0) * w2.dim(0)
        }
    }

    func apply(_ x: MLXArray) -> MLXArray {
        if envelope?.value == 0 {
            return MLXArray.zeros(Array(x.shape.dropLast()) + [place?.total ?? outDim], dtype: x.dtype)
        }
        var y: MLXArray
        switch kind {
        case .lowRank(let a, let b):
            y = matmul(matmul(x, a.T.asType(x.dtype)), b.T.asType(x.dtype))
        case .kron(let w1, let w2):
            // kron(W1, W2)·x = vec(W1 · X · W2ᵀ) with X = x reshaped to [n1, n2]
            // two plain 2D GEMMs (broadcast batched matmuls are slow in MLX)
            let lead = Array(x.shape.dropLast())
            let n1 = w1.dim(1), n2 = w2.dim(1), m1 = w1.dim(0), m2 = w2.dim(0)
            let t = matmul(x.reshaped(-1, n2), w2.T.asType(x.dtype)).reshaped(-1, n1, m2)  // X · W2ᵀ
            let u = matmul(t.transposed(0, 2, 1).reshaped(-1, n1), w1.T.asType(x.dtype)).reshaped(-1, m2, m1)  // (W1 · X · W2ᵀ)ᵀ
            y = u.transposed(0, 2, 1).reshaped(lead + [m1 * m2])
        }
        if let r = outRows { y = y[.ellipsis, r] }
        if let (offset, total) = place {
            let lead = Array(y.shape.dropLast())
            var parts: [MLXArray] = []
            if offset > 0 { parts.append(MLXArray.zeros(lead + [offset], dtype: y.dtype)) }
            parts.append(y)
            let rest = total - offset - y.dim(-1)
            if rest > 0 { parts.append(MLXArray.zeros(lead + [rest], dtype: y.dtype)) }
            y = concatenated(parts, axis: -1)
        }
        return y * currentScale
    }

    /// Output rows `range` (for fused weights kept split, e.g. qkv -> q/k/v, gate_up -> gate/up).
    func rows(_ range: Range<Int>) -> LoRAPair {
        var p = self
        let base = outRows?.lowerBound ?? 0
        p.outRows = (base + range.lowerBound) ..< (base + range.upperBound)
        return p
    }

    /// Places this adapter's output at `offset` inside a fused weight with `total` output rows.
    func embedded(offset: Int, total: Int) -> LoRAPair {
        var p = self
        p.place = (offset, total)
        return p
    }

    /// Dense ΔW (FP32) for merging into dense weights.
    func delta() -> MLXArray {
        var d: MLXArray
        switch kind {
        case .lowRank(let a, let b): d = matmul(b.asType(.float32), a.asType(.float32))
        case .kron(let w1, let w2):
            let m1 = w1.dim(0), n1 = w1.dim(1), m2 = w2.dim(0), n2 = w2.dim(1)
            d = (w1.asType(.float32).reshaped(m1, 1, n1, 1) * w2.asType(.float32).reshaped(1, m2, 1, n2)).reshaped(m1 * m2, n1 * n2)
        }
        if let r = outRows { d = d[r] }
        if let (offset, total) = place {
            d = concatenated([MLXArray.zeros([offset, d.dim(1)]), d, MLXArray.zeros([total - offset - d.dim(0), d.dim(1)])].filter { $0.dim(0) > 0 }, axis: 0)
        }
        return d * currentScale
    }
}

public enum FlowLoRA {
    /// Reads PEFT (lora_A/lora_B) and kohya-style (lora_down/lora_up, alpha) files; keys become module paths
    /// without prefixes, e.g. "layers.0.attention.qkv".
    /// `peftMetadata`: use the alpha from PEFT metadata when the file has no .alpha tensors (SDMLX Qwen21 adapters;
    /// ComfyUI itself ignores the metadata and uses scale 1).
    public static func read(_ spec: LoRASpec, peftMetadata: Bool = false) throws -> [String: [LoRAPair]] {
        try read(spec, peftMetadata: peftMetadata, onDiff: nil)
    }

    fileprivate static func read(_ spec: LoRASpec, peftMetadata: Bool,
                                 onDiff: ((String, MLXArray) throws -> Void)?) throws -> [String: [LoRAPair]] {
        let (arrays, metadata) = try loadArraysAndMetadata(url: URL(fileURLWithPath: spec.path))
        // PEFT files (diffusers save_lora_weights) keep alpha in their metadata instead of .alpha tensors
        var peftAlpha: Float?, peftRSLoRA = false
        var alphaPattern: [String: Float] = [:]
        if peftMetadata, let raw = metadata["lora_adapter_metadata"], let d = raw.data(using: .utf8),
           let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
            for prefix in ["transformer.", ""] {
                if peftAlpha == nil, let a = j[prefix + "lora_alpha"] as? Double { peftAlpha = Float(a) }
                if let r = j[prefix + "use_rslora"] as? Bool, r { peftRSLoRA = true }
                if let p = j[prefix + "alpha_pattern"] as? [String: Double] { for (k, v) in p { alphaPattern[k] = Float(v) } }
            }
        }
        func metadataAlpha(_ module: String) -> Float? {
            // PEFT: first pattern that matches a dotted suffix of the module name
            for (pattern, value) in alphaPattern where module == pattern || module.hasSuffix("." + pattern) { return value }
            return peftAlpha
        }
        func moduleName(_ name: String) -> String {
            for p in ["model.diffusion_model.", "diffusion_model.", "transformer.", "base_model.model."] where name.hasPrefix(p) {
                return String(name.dropFirst(p.count))
            }
            return name
        }
        var out: [String: [LoRAPair]] = [:]
        for (key, a) in arrays {
            if key.hasSuffix(".diff") {
                try onDiff?(moduleName(String(key.dropLast(5))), a)
                continue
            }
            var base: String
            var upKey: String
            // PEFT: <m>.lora_A[.<adapter>].weight ; kohya: <m>.lora_down.weight
            if let r = key.range(of: #"\.lora_A(\.[^.]+)?\.weight$"#, options: .regularExpression) {
                base = String(key[..<r.lowerBound])
                upKey = base + key[r].replacingOccurrences(of: ".lora_A", with: ".lora_B")
            } else if key.hasSuffix(".A") || key.hasSuffix(".lora_A") {  // Krea 2 control LoRAs
                base = String(key.dropLast(key.hasSuffix(".lora_A") ? 7 : 2)); upKey = key.dropLast() + "B"
            } else if key.hasSuffix(".lora_down.weight") {
                base = String(key.dropLast(".lora_down.weight".count)); upKey = base + ".lora_up.weight"
            } else if key.hasSuffix(".lora.down.weight") {
                base = String(key.dropLast(".lora.down.weight".count)); upKey = base + ".lora.up.weight"
            } else { continue }
            guard let b = arrays[upKey] else { continue }
            let rank = Float(a.dim(0))
            var scale = spec.strength
            if let alpha = arrays[base + ".alpha"] { scale *= alpha.asType(.float32).item(Float.self) / rank }
            else if let alpha = metadataAlpha(base) { scale *= alpha / (peftRSLoRA ? rank.squareRoot() : rank) }
            out[moduleName(base), default: []].append(LoRAPair(a: a.asType(.bfloat16), b: b.asType(.bfloat16), scale: scale))
        }
        // LyCORIS LoKr: ΔW = kron(w1, w2) · strength · (alpha / dim when a factor is decomposed, else 1)
        for key in arrays.keys where key.hasSuffix(".lokr_w1") || key.hasSuffix(".lokr_w1_a") {
            let base = String(key[..<key.range(of: ".lokr_w1")!.lowerBound])
            var dim: Float?
            var w1: MLXArray
            if let f = arrays[base + ".lokr_w1"] { w1 = f } else {
                guard let a = arrays[base + ".lokr_w1_a"], let b = arrays[base + ".lokr_w1_b"] else { continue }
                dim = Float(b.dim(0)); w1 = matmul(a.asType(.float32), b.asType(.float32))
            }
            var w2: MLXArray
            if let f = arrays[base + ".lokr_w2"] { w2 = f } else {
                guard let a = arrays[base + ".lokr_w2_a"], let b = arrays[base + ".lokr_w2_b"] else { continue }
                dim = Float(b.dim(0)); w2 = matmul(a.asType(.float32), b.asType(.float32))
            }
            var scale = spec.strength
            if let alpha = arrays[base + ".alpha"], let dim { scale *= alpha.asType(.float32).item(Float.self) / dim }
            out[moduleName(base), default: []].append(LoRAPair(kronW1: w1.asType(.bfloat16), w2: w2.asType(.bfloat16), scale: scale))
        }
        return out
    }
}

extension FlowLoRA {
    /// Maps kohya keys ("lora_unet_layers_0_attention_qkv") onto the model's module names by comparing with dots
    /// replaced by underscores. Other keys pass through.
    static func resolveKohya(_ data: [String: [LoRAPair]], known: [String]) -> [String: [LoRAPair]] {
        guard data.keys.contains(where: { $0.hasPrefix("lora_unet_") || $0.hasPrefix("lora_transformer_") }) else { return data }
        var byUnderscore: [String: String] = [:]
        for k in known { byUnderscore[k.replacingOccurrences(of: ".", with: "_")] = k }
        var out: [String: [LoRAPair]] = [:]
        for (k, v) in data {
            var key = k
            for p in ["lora_unet_", "lora_transformer_"] where key.hasPrefix(p) {
                let flat = String(key.dropFirst(p.count))
                key = byUnderscore[flat] ?? byUnderscore[flat.replacingOccurrences(of: "diffusion_model_", with: "")] ?? key
            }
            out[key, default: []] += v
        }
        return out
    }
}

extension StoredWeight {
    /// Adds LoRA pairs (indirect: stays a view on the base weight).
    /// LoKr (kron) adapters are merged into the weight once (as a run-time product they cost about a quarter of
    /// the base matmul); quantized weights are re-quantized to MLX 8-bit. Low-rank adapters stay run-time.
    func withLoRA(_ pairs: [LoRAPair]) -> StoredWeight {
        if pairs.isEmpty { return self }
        // A scheduled LoKr must stay separate, even alongside a fixed LoKr.
        let kron = pairs.filter(\.mergeOnce)
        let runtime = pairs.filter { !$0.mergeOnce }
        var merged = self
        if !kron.isEmpty, shape.count == 2 {
            var d = dense(.float32)
            for p in kron { d = d + p.delta() }
            if case .dense = self {
                let b = d.asType(.bfloat16); eval(b); merged = .dense(b)
            } else if Int8GPU.parts(self) != nil, let q = Int8GPU.quantize(d) {
                // the weight ran on the INT8 GPU path: back into the same form (ConvRot int8 rows), so steps stay as fast
                merged = q
            } else {
                let q = MLX.quantized(d.asType(.bfloat16), groupSize: 64, bits: 8)
                merged = .quantized(packed: q.wq, scales: q.scales, biases: q.biases!, groupSize: 64, bits: 8, shape: shape)
                merged.evaluate()
            }
            Memory.clearCache()
        } else if !kron.isEmpty {
            return .lora(self, pairs)
        }
        return runtime.isEmpty ? merged : .lora(merged, runtime)
    }
}

/// Linear layer with optional run-time LoRA (MOSS transformer).
final class LoRALinear: Linear {
    final class Box {
        var pairs: [LoRAPair] = []
        /// Adapters that only act on the image tokens of one box
        var regional: [(pair: LoRAPair, region: Int)] = []
        var regions: MossRegions?
        /// Int8 weight for the GPU's neural accelerators; `weight` is then only a placeholder with the right shape.
        var int8: StoredWeight?
        var isEmpty: Bool { pairs.isEmpty && regional.isEmpty }
    }
    let loraBox = Box()

    /// q, k and v share their input: one quantization of the activations for all. nil without int8 weights.
    static func int8(_ x: MLXArray, _ modules: [Linear]) -> [MLXArray]? {
        let m = modules.compactMap { $0 as? LoRALinear }, w = m.compactMap(\.loraBox.int8)
        guard w.count == modules.count, let ys = Int8GPU.linears(x, w) else { return nil }
        return zip(m, ys).map { l, y in l.adapted(l.bias.map { y + $0 } ?? y, x) }
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        var y: MLXArray
        let w = weight
        if let s = loraBox.int8 {
            y = s.linear(x)
            if let b = bias { y = y + b }
        } else if AneLinearCache.enabled, w.ndim == 2,
           let a = AneLinearCache.standard.run("module.\(ObjectIdentifier(self).hashValue)", x, id: ObjectIdentifier(w), n: w.dim(0), k: w.dim(1),
                                      dense: { w }, gpu: { xx, from in matmul(xx, w[from...].T) }) {
            y = bias.map { a + $0 } ?? a
        } else {
            y = super.callAsFunction(x)
        }
        return adapted(y, x)
    }

    private func adapted(_ base: MLXArray, _ x: MLXArray) -> MLXArray {
        var y = base
        for p in loraBox.pairs { y = y + p.apply(x) }
        if let r = loraBox.regions, r.active, !loraBox.regional.isEmpty { y = r.apply(loraBox.regional, x: x, base: y) }
        return y
    }
}
