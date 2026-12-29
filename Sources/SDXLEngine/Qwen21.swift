// Qwen Image 2.1 in Swift: Qwen3-VL 8B text stack (text only), the 32-block MMDiT-style transformer with
// block-causal attention, and the RGBA Wan-style VAE decoder. Follows SDMLX's qwen21_native port.

import Foundation
import MLX
import MLXNN

// MARK: - Small helpers

@inline(__always) func lin(_ x: MLXArray, _ w: MLXArray) -> MLXArray { matmul(x, w.T) }
@inline(__always) func siluF(_ x: MLXArray) -> MLXArray { x * sigmoid(x) }

/// LayerNorm without affine parameters, computed in FP32, returned in the input dtype.
func plainLayerNorm(_ x: MLXArray, eps: Float = 1e-6) -> MLXArray {
    MLXFast.layerNorm(x.asType(.float32), weight: nil, bias: nil, eps: eps).asType(x.dtype)
}

func rmsNormF32(_ x: MLXArray, _ w: MLXArray, eps: Float = 1e-6) -> MLXArray {
    MLXFast.rmsNorm(x.asType(.float32), weight: w.asType(.float32), eps: eps).asType(x.dtype)
}

func loadStripped(_ url: URL, prefixes: [String]) throws -> [String: MLXArray] {
    var out: [String: MLXArray] = [:]
    for (k, v) in try loadArrays(url: url) {
        var key = k
        for p in prefixes where key.hasPrefix(p) { key = String(key.dropFirst(p.count)); break }
        out[key] = v
    }
    return out
}

// MARK: - Text encoder

public final class Qwen21TextEncoder {
    public static let systemPrefix = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
    let w: [String: StoredWeight]
    let tokenizer: QwenTokenizer
    let layers = 36, heads = 32, kvHeads = 8, headDim = 128
    let ropeBase: Float = 5_000_000
    let prefixLength: Int

    public init(weights: URL, tokenizerDir: URL) throws {
        var arrays: [String: StoredWeight] = [:]
        // BF16 or ComfyUI INT8 (comfy_quant, ConvRot) files; INT8 stays quantized
        // vision tower, lm_head and MTP are not needed for the text conditioning: not even read from disk
        let skip = ["model.visual.", "visual.", "lm_head.", "mtp.", "model.mtp."]
        for (k, v) in try loadStoredWeights(weights, stripPrefixes: ["model.language_model.", "model."], skipPrefixes: skip) {
            guard !k.contains("visual."), k != "lm_head.weight", !k.hasPrefix("mtp.") else { continue }
            if case .dense(let a) = v { arrays[k] = .dense(a.asType(.bfloat16)) } else { arrays[k] = v }
        }
        guard arrays["embed_tokens.weight"] != nil, arrays["layers.35.mlp.down_proj.weight"] != nil else {
            throw SDXLError.unsupported("Expected a Qwen3-VL-8B text encoder: \(weights.lastPathComponent)")
        }
        w = arrays
        tokenizer = try QwenTokenizer(directory: tokenizerDir)
        prefixLength = tokenizer.encode(Self.systemPrefix).count
    }

    func rope(_ x: MLXArray, cos c: MLXArray, sin s: MLXArray) -> MLXArray {
        let halves = x.split(parts: 2, axis: -1)
        return x * c + concatenated([-halves[1], halves[0]], axis: -1) * s
    }

    public func tokens(_ prompt: String) -> [Int32] {
        let p = prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? " " : prompt
        return tokenizer.encode(Self.systemPrefix + "<|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\n")
    }

    /// Last decoder state before the final norm, without the system-prefix tokens: [1, T, 4096] BF16.
    public func encode(_ prompt: String) -> MLXArray { encode(ids: tokens(prompt)) }

    public func encode(ids: [Int32], observer: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        let t = ids.count
        // HF rotary: cos/sin in FP32, cast to the activation dtype, rotate_half in BF16
        let inv = MLXArray((0 ..< headDim / 2).map { 1 / pow(ropeBase, Float(2 * $0) / Float(headDim)) })
        let freqs = MLXArray(0 ..< t).asType(.float32).reshaped(t, 1) * inv.reshaped(1, -1)
        let x = w["embed_tokens.weight"]!.rows(MLXArray(ids)).reshaped(1, t, -1)
        return decoder(x, frequencies: freqs, observer: observer)[0..., prefixLength...]
    }

    /// All decoder layers; `deepstack` [1, T, D] is added after the first layers (image prompts).
    func decoder(_ embedded: MLXArray, frequencies freqs: MLXArray, deepstack: [MLXArray] = [],
                 observer: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        var x = embedded
        let t = x.dim(1)
        let emb = concatenated([freqs, freqs], axis: -1)
        let rc = cos(emb).asType(.bfloat16), rs = sin(emb).asType(.bfloat16)
        for i in 0 ..< layers {
            let p = "layers.\(i)."
            let h = rmsNormF32(x, w.vector(p + "input_layernorm.weight"))
            var q = w.linear(h, p + "self_attn.q_proj").reshaped(1, t, heads, headDim)
            var k = w.linear(h, p + "self_attn.k_proj").reshaped(1, t, kvHeads, headDim)
            let v = w.linear(h, p + "self_attn.v_proj").reshaped(1, t, kvHeads, headDim).transposed(0, 2, 1, 3)
            q = rmsNormF32(q, w.vector(p + "self_attn.q_norm.weight")).transposed(0, 2, 1, 3)
            k = rmsNormF32(k, w.vector(p + "self_attn.k_norm.weight")).transposed(0, 2, 1, 3)
            q = rope(q, cos: rc, sin: rs)
            k = rope(k, cos: rc, sin: rs)
            // the reference attends in FP32
            let a = MLXFast.scaledDotProductAttention(queries: q.asType(.float32), keys: k.asType(.float32), values: v.asType(.float32),
                                                      scale: 1 / Float(headDim).squareRoot(), mask: .causal).asType(.bfloat16)
            x = x + w.linear(a.transposed(0, 2, 1, 3).reshaped(1, t, -1), p + "self_attn.o_proj")
            let y = rmsNormF32(x, w.vector(p + "post_attention_layernorm.weight"))
            let g = w.linear(y, p + "mlp.gate_proj"), u = w.linear(y, p + "mlp.up_proj")
            x = x + w.linear(siluF(g) * u, p + "mlp.down_proj")
            if i < deepstack.count { x = x + deepstack[i] }
            eval(x)
            observer?("layer.\(i)", x)
        }
        return x
    }
}

// MARK: - Transformer

public final class Qwen21Transformer {
    let w: [String: MLXArray]
    var loras: [String: [LoRAPair]] = [:]
    private var normDeltas: [String: [FlowNormDelta]] = [:]
    /// Int8 weights for the GPU's neural accelerators; `w` then only holds placeholders with the right shape.
    var int8: [String: StoredWeight] = [:]
    let blocks = 32, heads = 32, headDim = 128
    let axes = [16, 56, 56]
    public var contextDim: Int { w["txt_in.in_layer.weight"]!.dim(1) }

    public init(url: URL) throws {
        var arrays: [String: MLXArray] = [:]
        var packed: [String: StoredWeight] = [:]
        // ANE splits read the dense arrays directly, so they must never see placeholders.
        let useInt8 = Int8GPU.enabled && !AneConfig.enabled
        func isProjection(_ key: String) -> Bool {
            key.hasPrefix("transformer_blocks.") && key.hasSuffix(".weight") && !key.contains("norm") && !key.contains("mod")
        }
        for (k, stored) in try BlockStream.transformerWeights(url) {
            let fused = k.hasSuffix(".img_mlp.gate_up.weight")
            if fused && (stored.shape.count != 2 || stored.shape[0] == 0 || stored.shape[0] % 2 != 0) {
                throw SDXLError.unsupported("Invalid Qwen Image 2.1 gate/up projection: \(k)")
            }
            // Keep the checkpoint's original INT8 rows, scales and optional ConvRot transform.
            if useInt8, isProjection(k), Int8GPU.parts(stored) != nil {
                if !fused {
                    packed[k] = stored
                    continue
                }
                let half = stored.shape[0] / 2
                if let gate = stored.int8Rows(0 ..< half), let up = stored.int8Rows(half ..< 2 * half) {
                    packed[k.replacingOccurrences(of: "gate_up", with: "gate_layer")] = gate
                    packed[k.replacingOccurrences(of: "gate_up", with: "proj")] = up
                    continue
                }
            }
            let b = stored.dense(.bfloat16)
            eval(b)
            if fused {
                let halves = b.split(parts: 2, axis: 0)
                arrays[k.replacingOccurrences(of: "gate_up", with: "gate_layer")] = halves[0]
                arrays[k.replacingOccurrences(of: "gate_up", with: "proj")] = halves[1]
            } else {
                arrays[k] = b
            }
        }
        let lastQuery = "transformer_blocks.31.attn.to_q.weight"
        guard arrays["img_in.weight"]?.dim(1) == 64, arrays[lastQuery] != nil || packed[lastQuery] != nil else {
            throw SDXLError.unsupported("Expected a Qwen Image 2.1 model: \(url.lastPathComponent)")
        }
        let direct = packed.count
        if useInt8 && Int8GPU.convertsDense {
            for k in arrays.keys.sorted() where isProjection(k) {
                guard let a = arrays[k], let q = Int8GPU.quantize(a) else { continue }
                packed[k] = q
                arrays[k] = nil
            }
        }
        // Keep the same names and shapes for LoRA matching, including split gate/up.
        for (k, q) in packed {
            int8[String(k.dropLast(7))] = q
            arrays[k] = broadcast(MLXArray(Float(0)).asType(.bfloat16), to: q.shape)
        }
        if !packed.isEmpty {
            Memory.clearCache()
            print("  Qwen 2.1 · 8-bit GPU: \(direct) projections loaded directly, \(packed.count - direct) converted")
        }
        w = arrays
        eval(Array(w.values))
    }

    /// Random weights of the given shapes (speed tests on machines without the model).
    public init(randomShapes: [String: [Int]]) {
        MLXRandom.seed(11)
        var arrays: [String: MLXArray] = [:]
        for (k, shape) in randomShapes {
            let a = (MLXRandom.normal(shape) * (k.hasSuffix("norm_q.weight") || k.hasSuffix("norm_k.weight") || k.contains("norm") ? 0.1 : 0.02)).asType(.bfloat16)
            eval(a)
            if k.hasSuffix(".img_mlp.gate_up.weight") {
                let halves = a.split(parts: 2, axis: 0)
                arrays[k.replacingOccurrences(of: "gate_up", with: "gate_layer")] = halves[0]
                arrays[k.replacingOccurrences(of: "gate_up", with: "proj")] = halves[1]
            } else { arrays[k] = a }
        }
        w = arrays
    }

    /// x·Wᵀ plus LoRA (name without ".weight").
    static let w8a8Sim = ProcessInfo.processInfo.environment["QWEN21_W8A8_SIM"] != nil

    // MARK: Neural Engine (M1–M4): part of the output rows of the QKV and MLP input projections run on the ANE
    // while the GPU computes the rest (AneSplit). LoRAs are added on the GPU on the full output.
    var aneSplits: [String: AneSplit] = [:]
    var aneTokens = 0
    var aneFailed = false

    func aneLinears(_ x: MLXArray, _ names: [String], key: String, fraction: Double = AneConfig.fraction) -> [MLXArray]? {
        guard AneConfig.enabled, fraction > 0, !aneFailed, !Self.w8a8Sim else { return nil }
        let t = x.dim(0)
        if aneTokens != t { aneSplits = [:]; aneTokens = t }
        if aneSplits[key] == nil {
            do {
                aneSplits[key] = try AneSplit(weights: names.map { w[$0 + ".weight"]! },
                                              tokens: t, fraction: fraction,
                                              sharedBuffers: AneLinearCache.shareBuffers)
            } catch {
                print("Neural Engine off (Qwen 2.1): \(error)"); aneFailed = true; return nil
            }
        }
        let split = aneSplits[key]!
        do {
            var outs = try split(x, gpu: { i, from in
                let wt = self.w[names[i] + ".weight"]!
                return from < wt.dim(0) ? lin(x, wt[from...]) : nil
            }, bias: { _ in nil })
            for (i, n) in names.enumerated() { if let pairs = loras[n] { for p in pairs { outs[i] = outs[i] + p.apply(x) } } }
            return outs
        } catch {
            print("Neural Engine off (Qwen 2.1): \(error)"); aneFailed = true; return nil
        }
    }

    /// Simulates the Neural Engine path: int8 weights (per output row) and int8 activations (per token).
    func w8a8(_ x: MLXArray, _ wt: MLXArray) -> MLXArray {
        let xf = x.asType(.float32), wf = wt.asType(.float32)
        let sx = maximum(abs(xf).max(axis: -1, keepDims: true), MLXArray(Float(1e-8))) / 127
        let sw = maximum(abs(wf).max(axis: -1, keepDims: true), MLXArray(Float(1e-8))) / 127
        let xq = clip(round(xf / sx), min: -127, max: 127), wq = clip(round(wf / sw), min: -127, max: 127)
        return (matmul(xq, wq.T) * sx * sw.reshaped(1, -1)).asType(x.dtype)
    }

    func l(_ x: MLXArray, _ name: String, adding extra: MLXArray? = nil) -> MLXArray {
        let pairs = loras[name] ?? []
        let big = name.contains("transformer_blocks.")
        var y: MLXArray
        if let weight = int8[name] {
            // Preserve addition order for stacks. Only the first delta can be fused.
            let first = pairs.first?.apply(x) ?? extra
            if let first {
                y = Int8GPU.linear(x, weight, adding: first) ?? (weight.linear(x) + first)
                for pair in pairs.dropFirst() { y = y + pair.apply(x) }
                if !pairs.isEmpty, let extra { y = y + extra }
                return y
            }
            return weight.linear(x)
        }
        let weight = w[name + ".weight"]!
        y = Self.w8a8Sim && big ? w8a8(x, weight) : lin(x, weight)
        for pair in pairs { y = y + pair.apply(x) }
        if let extra { y = y + extra }
        return y
    }

    /// A fused adapter shares its input projection. Split its result only after applying it once.
    func mlpInputs(_ x: MLXArray, _ prefix: String, aneKey: String? = nil) -> (MLXArray, MLXArray) {
        let gate = prefix + "img_mlp.gate_layer", up = prefix + "img_mlp.proj"
        let pairs = loras[prefix + "img_mlp.gate_up"] ?? []
        var outputs: (MLXArray, MLXArray)
        var remaining = pairs[...]
        if let aneKey, let ane = aneLinears(x.reshaped(-1, x.dim(-1)), [gate, up], key: aneKey) {
            outputs = (ane[0].reshaped(1, x.dim(1), -1), ane[1].reshaped(1, x.dim(1), -1))
        } else {
            let first = remaining.popFirst()?.apply(x).split(parts: 2, axis: -1)
            outputs = (l(x, gate, adding: first?[0]), l(x, up, adding: first?[1]))
        }
        for pair in remaining {
            let halves = pair.apply(x).split(parts: 2, axis: -1)
            outputs = (outputs.0 + halves[0], outputs.1 + halves[1])
        }
        return outputs
    }

    func normWeight(_ name: String) -> MLXArray {
        let base = w[name + ".weight"]!
        guard let deltas = normDeltas[name] else { return base }
        var result = base.asType(.float32)
        for delta in deltas where delta.strength != 0 { result = result + delta.vector.asType(.float32) * delta.strength }
        return result.asType(base.dtype)
    }

    public func setLoRAs(_ raw: [String: [LoRAPair]]) -> (Int, Int) {
        setLoRAs(raw, norms: [:])
    }

    func setLoRAs(_ raw: [String: [LoRAPair]], norms: [String: [FlowNormDelta]]) -> (Int, Int) {
        loras = [:]
        normDeltas = norms
        var known = w.keys.filter { $0.hasSuffix(".weight") }.map { String($0.dropLast(7)) }
        known += known.filter { $0.hasSuffix(".img_mlp.gate_layer") }.map { $0.replacingOccurrences(of: "gate_layer", with: "gate_up") }
        let data = FlowLoRA.resolveKohya(raw, known: known)
        var unmatched = 0
        for (key, pairs) in data {
            if key.hasSuffix(".img_mlp.gate_up") {
                let prefix = String(key.dropLast("gate_up".count))
                guard let gate = w[prefix + "gate_layer.weight"], let up = w[prefix + "proj.weight"],
                      gate.shape == up.shape, pairs.allSatisfy({ $0.outDim == 2 * gate.dim(0) }) else {
                    unmatched += 1
                    continue
                }
            } else if w[key + ".weight"] == nil {
                unmatched += 1
                continue
            }
            loras[key] = pairs
        }
        return (loras.count + norms.count, unmatched)
    }

    public static func isQwen21(_ url: URL) -> Bool {
        guard let h = weightNamesText(url) else { return false }  // safetensors header or GGUF tensor names
        return h.contains("transformer_blocks.31.attn.to_q.weight") && h.contains("txt_in.text_norm.weight")

    }

    /// Rotary angles [L, 64] for [text | image] (frame, height, width axes).
    func ropeAngles(textLength: Int, h: Int, w imgW: Int) -> MLXArray {
        let theta: Float = 10000
        var frame = (0 ..< textLength).map(Float.init), hi = frame, wi = frame
        for y in 0 ..< h {
            for x in 0 ..< imgW {
                frame.append(Float(textLength))
                hi.append(Float(y - (h - h / 2)))
                wi.append(Float(x - (imgW - imgW / 2)))
            }
        }
        var parts: [MLXArray] = []
        for (idx, d) in zip([frame, hi, wi], axes) {
            let omega = MLXArray((0 ..< d / 2).map { 1 / pow(theta, Float(2 * $0) / Float(d)) })
            parts.append(MLXArray(idx).reshaped(-1, 1) * omega.reshaped(1, -1))
        }
        return concatenated(parts, axis: -1)
    }

    static func applyRope(_ x: MLXArray, cos c: MLXArray, sin s: MLXArray) -> MLXArray {
        // x [B, L, H, D]; pairs (2k, 2k+1) rotate by angle k
        let f = x.asType(.float32).reshaped(x.dim(0), x.dim(1), x.dim(2), -1, 2)
        let re = f[.ellipsis, 0], im = f[.ellipsis, 1]
        let cc = c.reshaped(1, c.dim(0), 1, c.dim(1)), ss = s.reshaped(1, s.dim(0), 1, s.dim(1))
        let out = stacked([re * cc - im * ss, re * ss + im * cc], axis: -1)
        return out.reshaped(x.shape).asType(x.dtype)
    }

    /// Time embedding rows [sampled t, t = 0] and the shared block modulation [2, 16384].
    func timeEmbedding(_ sigma: Float) -> (MLXArray, MLXArray) {
        // timestep rounding of the pinned pipeline: sigma·1000 in BF16, /1000 in FP32, back to BF16
        let ts = (MLXArray([sigma * 1000]).asType(.bfloat16).asType(.float32) / 1000).asType(.bfloat16)
        let rows = concatenated([ts, MLXArray.zeros([1], dtype: .bfloat16)])
        let half = 128
        let freqs = exp(-log(Float(10000)) * MLXArray(0 ..< half).asType(.float32) / Float(half))
        let args = rows.asType(.float32).reshaped(2, 1) * 1000 * freqs.reshaped(1, half)
        let proj = concatenated([cos(args), sin(args)], axis: -1).asType(.bfloat16)
        let temb = l(siluF(l(proj, "time_text_embed.timestep_embedder.linear_1")),
                     "time_text_embed.timestep_embedder.linear_2")
        return (temb, l(siluF(temb), "modulation.1"))
    }

    /// Text projection: zero-centred RMS norm, Linear, GELU(tanh), Linear
    func projectText(_ context: MLXArray) -> MLXArray {
        let tn = (normWeight("txt_in.text_norm").asType(.float32) + 1)
        let text = MLXFast.rmsNorm(context.asType(.float32), weight: tn, eps: 1e-6).asType(.bfloat16)
        return l(geluApproximate(l(text, "txt_in.in_layer")), "txt_in.out_layer")
    }

    /// latent [1, 64, h, w]; sigma in (0, 1]; context [1, T, 4096] -> velocity [1, 64, h, w] FP32
    public func callAsFunction(_ latent: MLXArray, sigma: Float, context: MLXArray, skipLayers: Set<Int> = [],
                               controls: [(net: Qwen21ControlNet, condition: MLXArray, strength: Float)] = []) -> MLXArray {
        let h = latent.dim(2), wd = latent.dim(3), n = h * wd
        let textLength = context.dim(1)
        let (temb, modulation) = timeEmbedding(sigma)
        func select(_ m: MLXArray) -> MLXArray {
            // text tokens read the t=0 row, image tokens the sampled-t row
            concatenated([broadcast(m[1 ..< 2].reshaped(1, 1, -1), to: [1, textLength, m.dim(-1)]),
                          broadcast(m[0 ..< 1].reshaped(1, 1, -1), to: [1, n, m.dim(-1)])], axis: 1)
        }
        let mods = modulation.split(parts: 2, axis: -1)
        let mod1 = select(mods[0]), mod2 = select(mods[1])
        let m1 = mod1.split(parts: 2, axis: -1), m2 = mod2.split(parts: 2, axis: -1)
        let scale1 = 1 + m1[0], gate1 = tanh(m1[1]), scale2 = 1 + m2[0], gate2 = tanh(m2[1])

        let text = projectText(context)
        let tokens = latent.asType(.bfloat16).transposed(0, 2, 3, 1).reshaped(1, n, 64)
        var x = concatenated([text, l(tokens, "img_in")], axis: 1)

        let angles = ropeAngles(textLength: textLength, h: h, w: wd)
        let rc = cos(angles), rs = sin(angles)
        let scale = 1 / Float(headDim).squareRoot()
        let prof = ProcessInfo.processInfo.environment["QWEN21_PROFILE"] != nil
        var pt = [Double](repeating: 0, count: 8), pc = Date()
        func mark(_ i: Int, _ arrs: MLXArray...) { if prof { eval(arrs); pt[i] += Date().timeIntervalSince(pc); pc = Date() } }
        defer { if AneConfig.enabled, ProcessInfo.processInfo.environment["COMFYSWIFT_ANE_PROF"] != nil { let a = AneSplit.stats; print(String(format: "ane ms: prepare %.0f wait %.0f total %.0f calls %.0f", a[0]*1000, a[1]*1000, a[2]*1000, a[3])); AneSplit.stats = [0, 0, 0, 0] } }
        defer { if prof { print(String(format: "qwen21 block profile ms: norm1 %.0f qkv %.0f normrope %.0f attn %.0f out %.0f norm2 %.0f mlp %.0f", pt[0]*1000, pt[1]*1000, pt[2]*1000, pt[3]*1000, pt[4]*1000, pt[5]*1000, pt[6]*1000)) } }
        let input = Qwen21BlockInput(rc: rc, rs: rs, scale1: scale1, gate1: gate1, scale2: scale2, gate2: gate2,
                                     segments: [(0 ..< textLength, true), (textLength ..< textLength + n, false)], prefix: textLength)
        let control = controls.map { Qwen21ControlState($0.net, condition: $0.condition, strength: $0.strength, input: input) }
        for b in 0 ..< blocks {
            if RunCancellation.requested { return latent }
            for c in control { c.willRun(b, x) }
            defer { for c in control { x = c.didRun(b, x) } }
            if skipLayers.contains(b) { continue }
            let p = "transformer_blocks.\(b)."
            if prof { eval(x); pc = Date() }
            let a = CompiledOps.lnScale(x, scale1)
            mark(0, a)
            let len = x.dim(1)
            let qkv = aneLinears(a.reshaped(len, -1), [p + "attn.to_q", p + "attn.to_k", p + "attn.to_v"], key: "\(b)qkv")
                ?? [l(a, p + "attn.to_q"), l(a, p + "attn.to_k"), l(a, p + "attn.to_v")]
            var q = qkv[0].reshaped(1, len, heads, headDim)
            var k = qkv[1].reshaped(1, len, heads, headDim)
            let v = qkv[2].reshaped(1, len, heads, headDim).transposed(0, 2, 1, 3)
            mark(1, q, k, v)
            q = CompiledOps.qwenNormRope(q, normWeight(p + "attn.norm_q"), rc, rs).transposed(0, 2, 1, 3)
            k = CompiledOps.qwenNormRope(k, normWeight(p + "attn.norm_k"), rc, rs).transposed(0, 2, 1, 3)
            mark(2, q, k)
            // block-causal: causal text attention, full attention for the image tokens
            let textOut = MLXFast.scaledDotProductAttention(
                queries: q[0..., 0..., ..<textLength], keys: k[0..., 0..., ..<textLength], values: v[0..., 0..., ..<textLength],
                scale: scale, mask: .causal)
            let imageOut = MLXFast.scaledDotProductAttention(
                queries: q[0..., 0..., textLength...], keys: k, values: v, scale: scale, mask: .none)
            let attn = concatenated([textOut, imageOut], axis: 2).transposed(0, 2, 1, 3).reshaped(1, len, -1)
            mark(3, attn)
            let attnOut = aneLinears(attn.reshaped(len, -1), [p + "attn.to_out.0"], key: "\(b)out", fraction: AneConfig.downFraction)?[0]
                .reshaped(1, len, -1) ?? l(attn, p + "attn.to_out.0")
            x = CompiledOps.gatedAdd(x, gate1, attnOut)
            mark(4, x)
            let m = CompiledOps.lnScale(x, scale2)
            mark(5, m)
            let gateUp = mlpInputs(m, p, aneKey: "\(b)mlp")
            let hidden = CompiledOps.siluMul(gateUp.0, gateUp.1)
            let ff = aneLinears(hidden.reshaped(len, -1), [p + "img_mlp.out"], key: "\(b)down", fraction: AneConfig.downFraction)?[0]
                .reshaped(1, len, -1) ?? l(hidden, p + "img_mlp.out")
            x = CompiledOps.gatedAdd(x, gate2, ff)
            mark(6, x)
            eval(x)
        }
        let outScale = select(l(siluF(temb), "norm_out.linear"))
        let out = l(plainLayerNorm(x) * (1 + outScale), "proj_out")[0..., textLength...]
        return out.reshaped(1, h, wd, 64).transposed(0, 3, 1, 2).asType(.float32)
    }
}

func safetensorsHeader(_ url: URL) -> String? {
    guard let h = try? FileHandle(forReadingFrom: url) else { return nil }
    defer { try? h.close() }
    guard let lenData = try? h.read(upToCount: 8), lenData.count == 8 else { return nil }
    let len = lenData.withUnsafeBytes { $0.load(as: UInt64.self) }
    guard len < 100_000_000, let header = try? h.read(upToCount: Int(len)) else { return nil }
    return String(data: header, encoding: .utf8)
}

// MARK: - VAE decoder (RGBA)

public final class Qwen21VAE {
    static let mean: [Float] = [
        0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722, 1.8873, -1.7177, -0.651, 0.2732, 0.7562, -0.6163,
        -1.0277, 3.8363, 2.021, 0.0472, 0.932, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464, -0.5236, 1.2826, 3.7046, -1.3035,
        2.7286, -1.4518, -1.9036, -1.9955, -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376, -1.0914,
        -1.9435, -0.2784, -1.368, 0.4809, -0.4433, 0.3764, 0.5729, -2.0595, 1.096, -1.326, -2.0211, -5.0179, 0.5275, 4.0162,
        1.8505, 0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
    ]
    static let std: [Float] = [
        3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.791, 3.0785, 3.65, 3.9308, 3.0904, 2.8778, 3.7675, 3.732,
        5.0756, 3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489, 3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.283,
        3.5694, 4.2467, 3.9037, 3.2947, 5.077, 3.5075, 3.27, 3.4767, 2.8063, 5.1125, 3.5327, 4.7833, 3.1286, 4.1819, 3.8527,
        3.8312, 3.5605, 4.3875, 3.9624, 4.0168, 3.5643, 4.055, 5.5614, 4.2963, 4.408, 3.4959, 3.8747, 3.7608, 3.5735, 3.149,
        3.7662, 3.6746, 3.4563, 3.8161,
    ]
    let w: [String: MLXArray]
    let dtype: DType = ProcessInfo.processInfo.environment["QWEN21_VAE_BF16"] == "0" ? .float32 : .bfloat16  // bf16: ~1 s faster, 47 dB vs FP32

    public init(url: URL) throws {
        var arrays: [String: MLXArray] = [:]
        for (k, v) in try loadArrays(url: url) {
            var a = v.asType(dtype)
            if a.ndim == 5 { a = a.squeezed(axis: 2) }  // [out, in, 1, kh, kw] -> [out, in, kh, kw]
            if a.ndim == 4 && !k.hasSuffix("gamma") { a = a.transposed(0, 2, 3, 1) }  // MLX conv: [out, kh, kw, in]
            if k.hasSuffix("gamma") { a = a.reshaped(-1) }
            arrays[k] = a
        }
        guard arrays["decoder.conv1.weight"]?.dim(3) == 64 else {
            throw SDXLError.unsupported("Expected a Qwen Image 2.1 VAE: \(url.lastPathComponent)")
        }
        w = arrays
    }

    public static func isQwen21VAE(_ url: URL) -> Bool {
        safetensorsHeader(url)?.contains("\"decoder.conv1.weight\":{\"dtype\":\"BF16\",\"shape\":[1152,64,1,3,3]") == true
            || (safetensorsHeader(url)?.contains("decoder.upsamples.3.upsamples.3.resample.1.weight") == true
                && safetensorsHeader(url)?.contains("[1152,64,1,3,3]") == true)
    }

    func conv(_ x: MLXArray, _ name: String, padding: Int = 1) -> MLXArray {
        let weight = w[name + ".weight"]!, bias = w[name + ".bias"]!
        // Large 3x3 convolutions: nine shifted matmuls instead of a 9x im2col buffer (same result, far less memory).
        if padding == 1, weight.dim(1) == 3, x.size * 9 * 4 > 1_000_000_000 {
            let b = x.dim(0), h = x.dim(1), wd = x.dim(2), c = x.dim(3), o = weight.dim(0)
            let padded = MLX.padded(x, widths: [0, 1, 1, 0])
            var acc = MLXArray.zeros([b * h * wd, o], dtype: x.dtype) + bias
            for dy in 0 ..< 3 {
                for dx in 0 ..< 3 {
                    let tap = contiguous(padded[0..., dy ..< dy + h, dx ..< dx + wd]).reshaped(-1, c)
                    acc = addMM(acc, tap, weight[0..., dy, dx, 0...].T)
                    eval(acc)
                }
            }
            return acc.reshaped(b, h, wd, o)
        }
        return conv2d(x, weight, padding: .init(padding)) + bias
    }

    /// Wan RMS norm over channels: x / ||x|| * sqrt(C) * gamma (NHWC)
    func norm(_ x: MLXArray, _ gamma: String) -> MLXArray {
        let c = x.dim(-1)
        let f = x.asType(.float32)
        let l2 = sqrt((f * f).sum(axis: -1, keepDims: true))
        return (f / maximum(l2, 1e-12) * Float(Double(c).squareRoot()) * w[gamma]!.asType(.float32)).asType(x.dtype)
    }

    func res(_ x: MLXArray, _ p: String) -> MLXArray {
        let shortcut = w[p + ".shortcut.weight"] != nil ? conv(x, p + ".shortcut", padding: 0) : x
        var h = conv(siluF(norm(x, p + ".residual.0.gamma")), p + ".residual.2")
        h = conv(siluF(norm(h, p + ".residual.3.gamma")), p + ".residual.6")
        return h + shortcut
    }

    func attention(_ x: MLXArray, _ p: String) -> MLXArray {
        let b = x.dim(0), hh = x.dim(1), ww = x.dim(2), c = x.dim(3)
        let qkv = conv(norm(x, p + ".norm.gamma"), p + ".to_qkv", padding: 0).reshaped(b, 1, hh * ww, 3 * c)
        let parts = qkv.split(parts: 3, axis: -1)
        let o = MLXFast.scaledDotProductAttention(queries: parts[0], keys: parts[1], values: parts[2],
                                                  scale: 1 / Float(c).squareRoot(), mask: .none)
        return conv(o.reshaped(b, hh, ww, c), p + ".proj", padding: 0) + x
    }

    /// Parameterless DupUp shortcut: channel repeat rearranged into nearest 2x upsampling (last temporal slot).
    func dupUp(_ x: MLXArray, out: Int, factorT: Int) -> MLXArray {
        let b = x.dim(0), h = x.dim(1), wd = x.dim(2), inC = x.dim(3)
        let repeats = out * factorT * 4 / inC
        let r = repeated(x, count: repeats, axis: -1).reshaped(b, h, wd, out, factorT, 2, 2)[0..., 0..., 0..., 0..., factorT - 1]
        return r.transposed(0, 1, 4, 2, 5, 3).reshaped(b, h * 2, wd * 2, out)
    }

    /// latent [1, 64, h, w] (normalized) -> RGB uint8 [1, H, W, 3]
    public func decode(_ latent: MLXArray) -> SDXLImages {
        let x = decodeRaw(latent)
        let rgba = (clip((x + 1) / 2, min: 0, max: 1) * 255).round().asType(.uint8)
        let px = rgba[0..., 0..., 0..., ..<3]
        guard x.dim(-1) == 4 else { eval(px); return SDXLImages(pixels: px) }
        // this VAE always has an alpha channel: only keep it when the picture really has see-through parts
        let alpha = rgba[0..., 0..., 0..., 3 ..< 4]
        let share = (alpha .< 230).asType(.float32).mean()
        eval(px, alpha, share)
        return SDXLImages(pixels: px, alpha: share.item(Float.self) > 0.001 ? alpha : nil)
    }

    /// [-1, 1] RGB NHWC image -> normalized latent [1, 64, h, w] (Wan-style encoder; alpha is 1).
    public func encode(_ px: MLXArray) throws -> MLXArray {
        guard w["encoder.conv1.weight"] != nil, w["conv1.weight"] != nil else {
            throw SDXLError.unsupported("This VAE has no encoder.")
        }
        var x = concatenated([px, MLXArray.ones([px.dim(0), px.dim(1), px.dim(2), 1])], axis: -1).asType(dtype)
        x = conv(x, "encoder.conv1")
        let dims = [96, 96, 192, 384, 768, 768]
        let temporal = [false, true, true, true]
        for i in 0 ..< 5 {
            let p = "encoder.downsamples.\(i).downsamples"
            let input = x
            for j in 0 ..< 2 { x = res(x, "\(p).\(j)"); eval(x) }
            let down = i < 4
            if down {
                let padded = MLX.padded(x, widths: [0, [0, 1], [0, 1], 0])
                x = conv2d(padded, w["\(p).2.resample.1.weight"]!, stride: .init(2)) + w["\(p).2.resample.1.bias"]!
            }
            x = x + avgDown(input, out: dims[i + 1], factorT: (i < 4 && temporal[i]) ? 2 : 1, factorS: down ? 2 : 1)
            eval(x)
            Memory.clearCache()
        }
        x = res(x, "encoder.middle.0")
        x = attention(x, "encoder.middle.1")
        x = res(x, "encoder.middle.2")
        x = conv(siluF(norm(x, "encoder.head.0.gamma")), "encoder.head.2")
        x = conv(x, "conv1", padding: 0)[0..., 0..., 0..., ..<64].asType(.float32)
        x = (x - MLXArray(Self.mean)) / MLXArray(Self.std)
        return x.transposed(0, 3, 1, 2)
    }

    /// Parameterless AvgDown shortcut: (temporal, spatial) average pooling with a zero front frame, then channel-group mean.
    func avgDown(_ x: MLXArray, out: Int, factorT: Int, factorS: Int) -> MLXArray {
        let b = x.dim(0), h = x.dim(1) / factorS, wd = x.dim(2) / factorS, c = x.dim(3)
        var y = x.reshaped(b, h, factorS, wd, factorS, c).transposed(0, 1, 3, 5, 2, 4)  // [b, h, w, c, sh, sw]
        y = factorT == 2 ? stacked([zeros(like: y), y], axis: 4) : y.expandedDimensions(axis: 4)  // [b, h, w, c, t, sh, sw]
        let factor = factorT * factorS * factorS
        return y.reshaped(b, h, wd, out, c * factor / out).mean(axis: -1)
    }

    func zeros(like a: MLXArray) -> MLXArray { MLXArray.zeros(a.shape, dtype: a.dtype) }

    /// RGBA in [-1, 1] (NHWC, FP32). Optional: the last three up stages in overlapping row strips (`stripRows` at
    /// stage-2 resolution, 32 rows overlap; the convolutions reach about 30 rows there).
    public func decodeRaw(_ latent: MLXArray, stripRows: Int = 100_000) -> MLXArray {
        var x = latent.asType(.float32).transposed(0, 2, 3, 1)
        x = (x * MLXArray(Self.std) + MLXArray(Self.mean)).asType(dtype)
        x = conv(x, "conv2", padding: 0)
        x = conv(x, "decoder.conv1")
        x = res(x, "decoder.middle.0")
        x = attention(x, "decoder.middle.1")
        x = res(x, "decoder.middle.2")
        eval(x)
        for i in 0 ..< 2 { x = upStage(x, i) }
        // stages 2...4 and the head: strips of `stripRows` rows at this resolution, 16 rows overlap
        let h = x.dim(1), overlap = 32
        if h <= stripRows + 2 * overlap { return tail(x) }
        var parts: [MLXArray] = []
        var r0 = 0
        while r0 < h {
            let r1 = min(h, r0 + stripRows)
            let a = max(0, r0 - overlap), b = min(h, r1 + overlap)
            let out = tail(contiguous(x[0..., a ..< b]))
            parts.append(out[0..., ((r0 - a) * 4) ..< ((r1 - a) * 4)])
            eval(parts.last!)
            Memory.clearCache()
            r0 = r1
        }
        let result = concatenated(parts, axis: 1)
        eval(result)
        return result
    }

    private static let outDims = [1152, 1152, 576, 288, 144]
    private static let temporal = [true, true, true, false]

    func upStage(_ input: MLXArray, _ i: Int) -> MLXArray {
        let p = "decoder.upsamples.\(i).upsamples"
        var x = input
        for j in 0 ..< 3 { x = res(x, "\(p).\(j)"); eval(x) }
        if i < 4 {
            let up = repeated(repeated(x, count: 2, axis: 1), count: 2, axis: 2)
            x = conv(up, "\(p).3.resample.1") + dupUp(input, out: Self.outDims[i], factorT: Self.temporal[i] ? 2 : 1)
            eval(x)
        }
        Memory.clearCache()
        return x
    }

    func tail(_ input: MLXArray) -> MLXArray {
        var x = input
        for i in 2 ..< 5 { x = upStage(x, i) }
        x = conv(siluF(norm(x, "decoder.head.0.gamma")), "decoder.head.2").asType(.float32)
        eval(x)
        return x
    }
}
