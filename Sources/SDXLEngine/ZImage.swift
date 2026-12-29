// Z-Image (Lumina2 / NextDiT, dim 3840) in Swift, following ComfyUI's comfy/ldm/lumina/model.py.
// Weights come from BF16 safetensors or GGUF (Q8_0 / IQ4_NL stay quantized). Text: Qwen3-4B (hidden state of
// layer -2), VAE: FLUX.1 autoencoder (16 latent channels).

import Foundation
import MLX
import MLXNN

/// Tensor names of a weight file as searchable text: the safetensors JSON header, or for GGUF the quoted tensor names
/// plus `"general.architecture": "<arch>"` (cheap: header only). Lets name-based model detection work for both.
public func weightNamesText(_ url: URL) -> String? {
    if GGUFFile.isGGUF(url) {
        guard let g = try? GGUFFile(url: url) else { return nil }
        var text = g.tensors.map { "\"\($0.key)\": {\"shape\": \($0.value.shape)}" }.joined(separator: ", ")
        if let arch = g.architecture { text += ", \"general.architecture\": \"\(arch)\"" }
        return "{" + text + "}"
    }
    return safetensorsHeader(url)
}

extension GGUFFile {
    /// Tensor info by name, also when the file keeps ComfyUI's model prefixes (as the loaders strip them).
    public func tensor(_ name: String) -> (type: GGMLType, shape: [Int], offset: Int)? {
        for p in ["", "model.diffusion_model.", "diffusion_model."] { if let t = tensors[p + name] { return t } }
        return nil
    }
}

/// Loads a weight file (.gguf or .safetensors) as stored weights, without a name prefix.
/// `skipPrefixes`: tensors not needed (e.g. a vision tower). `quantizeFP8`: FP8 matrices become MLX 8-bit (group 64)
/// instead of BF16, which halves the memory of large FP8 checkpoints.
public func loadStoredWeights(_ url: URL, stripPrefixes: [String] = [], skipPrefixes: [String] = [],
                              quantizeFP8: Bool = false) throws -> [String: StoredWeight] {
    var out: [String: StoredWeight] = [:]
    func strip(_ k: String) -> String {
        for p in stripPrefixes where k.hasPrefix(p) { return String(k.dropFirst(p.count)) }
        return k
    }
    if GGUFFile.isGGUF(url) {
        let g = try GGUFFile(url: url)
        // skip unused tensors (e.g. a vision tower) before touching their data
        let names = g.tensors.keys.filter { n in !skipPrefixes.contains(where: { n.hasPrefix($0) }) }
        for (i, name) in names.enumerated() {
            try RunCancellation.check()
            let w = try g.weight(name)
            w.evaluate()  // convert tensor by tensor, so no conversion temporaries pile up
            out[strip(name)] = w
            if i % 32 == 31 { Memory.clearCache() }
        }
        Memory.clearCache()
    } else {
        let dtypes = safetensorsDTypes(url)
        // MLX reads F8_E4M3 as raw bytes but cannot read F8_E5M2; those files go through our own reader
        let plain = Set(["F32", "F16", "BF16", "U32", "I32", "U8", "I8", "I64"])
        let size = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int) ?? 0
        var arrays = dtypes.values.contains("F8_E5M2") ? try readSafetensorsRaw(url)
            : (size > 2_000_000_000 && dtypes.values.allSatisfy { plain.contains($0) } && ProcessInfo.processInfo.environment["SEQ_READ"] != "0"
                ? try readSafetensorsSequential(url, skipPrefixes: skipPrefixes) : try loadArrays(url: url))
        addLayerDescriptors(&arrays, from: url)
        // converted weights drop their raw source right away, so raw and converted copies never all live at once
        // MLX-native quantized tensors (weight U32 + scales + biases); bits/group from the package config, else group 64
        var mlxQuant: (bits: Int, group: Int)?
        if arrays.keys.contains(where: { $0.hasSuffix(".scales") }) {
            let dir = url.deletingLastPathComponent()
            for name in ["quantize_config.json", "config.json"] {
                if let d = try? Data(contentsOf: dir.appending(path: name)), let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
                    let q = (j["quantization"] as? [String: Any]) ?? j
                    if let b = q["bits"] as? Int, let g = q["group_size"] as? Int { mlxQuant = (b, g); break }
                }
            }
        }
        let offsets = safetensorsOffsets(url)
        for k in Array(arrays.keys).sorted(by: { (offsets[$0] ?? 0) < (offsets[$1] ?? 0) }) {
            try RunCancellation.check()
            guard let v = arrays[k] else { continue }
            if skipPrefixes.contains(where: { k.hasPrefix($0) }) { arrays[k] = nil; continue }
            if k.hasSuffix(".scales") || (k.hasSuffix(".biases") && arrays[String(k.dropLast(7)) + ".scales"] != nil) { continue }
            if k.hasSuffix(".weight"), v.dtype == .uint32, let sc = arrays[String(k.dropLast(7)) + ".scales"],
               let bi = arrays[String(k.dropLast(7)) + ".biases"] {
                let group = mlxQuant?.group ?? 64
                let inDim = sc.dim(-1) * group
                let bits = mlxQuant?.bits ?? (32 * v.dim(-1) / inDim)
                // affine MLX quantization: BF16 biases lose too much (min offsets); FP16 keeps them and stays fast
                let q = ProcessInfo.processInfo.environment["MLX_QSCALES"] ?? "f16"
                let st: DType = sc.dtype != .float32 ? sc.dtype : (q == "f32" ? .float32 : (q == "bf16" ? .bfloat16 : .float16))
                let w = StoredWeight.quantized(packed: v, scales: sc.asType(st), biases: bi.asType(st), groupSize: group, bits: bits,
                                               shape: [v.dim(0), v.dim(-1) * 32 / bits])
                w.evaluate()
                out[strip(k)] = w
                arrays[k] = nil
                continue
            }
            defer { if k.hasSuffix(".weight") { arrays[k] = nil } }
            if k.hasSuffix(".weight") {
                let stem = String(k.dropLast(7))
                let desc = arrays[stem + ".comfy_quant"].map { String(decoding: $0.asArray(UInt8.self), as: UTF8.self) } ?? ""
                if desc.contains("nvfp4") || (v.dtype == .uint8 && arrays[stem + ".weight_scale_2"] != nil),
                   let blocks = arrays[stem + ".weight_scale"], let global = arrays[stem + ".weight_scale_2"] {
                    let w = dequantizeNVFP4(v, blockScales: blocks, globalScale: global)
                    eval(w)
                    out[strip(k)] = .dense(w)
                    continue
                }
            }
            if k.hasSuffix(".weight_scale") || k.hasSuffix(".weight_scale_2") || k.hasSuffix(".comfy_quant") || k.hasSuffix(".input_scale") || k.hasSuffix(".scale_weight")
                || k.hasSuffix(".scale_input") || k == "scaled_fp8" { continue }
            // ComfyUI attention hint per block ({"attention": "comfy_kitchen_int8"}): asks for CUDA INT8 attention,
            // which ComfyUI itself skips on Macs (normal attention) -> metadata only, no weight
            if k.hasSuffix(".comfy_attention.config") { continue }
            if let fmt = dtypes[k], fmt.hasPrefix("F8_") {
                // FP8 (plain, "scaled" with weight_scale / scale_weight, or comfy_quant float8): dequantized to BF16
                let stem = k.hasSuffix(".weight") ? String(k.dropLast(7)) : k
                var w = fmt == "F8_E5M2"
                    ? (v.asType(.uint16) * 256).view(dtype: .float16).asType(.float32)
                    : fromFP8(v, dtype: .float32)
                if let s = arrays[stem + ".weight_scale"] ?? arrays[stem + ".scale_weight"] {
                    w = w * (s.ndim == 0 || s.size == 1 ? s.asType(.float32).reshaped([]) : s.asType(.float32).reshaped(-1, 1))
                }
                let b = w.asType(.bfloat16)
                if quantizeFP8, b.ndim == 2, b.dim(1) % 64 == 0, b.dim(0) >= 64 {
                    let q = MLX.quantized(b, groupSize: 64, bits: 8)
                    let sw = StoredWeight.quantized(packed: q.wq, scales: q.scales, biases: q.biases!, groupSize: 64, bits: 8, shape: b.shape)
                    sw.evaluate()
                    out[strip(k)] = sw
                    continue
                }
                eval(b)
                out[strip(k)] = .dense(b)
                continue
            }
            if k.hasSuffix(".weight"), v.dtype == .int8, let scale = arrays[String(k.dropLast(7)) + ".weight_scale"] {
                let desc = arrays[String(k.dropLast(7)) + ".comfy_quant"].map { String(decoding: $0.asArray(UInt8.self), as: UTF8.self) } ?? ""
                guard desc.isEmpty || desc.contains("int8_tensorwise") else {
                    throw SDXLError.unsupported("Unsupported quantization format in \(url.lastPathComponent): \(desc)")
                }
                let w = StoredWeight.comfyInt8(v, scale: scale, descriptor: desc)
                w.evaluate()
                out[strip(k)] = w
            } else {
                out[strip(k)] = .dense(v)
            }
        }
    }
    return out
}

extension Dictionary where Key == String, Value == StoredWeight {
    func linear(_ x: MLXArray, _ name: String, bias: Bool = false,
                ane: AneProjectionCache? = AneLinearCache.dictionaryCache) -> MLXArray {
        guard let w = self[name + ".weight"] else { fatalError("Missing weight: \(name).weight") }
        var y = ane.flatMap { w.aneLinear(x, name, cache: $0) } ?? w.linear(x)
        if bias, let b = self[name + ".bias"] { y = y + b.dense(y.dtype) }
        return y
    }
    func vector(_ name: String, _ dtype: DType = .float32) -> MLXArray {
        guard let w = self[name] else { fatalError("Missing weight: \(name)") }
        return w.dense(dtype)
    }
}

// MARK: - Qwen3-4B text encoder

public final class ZImageTextEncoder {
    let w: [String: StoredWeight]
    let tokenizer: QwenTokenizer
    let heads = 32, kvHeads = 8, headDim = 128, layers = 36
    /// Qwen3: 1e6; Qwen3-VL (text part, M-RoPE with equal positions = plain RoPE): 5e6
    let ropeBase: Float
    public let isQwen3VL: Bool
    var hiddenSize: Int { w["embed_tokens.weight"]!.shape.last! }
    let outputLayer = 34  // hidden state after layer -2 (ComfyUI layer_idx = -2, no final norm)

    public init(weights: URL, tokenizerDir: URL) throws {
        let header = weightNamesText(weights) ?? ""
        // Qwen3-VL: "language_model." names, a GGUF qwen3vl, or plain "model.layers." next to a vision tower (qwen3vl_8b_bf16)
        isQwen3VL = header.contains("language_model.layers.") || header.contains("\"general.architecture\": \"qwen3vl")
            || header.contains("visual.blocks.")
        ropeBase = isQwen3VL ? 5_000_000 : 1_000_000
        w = try loadStoredWeights(weights, stripPrefixes: ["model.language_model.", "language_model.", "qwen3vl_4b.transformer.model.language_model.",
                                                          "text_encoders.qwen3vl_4b.transformer.model.language_model.",
                                                          "model.", "qwen3_4b.transformer.model.", "text_encoders.qwen3_4b.transformer.model.",
                                                          "qwen3_8b.transformer.model.", "text_encoders.qwen3_8b.transformer.model.",
                                                          "qwen3vl_8b.transformer.model.", "text_encoders.qwen3vl_8b.transformer.model."],
                                  skipPrefixes: ["model.visual.", "visual.", "qwen3vl_4b.transformer.model.visual.", "qwen3vl_8b.transformer.model.visual.",
                                                 "text_encoders.qwen3vl_4b.transformer.model.visual."])
        guard let hidden = w["embed_tokens.weight"]?.shape.last, hidden == 2560 || hidden == 4096, w["layers.34.mlp.down_proj.weight"] != nil else {
            throw SDXLError.unsupported("Expected a Qwen3-4B/8B text encoder: \(weights.lastPathComponent)")
        }
        tokenizer = try QwenTokenizer(directory: tokenizerDir)
    }

    /// The same encoder with other weights (e.g. run-time LoRA wrappers); shares the tensors and tokenizer.
    init(copying base: ZImageTextEncoder, weights: [String: StoredWeight]) {
        w = weights
        tokenizer = base.tokenizer
        ropeBase = base.ropeBase
        isQwen3VL = base.isQwen3VL
    }

    public func tokens(_ prompt: String) -> [Int32] {
        tokenizer.encode("<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n")
    }

    public func encode(_ prompt: String) -> MLXArray { encode(ids: tokens(prompt)) }

    public func encode(ids: [Int32]) -> MLXArray { hiddenStates(ids: ids, layers: [outputLayer], validTokens: ids.count)[0] }

    /// Hidden states after the given layer indices. Tokens from `validTokens` on are padding: masked as keys.
    public func hiddenStates(ids: [Int32], layers wanted: [Int], validTokens: Int, paddingPosition: Int? = nil) -> [MLXArray] {
        let t = ids.count
        var x = w["embed_tokens.weight"]!.rows(MLXArray(ids)).reshaped(1, t, -1)
        let inv = MLXArray((0 ..< headDim / 2).map { 1 / pow(ropeBase, Float(2 * $0) / Float(headDim)) })
        let positions = paddingPosition.map { pad in MLXArray((0 ..< t).map { $0 < validTokens ? $0 : pad }) } ?? MLXArray(0 ..< t)
        let freqs = positions.asType(.float32).reshaped(t, 1) * inv.reshaped(1, -1)
        let emb = concatenated([freqs, freqs], axis: -1)
        let rc = cos(emb), rs = sin(emb)
        func rope(_ v: MLXArray) -> MLXArray {
            let f = v.asType(.float32), halves = f.split(parts: 2, axis: -1)
            return (f * rc + concatenated([-halves[1], halves[0]], axis: -1) * rs).asType(v.dtype)
        }
        var mask: MLXFast.ScaledDotProductAttentionMaskMode = .causal
        if validTokens < t {
            let qi = MLXArray(0 ..< t).reshaped(t, 1), ki = MLXArray(0 ..< t).reshaped(1, t)
            let blocked = (ki .> qi) .|| (ki .>= MLXArray(Int32(validTokens)))
            mask = .array(which(blocked, MLXArray(-Float.infinity), MLXArray(Float(0))).asType(x.dtype).reshaped(1, 1, t, t))
        }
        var outs: [MLXArray] = []
        for i in 0 ... (wanted.max() ?? outputLayer) {
            let p = "layers.\(i)."
            let h = rmsNormF32(x, w.vector(p + "input_layernorm.weight"))
            var q = w.linear(h, p + "self_attn.q_proj").reshaped(1, t, heads, headDim)
            var k = w.linear(h, p + "self_attn.k_proj").reshaped(1, t, kvHeads, headDim)
            let v = w.linear(h, p + "self_attn.v_proj").reshaped(1, t, kvHeads, headDim).transposed(0, 2, 1, 3)
            q = rope(rmsNormF32(q, w.vector(p + "self_attn.q_norm.weight")).transposed(0, 2, 1, 3))
            k = rope(rmsNormF32(k, w.vector(p + "self_attn.k_norm.weight")).transposed(0, 2, 1, 3))
            let a = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(headDim).squareRoot(), mask: mask)
            x = x + w.linear(a.transposed(0, 2, 1, 3).reshaped(1, t, -1), p + "self_attn.o_proj")
            let y = rmsNormF32(x, w.vector(p + "post_attention_layernorm.weight"))
            x = x + w.linear(siluF(w.linear(y, p + "mlp.gate_proj")) * w.linear(y, p + "mlp.up_proj"), p + "mlp.down_proj")
            eval(x)
            if wanted.contains(i) { outs.append(x) }
        }
        return outs
    }
}

// MARK: - NextDiT transformer

public final class ZImageTransformer {
    var w: [String: StoredWeight]
    var base: [String: StoredWeight] = [:]
    let dim = 3840, heads = 30, headDim = 128, layers: Int
    let axes = [32, 48, 48]
    let ropeTheta: Float = 256
    let padMultiple = 32
    let dtype: DType = ProcessInfo.processInfo.environment["ZIMAGE_F32"] == "1" ? .float32 : .bfloat16

    public init(url: URL) throws {
        var weights = try loadStoredWeights(url, stripPrefixes: ["model.diffusion_model.", "diffusion_model."])
        guard weights["cap_embedder.1.weight"]?.shape == [3840, 2560], weights["noise_refiner.0.attention.k_norm.weight"] != nil else {
            throw SDXLError.unsupported("Expected a Z-Image model: \(url.lastPathComponent)")
        }
        // dense weights in BF16 (GGUF stores small tensors as F32/F16)
        let computeType: DType = ProcessInfo.processInfo.environment["ZIMAGE_F32"] == "1" ? .float32 : .bfloat16
        for (k, v) in weights {
            if case .dense(let a) = v, a.ndim == 2, a.dim(0) > 1, a.dtype != computeType {
                let c = a.asType(computeType)
                eval(c)
                weights[k] = .dense(c)
            }
        }
        Memory.clearCache()
        try Int8GPU.convert(&weights)
        w = weights
        base = weights
        var n = 0
        while w["layers.\(n).attention.qkv.weight"] != nil { n += 1 }
        layers = n
        for v in w.values { v.evaluate() }
    }

    /// Puts LoRA pairs on top of the base weights (nil/empty = back to the base).
    func setLoRAs(_ loras: [String: [LoRAPair]]) -> (Int, Int) {
        w = base
        var known = base.keys.filter { $0.hasSuffix(".weight") }.map { String($0.dropLast(7)) }
        for k in known where k.hasSuffix(".attention.qkv") {
            let stem = String(k.dropLast(3))
            known += [stem + "to_q", stem + "to_k", stem + "to_v", stem + "to_out.0"]
        }
        let loras = FlowLoRA.resolveKohya(loras, known: known)
        // diffusers names -> ComfyUI's fused names: attention.to_q/k/v -> attention.qkv rows, to_out.0 -> out
        var mapped: [String: [LoRAPair]] = [:]
        var unmatched = 0
        for (key, pairs) in loras {
            var target = key, slot: Int?
            for (i, n) in ["to_q", "to_k", "to_v"].enumerated() where key.hasSuffix(".attention." + n) {
                target = String(key.dropLast(n.count)) + "qkv"; slot = i
            }
            if key.hasSuffix(".attention.to_out.0") { target = String(key.dropLast("to_out.0".count)) + "out" }
            guard let b = base[target + ".weight"] else { unmatched += 1; continue }
            if let slot {
                let total = b.shape[0], n = total / 3
                mapped[target, default: []] += pairs.map { $0.embedded(offset: slot * n, total: total) }
            } else {
                mapped[target, default: []] += pairs
            }
        }
        for (target, pairs) in mapped { w[target + ".weight"] = base[target + ".weight"]!.withLoRA(pairs) }
        return (loras.count - unmatched, unmatched)
    }

    public static func isZImage(_ url: URL) -> Bool {
        if GGUFFile.isGGUF(url) {
            guard let g = try? GGUFFile(url: url) else { return false }
            return g.tensor("cap_embedder.1.weight")?.shape == [3840, 2560] && g.tensor("noise_refiner.0.attention.k_norm.weight") != nil
        }
        guard let h = safetensorsHeader(url) else { return false }
        return h.contains("cap_embedder.1.weight") && h.contains("noise_refiner.0.attention.k_norm.weight")
            && h.contains("[3840,2560]")
    }

    func angles(_ pos: [(Float, Float, Float)]) -> MLXArray {
        var parts: [MLXArray] = []
        for (axis, d) in axes.enumerated() {
            let omega = MLXArray((0 ..< d / 2).map { 1 / pow(ropeTheta, Float(2 * $0) / Float(d)) })
            let p = MLXArray(pos.map { axis == 0 ? $0.0 : axis == 1 ? $0.1 : $0.2 })
            parts.append(p.reshaped(-1, 1) * omega.reshaped(1, -1))
        }
        return concatenated(parts, axis: -1)  // [L, 64]
    }

    /// One NextDiT block. The residual stream `x` stays FP32; matmuls run in the compute dtype.
    /// `weights`: the block of another network with the same layout (ControlNet).
    func block(_ x: MLXArray, _ p: String, rc: MLXArray, rs: MLXArray, adaln: MLXArray?, weights: [String: StoredWeight]? = nil) -> MLXArray {
        let w = weights ?? self.w
        let len = x.dim(1)
        var scaleA: MLXArray?, gateA: MLXArray?, scaleM: MLXArray?, gateM: MLXArray?
        if let adaln {
            let m = w.linear(adaln, p + "adaLN_modulation.0", bias: true).asType(.float32).split(parts: 4, axis: -1)
            scaleA = 1 + m[0].reshaped(1, 1, -1); gateA = tanh(m[1]).reshaped(1, 1, -1)
            scaleM = 1 + m[2].reshaped(1, 1, -1); gateM = tanh(m[3]).reshaped(1, 1, -1)
        }
        var a = MLXFast.rmsNorm(x, weight: w.vector(p + "attention_norm1.weight"), eps: 1e-5)
        if let scaleA { a = a * scaleA }
        let ab = a.asType(dtype)
        let qkv = w[p + "attention.qkv.weight"] != nil ? w.linear(ab, p + "attention.qkv").split(parts: 3, axis: -1)
            : ["to_q", "to_k", "to_v"].map { w.linear(ab, p + "attention." + $0) }
        let eps = Float.ulpOfOne
        var q = rmsNormF32(qkv[0].reshaped(1, len, heads, headDim), w.vector(p + "attention.q_norm.weight"), eps: eps)
        var k = rmsNormF32(qkv[1].reshaped(1, len, heads, headDim), w.vector(p + "attention.k_norm.weight"), eps: eps)
        q = Qwen21Transformer.applyRope(q, cos: rc, sin: rs).transposed(0, 2, 1, 3)
        k = Qwen21Transformer.applyRope(k, cos: rc, sin: rs).transposed(0, 2, 1, 3)
        let v = qkv[2].reshaped(1, len, heads, headDim).transposed(0, 2, 1, 3)
        let o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(headDim).squareRoot(), mask: .none)
        let attnRaw = w.linear(o.transposed(0, 2, 1, 3).reshaped(1, len, -1), p + "attention.out", bias: true)
        let attn = MLXFast.rmsNorm(attnRaw.asType(.float32), weight: w.vector(p + "attention_norm2.weight"), eps: 1e-5)
        var h = x + (gateA.map { $0 * attn } ?? attn)
        var f = MLXFast.rmsNorm(h, weight: w.vector(p + "ffn_norm1.weight"), eps: 1e-5)
        if let scaleM { f = f * scaleM }
        let fb = f.asType(dtype)
        let ffRaw = w.linear(siluF(w.linear(fb, p + "feed_forward.w1")) * w.linear(fb, p + "feed_forward.w3"), p + "feed_forward.w2")
        let ff = MLXFast.rmsNorm(ffRaw.asType(.float32), weight: w.vector(p + "ffn_norm2.weight"), eps: 1e-5)
        h = h + (gateM.map { $0 * ff } ?? ff)
        eval(h)
        return h
    }

    /// latent [1, 16, h, w], sigma, context [1, T, 2560] -> velocity [1, 16, h, w] FP32 (ComfyUI's model output)
    public func callAsFunction(_ latent: MLXArray, sigma: Float, context: MLXArray, skipLayers: Set<Int> = [],
                               controls: [(net: ZImageControlNet, condition: MLXArray, strength: Float)] = []) -> MLXArray {
        let hh = latent.dim(2), ww = latent.dim(3), hp = hh / 2, wp = ww / 2, n = hp * wp
        // time embedding of t = 1 - sigma, scaled by 1000
        let tval = (1 - sigma) * 1000
        let half = 128
        let freqs = exp(-log(Float(10000)) * MLXArray(0 ..< half).asType(.float32) / Float(half))
        let args = MLXArray([tval]).reshaped(1, 1) * freqs.reshaped(1, half)
        let tfreq = concatenated([cos(args), sin(args)], axis: -1).asType(dtype)
        let adaln = w.linear(siluF(w.linear(tfreq, "t_embedder.mlp.0", bias: true)), "t_embedder.mlp.2", bias: true)  // [1, 256]

        // caption tokens: RMSNorm + Linear, padded to a multiple of 32 with the learned pad token
        var cap = rmsNormF32(context.asType(dtype), w.vector("cap_embedder.0.weight"), eps: 1e-5)
        cap = w.linear(cap, "cap_embedder.1", bias: true)
        let capPad = (padMultiple - cap.dim(1) % padMultiple) % padMultiple
        if capPad > 0 {
            cap = concatenated([cap, broadcast(w.vector("cap_pad_token", dtype).reshaped(1, 1, dim), to: [1, capPad, dim])], axis: 1)
        }
        let capLen = cap.dim(1)

        // image tokens: 2x2 patches (ph, pw, C), padded likewise
        let patches = latent.asType(dtype).reshaped(1, 16, hp, 2, wp, 2).transposed(0, 2, 4, 3, 5, 1).reshaped(1, n, 64)
        var img = w.linear(patches, "x_embedder", bias: true)
        let imgPad = (padMultiple - n % padMultiple) % padMultiple
        if imgPad > 0 {
            img = concatenated([img, broadcast(w.vector("x_pad_token", dtype).reshaped(1, 1, dim), to: [1, imgPad, dim])], axis: 1)
        }
        var capPos: [(Float, Float, Float)] = (0 ..< capLen).map { (Float($0 + 1), 0, 0) }
        var imgPos: [(Float, Float, Float)] = []
        for y in 0 ..< hp { for x in 0 ..< wp { imgPos.append((Float(capLen + 1), Float(y), Float(x))) } }
        imgPos += Array(repeating: (0, 0, 0), count: imgPad)
        let capAngles = angles(capPos), imgAngles = angles(imgPos)
        capPos.removeAll()

        cap = cap.asType(.float32); img = img.asType(.float32)
        for i in 0 ..< 2 { cap = block(cap, "context_refiner.\(i).", rc: cos(capAngles), rs: sin(capAngles), adaln: nil) }
        let control = controls.map { ZImageControlState($0.net, condition: $0.condition, strength: $0.strength, model: self,
                                                        rc: cos(imgAngles), rs: sin(imgAngles), adaln: adaln) }
        let embedded = img
        for i in 0 ..< 2 {
            img = block(img, "noise_refiner.\(i).", rc: cos(imgAngles), rs: sin(imgAngles), adaln: adaln)
            for c in control { img = c.refiner(i, img, input: embedded) }
        }
        let refined = img
        var x = concatenated([cap, img], axis: 1)
        let all = concatenated([capAngles, imgAngles], axis: 0)
        let rc = cos(all), rs = sin(all)
        for i in 0 ..< layers {
            if RunCancellation.requested { return latent }
            if !skipLayers.contains(i) { x = block(x, "layers.\(i).", rc: rc, rs: rs, adaln: adaln) }
            for c in control { x = c.layer(i, x, input: refined, start: capLen) }
        }

        let scale = w.linear(siluF(adaln), "final_layer.adaLN_modulation.1", bias: true).reshaped(1, 1, -1)
        var out = plainLayerNorm(x) * (1 + scale)
        out = w.linear(out.asType(dtype), "final_layer.linear", bias: true)[0..., capLen ..< capLen + n]
        // unpatchify: [hp, wp, ph, pw, C] -> [C, H, W]; ComfyUI returns the negated output
        let image = out.reshaped(1, hp, wp, 2, 2, 16).transposed(0, 5, 1, 3, 2, 4).reshaped(1, 16, hh, ww)
        return -image.asType(.float32)
    }
}

// MARK: - FLUX.1 VAE decoder

public final class FluxVAE {
    let vae: Autoencoder
    var hasEncoder = false
    static let scale: Float = 0.3611, shift: Float = 0.1159

    /// [-1, 1] NHWC image -> latent [1, 16, h, w] in model space (ComfyUI Flux process_in on the mean).
    public func encode(_ px: MLXArray) throws -> MLXArray {
        guard hasEncoder else { throw SDXLError.unsupported("This VAE has no encoder.") }
        let (mean, _) = vae.encode(px)
        return ((mean - Self.shift) * Self.scale).transposed(0, 3, 1, 2)
    }

    public init(url: URL) throws {
        let json = """
        {"in_channels":3,"out_channels":3,"latent_channels":16,"block_out_channels":[128,256,512,512],
         "layers_per_block":2,"norm_num_groups":32,"scaling_factor":1.0}
        """
        vae = Autoencoder(configuration: try JSONDecoder().decode(AutoencoderConfiguration.self, from: Data(json.utf8)))
        var weights: [(String, MLXArray)] = []
        for (k, v) in try loadArrays(url: url) {
            var key = k
            for p in ["vae.", "first_stage_model."] where key.hasPrefix(p) { key = String(key.dropFirst(p.count)) }
            guard key.hasPrefix("decoder.") || key.hasPrefix("encoder."), let d = diffusersVAEKey(key) else { continue }
            if key.hasPrefix("encoder.") { hasEncoder = true }
            weights += vaeRemap(key: d, value: v.asType(.float32))
        }
        guard weights.count > 50 else { throw SDXLError.unsupported("Expected a FLUX VAE: \(url.lastPathComponent)") }
        // ... and no quant convolution either
        weights.append(("quant_proj.weight", MLXArray.eye(32)))
        weights.append(("quant_proj.bias", MLXArray.zeros([32])))
        // FLUX.1 has no post-quant convolution: identity
        weights.append(("post_quant_proj.weight", MLXArray.eye(16)))
        weights.append(("post_quant_proj.bias", MLXArray.zeros([16])))
        try vae.update(parameters: ModuleParameters.unflattened(weights), verify: .none)
        eval(vae)
    }

    /// latent [1, 16, h, w] (model space) -> uint8 [1, 8h, 8w, 3]; tiles above `tileAbovePixels`
    public func decode(_ latent: MLXArray, tileAbovePixels: Int = .max) -> SDXLImages {
        let z = (latent.asType(.float32) / Self.scale + Self.shift).transposed(0, 2, 3, 1)
        let previous = vaeStepwiseEval
        vaeStepwiseEval = true
        let pixels = z.dim(1) * z.dim(2) * 64
        let img = pixels > tileAbovePixels ? decodeLatentTiled(z, tile: 64, overlap: 16) { self.vae.decode($0) } : vae.decode(z)
        vaeStepwiseEval = previous
        let raster = (clip(img / 2 + 0.5, min: 0, max: 1) * 255).round().asType(.uint8)
        eval(raster)
        return SDXLImages(pixels: raster)
    }
}

// MARK: - Pipeline

public final class ZImageModel: FlowImageModel, ScheduledFlowModel, FlowControllable {
    public var controlRuns: [FlowControlRun] = []
    public var batchIndex = 0
    public let family = "zimage"
    public let displayName = "Z-Image"
    public var policy: MemoryPolicy = .balanced
    public let latentChannels = 16
    public let defaultScheduler = "simple"
    public static let schedulers = FlowSampler.schedulers
    public let latentFactor = 8
    private var transformerStore: ZImageTransformer?
    public let transformerURL: URL, textEncoderURL: URL?, vaeURL: URL?, tokenizerDir: URL
    private var textEncoder: ZImageTextEncoder?
    private var vae: FluxVAE?

    public init(transformer: URL, textEncoder: URL?, vae: URL?, tokenizerDir: URL) throws {
        for u in [transformer, textEncoder, vae].compactMap({ $0 }) where !FileManager.default.fileExists(atPath: u.path) {
            throw SDXLError.missingFile(u.path)
        }
        guard ZImageTransformer.isZImage(transformer) else { throw SDXLError.unsupported("Expected a Z-Image model: \(transformer.lastPathComponent)") }
        transformerURL = transformer; textEncoderURL = textEncoder; vaeURL = vae; self.tokenizerDir = tokenizerDir
    }

    /// Loaded on first use. In low-memory mode the text encoder and the transformer are never resident together.
    func transformer() throws -> ZImageTransformer {
        if let t = transformerStore { return t }
        if policy.unloadTextEncoders { releaseTextEncoder() }
        let t = try ZImageTransformer(url: transformerURL)
        transformerStore = t
        return t
    }

    private(set) var loraTimeline = FlowLoRATimeline()
    private var loraSpecs: [LoRASpec] = []
    private var loraData: [String: [LoRAPair]] = [:]

    private var appliedTo: ObjectIdentifier?

    public func prepareForSampling() throws {
        let t = try transformer()
        if appliedTo != ObjectIdentifier(t) { _ = t.setLoRAs(loraData); appliedTo = ObjectIdentifier(t) }
    }

    public func setLoRAs(_ specs: [LoRASpec]) throws -> (applied: Int, unmatched: Int) {
        if specs != loraSpecs {
            let timeline = FlowLoRATimeline()
            loraData = try timeline.readAll(specs)
            loraTimeline = timeline
            loraSpecs = specs
            appliedTo = nil
        }
        let t = try transformer()
        let r = t.setLoRAs(loraData)
        appliedTo = ObjectIdentifier(t)
        return r
    }

    public func encodeText(_ text: String) throws -> MLXArray {
        if policy.unloadTextEncoders, transformerStore != nil { transformerStore = nil; Memory.clearCache() }
        guard let textEncoderURL else { throw SDXLError.unsupported("Model loaded without a text encoder. Connect CLIPLoader.") }
        if textEncoder == nil { textEncoder = try ZImageTextEncoder(weights: textEncoderURL, tokenizerDir: tokenizerDir) }
        let c = textEncoder!.encode(text)
        eval(c)
        return c
    }

    public func releaseTextEncoder() { textEncoder = nil; Memory.clearCache() }

    /// ComfyUI ModelSamplingDiscreteFlow, shift 3.
    public func sigmas(_ scheduler: String, steps: Int, shift: Double?) throws -> [Float] {
        let s = shift ?? 3
        return try FlowSampler.comfyCurve(scheduler, steps: steps, timesteps: 1000) { timeSNRShift(s, $0) }
    }

    public func percentToSigma(_ percent: Double, shift: Double?) -> Float {
        if percent <= 0 { return 1 }
        if percent >= 1 { return 0 }
        return Float(timeSNRShift(shift ?? 3, 1 - percent))
    }

    public func velocity(_ x: MLXArray, sigma: Float, context: MLXArray, skipLayers: Set<Int>) -> MLXArray {
        let controls = controlRuns.filter { $0.active(sigma) && $0.strength != 0 }.compactMap { r in
            (r.net as? ZImageControlNet).map { (net: $0, condition: r.one(batchIndex), strength: r.strength) }
        }
        return try! transformer()(x, sigma: sigma, context: context, skipLayers: skipLayers, controls: controls)
    }

    public func encodePixels(_ pixels: MLXArray) throws -> MLXArray {
        guard let vaeURL else { throw SDXLError.unsupported("Model loaded without a VAE. Connect VAELoader.") }
        if vae == nil { vae = try FluxVAE(url: vaeURL) }
        return try vae!.encode(pixels)
    }

    public func encodeImages(_ images: SDXLImages) throws -> MLXArray {
        guard let vaeURL else { throw SDXLError.unsupported("Model loaded without a VAE. Connect VAELoader.") }
        if vae == nil { vae = try FluxVAE(url: vaeURL) }
        return try concatenated((0 ..< images.count).map { try vae!.encode(vaeInput(images, index: $0)) }, axis: 0)
    }

    public func decode(_ latent: MLXArray) throws -> SDXLImages {
        if policy.unloadTextEncoders { releaseTextEncoder() }
        guard let vaeURL else { throw SDXLError.unsupported("Model loaded without a VAE. Connect VAELoader.") }
        if vae == nil { vae = try FluxVAE(url: vaeURL) }
        var images: [MLXArray] = []
        for b in 0 ..< latent.dim(0) {
            images.append(vae!.decode(latent[b ..< b + 1], tileAbovePixels: policy.tiledDecodeAbovePixels).pixels)
            Memory.clearCache()
        }
        return SDXLImages(pixels: concatenated(images, axis: 0))
    }
}

/// dtype per tensor from the safetensors header.
/// data offset of every tensor (to read in file order: much faster on spinning / RAID volumes than hash order)
func safetensorsOffsets(_ url: URL) -> [String: Int] {
    guard let h = safetensorsHeader(url), let obj = try? JSONSerialization.jsonObject(with: Data(h.utf8)) as? [String: Any] else { return [:] }
    var out: [String: Int] = [:]
    for (k, v) in obj { if let o = (v as? [String: Any])?["data_offsets"] as? [Int], let f = o.first { out[k] = f } }
    return out
}

/// Layer name -> ComfyUI quantization descriptor from the file's metadata ("_quantization_metadata"). Some converters
/// write the descriptors only there instead of one "comfy_quant" tensor per layer (ComfyUI: convert_old_quants).
func layerDescriptors(metadata: [String: Any]) -> [String: String] {
    guard let text = metadata["_quantization_metadata"] as? String,
          let obj = try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any],
          let layers = obj["layers"] as? [String: Any] else { return [:] }
    return layers.compactMapValues { v in
        guard v is [String: Any], let d = try? JSONSerialization.data(withJSONObject: v, options: [.sortedKeys]) else { return nil }
        return String(decoding: d, as: UTF8.self)
    }
}

/// Adds the descriptors from the metadata as "<layer>.comfy_quant"; tensors stored in the file take precedence.
func addLayerDescriptors(_ arrays: inout [String: MLXArray], from url: URL) {
    guard let h = safetensorsHeader(url), h.contains("_quantization_metadata"),
          let obj = try? JSONSerialization.jsonObject(with: Data(h.utf8)) as? [String: Any],
          let metadata = obj["__metadata__"] as? [String: Any] else { return }
    for (layer, text) in layerDescriptors(metadata: metadata)
    where arrays[layer + ".weight"] != nil && arrays[layer + ".comfy_quant"] == nil {
        let bytes = Data(text.utf8)
        arrays[layer + ".comfy_quant"] = MLXArray(bytes, [bytes.count], dtype: .uint8)
    }
}

/// `loadArrays` for files that may hold ComfyUI quantized layers.
public func loadComfyArrays(_ url: URL) throws -> [String: MLXArray] {
    var arrays = try loadArrays(url: url)
    addLayerDescriptors(&arrays, from: url)
    return arrays
}

func safetensorsDTypes(_ url: URL) -> [String: String] {
    guard let h = safetensorsHeader(url), let obj = try? JSONSerialization.jsonObject(with: Data(h.utf8)) as? [String: Any] else { return [:] }
    var out: [String: String] = [:]
    for (k, v) in obj { if let d = (v as? [String: Any])?["dtype"] as? String { out[k] = d } }
    return out
}

/// Reads every tensor in file order with large sequential reads (spinning disks / RAID: ~2× faster than MLX's
/// per-tensor reads in hash order). Only for plain dtypes; returns evaluated arrays.
func readSafetensorsSequential(_ url: URL, skipPrefixes: [String] = []) throws -> [String: MLXArray] {
    let h = try FileHandle(forReadingFrom: url)
    defer { try? h.close() }
    guard let lenData = try h.read(upToCount: 8), lenData.count == 8 else { throw SDXLError.unsupported("Corrupt safetensors file: \(url.lastPathComponent)") }
    let len = Int(lenData.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) })
    guard let hd = try h.read(upToCount: len), let obj = try JSONSerialization.jsonObject(with: hd) as? [String: Any] else {
        throw SDXLError.unsupported("Corrupt safetensors file: \(url.lastPathComponent)")
    }
    var items: [(String, String, [Int], Int, Int)] = []
    for (k, v) in obj {
        guard let d = v as? [String: Any], let dtype = d["dtype"] as? String, let shape = d["shape"] as? [Int], let o = d["data_offsets"] as? [Int] else { continue }
        items.append((k, dtype, shape, o[0], o[1]))
    }
    items.sort { $0.3 < $1.3 }
    let base = 8 + len
    var out: [String: MLXArray] = [:]
    var pos = -1
    for (k, dtype, shape, a, b) in items {
        if skipPrefixes.contains(where: { k.hasPrefix($0) }) { continue }
        let dt: DType
        switch dtype {
        case "F32": dt = .float32
        case "F16": dt = .float16
        case "BF16": dt = .bfloat16
        case "U32": dt = .uint32
        case "I32": dt = .int32
        case "U8": dt = .uint8
        case "I8": dt = .int8
        case "I64": dt = .int64
        default: throw SDXLError.unsupported("Unsupported safetensors type \(dtype) (\(k)).")
        }
        if pos != base + a { try h.seek(toOffset: UInt64(base + a)) }
        // FileHandle data is autoreleased: drain per tensor, or a whole model's bytes pile up until the thread's pool ends
        try autoreleasepool {
            guard let bytes = try h.read(upToCount: b - a), bytes.count == b - a else { throw SDXLError.unsupported("File too short: \(url.lastPathComponent)") }
            let arr = MLXArray(bytes, shape, dtype: dt)
            eval(arr)
            out[k] = arr
        }
        pos = base + b
    }
    return out
}

/// Minimal safetensors reader (memory-mapped) for dtypes MLX cannot load; F8 tensors come back as raw uint8.
func readSafetensorsRaw(_ url: URL) throws -> [String: MLXArray] {
    let data = try Data(contentsOf: url, options: .alwaysMapped)
    let len = Int(data.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) })
    guard let obj = try JSONSerialization.jsonObject(with: data[8 ..< 8 + len]) as? [String: Any] else {
        throw SDXLError.unsupported("Corrupt safetensors file: \(url.lastPathComponent)")
    }
    let base = 8 + len
    var out: [String: MLXArray] = [:]
    for (k, v) in obj {
        guard let d = v as? [String: Any], let dtype = d["dtype"] as? String, let shape = d["shape"] as? [Int],
              let off = d["data_offsets"] as? [Int] else { continue }
        let bytes = data[base + off[0] ..< base + off[1]]
        let dt: DType
        switch dtype {
        case "F32": dt = .float32
        case "F16": dt = .float16
        case "BF16": dt = .bfloat16
        case "I8": dt = .int8
        case "U8", "F8_E4M3", "F8_E5M2": dt = .uint8
        case "I32": dt = .int32
        case "I64": dt = .int64
        default: throw SDXLError.unsupported("Unsupported safetensors type \(dtype) (\(k)).")
        }
        out[k] = MLXArray(bytes, shape, dtype: dt)
    }
    return out
}

/// ComfyUI NVFP4 (comfy_kitchen): packed E2M1 pairs (high nibble first), FP8-E4M3 block scales per 16 values in
/// cuBLAS' swizzled tile layout, and a per-tensor scale. Returns BF16 [n, k].
func dequantizeNVFP4(_ q: MLXArray, blockScales: MLXArray, globalScale: MLXArray) -> MLXArray {
    let n = q.dim(0), k = q.dim(1) * 2
    let lut = MLXArray([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6] as [Float])
    let hi = q >> UInt8(4), lo = q & UInt8(0x0F)
    let codes = stacked([hi, lo], axis: -1).reshaped(n, k).asType(.int32)
    let values = lut.take(codes, axis: 0).reshaped(n, k / 16, 16)
    // from_blocked: undo the 128x4 tile swizzle
    let cols = k / 16
    let rowBlocks = (n + 127) / 128, colBlocks = (cols + 3) / 4
    let raw = blockScales.dtype == .uint8 ? fromFP8(blockScales, dtype: .float32) : blockScales.asType(.float32)
    var s = raw.reshaped(-1, 32, 4, 4).transposed(0, 2, 1, 3)
    s = s.reshaped(rowBlocks, colBlocks, 128, 4).transposed(0, 2, 1, 3).reshaped(rowBlocks * 128, colBlocks * 4)
    s = s[..<n, ..<cols] * globalScale.asType(.float32).reshaped([])
    return (values * s.reshaped(n, cols, 1)).reshaped(n, k).asType(.bfloat16)
}
