// FLUX.2 [klein] (4B / 9B) in Swift, following ComfyUI's comfy/ldm/flux (image_model "flux2"): double and single
// stream blocks with global modulation, SwiGLU MLPs, 4-axis RoPE (theta 2000), packed 128-channel latents (patch 1).
// Text: Qwen3-4B / 8B hidden states of layers 9, 18, 27, padded to 512 tokens. VAE: FLUX.2 (32 channels, BN stats).

import Foundation
import CryptoKit
import MLX

public final class Flux2Transformer {
    var w: [String: StoredWeight]
    var base: [String: StoredWeight]
    /// SDMLX Enhanced Edit state for the next calls (nil = plain FLUX.2)
    public var enhance: Flux2Enhance?
    let dim: Int, heads: Int, headDim = 128
    let doubleBlocks: Int, singleBlocks: Int
    private var projections: AneProjectionCache?
    let mlpHidden: Int
    let dtype: DType = .bfloat16
    /// ComfyUI's QK RMSNorm has eps=None: torch then uses finfo(float32).eps internally (checked).
    let qkEps: Float = Float.ulpOfOne

    public init(url: URL) throws {
        var weights = try loadStoredWeights(url, stripPrefixes: ["model.diffusion_model.", "diffusion_model."])
        guard let imgIn = weights["img_in.weight"], imgIn.shape.last == 128, weights["double_stream_modulation_img.lin.weight"] != nil else {
            throw SDXLError.unsupported("Expected a FLUX.2 model: \(url.lastPathComponent)")
        }
        for (k, v) in weights {
            try RunCancellation.check()
            if case .dense(let a) = v, a.ndim == 2, a.dtype != .bfloat16 { let c = a.asType(.bfloat16); eval(c); weights[k] = .dense(c) }
        }
        try Int8GPU.convert(&weights)
        w = weights
        base = weights
        dim = imgIn.shape[0]
        heads = dim / headDim
        var d = 0, s = 0
        while weights["double_blocks.\(d).img_attn.qkv.weight"] != nil { d += 1 }
        while weights["single_blocks.\(s).linear1.weight"] != nil { s += 1 }
        doubleBlocks = d; singleBlocks = s
        mlpHidden = weights["double_blocks.0.img_mlp.2.weight"]!.shape[1]
        for v in w.values { v.evaluate() }
    }

    public static func isFlux2(_ url: URL) -> Bool {
        if GGUFFile.isGGUF(url) {
            guard let g = try? GGUFFile(url: url) else { return false }
            return g.tensor("double_stream_modulation_img.lin.weight") != nil  // same prefixes the loader strips
        }
        guard let h = safetensorsHeader(url) else { return false }
        return h.contains("double_stream_modulation_img.lin.weight") && h.contains("single_blocks.0.linear1")
    }

    /// BFL FLUX.2-klein-9B, revision 1498bcb8aaebb230bae82c34b02ecc4087beebac.
    /// The official BF16 file has no variant metadata. Width alone cannot distinguish
    /// KV or Base. Identify the standard release from three small weight samples.
    /// This is a variant hint, not an integrity check for the entire model.
    public static func isStandardKlein9BBF16(_ stream: BlockStream) -> Bool {
        guard let prefix = ["", "model.diffusion_model.", "diffusion_model."].first(where: {
            stream.shape($0 + "txt_in.weight") == [4096, 12288]
        }), stream.shape(prefix + "img_in.weight") == [4096, 128],
            stream.count(prefix + "double_blocks.", probe: "img_attn.qkv.weight") == 8,
            stream.count(prefix + "single_blocks.", probe: "linear1.weight") == 24 else { return false }
        var digest = SHA256()
        for key in ["double_blocks.0.img_attn.qkv.weight", "double_blocks.7.img_attn.qkv.weight", "single_blocks.23.linear1.weight"] {
            guard stream.entries[prefix + key]?.dtype == "BF16",
                  let sample = stream.tensorPrefix(prefix + key, bytes: 1024) else { return false }
            digest.update(data: sample)
        }
        return digest.finalize().map { String(format: "%02x", $0) }.joined()
            == "96b4585ef5f930f8762f14023f7eb5384c9876bf96192f0e4b5920261e0a61dc"
    }

    var textDim: Int { w["txt_in.weight"]!.shape[1] }

    func setLoRAs(_ loras: [String: [LoRAPair]]) -> (Int, Int) {
        w = base
        let known = base.keys.filter { $0.hasSuffix(".weight") }.map { String($0.dropLast(7)) }
        var applied = 0, unmatched = 0
        for (key, pairs) in FlowLoRA.resolveKohya(loras, known: known) {
            guard let b = base[key + ".weight"] else { unmatched += 1; continue }
            // LoKr replaces the weight. Its allocation can reuse the previous
            // address, so an ObjectIdentifier alone cannot validate this entry.
            // Ordinary low-rank adapters still share the unmodified base.
            for pair in pairs {
                if case .kron = pair.kind {
                    projections?.entries.removeValue(forKey: key)
                    break
                }
            }
            w[key + ".weight"] = b.withLoRA(pairs)
            applied += 1
        }
        return (applied, unmatched)
    }

    func prepareNeuralEngine(policy: MemoryPolicy) {
        guard let model = ImageANEPolicy.flux2(dim: dim, textDim: textDim, doubleBlocks: doubleBlocks,
                                               singleBlocks: singleBlocks) else { return }
        projections = AneProjectionCache.prepared(projections, for: model, policy: policy)
    }

    func lin(_ x: MLXArray, _ name: String) -> MLXArray {
        w.linear(x, name, bias: true, ane: projections)
    }

    /// Modulation (SiLU -> Linear) chunks: [shift, scale, gate] (x2 for double).
    func modulation(_ vec: MLXArray, _ name: String, chunks: Int) -> [MLXArray] {
        lin(siluF(vec), name).asType(.float32).split(parts: chunks, axis: -1).map { $0.reshaped(1, 1, -1) }
    }

    func modNorm(_ x: MLXArray, shift: MLXArray, scale: MLXArray) -> MLXArray {
        (MLXFast.layerNorm(x.asType(.float32), weight: nil, bias: nil, eps: 1e-6) * (1 + scale) + shift).asType(dtype)
    }

    /// q/k/v [B, L, H, D] -> normalized q/k (RMS with "scale" weights), RoPE, attention -> [B, L, H·D]
    func attention(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, qNorm: String, kNorm: String, rc: MLXArray, rs: MLXArray,
                   block: (double: Bool, index: Int)) -> MLXArray {
        let qn = MLXFast.rmsNorm(q, weight: w.vector(qNorm, q.dtype), eps: qkEps)
        let kn = MLXFast.rmsNorm(k, weight: w.vector(kNorm, k.dtype), eps: qkEps)
        let qr = Qwen21Transformer.applyRope(qn, cos: rc, sin: rs).transposed(0, 2, 1, 3)
        let kr = Qwen21Transformer.applyRope(kn, cos: rc, sin: rs).transposed(0, 2, 1, 3)
        return sdpa(qr, kr, v.transposed(0, 2, 1, 3), block: block)
    }

    /// Attention over [txt, image, refs] ([1, H, L, D]) -> [1, L, H·D], with the SDMLX Enhanced Edit hooks
    /// (text/reference K/V scaling, masked reference tokens, identity feature pull) when `enhance` is set.
    func sdpa(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, block: (double: Bool, index: Int)) -> MLXArray {
        let l = q.dim(2)
        var k = k, v = v
        var mask: MLXFast.ScaledDotProductAttentionMaskMode = .none
        if let e = enhance {
            (k, v) = e.scaleKV(k, v, total: l)
            if let bias = e.sourceBias(total: l, dtype: k.dtype) { mask = .array(bias) }
        }
        var o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(headDim).squareRoot(), mask: mask)
            .transposed(0, 2, 1, 3).reshaped(1, l, -1)
        if let e = enhance { o = e.featurePull(o, total: l, double: block.double, index: block.index) }
        return o
    }

    func swiglu(_ x: MLXArray) -> MLXArray {
        let h = x.split(parts: 2, axis: -1)
        return siluF(h[0]) * h[1]
    }

    /// 4-axis RoPE angles (theta 2000, 32 dims per axis) for ids [L, 4] -> [L, 64]
    static func ropeAngles(_ ids: [[Float]]) -> MLXArray {
        let theta: Float = 2000
        var parts: [MLXArray] = []
        for axis in 0 ..< 4 {
            let omega = MLXArray((0 ..< 16).map { 1 / pow(theta, Float(2 * $0) / 32) })
            parts.append(MLXArray(ids.map { $0[axis] }).reshaped(-1, 1) * omega.reshaped(1, -1))
        }
        return concatenated(parts, axis: -1)
    }

    /// latent [1, 128, h, w], sigma, context [1, T, textDim] -> velocity [1, 128, h, w] FP32
    public func callAsFunction(_ latent: MLXArray, sigma: Float, context: MLXArray, references: [MLXArray] = [],
                               skipLayers: Set<Int> = []) -> MLXArray {
        let h = latent.dim(2), wd = latent.dim(3), nImg = h * wd
        let t = context.dim(1)
        // timestep_embedding(t · 1000, 256): cos | sin
        let half = 128
        let freqs = exp(-log(Float(10000)) * MLXArray(0 ..< half).asType(.float32) / Float(half))
        let args = MLXArray([sigma * 1000]).reshaped(1, 1) * freqs.reshaped(1, half)
        let tEmb = concatenated([cos(args), sin(args)], axis: -1).asType(dtype)
        let vec = lin(siluF(lin(tEmb, "time_in.in_layer")), "time_in.out_layer")  // [1, dim]

        // reference latents follow the image tokens with ids [10·i, row, col, 0] (ComfyUI "index", ref_index_scale 10)
        var tokens = [latent.asType(dtype).reshaped(1, 128, nImg).transposed(0, 2, 1)]
        for r in references { tokens.append(r[0 ..< 1].asType(dtype).reshaped(1, 128, -1).transposed(0, 2, 1)) }
        let packed = concatenated(tokens, axis: 1)
        let n = packed.dim(1)
        var img = lin(packed, "img_in").asType(.float32)
        var txt = lin(context.asType(dtype), "txt_in").asType(.float32)

        var ids: [[Float]] = (0 ..< t).map { [0, 0, 0, Float($0)] }
        for y in 0 ..< h { for x in 0 ..< wd { ids.append([0, Float(y), Float(x), 0]) } }
        for (i, r) in references.enumerated() {
            for y in 0 ..< r.dim(2) { for x in 0 ..< r.dim(3) { ids.append([Float(10 * (i + 1)), Float(y), Float(x), 0]) } }
        }
        let angles = Self.ropeAngles(ids)
        let rc = cos(angles), rs = sin(angles)

        let mi = modulation(vec, "double_stream_modulation_img.lin", chunks: 6)
        let mt = modulation(vec, "double_stream_modulation_txt.lin", chunks: 6)
        for b in 0 ..< doubleBlocks where !skipLayers.contains(b) {
            if RunCancellation.requested { return latent }
            let p = "double_blocks.\(b)."
            let iq = lin(modNorm(img, shift: mi[0], scale: mi[1]), p + "img_attn.qkv").reshaped(1, n, 3, heads, headDim)
            let tq = lin(modNorm(txt, shift: mt[0], scale: mt[1]), p + "txt_attn.qkv").reshaped(1, t, 3, heads, headDim)
            let q = concatenated([tq[0..., 0..., 0], iq[0..., 0..., 0]], axis: 1)
            let k = concatenated([tq[0..., 0..., 1], iq[0..., 0..., 1]], axis: 1)
            let v = concatenated([tq[0..., 0..., 2], iq[0..., 0..., 2]], axis: 1)
            // per-stream q/k norms: apply on the halves, then rope over the joint sequence
            let qn = concatenated([MLXFast.rmsNorm(q[0..., ..<t], weight: w.vector(p + "txt_attn.norm.query_norm.scale", q.dtype), eps: qkEps),
                                   MLXFast.rmsNorm(q[0..., t...], weight: w.vector(p + "img_attn.norm.query_norm.scale", q.dtype), eps: qkEps)], axis: 1)
            let kn = concatenated([MLXFast.rmsNorm(k[0..., ..<t], weight: w.vector(p + "txt_attn.norm.key_norm.scale", k.dtype), eps: qkEps),
                                   MLXFast.rmsNorm(k[0..., t...], weight: w.vector(p + "img_attn.norm.key_norm.scale", k.dtype), eps: qkEps)], axis: 1)
            let qr = Qwen21Transformer.applyRope(qn, cos: rc, sin: rs).transposed(0, 2, 1, 3)
            let kr = Qwen21Transformer.applyRope(kn, cos: rc, sin: rs).transposed(0, 2, 1, 3)
            let o = sdpa(qr, kr, v.transposed(0, 2, 1, 3), block: (true, b))
            img = img + mi[2] * lin(o[0..., t...], p + "img_attn.proj").asType(.float32)
            img = img + mi[5] * lin(swiglu(lin(modNorm(img, shift: mi[3], scale: mi[4]), p + "img_mlp.0")), p + "img_mlp.2").asType(.float32)
            txt = txt + mt[2] * lin(o[0..., ..<t], p + "txt_attn.proj").asType(.float32)
            txt = txt + mt[5] * lin(swiglu(lin(modNorm(txt, shift: mt[3], scale: mt[4]), p + "txt_mlp.0")), p + "txt_mlp.2").asType(.float32)
            eval(img, txt)
        }
        var x = concatenated([txt, img], axis: 1)
        let ms = modulation(vec, "single_stream_modulation.lin", chunks: 3)
        for b in 0 ..< singleBlocks where !skipLayers.contains(doubleBlocks + b) {
            if RunCancellation.requested { return latent }
            let p = "single_blocks.\(b)."
            let l1 = lin(modNorm(x, shift: ms[0], scale: ms[1]), p + "linear1")
            let parts = l1.split(indices: [3 * dim], axis: -1)
            let qkv = parts[0].reshaped(1, t + n, 3, heads, headDim)
            let o = attention(qkv[0..., 0..., 0], qkv[0..., 0..., 1], qkv[0..., 0..., 2],
                              qNorm: p + "norm.query_norm.scale", kNorm: p + "norm.key_norm.scale", rc: rc, rs: rs,
                              block: (false, b))
            let out = lin(concatenated([o, swiglu(parts[1])], axis: -1), p + "linear2")
            x = x + ms[2] * out.asType(.float32)
            eval(x)
        }
        let fin = lin(siluF(vec), "final_layer.adaLN_modulation.1").asType(.float32).split(parts: 2, axis: -1)
        let y = lin(modNorm(x[0..., t ..< (t + nImg)], shift: fin[0].reshaped(1, 1, -1), scale: fin[1].reshaped(1, 1, -1)), "final_layer.linear")
        return y.asType(.float32).transposed(0, 2, 1).reshaped(1, 128, h, wd)
    }
}

// MARK: - Pipeline

public final class Flux2Model: FlowImageModel, ScheduledFlowModel {
    public let family = "flux2"
    public let displayName = "FLUX.2"
    public var policy: MemoryPolicy = .balanced
    public let latentChannels = 128
    public let latentFactor = 16
    public let defaultScheduler = "simple"
    public static let schedulers = FlowSampler.schedulers
    public let transformerURL: URL, textEncoderURL: URL?, vaeURL: URL?, tokenizerDir: URL
    private var transformerStore: Flux2Transformer?
    private var textEncoder: ZImageTextEncoder?
    private var vae: Flux2SmallVAE?
    private(set) var loraTimeline = FlowLoRATimeline()
    private var loraSpecs: [LoRASpec] = []
    private var loraData: [String: [LoRAPair]] = [:]

    public init(transformer: URL, textEncoder: URL?, vae: URL?, tokenizerDir: URL) throws {
        guard Flux2Transformer.isFlux2(transformer) else { throw SDXLError.unsupported("Expected a FLUX.2 model: \(transformer.lastPathComponent)") }
        transformerURL = transformer; textEncoderURL = textEncoder; vaeURL = vae; self.tokenizerDir = tokenizerDir
    }

    func transformer() throws -> Flux2Transformer {
        if let t = transformerStore { return t }
        if policy.unloadTextEncoders { releaseTextEncoder() }
        let t = try Flux2Transformer(url: transformerURL)
        _ = t.setLoRAs(loraData)
        transformerStore = t
        return t
    }

    public func prepareForSampling() throws { try transformer().prepareNeuralEngine(policy: policy) }

    public func setLoRAs(_ specs: [LoRASpec]) throws -> (applied: Int, unmatched: Int) {
        if specs != loraSpecs {
            let timeline = FlowLoRATimeline()
            loraData = try timeline.readAll(specs)
            loraTimeline = timeline
            loraSpecs = specs
        }
        return try transformer().setLoRAs(loraData)
    }

    public func encodeText(_ text: String) throws -> MLXArray {
        guard let textEncoderURL else { throw SDXLError.unsupported("Model loaded without a text encoder. Connect CLIPLoader.") }
        if policy.unloadTextEncoders, transformerStore != nil { transformerStore = nil; Memory.clearCache() }
        if textEncoder == nil { textEncoder = try ZImageTextEncoder(weights: textEncoderURL, tokenizerDir: tokenizerDir) }
        let c = textEncoder!.flux2Context(text)
        eval(c)
        return c
    }

    public func releaseTextEncoder() { textEncoder = nil; Memory.clearCache() }

    /// ComfyUI ModelSamplingFlux, shift (mu) 2.02, 10000 timesteps; an override shift switches to discrete flow.
    public func sigmas(_ scheduler: String, steps: Int, shift: Double?) throws -> [Float] {
        if let shift { return try FlowSampler.comfyCurve(scheduler, steps: steps, timesteps: 1000) { timeSNRShift(shift, $0) } }
        let mu = exp(2.02)
        return try FlowSampler.comfyCurve(scheduler, steps: steps, timesteps: 10000) { t in mu / (mu + (1 / t - 1)) }
    }

    public func percentToSigma(_ percent: Double, shift: Double?) -> Float {
        if percent <= 0 { return 1 }
        if percent >= 1 { return 0 }
        let t = 1 - percent
        if let shift { return Float(timeSNRShift(shift, t)) }
        let mu = exp(2.02)
        return Float(mu / (mu + (1 / t - 1)))
    }

    public func velocity(_ x: MLXArray, sigma: Float, context: MLXArray, skipLayers: Set<Int>) -> MLXArray {
        try! transformer()(x, sigma: sigma, context: context, skipLayers: skipLayers)
    }

    public var supportsReferences: Bool { true }
    public func velocity(_ x: MLXArray, sigma: Float, context: MLXArray, references: [MLXArray], skipLayers: Set<Int>) -> MLXArray {
        let t = try! transformer()
        let v = t(x, sigma: sigma, context: context, references: references, skipLayers: skipLayers)
        return t.enhance.map { $0.colorAnchor(v, x: x, sigma: sigma) } ?? v
    }

    /// SDMLX Enhanced Edit state for the following sampling (nil clears it).
    public func setEnhance(_ e: Flux2Enhance?) throws { try transformer().enhance = e }

    public func encodeImages(_ images: SDXLImages) throws -> MLXArray {
        guard let vaeURL else { throw SDXLError.unsupported("Model loaded without a VAE. Connect VAELoader.") }
        if vae == nil { vae = try Flux2SmallVAE(url: vaeURL) }
        return try concatenated((0 ..< images.count).map { try vae!.encode(vaeInput(images, index: $0)) }, axis: 0)
    }

    public func decode(_ latent: MLXArray) throws -> SDXLImages {
        guard let vaeURL else { throw SDXLError.unsupported("Model loaded without a VAE. Connect VAELoader.") }
        if policy.unloadTextEncoders { releaseTextEncoder() }
        if vae == nil { vae = try Flux2SmallVAE(url: vaeURL) }
        var images: [MLXArray] = []
        for b in 0 ..< latent.dim(0) { images.append(vae!.decode(latent[b ..< b + 1]).pixels); Memory.clearCache() }
        return SDXLImages(pixels: concatenated(images, axis: 0))
    }
}

extension ZImageTextEncoder {
    /// FLUX.2 [klein] conditioning: chat template with an empty think block, padded to 512 tokens (pad 151643, masked
    /// as keys), hidden_states 9, 18 and 27 (after layers 8, 17, 26) concatenated per token -> [1, 512, 3·hidden].
    public func flux2Context(_ prompt: String) -> MLXArray {
        var ids = tokenizer.encode("<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        let real = ids.count
        if ids.count < 512 { ids += Array(repeating: 151643, count: 512 - ids.count) }
        // ComfyUI layer list [9, 18, 27] = hidden_states[k] = output after layer k-1
        let outs = hiddenStates(ids: ids, layers: [8, 17, 26], validTokens: real)
        return concatenated(outs, axis: -1)
    }
}

// MARK: - SDMLX Enhanced Edit (identity lock)

/// Port of the SDMLX Suite's FLUX.2 [klein] Enhanced Edit state: the sequence is [text, generated, references].
public final class Flux2Enhance {
    public var refCounts: [Int]
    public var textLen: Int
    public var selected: [Int]
    /// per reference: kept token indices (nil = all)
    public var maskKeep: [[Int32]?]
    public var zeroUnmasked = false
    public var identityStrength: Float
    public var similarityFloor: Float
    public var temperature: Float
    public var doubleMap: [Int: Float], singleMap: [Int: Float]
    public var textScale: Float, refScale: Float
    public var colorMeans: MLXArray?  // [1, 128, 1, 1]
    public var colorStrength: Float = 0
    private var biasCache: [Int: MLXArray] = [:]

    public init(refCounts: [Int], textLen: Int, selected: [Int], maskKeep: [[Int32]?], identityStrength: Float, similarityFloor: Float,
                temperature: Float, doubleMap: [Int: Float], singleMap: [Int: Float], textScale: Float, refScale: Float) {
        self.refCounts = refCounts; self.textLen = textLen
        self.selected = selected.isEmpty ? Array(refCounts.indices) : selected
        self.maskKeep = maskKeep; self.identityStrength = identityStrength; self.similarityFloor = similarityFloor
        self.temperature = max(1e-6, temperature); self.doubleMap = doubleMap; self.singleMap = singleMap
        self.textScale = textScale; self.refScale = refScale
    }

    var totalRef: Int { refCounts.reduce(0, +) }

    func refSlices(_ total: Int) -> [(Int, Int, Int)] {
        var out: [(Int, Int, Int)] = [], offset = total - totalRef
        for (i, c) in refCounts.enumerated() { if c > 0 { out.append((i, offset, offset + c)) }; offset += c }
        return out
    }

    /// k, v [1, H, L, D]: text tokens · textScale, reference tokens · refScale
    func scaleKV(_ k: MLXArray, _ v: MLXArray, total: Int) -> (MLXArray, MLXArray) {
        if textScale == 1 && refScale == 1 { return (k, v) }
        let t = min(textLen, total), g = max(t, total - totalRef)
        var f = [Float](repeating: 1, count: total)
        for i in 0 ..< t { f[i] = textScale }
        for i in g ..< total { f[i] = refScale }
        let s = MLXArray(f).reshaped(1, 1, total, 1).asType(k.dtype)
        return (k * s, v * s)
    }

    /// zero_unmasked_tokens: unmasked reference tokens are hidden from attention
    func sourceBias(total: Int, dtype: DType) -> MLXArray? {
        guard zeroUnmasked, maskKeep.contains(where: { $0 != nil }) else { return nil }
        if let b = biasCache[total] { return b.asType(dtype) }
        var bias = [Float](repeating: 0, count: total)
        for (i, start, end) in refSlices(total) where i < maskKeep.count {
            guard let keep = maskKeep[i] else { continue }
            for j in start ..< end { bias[j] = -1e9 }
            for k in keep where Int(k) + start < end { bias[Int(k) + start] = 0 }
        }
        let b = MLXArray(bias).reshaped(1, 1, 1, total)
        biasCache[total] = b
        return b.asType(dtype)
    }

    /// Pulls generated-token attention outputs towards their most similar reference tokens. attn [1, L, C]
    func featurePull(_ attn: MLXArray, total: Int, double: Bool, index: Int) -> MLXArray {
        let strength = (double ? doubleMap[index] : singleMap[index]).map { $0 * identityStrength } ?? 0
        guard strength > 0, totalRef > 0 else { return attn }
        let gs = min(textLen, total), ge = total - totalRef
        guard ge > gs else { return attn }
        var parts: [MLXArray] = []
        let chosen = Set(selected)
        for (i, start, end) in refSlices(total) where chosen.contains(i) {
            var r = attn[0..., start ..< end]
            if i < maskKeep.count, let keep = maskKeep[i] {
                if keep.isEmpty { continue }
                r = r.take(MLXArray(keep), axis: 1)
            }
            parts.append(r)
        }
        guard !parts.isEmpty else { return attn }
        // 2D matrices: [tokens, C] (plain GEMMs; the similarity matmuls run in BF16, softmax in FP32)
        let ref = concatenated(parts, axis: 1)[0].asType(.float32)
        let gen = attn[0, gs ..< ge].asType(.float32)
        func unit(_ a: MLXArray) -> MLXArray {
            let c = a - a.mean(axis: 0, keepDims: true)
            return (c / sqrt((c * c).sum(axis: -1, keepDims: true) + 1e-8)).asType(.bfloat16)
        }
        var sim = matmul(unit(gen), unit(ref).T).asType(.float32)
        sim = which(sim .>= similarityFloor, sim, MLXArray(Float(-1e9)))
        let weights = softmax(sim / temperature, axis: -1)
        let pooled = matmul(weights.asType(.bfloat16), ref.asType(.bfloat16)).asType(.float32)
        let best = sim.max(axis: -1)
        let confidence = clip((best - similarityFloor) / max(1 - similarityFloor, 1e-6), min: 0, max: 1)
        let adjusted = (gen + (pooled - gen) * (confidence.expandedDimensions(axis: -1) * strength)).asType(attn.dtype).expandedDimensions(axis: 0)
        return concatenated([attn[0..., ..<gs], adjusted, attn[0..., ge...]], axis: 1)
    }

    /// Color anchor on the velocity: moves the x0 channel means towards the reference means.
    public func colorAnchor(_ v: MLXArray, x: MLXArray, sigma: Float) -> MLXArray {
        guard colorStrength > 0, let ref = colorMeans, sigma > 1e-8 else { return v }
        let x0 = x - v * sigma
        let cur = x0.mean(axes: [2, 3], keepDims: true)
        let corrected = x0 + (ref - cur) * colorStrength
        return (x - corrected) / sigma
    }
}
