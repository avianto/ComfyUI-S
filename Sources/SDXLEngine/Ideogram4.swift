// Ideogram 4.6 [dev] in Swift, following ComfyUI's comfy/ldm/ideogram4/model.py (0.48) and the official reference
// (github.com/ideogram-oss/ideogram4.6, modeling_ideogram4_6.py / pipeline_ideogram4_6.py).
// Transformer: single-stream DiT, 4608 wide, 34 blocks, 18 heads of 256, fused qkv without bias, QK RMSNorm,
// sandwich norms, SwiGLU 12288 (w1/w2/w3), AdaLN (scale + tanh gate per branch) from a 512-wide time vector,
// 3-axis interleaved MRoPE (theta 5e6, sections 24/20/20). The packed sequence is [text, references, image]:
// text = Qwen3-VL-8B hidden states after layers 0, 3, ..., 33, 35 (13 taps, interleaved per hidden unit -> 53248),
// references = 4×4 patches of the /8 FLUX.2 latent (512 values per token), image = 2×2 patches (128 values).
// Latent: the FLUX.2 VAE latent (batch-norm normalized, 128 packed channels at /16) mapped with Ideogram's own
// per-channel statistics (ComfyUI latent_formats.Ideogram46: model = flux2 · scale + shift).
// Sampling: flow matching without CFG; ComfyUI sigma = 1 − Ideogram's t, and the model output is −v.

import Foundation
import MLX

public final class Ideogram4Transformer {
    var w: [String: StoredWeight]
    var base: [String: StoredWeight]
    let dim: Int, heads: Int, layers: Int
    let headDim = 256, inChannels = 128, aeChannels = 32
    /// 512 for Ideogram 4.6 (reference latents); nil for Ideogram 4.0
    let refChannels: Int?
    let dtype: DType = .bfloat16
    let ropeTheta: Float = 5_000_000
    let mropeSection = [24, 20, 20]
    static let imagePositionOffset: Float = 65536
    /// Ideogram 4.6 references continue the user turn: the template's trailing "<|im_start|>assistant\n" (3 tokens) is dropped
    static let assistantPromptTokens = 3

    public init(url: URL) throws {
        var weights = try BlockStream.transformerWeights(url, quantizeFP8: true)
        guard let inProj = weights["input_proj.weight"], weights["embed_image_indicator.weight"] != nil,
              weights["final_layer.linear.weight"] != nil else {
            throw SDXLError.unsupported("Expected an Ideogram 4 model: \(url.lastPathComponent)")
        }
        // diffusers layout (to_q / to_k / to_v, to_out.0) is not the ComfyUI file; only the fused layout is read here
        if weights["layers.0.attention.qkv.weight"] == nil {
            throw SDXLError.unsupported("Ideogram 4 requires a ComfyUI file with fused qkv (e.g. ideogram_4.6_int8_convrot.safetensors).")
        }
        // fused SwiGLU input (w13) -> w1 / w3, so one code path serves both layouts
        for (k, v) in weights where k.hasSuffix(".feed_forward.w13.weight") {
            try RunCancellation.check()
            let stem = String(k.dropLast(".w13.weight".count))
            let n = v.shape[0] / 2
            if let a = v.int8Rows(0 ..< n), let b = v.int8Rows(n ..< 2 * n) {
                weights[stem + ".w1.weight"] = a; weights[stem + ".w3.weight"] = b
            } else {
                let d = v.dense(.bfloat16)
                weights[stem + ".w1.weight"] = .dense(d[0 ..< n]); weights[stem + ".w3.weight"] = .dense(d[n ..< 2 * n])
            }
            weights[k] = nil
        }
        for (k, v) in weights {
            try RunCancellation.check()
            if case .dense(let a) = v, a.ndim >= 1, a.dtype != .bfloat16 { let c = a.asType(.bfloat16); eval(c); weights[k] = .dense(c) }
        }
        try Int8GPU.convert(&weights)
        w = weights
        base = weights
        dim = inProj.shape[0]
        heads = dim / headDim
        var n = 0
        while weights["layers.\(n).adaln_modulation.weight"] != nil { n += 1 }
        layers = n
        refChannels = weights["ref_latent_proj.weight"]?.shape.last
        for v in w.values { v.evaluate() }
    }

    /// Ideogram 4 / 4.6 transformer file (ComfyUI layout), by its tensor names.
    public static func isIdeogram4(_ url: URL) -> Bool {
        guard let h = weightNamesText(url) else { return false }
        return h.contains("embed_image_indicator.weight") && h.contains("final_layer.linear.weight")
    }

    /// Ideogram 4.6 (has the reference latent projection).
    public static func isIdeogram46(_ url: URL) -> Bool {
        guard let h = weightNamesText(url) else { return false }
        return h.contains("ref_latent_proj.weight")
    }

    public var isVersion46: Bool { refChannels != nil }

    private var applied: (id: String, counts: (Int, Int))?

    /// `id` identifies the adapter set: the same set is not applied (merged) again.
    func setLoRAs(_ loras: [String: [LoRAPair]], id: String = UUID().uuidString) -> (Int, Int) {
        if let a = applied, a.id == id { return a.counts }
        w = base
        let known = base.keys.filter { $0.hasSuffix(".weight") }.map { String($0.dropLast(7)) }
        var ok = 0, unmatched = 0
        for (key, pairs) in FlowLoRA.resolveKohya(loras, known: known) {
            if let b = base[key + ".weight"] { w[key + ".weight"] = b.withLoRA(pairs); ok += 1 } else { unmatched += 1 }
        }
        applied = (id, (ok, unmatched))
        return (ok, unmatched)
    }

    func lin(_ x: MLXArray, _ name: String, bias: Bool = true) -> MLXArray { w.linear(x, name, bias: bias) }

    /// RMSNorm (plain weight), FP32
    func rms(_ x: MLXArray, _ name: String, eps: Float = 1e-5) -> MLXArray {
        MLXFast.rmsNorm(x.asType(.float32), weight: w.vector(name), eps: eps)
    }

    /// Time embedding: t in [0, 1] (0 = noise) -> AdaLN input [1, 512] (after SiLU), FP32
    func adalnInput(_ t: Float) -> MLXArray {
        let half = dim / 2
        let freq = exp(MLXArray(0 ..< half).asType(.float32) * (-log(Float(1e4)) / Float(half - 1)))
        let args = MLXArray([Float(1e4) * t]).reshaped(1, 1) * freq.reshaped(1, half)
        let emb = concatenated([sin(args), cos(args)], axis: -1).asType(dtype)
        let tc = lin(siluF(lin(emb, "t_embedding.mlp_in")), "t_embedding.mlp_out")
        return siluF(lin(tc, "adaln_proj").asType(.float32))
    }

    /// Interleaved MRoPE for positions [L, 3] -> (cos, sin) [L, headDim] (rotate-half convention)
    func rope(_ positions: [[Float]]) -> (MLXArray, MLXArray) {
        let half = headDim / 2
        let inv = (0 ..< half).map { 1 / pow(ropeTheta, Float(2 * $0) / Float(headDim)) }
        // frequency index j uses axis 1 (h) for j ≡ 1 mod 3 and axis 2 (w) for j ≡ 2 mod 3 inside the first 3·section slots
        let axisOf: [Int] = (0 ..< half).map { j in
            if j % 3 == 1 && j < 3 * mropeSection[1] { return 1 }
            if j % 3 == 2 && j < 3 * mropeSection[2] { return 2 }
            return 0
        }
        let l = positions.count
        var angles = [Float](repeating: 0, count: l * half)
        for (i, p) in positions.enumerated() {
            for j in 0 ..< half { angles[i * half + j] = Float(Double(p[axisOf[j]]) * Double(inv[j])) }
        }
        let a = MLXArray(angles, [l, half])
        let emb = concatenated([a, a], axis: -1)
        return (cos(emb), sin(emb))
    }

    static func rotateHalf(_ x: MLXArray, _ c: MLXArray, _ s: MLXArray) -> MLXArray {
        // x [1, H, L, D] FP32; c, s [L, D]
        let parts = x.split(parts: 2, axis: -1)
        return x * c + concatenated([-parts[1], parts[0]], axis: -1) * s
    }

    func block(_ x: MLXArray, _ i: Int, adaln: MLXArray, rope: (MLXArray, MLXArray)) -> MLXArray {
        let p = "layers.\(i)."
        let l = x.dim(1)
        let mod = lin(adaln.asType(dtype), p + "adaln_modulation").asType(.float32).split(parts: 4, axis: -1).map { $0.reshaped(1, 1, -1) }
        let scaleMSA = 1 + mod[0], gateMSA = tanh(mod[1]), scaleMLP = 1 + mod[2], gateMLP = tanh(mod[3])

        let h = (rms(x, p + "attention_norm1.weight") * scaleMSA).asType(dtype)
        let qkv = lin(h, p + "attention.qkv", bias: false).reshaped(1, l, 3, heads, headDim)
        var q = MLXFast.rmsNorm(qkv[0..., 0..., 0].asType(.float32), weight: w.vector(p + "attention.norm_q.weight"), eps: 1e-5)
        var k = MLXFast.rmsNorm(qkv[0..., 0..., 1].asType(.float32), weight: w.vector(p + "attention.norm_k.weight"), eps: 1e-5)
        let v = qkv[0..., 0..., 2].transposed(0, 2, 1, 3)
        q = Self.rotateHalf(q.transposed(0, 2, 1, 3), rope.0, rope.1).asType(dtype)
        k = Self.rotateHalf(k.transposed(0, 2, 1, 3), rope.0, rope.1).asType(dtype)
        let o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(headDim).squareRoot(), mask: .none)
            .transposed(0, 2, 1, 3).reshaped(1, l, dim)
        let attn = lin(o, p + "attention.o", bias: false)
        var x = x + gateMSA * rms(attn, p + "attention_norm2.weight")

        let f = (rms(x, p + "ffn_norm1.weight") * scaleMLP).asType(dtype)
        let ff = lin(siluF(lin(f, p + "feed_forward.w1", bias: false)) * lin(f, p + "feed_forward.w3", bias: false), p + "feed_forward.w2", bias: false)
        x = x + gateMLP * rms(ff, p + "ffn_norm2.weight")
        return x
    }

    /// Reference latent [1, 128, h, w] (model space) -> tokens [1, gh·gw, 512] and grid; odd sizes padded circularly (ComfyUI pad_to_patch_size)
    func referenceTokens(_ ref: MLXArray) -> (MLXArray, Int, Int) {
        var r = ref[0 ..< 1].asType(.float32)
        if r.dim(2) % 2 == 1 { r = concatenated([r, r[0..., 0..., ..<1]], axis: 2) }
        if r.dim(3) % 2 == 1 { r = concatenated([r, r[0..., 0..., 0..., ..<1]], axis: 3) }
        let h = r.dim(2), wd = r.dim(3), gh = h / 2, gw = wd / 2
        // [1, c, pi, pj, gh, row cell, gw, col cell] -> (gh, gw, row cell, pi, col cell, pj, c)
        let t = r.reshaped(1, aeChannels, 2, 2, gh, 2, gw, 2).transposed(0, 4, 6, 5, 2, 7, 3, 1).reshaped(1, gh * gw, aeChannels * 16)
        return (t, gh, gw)
    }

    /// latent [1, 128, gh, gw] in model space, ComfyUI sigma, context [1, T, 53248] (full chat template),
    /// references (model space) -> ComfyUI velocity [1, 128, gh, gw] FP32
    public func callAsFunction(_ latent: MLXArray, sigma: Float, context: MLXArray, references: [MLXArray] = []) -> MLXArray {
        let gh = latent.dim(2), gw = latent.dim(3), n = gh * gw
        let refs = isVersion46 ? references : []
        let adaln = adalnInput(1 - sigma)

        var parts: [MLXArray] = []
        var positions: [[Float]] = []
        var ctx = context
        if !refs.isEmpty, ctx.dim(1) > Self.assistantPromptTokens {
            // the text encoder is causal: dropping the trailing tokens equals encoding the prompt without them
            ctx = ctx[0..., ..<(ctx.dim(1) - Self.assistantPromptTokens)]
        }
        let lText = ctx.dim(1)
        let txt = lin(MLXFast.rmsNorm(ctx.asType(.float32), weight: w.vector("llm_cond_norm.weight"), eps: 1e-6).asType(dtype), "llm_cond_proj")
        parts.append(txt.asType(.float32))
        for i in 0 ..< lText { positions.append([Float(i), Float(i), Float(i)]) }

        var lRef = 0
        if !refs.isEmpty {
            // Qwen-VL style: each reference grid starts one position past the previous one's extent, the first right after the text
            var start = lText
            for r in refs {
                let (tokens, rh, rw) = referenceTokens(r)
                parts.append(lin(tokens.asType(dtype), "ref_latent_proj").asType(.float32))
                for y in 0 ..< rh { for x in 0 ..< rw { positions.append([Float(start), Float(start + y), Float(start + x)]) } }
                start += max(rh, rw) + 1
                lRef += rh * rw
            }
        }
        let img = latent.asType(dtype).reshaped(1, aeChannels, 2, 2, gh, gw).transposed(0, 4, 5, 2, 3, 1).reshaped(1, n, inChannels)
        parts.append(lin(img, "input_proj").asType(.float32))
        let o = Self.imagePositionOffset
        for y in 0 ..< gh { for x in 0 ..< gw { positions.append([o, o + Float(y), o + Float(x)]) } }

        var x = concatenated(parts, axis: 1)
        let lCond = lText + lRef
        // indicator embeddings: image tokens get row 1, all others row 0; 4.6 adds the reference indicator to every token
        let imgInd = w.vector("embed_image_indicator.weight")  // [2, dim]
        var ind = concatenated([broadcast(imgInd[0 ..< 1], to: [lCond, dim]), broadcast(imgInd[1 ..< 2], to: [n, dim])], axis: 0)
        if isVersion46, w["reference_latent_indicator.weight"] != nil {
            let refInd = w.vector("reference_latent_indicator.weight")
            var segs = [broadcast(refInd[0 ..< 1], to: [lText, dim])]
            if lRef > 0 { segs.append(broadcast(refInd[1 ..< 2], to: [lRef, dim])) }
            segs.append(broadcast(refInd[0 ..< 1], to: [n, dim]))
            ind = ind + concatenated(segs, axis: 0)
        }
        x = x + ind.expandedDimensions(axis: 0)
        eval(x)

        let r = rope(positions)
        for i in 0 ..< layers {
            if RunCancellation.requested { return latent }
            x = block(x, i, adaln: adaln, rope: r)
            eval(x)
        }

        let fin = MLXFast.layerNorm(x[0..., lCond...], weight: nil, bias: nil, eps: 1e-6)
        // reference quirk kept: the final modulation applies SiLU to the already activated AdaLN input
        let scale = 1 + lin(siluF(adaln).asType(dtype), "final_layer.adaln_modulation").asType(.float32).reshaped(1, 1, -1)
        let y = lin((fin * scale).asType(dtype), "final_layer.linear").asType(.float32)
        // tokens (gh, gw, pi, pj, c) -> [1, c·pi·pj, gh, gw]; ComfyUI flow velocity is the negated Ideogram one
        let out = y.reshaped(1, gh, gw, 2, 2, aeChannels).transposed(0, 5, 3, 4, 1, 2).reshaped(1, inChannels, gh, gw)
        return -out
    }
}

// MARK: - Text

extension ZImageTextEncoder {
    /// Ideogram 4 conditioning: "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", hidden states after layers
    /// 0, 3, ..., 33, 35 (no final norm), per token laid out [hidden, tap] -> [1, T, 13·4096] (ComfyUI Ideogram4TEModel).
    public func ideogram4Context(_ prompt: String) -> MLXArray {
        let text = prompt.hasPrefix("<|im_start|>") ? prompt : "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n"
        let ids = tokenizer.encode(text)
        let taps = Array(stride(from: 0, through: 33, by: 3)) + [35]
        let outs = hiddenStates(ids: ids, layers: taps, validTokens: ids.count)
        return MLX.stacked(outs.map { $0.asType(.float32) }, axis: -1).reshaped(1, ids.count, -1)
    }
}

// MARK: - Sampling schedule

public enum Ideogram4Schedule {
    static let logsnrMin = -15.0, logsnrMax = 18.0

    /// erf⁻¹-based probit (standard normal quantile)
    static func ndtri(_ p: Double) -> Double {
        if p <= 0 { return -.infinity }
        if p >= 1 { return .infinity }
        // Acklam's rational approximation, refined by one Halley step
        let a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
        let b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01]
        let c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
        let d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
        let pl = 0.02425
        var x: Double
        if p < pl {
            let q = (-2 * log(p)).squareRoot()
            x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
        } else if p <= 1 - pl {
            let q = p - 0.5, r = q * q
            x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
        } else {
            let q = (-2 * log(1 - p)).squareRoot()
            x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
        }
        let e = 0.5 * erfc(-x / 2.0.squareRoot()) - p
        let u = e * (2 * Double.pi).squareRoot() * exp(x * x / 2)
        x = x - u / (1 + x * u / 2)
        return x
    }

    /// ComfyUI Ideogram4Scheduler: descending sigmas (steps + 1, last 0) of the resolution-aware logit-normal schedule.
    /// 4.6 defaults: 12 steps, mu 1.25, std 2.25, alpha 0.25.
    public static func sigmas(steps: Int, width: Int, height: Int, mu: Double, std: Double, alpha: Double) -> [Float] {
        let mean = mu + alpha * log(Double(width * height) / Double(512 * 512))
        let tMin = 1 / (1 + exp(0.5 * logsnrMax)), tMax = 1 / (1 + exp(0.5 * logsnrMin))
        var out: [Float] = []
        for i in 0 ... steps {
            let u = Double(i) / Double(steps)
            let y = mean + std * ndtri(u)
            let expit = y == .infinity ? 1 : (y == -.infinity ? 0 : 1 / (1 + exp(-y)))
            let t = min(max(1 - expit, tMin), tMax)
            out.append(Float(1 - t))  // sigma = 1 − reference time
        }
        out.reverse()  // flip: descending
        out[out.count - 1] = 0
        return out
    }
}

// MARK: - Pipeline

public final class Ideogram4Model: FlowImageModel, ScheduledFlowModel {
    public let family = "ideogram4"
    public var displayName: String { "Ideogram 4.6" }
    public var policy: MemoryPolicy = .balanced
    public let latentChannels = 128
    public let latentFactor = 16
    public let defaultScheduler = "simple"
    public static let schedulers = FlowSampler.schedulers
    public let transformerURL: URL, textEncoderURL: URL?, vaeURL: URL?, tokenizerDir: URL
    private var transformerStore: Ideogram4Transformer?
    private var textEncoder: ZImageTextEncoder?
    private var vae: Flux2SmallVAE?
    private(set) var loraTimeline = FlowLoRATimeline()
    private var loraSpecs: [LoRASpec] = []
    private var loraData: [String: [LoRAPair]] = [:]

    // ComfyUI latent_formats.Ideogram46: model latent = flux2 latent · scale + shift (per packed channel)
    static let latentScale: [Float] = [
        1.0997508, 1.0879266, 1.0847897, 1.0787898, 1.0409388, 1.0377033, 1.0472225, 1.0432754,
        0.99835718, 1.0045767, 0.99656679, 1.0007486, 0.98026808, 0.96844267, 0.96630165, 0.95786013,
        1.0550235, 1.0492188, 1.0486571, 1.0472407, 1.0270466, 1.009937, 1.0367877, 1.019348,
        1.1056394, 1.1004371, 1.1049393, 1.0999753, 1.081318, 1.081477, 1.0825678, 1.0799729,
        0.97559607, 0.97834218, 0.98870259, 0.9904078, 1.1537695, 1.1352384, 1.1456165, 1.1485253,
        1.122196, 1.1210519, 1.1239154, 1.1280181, 1.1047489, 1.0984595, 1.1084591, 1.104556,
        1.0763669, 1.0714101, 1.0719786, 1.0670734, 1.1507925, 1.1533179, 1.1513295, 1.1529035,
        1.0252348, 1.021846, 1.0239482, 1.0230915, 0.97807492, 0.98259656, 0.97734866, 0.9770959,
        1.0835666, 1.0822635, 1.0819719, 1.0816311, 1.0888263, 1.0826917, 1.0861879, 1.0855199,
        1.0928028, 1.0865344, 1.0921121, 1.0917141, 1.0035196, 0.99953866, 1.0064265, 1.0049836,
        1.0825116, 1.0762028, 1.0824502, 1.0755976, 1.0889732, 1.0940681, 1.0951063, 1.0896253,
        1.0891044, 1.0902681, 1.0881051, 1.089138, 1.1103998, 1.1063806, 1.1098268, 1.1069829,
        1.0523278, 1.0400512, 1.0566604, 1.0425203, 1.1457594, 1.1407889, 1.1401787, 1.1402621,
        1.0420462, 1.0378742, 1.0586632, 1.0498628, 1.0459853, 1.0473909, 1.0437312, 1.0449666,
        0.97833349, 0.98377942, 0.97795346, 0.97828927, 1.0354514, 1.0283534, 1.0330073, 1.0278732,
        1.0664949, 1.0651445, 1.0693036, 1.0663133, 1.0517942, 1.0504279, 1.0431164, 1.0401514,
    ]
    static let latentShift: [Float] = [
        -0.053351695, -0.059552484, -0.057423481, -0.060648232, -0.046543153, -0.049497806, -0.037066585, -0.036752428,
        -0.17101665, -0.16785292, -0.17228185, -0.16708816, -0.15741125, -0.1555729, -0.15066089, -0.14913243,
        0.082497359, 0.089308536, 0.077610366, 0.080634617, 0.10447923, 0.11294711, 0.080680553, 0.091880745,
        -0.026689291, -0.026830258, -0.030837626, -0.028528073, 0.065895903, 0.066805032, 0.059788671, 0.060079861,
        0.075806277, 0.075101855, 0.081409349, 0.083540813, 0.10769732, 0.101431, 0.11835852, 0.11781283,
        -0.010074688, -0.01605848, -0.0045449824, -0.0073686456, -0.017110593, -0.013883664, -0.01333995, -0.012520937,
        -0.06087967, -0.062934176, -0.058534095, -0.061045847, 0.051044211, 0.049115312, 0.046481986, 0.049958938,
        -0.17744182, -0.18066527, -0.17395891, -0.1791737, 0.10463463, 0.1099917, 0.09726692, 0.096549375,
        -0.24653694, -0.24722817, -0.23661023, -0.24279735, -0.0034748322, -0.00060156072, -0.0017669601, 0.0057117311,
        0.048732481, 0.046371067, 0.055231514, 0.049718989, 0.038282741, 0.038031581, 0.033510955, 0.037498385,
        0.085083714, 0.0814165, 0.084093512, 0.082934199, -0.015988886, -0.017991053, -0.011538958, -0.013104155,
        0.14944306, 0.14553683, 0.15419636, 0.15207424, -0.13986795, -0.13735646, -0.15575202, -0.15023613,
        0.059424614, 0.070419997, 0.055270466, 0.066260378, -0.082859313, -0.08483998, -0.090503809, -0.092090036,
        -0.0048727634, 0.0028873363, -0.027038762, -0.015874432, -0.15406139, -0.15027591, -0.15512416, -0.14999216,
        0.067705546, 0.063620461, 0.073422595, 0.071244098, 0.098291568, 0.097612492, 0.10337166, 0.10057332,
        0.17491868, 0.17682759, 0.17716946, 0.17831903, 0.028496772, 0.027506596, 0.017347699, 0.01660836,
    ]

    public init(transformer: URL, textEncoder: URL?, vae: URL?, tokenizerDir: URL) throws {
        guard Ideogram4Transformer.isIdeogram4(transformer) else { throw SDXLError.unsupported("Expected an Ideogram 4 model: \(transformer.lastPathComponent)") }
        guard Ideogram4Transformer.isIdeogram46(transformer) else {
            throw SDXLError.unsupported("Ideogram 4.0 with a second unconditional model is unsupported. Use Ideogram 4.6.")
        }
        transformerURL = transformer; textEncoderURL = textEncoder; vaeURL = vae; self.tokenizerDir = tokenizerDir
    }

    func transformer() throws -> Ideogram4Transformer {
        if let t = transformerStore { return t }
        if policy.unloadTextEncoders { releaseTextEncoder() }
        let t = try Ideogram4Transformer(url: transformerURL)
        _ = t.setLoRAs(loraData, id: loraID)
        transformerStore = t
        return t
    }

    public func prepareForSampling() throws { _ = try transformer() }

    public func setLoRAs(_ specs: [LoRASpec]) throws -> (applied: Int, unmatched: Int) {
        if specs != loraSpecs {
            let timeline = FlowLoRATimeline()
            loraData = try timeline.readAll(specs)
            loraTimeline = timeline
            loraSpecs = specs
            loraID = UUID().uuidString
        }
        return try transformer().setLoRAs(loraData, id: loraID)
    }
    // A changed curve also replaces the pairs, even for the same file and unit strength.
    private var loraID = UUID().uuidString

    public func encodeText(_ text: String) throws -> MLXArray {
        guard let textEncoderURL else { throw SDXLError.unsupported("Model loaded without a text encoder. Connect CLIPLoader.") }
        if policy.unloadTextEncoders, transformerStore != nil { transformerStore = nil; Memory.clearCache() }
        if textEncoder == nil { textEncoder = try ZImageTextEncoder(weights: textEncoderURL, tokenizerDir: tokenizerDir) }
        let c = textEncoder!.ideogram4Context(text)
        eval(c)
        return c
    }

    public func releaseTextEncoder() { textEncoder = nil; Memory.clearCache() }

    /// KSampler path: ComfyUI's Ideogram4 model sampling is plain discrete flow with shift 1 (the official schedule comes
    /// from the Ideogram4Scheduler node).
    public func sigmas(_ scheduler: String, steps: Int, shift: Double?) throws -> [Float] {
        let s = shift ?? 1
        return try FlowSampler.comfyCurve(scheduler, steps: steps, timesteps: 1000) { timeSNRShift(s, $0) }
    }

    public func percentToSigma(_ percent: Double, shift: Double?) -> Float {
        if percent <= 0 { return 1 }
        if percent >= 1 { return 0 }
        return Float(timeSNRShift(shift ?? 1, 1 - percent))
    }

    // FLUX.2 latent (what VAE Encode / Empty Flux 2 Latent give) <-> Ideogram model latent
    public func latentIn(_ latent: MLXArray) -> MLXArray {
        latent.asType(.float32) * MLXArray(Self.latentScale).reshaped(1, 128, 1, 1) + MLXArray(Self.latentShift).reshaped(1, 128, 1, 1)
    }
    public func latentOut(_ latent: MLXArray) -> MLXArray {
        (latent.asType(.float32) - MLXArray(Self.latentShift).reshaped(1, 128, 1, 1)) / MLXArray(Self.latentScale).reshaped(1, 128, 1, 1)
    }

    public func velocity(_ x: MLXArray, sigma: Float, context: MLXArray, skipLayers: Set<Int>) -> MLXArray {
        try! transformer()(x, sigma: sigma, context: context)
    }

    public var supportsReferences: Bool { true }
    /// References arrive as FLUX.2 latents (ReferenceLatent / Set Reference Multi Latent); ComfyUI maps them with process_latent_in.
    public func velocity(_ x: MLXArray, sigma: Float, context: MLXArray, references: [MLXArray], skipLayers: Set<Int>) -> MLXArray {
        let refs = references.flatMap { r in (0 ..< r.dim(0)).map { latentIn(r[$0 ..< $0 + 1]) } }
        return try! transformer()(x, sigma: sigma, context: context, references: refs)
    }

    func loadVAE() throws -> Flux2SmallVAE {
        guard let vaeURL else { throw SDXLError.unsupported("Model loaded without a VAE. Connect VAELoader.") }
        if vae == nil { vae = try Flux2SmallVAE(url: vaeURL) }
        return vae!
    }

    /// Encodes to the FLUX.2 latent (the LATENT space ComfyUI keeps for Ideogram 4.6)
    public func encodeImages(_ images: SDXLImages) throws -> MLXArray {
        let v = try loadVAE()
        return try concatenated((0 ..< images.count).map { try v.encode(vaeInput(images, index: $0)) }, axis: 0)
    }

    public func decode(_ latent: MLXArray) throws -> SDXLImages {
        if policy.unloadTextEncoders { releaseTextEncoder() }
        let v = try loadVAE()
        var images: [MLXArray] = []
        for b in 0 ..< latent.dim(0) { images.append(v.decode(latent[b ..< b + 1]).pixels); Memory.clearCache() }
        return SDXLImages(pixels: concatenated(images, axis: 0))
    }
}

/// PyTorch bicubic resize (A = −0.75, align_corners false) of a batch [B, H, W, 3] (ComfyUI F.interpolate "bicubic").
public func torchBicubicResize(_ images: MLXArray, height: Int, width: Int) -> MLXArray {
    stacked((0 ..< images.dim(0)).map { Gemma3Vision.bicubic(images[$0].asType(.float32), height: height, width: width) }, axis: 0)
}

// MARK: - Test against a PyTorch reference (random weights, Tools/ideogram4/make_ref.py)

public enum Ideogram4Debug {
    public static func run(transformer: URL, ref: URL) throws -> String {
        let r = try loadArrays(url: ref)
        let t = try Ideogram4Transformer(url: transformer)
        var lines: [String] = ["Ideogram 4 test: \(t.layers) blocks, width \(t.dim), references \(t.refChannels ?? 0)"]
        func compare(_ name: String, _ got: MLXArray, _ want: MLXArray) {
            let d = abs(got.asType(.float32) - want.asType(.float32))
            let rel = (d.max() / abs(want).max()).item(Float.self), mean = (d.mean() / abs(want).mean()).item(Float.self)
            lines.append(String(format: "%@: max %.4f, mean %.4f (relative)", name, rel, mean))
        }
        compare("Text to Image", t(r["latent"]!, sigma: 0.7, context: r["context"]!), r["out_t2i"]!)
        compare("Edit with 2 references", t(r["latent"]!, sigma: 0.3, context: r["context"]!, references: [r["ref"]!, r["ref2"]!]), r["out_edit"]!)
        for (key, w, h) in [("sched_1024", 1024, 1024), ("sched_1344x768", 1344, 768)] {
            let s = Ideogram4Schedule.sigmas(steps: 12, width: w, height: h, mu: 1.25, std: 2.25, alpha: 0.25)
            compare("Sigmas \(w)×\(h)", MLXArray(s), r[key]!)
        }
        return lines.joined(separator: "\n")
    }
    /// Load check with the real files: transformer + text encoder load, one forward pass on a tiny zero latent.
    /// No sampling, no image.
    public static func loadCheck(transformer: URL, textEncoder: URL, tokenizerDir: URL) throws -> String {
        var lines: [String] = []
        var t0 = Date()
        let te = try ZImageTextEncoder(weights: textEncoder, tokenizerDir: tokenizerDir)
        let ctx = te.ideogram4Context("a red apple on a table")
        eval(ctx)
        let cf = ctx.asType(.float32)
        lines.append(String(format: "Text-Encoder: %.1f s, context %@, finite %@, mean magnitude %.3f", Date().timeIntervalSince(t0),
                            "\(ctx.shape)", "\(isNaN(cf).any().item(Bool.self) == false && isInf(cf).any().item(Bool.self) == false)",
                            abs(cf).mean().item(Float.self)))
        t0 = Date()
        let t = try Ideogram4Transformer(url: transformer)
        lines.append(String(format: "Transformer: %.1f s, %d blocks, width %d, heads %d, reference channels %d",
                            Date().timeIntervalSince(t0), t.layers, t.dim, t.heads, t.refChannels ?? 0))
        let lat = MLXRandom.normal([1, 128, 4, 4], key: MLXRandom.key(0))
        let ref = MLXRandom.normal([1, 128, 4, 6], key: MLXRandom.key(1))
        for (name, out) in [("without reference", t(lat, sigma: 0.8, context: ctx)), ("with reference", t(lat, sigma: 0.8, context: ctx, references: [ref]))] {
            let o = out.asType(.float32); eval(o)
            lines.append(String(format: "Forward pass %@: shape %@, finite %@, mean absolute value %.3f", name, "\(o.shape)",
                                "\(isNaN(o).any().item(Bool.self) == false && isInf(o).any().item(Bool.self) == false)", abs(o).mean().item(Float.self)))
        }
        return lines.joined(separator: "\n")
    }
    /// Speed and accuracy of LoRA merging: steps without LoRA, merge time, steps with the merged LoRA, and the
    /// merged result against the LoRA added at run time on top of the unchanged weights. No image.
    public static func loraBench(transformer: URL, lora: URL, width: Int = 1536, height: Int = 1024, refs: Int = 2) throws -> String {
        var lines: [String] = []
        let t = try Ideogram4Transformer(url: transformer)
        let lat = MLXRandom.normal([1, 128, height / 16, width / 16], key: MLXRandom.key(0))
        let refLat = (0 ..< refs).map { MLXRandom.normal([1, 128, 64, 64], key: MLXRandom.key(UInt64(10 + $0))) }
        let ctx = MLXRandom.normal([1, 300, 53248], key: MLXRandom.key(2)).asType(.bfloat16)
        func step() -> MLXArray { let o = t(lat, sigma: 0.6, context: ctx, references: refLat).asType(.float32); eval(o); return o }
        func timed(_ name: String, _ n: Int = 2) -> MLXArray {
            var o = step()  // warm-up
            let t0 = Date()
            for _ in 0 ..< n { o = step() }
            lines.append(String(format: "%@: %.2f s per step", name, Date().timeIntervalSince(t0) / Double(n)))
            return o
        }
        let plain = timed("without LoRA")
        // pure requantization noise: the same merge with a vanishing LoRA
        let tiny = try FlowLoRA.read(LoRASpec(path: lora.path, strength: 1e-6))
        _ = t.setLoRAs(tiny, id: "tiny")
        let requant = step()
        lines.append(String(format: "Requantization only (zero LoRA): difference %.4f", (abs(requant - plain).mean() / abs(plain).mean()).item(Float.self)))
        let data = try FlowLoRA.read(LoRASpec(path: lora.path, strength: 1))
        var t0 = Date()
        let (ok, miss) = t.setLoRAs(data, id: "bench")
        lines.append(String(format: "Merge LoRA: %.1f s (%d weights, %d unmatched)", Date().timeIntervalSince(t0), ok, miss))
        let merged = timed("with merged LoRA")
        // reference: unchanged weights + LoRA at run time (exact delta, no requantization)
        var exact = t.base
        for (key, pairs) in data { if let b = exact[key + ".weight"] { exact[key + ".weight"] = .lora(b, pairs) } }
        t.w = exact
        t0 = Date()
        let ref = step()
        lines.append(String(format: "Reference (runtime LoRA): %.2f s per step", Date().timeIntervalSince(t0)))
        func rel(_ a: MLXArray, _ b: MLXArray) -> Float { (abs(a - b).mean() / abs(b).mean()).item(Float.self) }
        lines.append(String(format: "Merged vs. reference: %.4f (relative mean). LoRA effect: %.4f",
                            rel(merged, ref), rel(plain, ref)))
        return lines.joined(separator: "\n")
    }
}
