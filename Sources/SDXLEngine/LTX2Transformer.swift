// LTX-2.3 audio+video DiT in Swift, following the SDMLX Suite's vendored ltx_core_mlx (model/transformer/*):
// 48 blocks, video 4096 (32×128) / audio 2048 (32×64), gated attention, text cross-attention with prompt AdaLN,
// audio<->video cross-attention on temporal RoPE, split RoPE with fractional positions.

import Foundation
import MLX

public final class LTX2Transformer {
    var w: [String: StoredWeight]
    var base: [String: StoredWeight]
    public let layers: Int
    let videoDim: Int, audioDim: Int
    let videoHeads = 32, videoHeadDim = 128, audioHeads = 32, audioHeadDim = 64, crossHeads = 32, crossHeadDim = 64
    let eps: Float = 1e-6
    let ropeTheta: Float = 10000
    let maxPos: [Float] = [20, 2048, 2048]
    let audioMaxPos: [Float] = [20]
    let timestepScale: Float = 1000, avTimestepScale: Float = 1000
    // the reference runs attention and feed-forward in FP32 (the FP32 AdaLN tables promote the activations); BF16 is
    // ~30 % faster but drifts in the late blocks (LTX_COMPUTE=bf16)
    var dtype: DType = .float32
    /// first block computed in FP32 (earlier blocks BF16): 0 = all FP32 ("genau"), layers = all BF16 ("schnell")
    public var fp32From = 0
    /// blocks below this index also run in FP32 ("front:N")
    public var fp32Until = 0
    /// low precision type for the non-FP32 blocks
    public var lowDType: DType = .bfloat16
    /// "genau"/f32, "schnell"/bf16, "f16", "mixed:N" (last N blocks FP32), "front:N" (first N blocks FP32)
    public func setPrecision(_ mode: String) {
        lowDType = .bfloat16; fp32Until = 0
        fp32From = Self.fp32From(mode: mode, layers: layers)
        if mode == "f16" || mode == "fp16" { fp32From = layers; lowDType = .float16 }
        if mode.hasPrefix("front:") { fp32From = layers; fp32Until = Int(mode.dropFirst(6)) ?? 0 }
    }
    public static func fp32From(mode: String, layers: Int) -> Int {
        switch mode {
        case "bf16", "schnell", "fast": return layers
        case "f32", "fp32", "genau", "precise": return 0
        default:
            if mode.hasPrefix("mixed") { return max(0, layers - (Int(mode.dropFirst(5).trimmingCharacters(in: CharacterSet(charactersIn: ":"))) ?? 16)) }
            return 0
        }
    }
    public var debugCapture: ((String, MLXArray) -> Void)?
    let bf16Residual = ProcessInfo.processInfo.environment["LTX_BF16_RESIDUAL"] == "1"
    public var debugBlock = Int(ProcessInfo.processInfo.environment["LTX_CAPTURE_BLOCK"] ?? "0") ?? 0

    public init(url: URL) throws {
        let tl = Date()
        let checkpoint = LTX2Checkpoint.isCheckpoint(url)
        let keepBF16 = checkpoint && LTX2Checkpoint.keepBF16(url)
        var weights = checkpoint ? try LTX2Checkpoint.transformer(url, keepBF16: keepBF16)
            : try loadStoredWeights(url, stripPrefixes: ["transformer.", "model.diffusion_model."])
        if ProcessInfo.processInfo.environment["LTX_TIMING"] != nil { print(String(format: "    loadStoredWeights: %.1f s", Date().timeIntervalSince(tl))) }
        guard let pp = weights["patchify_proj.weight"], weights["audio_patchify_proj.weight"] != nil else {
            throw SDXLError.unsupported("Expected an LTX-2 transformer: \(url.lastPathComponent)")
        }
        // MLX q8 files of the SDMLX Suite carry FP32 scales: BF16 scales make the quantized matmul much faster
        for (k, v) in weights {
            try RunCancellation.check()
            if case .quantized(let p, let s, let b, let g, let bits, let shape) = v, s.dtype == .float32, ProcessInfo.processInfo.environment["MLX_QSCALES"] == "bf16" {
                let n = StoredWeight.quantized(packed: p, scales: s.asType(.bfloat16), biases: b.asType(.bfloat16), groupSize: g, bits: bits, shape: shape)
                n.evaluate(); weights[k] = n
            } else if case .dense(let a) = v, a.dtype != .bfloat16 {
                let c = a.asType(.bfloat16); eval(c); weights[k] = .dense(c)
            }
        }
        // A preconverted mixed checkpoint deliberately retains some BF16 projections.
        // LTX_AS_STORED lets the lab use the original BF16 file as a reference under
        // the same GPU settings (including halfAttention) as the three INT8 profiles.
        let asStored = ProcessInfo.processInfo.environment["LTX_AS_STORED"] == "1"
        if !asStored && !keepBF16 {
            try Int8GPU.convert(&weights)
        }
        if keepBF16 || ProcessInfo.processInfo.environment["LTX_TIMING"] != nil {
            let large = weights.filter { key, value in
                let s = value.shape
                return key.hasPrefix("transformer_blocks.") && key.hasSuffix(".weight") &&
                    s.count == 2 && s[0] >= 1024 && s[1] >= 1024 && s[1] % 256 == 0
            }
            let direct = large.values.filter { weight in
                if case .rotated = weight { return true }
                return Int8GPU.parts(weight) != nil
            }.count
            let bf16 = large.values.filter { if case .dense(let d) = $0 { return d.dtype == .bfloat16 }; return false }.count
            print("  LTX projections: INT8 \(direct), BF16 \(bf16), total \(large.count)")
        }
        w = weights
        base = weights
        videoDim = pp.shape[0]
        audioDim = weights["audio_patchify_proj.weight"]!.shape[0]
        var n = 0
        while weights["transformer_blocks.\(n).attn1.to_q.weight"] != nil { n += 1 }
        layers = n
        setPrecision(ProcessInfo.processInfo.environment["LTX_COMPUTE"] ?? "genau")
        for v in w.values { v.evaluate() }
    }

    func setLoRAs(_ loras: [String: [LoRAPair]]) -> (Int, Int) {
        w = base
        let known = base.keys.filter { $0.hasSuffix(".weight") }.map { String($0.dropLast(7)) }
        var applied = 0, unmatched = 0
        for (key, pairs) in FlowLoRA.resolveKohya(loras, known: known) {
            var k = key.hasPrefix("transformer.") ? String(key.dropFirst(12)) : key
            // ComfyUI/diffusers names -> the Suite's MLX names (ltx_core_mlx LTXV_LORA_COMFY_RENAMING_MAP)
            for (a, b) in [(".to_out.0", ".to_out"), ("ff.net.0.proj", "ff.proj_in"), ("ff.net.2", "ff.proj_out"),
                           (".linear_1", ".linear1"), (".linear_2", ".linear2")] {
                k = k.replacingOccurrences(of: a, with: b)
            }
            if let b = base[k + ".weight"] { w[k + ".weight"] = b.withLoRA(pairs); applied += 1 } else { unmatched += 1 }
        }
        return (applied, unmatched)
    }

    func lin(_ x: MLXArray, _ name: String) -> MLXArray { w.linear(x, name, bias: true) }
    func vec(_ name: String) -> MLXArray { w.vector(name, .float32) }

    // MARK: embeddings

    /// sinusoidal [cos | sin], 256 dims
    static func timestepEmbedding(_ t: Float) -> MLXArray {
        let half = 128
        let freqs = exp(-log(Float(10000)) * MLXArray(0 ..< half).asType(.float32) / Float(half))
        let args = MLXArray([t]).reshaped(1, 1) * freqs.reshaped(1, half)
        return concatenated([cos(args), sin(args)], axis: -1)
    }

    /// AdaLayerNormSingle: (linear(silu(emb)), emb) with emb = TimestepEmbedding(sinusoid)
    func adaln(_ name: String, _ t: MLXArray) -> (MLXArray, MLXArray) {
        let e = lin(siluF(lin(t.asType(dtype), name + ".emb.timestep_embedder.linear1")), name + ".emb.timestep_embedder.linear2")
        return (lin(siluF(e), name + ".linear").asType(.float32), e.asType(.float32))
    }

    /// Split RoPE: cos/sin [1, heads, N, headDim/2] from positions [N, axes] (fractions of maxPos, mapped to [-1, 1])
    func ropeFreqs(_ positions: [[Float]], heads: Int, headDim: Int, maxPos: [Float]) -> (MLXArray, MLXArray) {
        let axes = positions.first?.count ?? 1
        let inner = heads * headDim
        let numFreqs = inner / (2 * axes)
        // theta^linspace(0, 1, numFreqs) · π/2
        // angles and cos/sin in double precision (the original model uses float64 frequencies)
        let idx = (0 ..< numFreqs).map { pow(Double(ropeTheta), numFreqs == 1 ? 0 : Double($0) / Double(numFreqs - 1)) * Double.pi / 2 }
        let n = positions.count
        var cs = [Float](repeating: 1, count: n * inner / 2), sn = [Float](repeating: 0, count: n * inner / 2)
        let pad = inner / 2 - numFreqs * axes
        for (i, p) in positions.enumerated() {
            // layout: [padding (angle 0), then freq-major: (freq f, axis a)]
            for f in 0 ..< numFreqs {
                for a in 0 ..< axes {
                    let ang = idx[f] * (Double(p[a]) / Double(maxPos[a]) * 2 - 1)
                    cs[i * inner / 2 + pad + f * axes + a] = Float(cos(ang))
                    sn[i * inner / 2 + pad + f * axes + a] = Float(sin(ang))
                }
            }
        }
        return (MLXArray(cs, [1, n, heads, headDim / 2]).transposed(0, 2, 1, 3), MLXArray(sn, [1, n, heads, headDim / 2]).transposed(0, 2, 1, 3))
    }

    static func applyRope(_ x: MLXArray, _ c: MLXArray, _ s: MLXArray) -> MLXArray {
        let half = x.dim(-1) / 2
        let cf = c.asType(x.dtype), sf = s.asType(x.dtype)
        let x1 = x[.ellipsis, ..<half], x2 = x[.ellipsis, half...]
        return concatenated([x1 * cf - x2 * sf, x1 * sf + x2 * cf], axis: -1)
    }

    /// Part of the 8-bit setting: "genau" attends in BF16 (stage 2 is about 10 s faster at 1280x704x121), the rest stays FP32.
    static let halfAttention = Int8GPU.enabled && ProcessInfo.processInfo.environment["COMFYSWIFT_HALF_ATTENTION"] != "0"

    /// Gated attention: q/k RMSNorm over all heads, optional split RoPE (separate for keys), gate 2·sigmoid per head.
    func attention(_ x: MLXArray, _ p: String, kv: MLXArray? = nil, heads: Int, headDim: Int,
                   rope: (MLXArray, MLXArray)? = nil, ropeK: (MLXArray, MLXArray)? = nil,
                   mask: MLXFast.ScaledDotProductAttentionMaskMode = .none, skip: Bool = false) -> MLXArray {
        let b = x.dim(0), n = x.dim(1)
        let src = kv ?? x
        let v = lin(src, p + "to_v").reshaped(b, -1, heads, headDim).transposed(0, 2, 1, 3)
        var o: MLXArray
        if skip {
            // STG perturbation: the attention output is replaced by the values
            o = v
        } else {
        var q = MLXFast.rmsNorm(lin(x, p + "to_q"), weight: w.vector(p + "q_norm.weight", dtype), eps: eps)
        var k = MLXFast.rmsNorm(lin(src, p + "to_k"), weight: w.vector(p + "k_norm.weight", dtype), eps: eps)
        q = q.reshaped(b, n, heads, headDim).transposed(0, 2, 1, 3)
        k = k.reshaped(b, -1, heads, headDim).transposed(0, 2, 1, 3)
        if let (c, s) = rope {
            q = Self.applyRope(q, c, s)
            let (ck, sk) = ropeK ?? (c, s)
            k = Self.applyRope(k, ck, sk)
        }
        if Self.halfAttention, dtype == .float32 {
            o = MLXFast.scaledDotProductAttention(queries: q.asType(.bfloat16), keys: k.asType(.bfloat16), values: v.asType(.bfloat16),
                                                  scale: 1 / Float(headDim).squareRoot(), mask: mask).asType(dtype)
        } else {
            o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(headDim).squareRoot(), mask: mask)
        }
        }
        if w[p + "to_gate_logits.weight"] != nil {
            let gate = 2 * sigmoid(lin(x, p + "to_gate_logits"))  // [b, n, heads]
            o = o * gate.transposed(0, 2, 1).expandedDimensions(axis: -1)
        }
        return lin(o.transposed(0, 2, 1, 3).reshaped(b, n, heads * headDim), p + "to_out")
    }

    func rms(_ x: MLXArray) -> MLXArray { MLXFast.rmsNorm(x, weight: MLXArray.ones([x.dim(-1)], dtype: x.dtype), eps: eps) }

    /// params [1, P·D] (+ table [P', D]) -> P modulation vectors [1, 1, D]
    func unpack(_ params: MLXArray, _ table: String, _ count: Int, _ dim: Int) -> [MLXArray] {
        // params [1, P·D] (global) or [1, N, P·D] (per token)
        let p = params.reshaped(1, -1, count, dim) + vec(table)[0 ..< count].reshaped(1, 1, count, dim)
        return (0 ..< count).map { p[0..., 0..., $0] }
    }

    func ff(_ x: MLXArray, _ p: String) -> MLXArray { lin(geluTanh(lin(x, p + "proj_in")), p + "proj_out") }

    // MARK: forward

    public struct Inputs {
        public var video: MLXArray            // [1, Nv, 128] patchified tokens
        public var audio: MLXArray            // [1, Na, 128]
        public var videoPositions: [[Float]]  // [Nv, 3] (seconds, pixels, pixels)
        public var audioPositions: [[Float]]  // [Na, 1] (seconds)
        public var videoText: MLXArray        // [1, T, videoDim] (connector output)
        public var audioText: MLXArray        // [1, T, audioDim]
        /// per video token denoise mask (1 = generate, 0 = clean condition); nil = all 1
        public var videoMask: [Float]?
        public init(video: MLXArray, audio: MLXArray, videoPositions: [[Float]], audioPositions: [[Float]], videoText: MLXArray, audioText: MLXArray) {
            self.video = video; self.audio = audio; self.videoPositions = videoPositions; self.audioPositions = audioPositions
            self.videoText = videoText; self.audioText = audioText
        }
    }

    /// Precomputed RoPE tables for one geometry (reused across steps)
    public struct Rope {
        let video: (MLXArray, MLXArray), audio: (MLXArray, MLXArray)
        let videoCross: (MLXArray, MLXArray), audioCross: (MLXArray, MLXArray)
    }

    public func rope(_ i: Inputs) -> Rope {
        let crossMax = max(maxPos[0], audioMaxPos[0])
        let r = Rope(video: ropeFreqs(i.videoPositions, heads: videoHeads, headDim: videoHeadDim, maxPos: maxPos),
                     audio: ropeFreqs(i.audioPositions, heads: audioHeads, headDim: audioHeadDim, maxPos: audioMaxPos),
                     videoCross: ropeFreqs(i.videoPositions.map { [$0[0]] }, heads: crossHeads, headDim: crossHeadDim, maxPos: [crossMax]),
                     audioCross: ropeFreqs(i.audioPositions.map { [$0[0]] }, heads: crossHeads, headDim: crossHeadDim, maxPos: [crossMax]))
        eval(r.video.0, r.video.1, r.audio.0, r.audio.1, r.videoCross.0, r.videoCross.1, r.audioCross.0, r.audioCross.1)
        return r
    }

    /// SDMLX Best-FaceID (BFS "source phase"): the video self-attention RoPE of the appended reference tokens
    /// [start, start + length) turned by segment · 10000^(−j / size) per head frequency j. Cross-modal RoPE is unchanged.
    public func rotatingReference(_ r: Rope, start: Int, length: Int, segment: Float = 2) -> Rope {
        guard length > 0 else { return r }
        let (c, s) = r.video
        let size = c.dim(-1)
        let phase = (0 ..< size).map { Double(segment) * pow(10000, -Double($0) / Double(size)) }
        let pc = MLXArray(phase.map { Float(cos($0)) }), ps = MLXArray(phase.map { Float(sin($0)) })
        let n = c.dim(2)
        let cr = c[0..., 0..., start ..< start + length], sr = s[0..., 0..., start ..< start + length]
        let c2 = concatenated([c[0..., 0..., ..<start], cr * pc - sr * ps, c[0..., 0..., (start + length) ..< n]], axis: 2)
        let s2 = concatenated([s[0..., 0..., ..<start], sr * pc + cr * ps, s[0..., 0..., (start + length) ..< n]], axis: 2)
        eval(c2, s2)
        return Rope(video: (c2, s2), audio: r.audio, videoCross: r.videoCross, audioCross: r.audioCross)
    }

    /// Guidance perturbations: skip self attention in some blocks (STG), cut the audio<->video cross attention (modality)
    public struct Perturbation {
        public var skipVideoSelf: Set<Int> = []
        public var skipAudioSelf: Set<Int> = []
        public var isolateModalities = false
        public init(skipVideoSelf: Set<Int> = [], skipAudioSelf: Set<Int> = [], isolateModalities: Bool = false) {
            self.skipVideoSelf = skipVideoSelf; self.skipAudioSelf = skipAudioSelf; self.isolateModalities = isolateModalities
        }
    }

    /// sigma -> (video velocity [1, Nv, 128], audio velocity [1, Na, 128]) FP32
    public func callAsFunction(_ i: Inputs, sigma: Float, rope r: Rope, perturbation pt: Perturbation = .init()) throws -> (MLXArray, MLXArray) {
        var vh = lin(i.video.asType(.bfloat16), "patchify_proj").asType(.float32)
        var ah = lin(i.audio.asType(.bfloat16), "audio_patchify_proj").asType(.float32)
        // the reference computes timesteps in BF16 (sigma and sigma·1000 both rounded)
        func bf(_ x: Float) -> Float { MLXArray(x).asType(.bfloat16).asType(.float32).item(Float.self) }
        let tEmb = Self.timestepEmbedding(bf(bf(sigma) * timestepScale))
        let tGate = Self.timestepEmbedding(bf(bf(bf(sigma) * timestepScale) * (avTimestepScale / timestepScale)))
        var (vAd, vEmbT) = adaln("adaln_single", tEmb)
        let (aAd, aEmbT) = adaln("audio_adaln_single", tEmb)
        var (avV, _) = adaln("av_ca_video_scale_shift_adaln_single", tEmb)
        // per-token timesteps (mask · sigma): conditioned frames get their own modulation
        if let mask = i.videoMask, mask.contains(where: { $0 != 1 }) {
            let uniq = Array(Set(mask)).sorted()
            var ads: [MLXArray] = [], embs: [MLXArray] = [], avs: [MLXArray] = []
            for u in uniq {
                let te = Self.timestepEmbedding(bf(bf(u * bf(sigma)) * timestepScale))
                let (a, e) = adaln("adaln_single", te)
                ads.append(a); embs.append(e); avs.append(adaln("av_ca_video_scale_shift_adaln_single", te).0)
            }
            let idx = MLXArray(mask.map { Int32(uniq.firstIndex(of: $0)!) })
            vAd = concatenated(ads, axis: 0).take(idx, axis: 0).expandedDimensions(axis: 0)
            vEmbT = concatenated(embs, axis: 0).take(idx, axis: 0).expandedDimensions(axis: 0)
            avV = concatenated(avs, axis: 0).take(idx, axis: 0).expandedDimensions(axis: 0)
        }
        let (avA, _) = adaln("av_ca_audio_scale_shift_adaln_single", tEmb)
        let (a2vGate, _) = adaln("av_ca_a2v_gate_adaln_single", tGate)
        let (v2aGate, _) = adaln("av_ca_v2a_gate_adaln_single", tGate)
        let (vPrompt, _) = adaln("prompt_adaln_single", tEmb)
        let (aPrompt, _) = adaln("audio_prompt_adaln_single", tEmb)
        let vText = i.videoText.asType(.float32), aText = i.audioText.asType(.float32)
        let vd = videoDim, ad = audioDim

        let nl = ProcessInfo.processInfo.environment["LTX_LAYERS"].flatMap(Int.init) ?? layers
        defer { dtype = .float32 }
        for bi in 0 ..< min(layers, nl) {
            try RunCancellation.check()
            dtype = bi >= fp32From || bi < fp32Until ? .float32 : lowDType
            let p = "transformer_blocks.\(bi)."
            let v9 = unpack(vAd, p + "scale_shift_table", 9, vd)
            let a9 = unpack(aAd, p + "audio_scale_shift_table", 9, ad)
            let avv = unpack(avV, p + "scale_shift_table_a2v_ca_video", 4, vd)
            let ava = unpack(avA, p + "scale_shift_table_a2v_ca_audio", 4, ad)
            let gA2V = (a2vGate + vec(p + "scale_shift_table_a2v_ca_video")[4]).reshaped(1, 1, vd)
            let gV2A = (v2aGate + vec(p + "scale_shift_table_a2v_ca_audio")[4]).reshaped(1, 1, ad)

            // self attention
            var vn = (rms(vh) * (1 + v9[1]) + v9[0]).asType(dtype)
            let o1 = attention(vn, p + "attn1.", heads: videoHeads, headDim: videoHeadDim, rope: r.video,
                               skip: pt.skipVideoSelf.contains(bi))
            if bi == debugBlock { debugCapture?("attn1", o1) }
            vh = vh + o1.asType(.float32) * v9[2]
            var an = (rms(ah) * (1 + a9[1]) + a9[0]).asType(dtype)
            ah = ah + attention(an, p + "audio_attn1.", heads: audioHeads, headDim: audioHeadDim, rope: r.audio,
                                skip: pt.skipAudioSelf.contains(bi)).asType(.float32) * a9[2]

            // text cross attention (prompt AdaLN on the text)
            vn = (rms(vh) * (1 + v9[7]) + v9[6]).asType(dtype)
            let vp = unpack(vPrompt, p + "prompt_scale_shift_table", 2, vd)
            let o2 = attention(vn, p + "attn2.", kv: (vText * (1 + vp[1]) + vp[0]).asType(dtype), heads: videoHeads, headDim: videoHeadDim)
            if bi == debugBlock { debugCapture?("attn2", o2) }
            vh = vh + o2.asType(.float32) * v9[8]
            an = (rms(ah) * (1 + a9[7]) + a9[6]).asType(dtype)
            let ap = unpack(aPrompt, p + "audio_prompt_scale_shift_table", 2, ad)
            ah = ah + attention(an, p + "audio_attn2.", kv: (aText * (1 + ap[1]) + ap[0]).asType(dtype), heads: audioHeads, headDim: audioHeadDim)
                .asType(.float32) * a9[8]

            // audio <-> video cross attention on temporal RoPE
            let v3 = rms(vh), a3 = rms(ah)
            if !pt.isolateModalities {
            let a2v = attention((v3 * (1 + avv[0]) + avv[1]).asType(dtype), p + "audio_to_video_attn.", kv: (a3 * (1 + ava[0]) + ava[1]).asType(dtype),
                                heads: crossHeads, headDim: crossHeadDim, rope: r.videoCross, ropeK: r.audioCross)
            if bi == debugBlock { debugCapture?("audio_to_video_attn", a2v) }
            vh = vh + a2v.asType(.float32) * gA2V
            let v2a = attention((a3 * (1 + ava[2]) + ava[3]).asType(dtype), p + "video_to_audio_attn.", kv: (v3 * (1 + avv[2]) + avv[3]).asType(dtype),
                                heads: crossHeads, headDim: crossHeadDim, rope: r.audioCross, ropeK: r.videoCross)
            ah = ah + v2a.asType(.float32) * gV2A
            }

            // feed forward
            let of = ff((rms(vh) * (1 + v9[4]) + v9[3]).asType(dtype), p + "ff.")
            if bi == debugBlock { debugCapture?("ff", of) }
            vh = vh + of.asType(.float32) * v9[5]
            ah = ah + ff((rms(ah) * (1 + a9[4]) + a9[3]).asType(dtype), p + "audio_ff.").asType(.float32) * a9[5]
            if bf16Residual { vh = vh.asType(.bfloat16).asType(.float32); ah = ah.asType(.bfloat16).asType(.float32) }
            eval(vh, ah)
        }
        dtype = .float32
        func out(_ x: MLXArray, _ emb: MLXArray, _ table: String, _ proj: String) -> MLXArray {
            let t = vec(table)  // [2, D]: shift, scale
            let e = emb.reshaped(1, -1, emb.dim(-1))
            let shift = t[0].reshaped(1, 1, -1) + e, scale = t[1].reshaped(1, 1, -1) + e
            let y = MLXFast.layerNorm(x, weight: nil, bias: nil, eps: eps) * (1 + scale) + shift
            return lin(y.asType(dtype), proj).asType(.float32)
        }
        return (out(vh, vEmbT, "scale_shift_table", "proj_out"), out(ah, aEmbT, "audio_scale_shift_table", "audio_proj_out"))
    }
}
