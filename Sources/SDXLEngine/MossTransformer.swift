// MOSS Image DiT (OpenMOSS, Apache-2.0) in Swift + MLX, ported from SDMLX's moss_native/model.py.
// Keeps the same precision boundaries as the reference (BF16 weights, FP32 norms/rotary/modulation).

import Foundation
import MLX
import MLXNN

public struct MossConfig {
    public var dim = 3072, ffnDim = 8192, numHeads = 24, numLayers = 42, textDim = 4096
    public var freqDim = 256, latentChannels = 128
    public var ropeBase: Float = 10000
    public var headDim: Int { dim / numHeads }
    public init() {}
}

// MARK: - Small helpers with the reference rounding

private func f32(_ x: MLXArray) -> MLXArray { x.asType(.float32) }

/// Torch-style SiLU: whole activation in FP32, one output rounding.
func mossSiLU(_ x: MLXArray) -> MLXArray { let v = f32(x); return (v / (1 + exp(-v))).asType(x.dtype) }
func mossSigmoid(_ x: MLXArray) -> MLXArray { let v = f32(x); return (1 / (1 + exp(-v))).asType(x.dtype) }

/// SiTU activation of the MOSS feed-forward.
func situ(_ hidden: MLXArray, _ gate: MLXArray) -> MLXArray {
    (4 * tanh(gate / 4) * mossSigmoid(gate)) * (25 * tanh(hidden / 25))
}

final class MossRMSNorm: Module, UnaryLayer {
    var weight: MLXArray
    init(_ dim: Int) { weight = MLXArray.ones([dim]) }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(f32(x), weight: MLXArray.ones([x.dim(-1)], dtype: .float32), eps: 1e-6).asType(x.dtype) * weight
    }
}

/// Linear whose bias stays in the FP32 accumulator (time/modulation projections).
final class TimeLinear: Module, UnaryLayer {
    var weight: MLXArray
    var bias: MLXArray
    /// run-time LoRA (turbo LoRAs also adapt the time embedding and the modulation layers)
    let loraBox = LoRALinear.Box()
    init(_ inDim: Int, _ outDim: Int) {
        weight = MLXArray.zeros([outDim, inDim])
        bias = MLXArray.zeros([outDim])
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var y: MLXArray
        if weight.dtype == .bfloat16 {
            y = addMM(bias.asType(.float32), x, weight.T).asType(x.dtype)
        } else {
            y = matmul(x, weight.T) + bias
        }
        for p in loraBox.pairs { y = y + p.apply(x) }
        return y
    }
}

func modulatedRMSNorm(_ x: MLXArray, _ norm: MossRMSNorm, scale: MLXArray, shift: MLXArray) -> MLXArray {
    let folded = norm.weight * (1 + scale) - 1
    let normalized = MLXFast.rmsNorm(f32(x), weight: MLXArray.ones([x.dim(-1)], dtype: .float32), eps: 1e-6).asType(x.dtype)
    return normalized * (1 + folded) + shift
}

func gatedResidual(_ x: MLXArray, _ y: MLXArray, _ gate: MLXArray) -> MLXArray {
    (f32(x) + f32(y) * f32(gate)).asType(x.dtype)
}

/// Prepare the two rotary factors once for both Q and K across all blocks.
/// The caller rounds positions to the image dtype first, as in the unfused path.
struct MossRotation {
    let sin: MLXArray
    let cos: MLXArray

    init(_ rope: MLXArray) {
        let parts = f32(rope).split(parts: 2, axis: -1)
        sin = concatenated([parts[0], parts[0]], axis: -1).expandedDimensions(axis: -2)
        cos = concatenated([parts[1], parts[1]], axis: -1).expandedDimensions(axis: -2)
    }

    private init(sin: MLXArray, cos: MLXArray) { self.sin = sin; self.cos = cos }

    func slice(_ rows: Range<Int>) -> MossRotation {
        MossRotation(sin: sin[0..., rows], cos: cos[0..., rows])
    }

    func apply(_ x: MLXArray) -> MLXArray {
        let v = f32(x)
        let ab = v.split(parts: 2, axis: -1)
        return (v * cos + concatenated([-ab[1], ab[0]], axis: -1) * sin).asType(x.dtype)
    }
}

/// One sampler invocation. At most two entries per kind for alternating CFG.
/// Positions depend on geometry, not image contents. In mossRotary the text
/// positions only depend on token count and offset, not the canvas size.
final class MossSamplingCache {
    struct Geometry: Equatable {
        let height: Int, width: Int, length: Int, offset: Int
        let references: [[Int]]
        let dtype: DType
    }
    private var positions: [(Geometry, MossRotation)] = []
    private var prompts: [(context: MLXArray, offset: Int, bias: [Float]?, dtype: DType, text: MLXArray)] = []

    func invalidatePrompts() { prompts.removeAll() }

    func rotation(_ key: Geometry, make: () -> MossRotation) -> MossRotation {
        if let hit = positions.first(where: { $0.0 == key }) { return hit.1 }
        let value = make()
        if positions.count == 2 { positions.removeFirst() }
        positions.append((key, value))
        return value
    }

    func text(_ context: MLXArray, offset: Int, bias: [Float]?, dtype: DType, make: () -> MLXArray) -> MLXArray {
        if let hit = prompts.first(where: {
            $0.context === context && $0.offset == offset && $0.bias == bias && $0.dtype == dtype
        }) { return hit.text }
        let value = make()
        if prompts.count == 2 { prompts.removeFirst() }
        prompts.append((context, offset, bias, dtype, value))
        return value
    }
}

let mossReferenceAttention = ProcessInfo.processInfo.environment["MOSS_REFERENCE_ATTENTION"] == "1"

/// Reference attention: BF16 scaled scores and probabilities, query chunks of 256. Inputs [B, H, N, D].
/// `bias`: added to the scores of every key, [1, 1, 1, keys].
func mossAttention(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, bias: MLXArray? = nil) -> MLXArray {
    if let bias {
        return MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(q.dim(-1)).squareRoot(), mask: .array(bias.asType(q.dtype)))
    }
    // Fast path: MLX fused attention (FP32 softmax inside the kernel). The chunked reference below follows
    // the HF implementation bit for bit and is kept for parity checks (MOSS_REFERENCE_ATTENTION=1).
    if !mossReferenceAttention {
        return MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(q.dim(-1)).squareRoot(), mask: .none)
    }
    let scale = MLXArray(Float(1 / sqrt(Double(q.dim(-1))))).asType(q.dtype).item(Float.self)
    let kt = k.swappedAxes(-1, -2)
    let zero = MLXArray(Float(0))
    var outs: [MLXArray] = []
    var start = 0
    let n = q.dim(-2)
    while start < n {
        let end = min(n, start + 256)
        let scores = addMM(zero, q[0..., 0..., start ..< end, 0...], kt, alpha: scale, beta: 0).asType(q.dtype)
        let probs = softmax(f32(scores), axis: -1).asType(v.dtype)
        let o = matmul(probs, v)
        eval(o)
        outs.append(o)
        start = end
    }
    return concatenated(outs, axis: -2)
}

/// Keys and values of one block, [1, heads, tokens, headDim]
typealias MossKV = (k: MLXArray, v: MLXArray)

/// `reference`: additional keys/values to attend to (AnyPaint); `capture` receives this block's own ones.
func mossJointAttention(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, rope: MossRotation, heads: Int,
                        reference: MossKV? = nil, bias: MLXArray? = nil, capture: ((MossKV) -> Void)? = nil) -> MLXArray {
    let b = q.dim(0), n = q.dim(1)
    let shape = [b, n, heads, q.dim(-1) / heads]
    let qr = rope.apply(q.reshaped(shape)).transposed(0, 2, 1, 3).asType(v.dtype)
    let kr = rope.apply(k.reshaped(shape)).transposed(0, 2, 1, 3).asType(v.dtype)
    let vr = v.reshaped(shape).transposed(0, 2, 1, 3)
    capture?((kr, vr))
    if let r = reference {
        return mossAttention(qr, concatenated([kr, r.k], axis: 2), concatenated([vr, r.v], axis: 2), bias: bias).transposed(0, 2, 1, 3).reshaped(b, n, -1)
    }
    return mossAttention(qr, kr, vr, bias: bias).transposed(0, 2, 1, 3).reshaped(b, n, -1)
}

/// Rotary table for an image of h×w tokens followed by `textLength` text tokens, then `references` (rows, columns), each
/// centred one step further on the first axis. `offset` moves image and text on the second axis. [1, tokens, headDim]
func mossRotary(height: Int, width: Int, textLength: Int, headDim: Int, base: Float, offset: Int = 0, references: [(Int, Int)] = []) -> MLXArray {
    let nb = headDim / 8
    let bands = (0 ..< nb).map { 1 / pow(base, Float($0) / Float(nb)) }
    var pos: [Float] = []
    pos.reserveCapacity((height * width + textLength) * 4)
    for y in 0 ..< height {
        for x in 0 ..< width {
            pos += [0, Float(textLength + offset), Float(y) - Float(height - 1) / 2, Float(x) - Float(width - 1) / 2]
        }
    }
    for t in 0 ..< textLength { pos += [0, Float(t + offset), 0, 0] }
    for (i, r) in references.enumerated() {
        for y in 0 ..< r.0 { for x in 0 ..< r.1 { pos += [Float(i + 1), 0, Float(y) - Float(r.0 - 1) / 2, Float(x) - Float(r.1 - 1) / 2] } }
    }
    let n = pos.count / 4
    let phase = MLXArray(pos, [n, 4, 1]) * MLXArray(bands, [1, 1, nb])
    return concatenated([sin(phase), cos(phase)], axis: -2).reshaped(1, n, headDim)
}

/// AnyPaint: the reference tokens lie over the whole target canvas (token centres), one step apart on the first axis.
func mossReferenceRotary(rows: Int, cols: Int, height: Int, width: Int, textLength: Int, headDim: Int, base: Float) -> MLXArray {
    let nb = headDim / 8
    let bands = (0 ..< nb).map { 1 / pow(base, Float($0) / Float(nb)) }
    var pos: [Float] = []
    for y in 0 ..< rows {
        for x in 0 ..< cols {
            pos += [1, Float(textLength),
                    (Float(y) + 0.5) * Float(height) / Float(rows) - 0.5 - Float(height - 1) / 2,
                    (Float(x) + 0.5) * Float(width) / Float(cols) - 0.5 - Float(width - 1) / 2]
        }
    }
    let phase = MLXArray(pos, [rows * cols, 4, 1]) * MLXArray(bands, [1, 1, nb])
    return concatenated([sin(phase), cos(phase)], axis: -2).reshaped(1, rows * cols, headDim)
}

/// Sinusoidal time features (FP64 math on the CPU like the reference), [B, dim] FP32.
func mossTimeFeatures(_ times: [Float], dim: Int) -> MLXArray {
    let half = dim / 2
    var out: [Float] = []
    for t in times {
        let phase = (0 ..< half).map { Double(t) * pow(10000.0, -Double($0) / Double(half)) }
        out += phase.map { Float(cos($0)) } + phase.map { Float(sin($0)) }
    }
    return MLXArray(out, [times.count, dim])
}

// MARK: - Blocks

/// Parameterless slot (the SiLU between the two time projections).
final class MossPlaceholder: Module {}

final class MossTextBlock: Module {
    let heads: Int
    let norm1: MossRMSNorm, norm2: MossRMSNorm
    @ModuleInfo(key: "q_norm") var qNorm: MossRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: MossRMSNorm
    let qkv: Linear, proj: Linear
    @ModuleInfo(key: "ffn_gate") var ffnGate: Linear
    @ModuleInfo(key: "ffn_up") var ffnUp: Linear
    @ModuleInfo(key: "ffn_down") var ffnDown: Linear

    init(_ c: MossConfig) {
        heads = c.numHeads
        norm1 = MossRMSNorm(c.dim); norm2 = MossRMSNorm(c.dim)
        _qNorm.wrappedValue = MossRMSNorm(c.headDim); _kNorm.wrappedValue = MossRMSNorm(c.headDim)
        qkv = LoRALinear(c.dim, 3 * c.dim); proj = LoRALinear(c.dim, c.dim)
        _ffnGate.wrappedValue = LoRALinear(c.dim, c.ffnDim)
        _ffnUp.wrappedValue = LoRALinear(c.dim, c.ffnDim)
        _ffnDown.wrappedValue = LoRALinear(c.ffnDim, c.dim)
    }

    func callAsFunction(_ x: MLXArray, rope: MossRotation, bias: MLXArray? = nil) -> MLXArray {
        let parts = qkv(norm1(x)).split(parts: 3, axis: -1)
        let shape = [x.dim(0), x.dim(1), heads, -1]
        let q = qNorm(parts[0].reshaped(shape)).reshaped(parts[0].shape)
        let k = kNorm(parts[1].reshaped(shape)).reshaped(parts[1].shape)
        let h = x + proj(mossJointAttention(q, k, parts[2], rope: rope, heads: heads, bias: bias))
        let y = norm2(h)
        return h + ffnDown(situ(ffnUp(y), ffnGate(y)))
    }
}

final class MossTextProjection: Module {
    let proj: Linear
    let blocks: [MossTextBlock]
    init(_ c: MossConfig) {
        proj = LoRALinear(c.textDim, c.dim)
        blocks = [MossTextBlock(c), MossTextBlock(c)]
    }
    func callAsFunction(_ x: MLXArray, rope: MossRotation, bias: MLXArray? = nil, observer: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        var h = proj(x.asType(proj.weight.dtype))
        observer?("text.proj", h)
        for (i, b) in blocks.enumerated() {
            h = b(h, rope: rope, bias: bias)
            observer?("text.block.\(i)", h)
        }
        return h
    }
}

final class MossBlock: Module {
    let heads: Int
    let norm1: MossRMSNorm, norm2: MossRMSNorm
    @ModuleInfo(key: "q_norm") var qNorm: MossRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: MossRMSNorm
    let proj: [String: Linear]

    init(_ c: MossConfig) {
        heads = c.numHeads
        norm1 = MossRMSNorm(c.dim); norm2 = MossRMSNorm(c.dim)
        _qNorm.wrappedValue = MossRMSNorm(c.headDim); _kNorm.wrappedValue = MossRMSNorm(c.headDim)
        proj = ["q": LoRALinear(c.dim, c.dim, bias: false), "k": LoRALinear(c.dim, c.dim, bias: false),
                "v": LoRALinear(c.dim, c.dim, bias: false), "o": LoRALinear(c.dim, c.dim, bias: false),
                "ffn_up_gate": LoRALinear(c.dim, 2 * c.ffnDim, bias: false), "ffn_down": LoRALinear(c.ffnDim, c.dim, bias: false)]
    }

    /// `tail`: tokens from `start` on take their own modulation (references at t = 0); `bias`: attention bias per key.
    func callAsFunction(_ x: MLXArray, rope: MossRotation, mod: MLXArray, reference: MossKV? = nil, tail: (start: Int, mod: MLXArray)? = nil,
                        bias: MLXArray? = nil, capture: ((MossKV) -> Void)? = nil) -> MLXArray {
        // [B, 1, dim], with a tail [B, tokens, dim]
        func m(_ i: Int) -> MLXArray {
            let a = mod[0..., i ..< i + 1]
            guard let t = tail else { return a }
            let b = t.mod[0..., i ..< i + 1]
            return concatenated([broadcast(a, to: [a.dim(0), t.start, a.dim(2)]), broadcast(b, to: [b.dim(0), x.dim(1) - t.start, b.dim(2)])], axis: 1)
        }
        let dtype = proj["q"]!.weight.dtype
        var y = modulatedRMSNorm(x, norm1, scale: m(1), shift: m(0)).asType(dtype)
        let shape = [x.dim(0), x.dim(1), heads, -1]
        let qkvMods = [proj["q"]!, proj["k"]!, proj["v"]!]
        let q0: MLXArray, k0: MLXArray, v: MLXArray
        if let o = LoRALinear.int8(y, qkvMods) {
            q0 = o[0]; k0 = o[1]; v = o[2]
        } else if qkvMods.allSatisfy({ ($0 as? LoRALinear)?.loraBox.isEmpty ?? true }), let o = AneLinearCache.runModules(y, qkvMods) {
            q0 = o[0]; k0 = o[1]; v = o[2]
        } else {
            q0 = proj["q"]!(y); k0 = proj["k"]!(y); v = proj["v"]!(y)
        }
        let q = qNorm(q0.reshaped(shape)).reshaped(q0.shape)
        let k = kNorm(k0.reshaped(shape)).reshaped(k0.shape)
        var h = gatedResidual(x, proj["o"]!(mossJointAttention(q, k, v, rope: rope, heads: heads, reference: reference, bias: bias, capture: capture)), m(2))
        y = modulatedRMSNorm(h, norm2, scale: m(4), shift: m(3)).asType(dtype)
        let hg = proj["ffn_up_gate"]!(y).split(parts: 2, axis: -1)
        h = gatedResidual(h, proj["ffn_down"]!(situ(hg[0], hg[1])), m(5))
        return h
    }
}

public final class MossTransformer: Module {
    let config: MossConfig
    private var samplingCache: MossSamplingCache?
    func beginSampling() { samplingCache = MossSamplingCache() }
    func endSampling() { samplingCache = nil }
    func invalidatePromptCache() { samplingCache?.invalidatePrompts() }
    @ModuleInfo(key: "video_embedder") var videoEmbedder: Linear
    @ModuleInfo(key: "text_embedder") var textEmbedder: MossTextProjection
    @ModuleInfo(key: "time_embedding") var timeEmbedding: [Module]
    @ModuleInfo(key: "shared_block_modulation") var sharedBlockModulation: TimeLinear
    let layers: [MossBlock]
    @ModuleInfo(key: "final_norm_video") var finalNorm: MossRMSNorm
    @ModuleInfo(key: "final_linear_video") var finalLinear: Linear
    @ModuleInfo(key: "video_head_modulation") var headModulation: TimeLinear

    public init(_ c: MossConfig = MossConfig()) {
        config = c
        _videoEmbedder.wrappedValue = LoRALinear(c.latentChannels, c.dim)
        _textEmbedder.wrappedValue = MossTextProjection(c)
        _timeEmbedding.wrappedValue = [TimeLinear(c.freqDim, c.dim), MossPlaceholder(), TimeLinear(c.dim, c.dim)]
        _sharedBlockModulation.wrappedValue = TimeLinear(c.dim, 6 * c.dim)
        layers = (0 ..< c.numLayers).map { _ in MossBlock(c) }
        _finalNorm.wrappedValue = MossRMSNorm(c.dim)
        _finalLinear.wrappedValue = LoRALinear(c.dim, c.latentChannels, bias: false)
        _headModulation.wrappedValue = TimeLinear(c.dim, 2 * c.dim)
    }

    /// latent [1, 128, h, w] (packed), timestep t·1000, context [1, T, 4096] -> velocity [1, 128, h, w] FP32
    public func callAsFunction(_ latent: MLXArray, timestep: Float, context: MLXArray, skipLayers: Set<Int> = [],
                               observer: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        self(latent, timestep: timestep, context: context, skipLayers: skipLayers, reference: nil, observer: observer)
    }

    private func embedTime(_ timestep: Float, observer: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        var time = mossTimeFeatures([timestep], dim: config.freqDim)
        let t0 = timeEmbedding[0] as! TimeLinear, t2 = timeEmbedding[2] as! TimeLinear
        time = t0(time.asType(t0.weight.dtype))
        observer?("time.0", time)
        time = mossSiLU(time)
        time = t2(time.asType(t2.weight.dtype))
        observer?("time.2", time)
        return time.asType(.float32)
    }

    /// AnyPaint: keys and values of a clean reference latent [1, 128, h, w] that runs on its own at t = 0.
    func referenceKeysValues(_ latent: MLXArray, height: Int, width: Int, textLength: Int) -> [MossKV] {
        let c = config, rows = latent.dim(2), cols = latent.dim(3)
        let mod = sharedBlockModulation(embedTime(0).asType(sharedBlockModulation.weight.dtype)).reshaped(1, 6, -1)
        let rope = MossRotation(mossReferenceRotary(rows: rows, cols: cols, height: height, width: width, textLength: textLength,
                                       headDim: c.headDim, base: c.ropeBase))
        var x = embed(latent)
        var out: [MossKV] = []
        for layer in layers {
            x = layer(x, rope: rope, mod: mod, capture: { out.append($0) })
            eval(x, out.last!.k, out.last!.v)
        }
        return out
    }

    /// Edit LoRAs: keys and values of all references together; they see only each other, at t = 0.
    func referenceKeysValues(_ latents: [MLXArray]) -> [MossKV] {
        let c = config
        let mod = sharedBlockModulation(embedTime(0).asType(sharedBlockModulation.weight.dtype)).reshaped(1, 6, -1)
        let rope = MossRotation(mossRotary(height: 0, width: 0, textLength: 0, headDim: c.headDim, base: c.ropeBase, references: latents.map { ($0.dim(2), $0.dim(3)) }))
        var x = concatenated(latents.map { embed($0) }, axis: 1)
        var out: [MossKV] = []
        for layer in layers {
            x = layer(x, rope: rope, mod: mod, capture: { out.append($0) })
            eval(x, out.last!.k, out.last!.v)
        }
        return out
    }

    /// The image projection of a control adapter: it replaces the model's own and has more inputs (control latents).
    var controlEmbedder: (weight: MLXArray, bias: MLXArray)?
    /// Channels of the control latents (0 = no control adapter loaded)
    var controlChannels: Int { controlEmbedder.map { $0.weight.dim(1) - config.latentChannels } ?? 0 }

    /// latent [1, 128, h, w] -> image tokens [1, h·w, dim]
    private func embed(_ latent: MLXArray) -> MLXArray {
        let c = config.latentChannels, t = latent.reshaped(1, c, -1).transposed(0, 2, 1)
        guard let e = controlEmbedder else { return videoEmbedder(t.asType(videoEmbedder.weight.dtype)) }
        let x = t.asType(e.weight.dtype)
        var y = matmul(x, e.weight[0..., ..<c].T) + e.bias
        if let l = videoEmbedder as? LoRALinear { for p in l.loraBox.pairs { y = y + p.apply(x) } }
        return y
    }

    /// What control latents [1, channels, h, w] add to the image tokens (the projection is linear)
    func controlTokens(_ latent: MLXArray) -> MLXArray? {
        guard let e = controlEmbedder, latent.dim(1) == controlChannels else { return nil }
        let x = latent.reshaped(1, controlChannels, -1).transposed(0, 2, 1).asType(e.weight.dtype)
        return matmul(x, e.weight[0..., config.latentChannels...].T)
    }

    /// Inputs of the edit and control adapters for one model call
    struct Extras {
        /// moves image and text on the second rotary axis
        var offset = 0
        /// references inside the sequence; they also see the image
        var joint: [MLXArray] = []
        /// the joint references take t = 0 instead of the image's time
        var jointAtZero = true
        /// attention bias per text token
        var textBias: [Float]?
        var control: MLXArray?
    }

    /// Boxes of the regional LoRAs (nil = none)
    private var regions: MossRegions?

    func callAsFunction(_ latent: MLXArray, timestep: Float, context: MLXArray, skipLayers: Set<Int>, reference: [MossKV]?, extras: Extras = Extras(),
                        observer: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        let c = config
        let h = latent.dim(2), w = latent.dim(3)
        regions?.activate(height: h, width: w)
        defer { regions?.active = false }
        let time = embedTime(timestep, observer: observer)
        let mod = sharedBlockModulation(time.asType(sharedBlockModulation.weight.dtype)).reshaped(1, 6, -1)
        let head = headModulation(time.asType(headModulation.weight.dtype)).reshaped(1, 2, -1)
        observer?("modulation", mod)

        var video = embed(latent)
        if let control = extras.control { video = video + control }
        observer?("video", video)
        let textEnd = h * w + context.dim(1)
        let cache = observer == nil ? samplingCache : nil
        let key = MossSamplingCache.Geometry(height: h, width: w, length: context.dim(1), offset: extras.offset,
            references: extras.joint.map { [$0.dim(2), $0.dim(3)] }, dtype: video.dtype)
        func makeRotation() -> MossRotation {
            MossRotation(mossRotary(height: h, width: w, textLength: key.length, headDim: c.headDim, base: c.ropeBase,
                offset: key.offset, references: key.references.map { ($0[0], $0[1]) }).asType(key.dtype))
        }
        let rope = cache?.rotation(key, make: makeRotation) ?? makeRotation()
        let weights = extras.textBias.flatMap { $0.count == key.length ? $0 : nil }
        var bias: MLXArray?
        if let b = weights {
            let after = extras.joint.reduce(0) { $0 + $1.dim(2) * $1.dim(3) } + (reference?.first?.k.dim(2) ?? 0)
            bias = MLXArray([Float](repeating: 0, count: h * w) + b + [Float](repeating: 0, count: after), [1, 1, 1, h * w + b.count + after])
        }
        func project() -> MLXArray {
            let textBias = weights.map { MLXArray($0, [1, 1, 1, $0.count]) }
            return textEmbedder(context, rope: rope.slice((h * w) ..< textEnd), bias: textBias, observer: observer)
        }
        let text = cache?.text(context, offset: key.offset, bias: weights, dtype: key.dtype, make: project) ?? project()
        var x = concatenated([video, text] + extras.joint.map { embed($0) }, axis: 1)
        var tail: (start: Int, mod: MLXArray)?
        if !extras.joint.isEmpty, extras.jointAtZero {
            tail = (textEnd, sharedBlockModulation(embedTime(0).asType(sharedBlockModulation.weight.dtype)).reshaped(1, 6, -1))
        }
        for (j, layer) in layers.enumerated() where !skipLayers.contains(j) {
            if RunCancellation.requested { return latent }
            x = layer(x, rope: rope, mod: mod, reference: reference?[j], tail: tail, bias: bias)
            eval(x)  // bound the lazy graph, like the reference
            observer?("block.\(j)", x)
        }
        x = modulatedRMSNorm(x[0..., ..<(h * w)].asType(finalNorm.weight.dtype), finalNorm,
                             scale: head[0..., 1 ..< 2], shift: head[0..., 0 ..< 1])
        x = finalLinear(x.asType(finalLinear.weight.dtype))
        observer?("final_linear", x)
        return x.transposed(0, 2, 1).reshaped(1, c.latentChannels, h, w).asType(.float32)
    }

    /// Run-time LoRA: module paths as in the checkpoint (layers.N.proj.qkv is split into q/k/v like the weights).
    /// `regional`: adapters that only act inside one box. Returns the applied modules, also per regional adapter.
    func setLoRAs(_ data: [String: [LoRAPair]], regional: [(region: LoRARegion, data: [String: [LoRAPair]])] = [])
        -> (applied: Int, unmatched: Int, regional: [Int]) {
        if samplingCache != nil { beginSampling() }
        var modules: [String: LoRALinear] = [:]
        var timeModules: [String: TimeLinear] = [:]
        for (path, m) in leafModules().flattened() {
            if let t = m as? TimeLinear { t.loraBox.pairs = []; timeModules[path] = t; continue }
            guard let l = m as? LoRALinear else { continue }
            l.loraBox.pairs = []; l.loraBox.regional = []; l.loraBox.regions = nil
            modules[path] = l
        }
        let known = Array(modules.keys) + Array(timeModules.keys) + modules.keys.filter { $0.hasSuffix(".proj.q") }.map { String($0.dropLast(1)) + "qkv" }
        // several files may address the same weights, some as qkv and some as q, k and v
        func assign(_ key: String, _ pairs: [LoRAPair], _ put: (LoRALinear, [LoRAPair]) -> Void) -> Bool {
            if let m = modules[key] { put(m, pairs); return true }
            guard key.hasSuffix(".proj.qkv") else { return false }
            let parts = ["q", "k", "v"].compactMap { modules[String(key.dropLast(3)) + $0] }
            guard parts.count == 3 else { return false }
            for (i, m) in parts.enumerated() { put(m, pairs.map { let n = $0.outDim / 3; return $0.rows(i * n ..< (i + 1) * n) }) }
            return true
        }
        var applied = 0, unmatched = 0
        for (key, pairs) in FlowLoRA.resolveKohya(data, known: known) {
            if let t = timeModules[key] { t.loraBox.pairs += pairs; applied += 1; continue }
            if assign(key, pairs, { $0.loraBox.pairs += $1 }) { applied += 1 } else { unmatched += 1 }
        }
        let r = regional.isEmpty ? nil : MossRegions(regional.map(\.region))
        regions = r
        let perRegion = regional.map { region, data in
            FlowLoRA.resolveKohya(data, known: known).filter { key, pairs in
                // only layers that work on image tokens
                (key.hasPrefix("layers.") || key == "final_linear_video") && assign(key, pairs) { m, p in
                    m.loraBox.regional += p.map { ($0, region.number) }
                    m.loraBox.regions = r
                }
            }.count
        }
        return (applied, unmatched, perRegion)
    }

    /// Loads a MOSS transformer checkpoint (BF16), splitting fused q/k/v.
    public static func load(_ url: URL, config: MossConfig = MossConfig()) throws -> MossTransformer {
        try load(weights: BlockStream.transformerWeights(url), config: config)
    }

    static func load(weights: [String: StoredWeight], config: MossConfig = MossConfig()) throws -> MossTransformer {
        let model = MossTransformer(config)
        var params: [(String, MLXArray)] = []
        // BF16 or ComfyUI INT8 (comfy_quant, ConvRot); INT8 is reconstructed to BF16 for this module-based port
        var int8: [String: StoredWeight] = [:]
        for (key, stored) in weights {
            try RunCancellation.check()
            if key == "rope.bands" { continue }
            // with Int8GPU the block weights stay int8 and the module only gets a placeholder
            if Int8GPU.enabled, key.hasPrefix("layers."), key.hasSuffix(".weight") {
                var w: StoredWeight? = Int8GPU.parts(stored) == nil ? nil : stored
                if w == nil, Int8GPU.convertsDense, case .dense(let d) = stored { w = Int8GPU.quantize(d) }
                if let w {
                    let path = String(key.dropLast(7)), n = w.shape[0]
                    let parts: [(String, StoredWeight)] = path.hasSuffix(".proj.qkv")
                        ? ["q", "k", "v"].enumerated().map { i, s in (String(path.dropLast(3)) + s, w.int8Rows(i * n / 3 ..< (i + 1) * n / 3)!) }
                        : [(path, w)]
                    for (p, s) in parts {
                        s.evaluate()
                        int8[p] = s
                        params.append((p + ".weight", broadcast(MLXArray(Float(0)).asType(.bfloat16), to: s.shape)))
                    }
                    continue
                }
            }
            let v = stored.dense(.bfloat16)
            eval(v)
            if key.hasSuffix(".proj.qkv.weight") && key.hasPrefix("layers.") {
                let parts = v.split(parts: 3, axis: 0)
                for (n, part) in zip(["q", "k", "v"], parts) {
                    params.append((key.replacingOccurrences(of: "qkv.weight", with: n + ".weight"), part))
                }
            } else {
                params.append((key, v))
            }
        }
        try model.update(parameters: ModuleParameters.unflattened(params), verify: .all)
        eval(model)
        for (path, m) in model.leafModules().flattened() { (m as? LoRALinear)?.loraBox.int8 = int8[path] }
        return model
    }
}
