// ControlNet for the flow families: Z-Image Fun ControlNet Union / Tile (full, lite, 1.0) and Qwen Image 2.1 Fun
// ControlNet Union, following ComfyUI's comfy_extras/nodes_model_patch.py, comfy/ldm/lumina/controlnet.py and
// comfy/ldm/qwen_image21/model.py. Krea 2 control LoRAs (depth, silhouette, …) widen the image projection by the
// latent of the control image.

import Foundation
import MLX

/// ComfyUI common_upscale (torch interpolate without antialiasing; "lanczos" = Pillow) on float images [B, H, W, C].
public enum TorchResize {
    public enum Method: String { case area, bilinear, bicubic, nearest, nearestExact = "nearest-exact", lanczos }

    /// Resampling matrix [out, in]
    static func kernel(_ method: Method, from n: Int, to o: Int) -> MLXArray {
        var m = [Float](repeating: 0, count: n * o)
        let scale = Double(n) / Double(o)
        func at(_ i: Int) -> Int { min(max(i, 0), n - 1) }
        for i in 0 ..< o {
            switch method {
            case .area:
                let a = i * n / o, b = ((i + 1) * n + o - 1) / o
                for j in a ..< b { m[i * n + j] = 1 / Float(b - a) }
            // torch takes the places in single precision
            case .nearest: m[i * n + at(Int(Float(i) * (Float(n) / Float(o))))] = 1
            case .nearestExact: m[i * n + at(Int((Float(i) + 0.5) * (Float(n) / Float(o))))] = 1
            case .bilinear:
                let s = max(0, (Double(i) + 0.5) * scale - 0.5), a = Int(s), t = Float(s - Double(a))
                m[i * n + at(a)] += 1 - t
                m[i * n + at(a + 1)] += t
            case .bicubic:
                let s = (Double(i) + 0.5) * scale - 0.5, f = floor(s), t = s - f, a = -0.75
                func near(_ x: Double) -> Double { ((a + 2) * x - (a + 3)) * x * x + 1 }
                func far(_ x: Double) -> Double { ((a * x - 5 * a) * x + 8 * a) * x - 4 * a }
                for (k, w) in [far(t + 1), near(t), near(1 - t), far(2 - t)].enumerated() { m[i * n + at(Int(f) + k - 1)] += Float(w) }
            case .lanczos:
                let fs = max(scale, 1), support = 3 * fs, c = (Double(i) + 0.5) * scale
                func sinc(_ x: Double) -> Double { x == 0 ? 1 : sin(x * .pi) / (x * .pi) }
                let lo = max(0, Int(c - support + 0.5)), hi = min(n, Int(c + support + 0.5))
                let w = (lo ..< hi).map { j -> Double in
                    let x = (Double(j) + 0.5 - c) / fs
                    return abs(x) < 3 ? sinc(x) * sinc(x / 3) : 0
                }
                let sum = w.reduce(0, +)
                for (j, v) in w.enumerated() { m[i * n + lo + j] = Float(v / sum) }
            }
        }
        return MLXArray(m, [o, n])
    }

    /// `center`: crop to the target's aspect ratio first
    public static func resize(_ image: MLXArray, width: Int, height: Int, _ method: Method, center: Bool) -> MLXArray {
        var x = image.asType(.float32)
        if center {
            let w = x.dim(2), h = x.dim(1), old = Double(w) / Double(h), new = Double(width) / Double(height)
            var cx = 0, cy = 0
            if old > new { cx = Int(((Double(w) - Double(w) * (new / old)) / 2).rounded(.toNearestOrEven)) }
            if old < new { cy = Int(((Double(h) - Double(h) * (old / new)) / 2).rounded(.toNearestOrEven)) }
            x = x[0..., cy ..< h - cy, cx ..< w - cx]
        }
        // Pillow works in 8 bit and rounds after each direction
        func done(_ a: MLXArray) -> MLXArray { method == .lanczos ? clip(floor(a * 255 + 0.5), min: 0, max: 255) / 255 : a }
        if x.dim(2) != width { x = done(matmul(kernel(method, from: x.dim(2), to: width), x)) }
        if x.dim(1) != height { x = done(matmul(kernel(method, from: x.dim(1), to: height), x.transposed(0, 2, 1, 3)).transposed(0, 2, 1, 3)) }
        return x
    }
}

extension SDXLImages {
    /// RGB in 0…1, [B, H, W, 3]
    public var unitFloat: MLXArray { pixels[.ellipsis, ..<3].asType(.float32) / 255 }
}

// MARK: - Control of one sampling run

/// Latents and range of one ControlNet for the current image.
public struct FlowControlRun {
    let net: FlowControlNet
    let condition: MLXArray  // [B, C, h, w]
    let strength: Float
    let sigmas: ClosedRange<Float>
    func active(_ sigma: Float) -> Bool { sigma <= sigmas.upperBound + 1e-6 && sigma >= sigmas.lowerBound - 1e-6 }
    /// the condition of image `i` of the batch
    func one(_ i: Int) -> MLXArray { let k = i % condition.dim(0); return condition[k ..< k + 1] }
}

/// Models whose inputs differ from image to image of a batch
public protocol FlowBatchAware: AnyObject { var batchIndex: Int { get set } }
public protocol FlowControllable: FlowBatchAware { var controlRuns: [FlowControlRun] { get set } }

public protocol FlowControlNet: AnyObject {
    var family: String { get }
    var url: URL { get }
    /// Control, mask and inpaint latents at the sampling size
    func condition(_ c: FlowControl, width: Int, height: Int) throws -> MLXArray
}

/// "Apply Fun ControlNet": the network, its pictures and the VAE. Keeps the encoded pictures for the next run.
public final class FlowControl {
    public let net: FlowControlNet
    let image: SDXLImages?, inpaint: SDXLImages?
    let mask: MLXArray?  // [B, H, W], 1 = paint
    let strength: Float, start: Double, end: Double
    /// [-1, 1] NHWC -> model latents [B, C, h, w]
    private let encoder: (MLXArray) throws -> MLXArray
    private var cached: (size: [Int], condition: MLXArray)?

    public init(net: FlowControlNet, image: SDXLImages?, inpaint: SDXLImages?, mask: MLXArray?, strength: Double, start: Double, end: Double,
                encoder: @escaping (MLXArray) throws -> MLXArray) {
        self.net = net; self.image = image; self.inpaint = inpaint
        self.mask = mask.map { $0.ndim == 2 ? $0.expandedDimensions(axis: 0) : $0 }
        self.strength = Float(strength); self.start = start; self.end = end
        self.encoder = encoder
    }

    /// pixels in 0…1, one picture after the other
    func encode(_ pixels: MLXArray) throws -> MLXArray {
        var out: [MLXArray] = []
        for b in 0 ..< pixels.dim(0) {
            let z = try encoder(pixels[b ..< b + 1] * 2 - 1).asType(.float32)
            eval(z)
            out.append(z)
            Memory.clearCache()
        }
        return concatenated(out, axis: 0)
    }

    func run(width: Int, height: Int, percentToSigma: (Double) -> Float) throws -> FlowControlRun {
        if cached?.size != [width, height] {
            let c = try net.condition(self, width: width, height: height)
            eval(c)
            cached = ([width, height], c)
        }
        let high = percentToSigma(start), low = percentToSigma(end)
        // an empty range (end before start) is never active
        return FlowControlRun(net: net, condition: cached!.condition, strength: low <= high ? strength : 0, sigmas: min(low, high) ... high)
    }
}

/// [B, …] arrays with different batch sizes: the shorter ones repeat their pictures
private func stackChannels(_ parts: [MLXArray]) -> MLXArray {
    let b = parts.map { $0.dim(0) }.max()!
    return concatenated(parts.map { p in p.dim(0) == b ? p : p.take(MLXArray((0 ..< b).map { Int32($0 % p.dim(0)) }), axis: 0) }, axis: 1)
}

/// Adds `y` to the image tokens `range` of x.
private func add(_ y: MLXArray, to x: MLXArray, at start: Int) -> MLXArray {
    let end = start + y.dim(1)
    var parts: [MLXArray] = []
    if start > 0 { parts.append(x[0..., ..<start]) }
    parts.append(x[0..., start ..< end] + y)
    if end < x.dim(1) { parts.append(x[0..., end...]) }
    return parts.count == 1 ? parts[0] : concatenated(parts, axis: 1)
}

private func loadControlWeights(_ url: URL) throws -> [String: StoredWeight] {
    var w = try loadStoredWeights(url, stripPrefixes: ["model.diffusion_model.", "diffusion_model."])
    for (k, v) in w {
        if case .dense(let a) = v, a.ndim == 2, a.dtype != .bfloat16 { let c = a.asType(.bfloat16); eval(c); w[k] = .dense(c) } else { v.evaluate() }
    }
    Memory.clearCache()
    return w
}

public enum FlowControlFile {
    /// Loads a file from models/model_patches.
    public static func load(_ url: URL) throws -> FlowControlNet {
        let h = weightNamesText(url) ?? ""
        if h.contains("control_all_x_embedder.2-1.weight") { return try ZImageControlNet(url: url) }
        if h.contains("control_img_in.weight"), h.contains("control_blocks.0.img_mlp.out.weight") { return try Qwen21ControlNet(url: url) }
        throw SDXLError.unsupported("\(url.lastPathComponent): expected a Fun ControlNet for Z-Image or Qwen Image 2.1.")
    }
}

// MARK: - Z-Image

public final class ZImageControlNet: FlowControlNet {
    public let family = "zimage", url: URL
    let w: [String: StoredWeight]
    let layers: Int
    /// 17 = mask + inpaint latents next to the control latents, 0 = control latents only (version 1)
    let extraChannels: Int
    /// The refiner blocks are control blocks themselves (2.x)
    let refinerControl: Bool
    /// 2.0: trained with the control layers running in the refiner's place
    let layersInRefiner: Bool

    public init(url: URL) throws {
        self.url = url
        var w: [String: StoredWeight] = [:]
        for (k, v) in try loadControlWeights(url) {
            w[k.replacingOccurrences(of: ".attention.to_out.0.", with: ".attention.out.")
                .replacingOccurrences(of: ".attention.norm_", with: ".attention.")
                .replacingOccurrences(of: ".attention.q.weight", with: ".attention.q_norm.weight")
                .replacingOccurrences(of: ".attention.k.weight", with: ".attention.k_norm.weight")] = v
        }
        var n = 0
        while w["control_layers.\(n).after_proj.weight"] != nil { n += 1 }
        guard let embed = w["control_all_x_embedder.2-1.weight"]?.shape, embed[0] == 3840, n > 0, w["control_layers.0.before_proj.weight"] != nil,
              [0, 17].contains(embed[1] / 4 - 16) else {
            throw SDXLError.unsupported("\(url.lastPathComponent): unrecognized Z-Image ControlNet architecture.")
        }
        layers = n
        extraChannels = embed[1] / 4 - 16
        let after = w["control_noise_refiner.0.after_proj.weight"]
        refinerControl = after != nil
        layersInRefiner = n == 15 && after.map { abs($0.dense(.float32)).max().item(Float.self) == 0 } == true
        for p in (0 ..< n).map({ "control_layers.\($0)." }) + ["control_noise_refiner.0.", "control_noise_refiner.1."] {
            for k in ["attention.out", "attention.q_norm", "attention.k_norm", "attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2",
                      "feed_forward.w1", "feed_forward.w2", "feed_forward.w3", "adaLN_modulation.0"] where w[p + k + ".weight"] == nil {
                throw SDXLError.unsupported("\(url.lastPathComponent): missing weight: \(p)\(k)")
            }
        }
        self.w = w
    }

    public func condition(_ c: FlowControl, width: Int, height: Int) throws -> MLXArray {
        func fit(_ i: SDXLImages) -> MLXArray { TorchResize.resize(i.unitFloat, width: width, height: height, .area, center: true) }
        let control = c.image.map(fit)
        if extraChannels == 0 {
            guard let control else { throw SDXLError.unsupported("\(url.lastPathComponent): connect a control image to the image input.") }
            return try c.encode(control)
        }
        let gray = MLXArray.full([1, height, width, 3], values: MLXArray(Float(0.5)))
        guard control != nil || c.inpaint != nil else { throw SDXLError.unsupported("Fun ControlNet: connect image or inpaint_image.") }
        var inpaint = c.inpaint.map(fit) ?? gray
        let z = try c.encode(control ?? gray)
        var keep = MLXArray.zeros([1, 1, z.dim(2), z.dim(3)])
        if let m = c.mask {
            let k = (1 - m.asType(.float32)).expandedDimensions(axis: -1)
            inpaint = (inpaint - 0.5) * round(TorchResize.resize(k, width: width, height: height, .bilinear, center: true)) + 0.5
            keep = TorchResize.resize(k, width: z.dim(3), height: z.dim(2), .nearest, center: true).transposed(0, 3, 1, 2)
        }
        return stackChannels([z, keep, try c.encode(inpaint)])
    }
}

/// One ControlNet during one model call
final class ZImageControlState {
    let net: ZImageControlNet, strength: Float, every: Int
    private let model: ZImageTransformer
    private let rc: MLXArray, rs: MLXArray, adaln: MLXArray, tokens: Int
    private var stream: MLXArray

    init(_ net: ZImageControlNet, condition: MLXArray, strength: Float, model: ZImageTransformer, rc: MLXArray, rs: MLXArray, adaln: MLXArray) {
        let c = condition.dim(1), hp = condition.dim(2) / 2, wp = condition.dim(3) / 2
        self.net = net; self.strength = strength; self.model = model
        tokens = hp * wp
        every = Int((30 / Double(net.layers)).rounded(.toNearestOrEven))
        self.rc = rc[..<tokens]; self.rs = rs[..<tokens]; self.adaln = adaln
        let patches = condition.asType(model.dtype).reshaped(1, c, hp, 2, wp, 2).transposed(0, 2, 4, 3, 5, 1).reshaped(1, tokens, 4 * c)
        stream = net.w.linear(patches, "control_all_x_embedder.2-1", bias: true).asType(.float32)
        if !net.refinerControl {
            for i in 0 ..< 2 { stream = model.block(stream, "control_noise_refiner.\(i).", rc: self.rc, rs: self.rs, adaln: adaln, weights: net.w) }
        }
    }

    private func step(_ p: String, _ x: MLXArray) -> MLXArray {
        if net.w[p + "before_proj.weight"] != nil {
            stream = net.w.linear(stream.asType(model.dtype), p + "before_proj", bias: true).asType(.float32) + x[0..., ..<tokens]
        }
        stream = model.block(stream, p, rc: rc, rs: rs, adaln: adaln, weights: net.w)
        return net.w.linear(stream.asType(model.dtype), p + "after_proj", bias: true).asType(.float32)
    }

    /// after noise refiner block i; `input`: image tokens before the first one
    func refiner(_ i: Int, _ x: MLXArray, input: MLXArray) -> MLXArray {
        guard net.refinerControl else { return x }
        var skip: MLXArray
        if net.layersInRefiner {
            skip = step("control_layers.\(i).", input)
            if i == 1 { for k in 2 ..< net.layers { _ = step("control_layers.\(k).", input) } }
        } else { skip = step("control_noise_refiner.\(i).", input) }
        skip = skip * strength
        return add(skip, to: x, at: 0)
    }

    /// after main block i; `input`: image tokens before the first one, `start`: where they begin in x
    func layer(_ i: Int, _ x: MLXArray, input: MLXArray, start: Int) -> MLXArray {
        guard i % every == 0, i / every < net.layers else { return x }
        return add(step("control_layers.\(i / every).", input) * strength, to: x, at: start)
    }
}

// MARK: - Qwen Image 2.1

public final class Qwen21ControlNet: FlowControlNet {
    public let family = "qwen21", url: URL
    let w: [String: StoredWeight]
    let blocks: Int

    public init(url: URL) throws {
        self.url = url
        w = try loadControlWeights(url)
        var n = 0
        while w["control_blocks.\(n).after_proj.weight"] != nil { n += 1 }
        blocks = n
        guard w["control_img_in.weight"]?.shape == [4096, 129], n > 0, 32 % n == 0, w["control_blocks.0.before_proj.weight"] != nil else {
            throw SDXLError.unsupported("\(url.lastPathComponent): unrecognized Qwen Image 2.1 ControlNet architecture.")
        }
        for i in 0 ..< n {
            let p = "control_blocks.\(i)."
            let mlp = w[p + "img_mlp.gate_up.weight"] != nil ? ["img_mlp.gate_up"] : ["img_mlp.gate_layer", "img_mlp.proj"]
            for k in ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "attn.norm_q", "attn.norm_k", "img_mlp.out"] + mlp where w[p + k + ".weight"] == nil {
                throw SDXLError.unsupported("\(url.lastPathComponent): missing weight: \(p)\(k)")
            }
        }
    }

    public func condition(_ c: FlowControl, width: Int, height: Int) throws -> MLXArray {
        func fit(_ i: SDXLImages) -> MLXArray { TorchResize.resize(i.unitFloat[..<1], width: width, height: height, .bicubic, center: false) }
        let h = height / 16, w = width / 16
        let empty = MLXArray.zeros([1, 64, h, w])
        let control = try c.image.map { try c.encode(fit($0)) } ?? empty
        var paint = MLXArray.ones([1, height, width, 1])
        if let m = c.mask {
            paint = (TorchResize.resize(m[..<1].asType(.float32).expandedDimensions(axis: -1), width: width, height: height, .bilinear, center: false) .>= 0.5).asType(.float32)
        }
        let inpaint = try c.inpaint.map { try c.encode(fit($0) * (1 - paint) + 0.5 * paint) } ?? empty
        let keep = 1 - TorchResize.resize(paint, width: w, height: h, .nearest, center: false).transposed(0, 3, 1, 2)
        return concatenated([control, keep, inpaint], axis: 1)
    }
}

/// What a transformer block of Qwen Image 2.1 needs besides its weights
struct Qwen21BlockInput {
    let rc: MLXArray, rs: MLXArray
    let scale1: MLXArray, gate1: MLXArray, scale2: MLXArray, gate2: MLXArray
    let segments: [(range: Range<Int>, causal: Bool)]
    /// tokens in front of the target image
    let prefix: Int
}

final class Qwen21ControlState {
    private let net: Qwen21ControlNet, strength: Float, every: Int
    private let tokens: MLXArray, input: Qwen21BlockInput
    private var stream: MLXArray?, before: MLXArray?

    init(_ net: Qwen21ControlNet, condition: MLXArray, strength: Float, input: Qwen21BlockInput) {
        self.net = net; self.strength = strength; self.input = input
        every = 32 / net.blocks
        let n = condition.dim(2) * condition.dim(3)
        tokens = net.w.linear(condition.asType(.bfloat16).transposed(0, 2, 3, 1).reshaped(1, n, 129), "control_img_in", bias: true)
    }

    func willRun(_ b: Int, _ x: MLXArray) { if b == 0 { before = x } }

    func didRun(_ b: Int, _ x: MLXArray) -> MLXArray {
        guard b % every == 0, b / every < net.blocks else { return x }
        if b == 0 {
            // the control tokens fill the target's places, text and references stay zero
            let joint = input.prefix == 0 ? tokens : concatenated([MLXArray.zeros([1, input.prefix, 4096], dtype: tokens.dtype), tokens], axis: 1)
            stream = net.w.linear(joint, "control_blocks.0.before_proj", bias: true) + before!
            before = nil
        }
        let p = "control_blocks.\(b / every)."
        let s = block(stream!, p)
        stream = s
        let out = x + net.w.linear(s, p + "after_proj", bias: true) * strength
        eval(out, s)
        return out
    }

    private func block(_ x: MLXArray, _ p: String) -> MLXArray {
        let w = net.w, len = x.dim(1), heads = 32, headDim = 128
        let a = CompiledOps.lnScale(x, input.scale1)
        func split(_ n: String) -> MLXArray { w.linear(a, p + n).reshaped(1, len, heads, headDim) }
        let q = CompiledOps.qwenNormRope(split("attn.to_q"), w.vector(p + "attn.norm_q.weight"), input.rc, input.rs).transposed(0, 2, 1, 3)
        let k = CompiledOps.qwenNormRope(split("attn.to_k"), w.vector(p + "attn.norm_k.weight"), input.rc, input.rs).transposed(0, 2, 1, 3)
        let v = split("attn.to_v").transposed(0, 2, 1, 3)
        let attn = concatenated(input.segments.map { s in
            MLXFast.scaledDotProductAttention(queries: q[0..., 0..., s.range], keys: k[0..., 0..., ..<s.range.upperBound], values: v[0..., 0..., ..<s.range.upperBound],
                                              scale: 1 / Float(headDim).squareRoot(), mask: s.causal ? .causal : .none)
        }, axis: 2)
        let y = CompiledOps.gatedAdd(x, input.gate1, w.linear(attn.transposed(0, 2, 1, 3).reshaped(1, len, -1), p + "attn.to_out.0"))
        let m = CompiledOps.lnScale(y, input.scale2)
        let gate: MLXArray, up: MLXArray
        if w[p + "img_mlp.gate_up.weight"] != nil {
            let g = w.linear(m, p + "img_mlp.gate_up").split(parts: 2, axis: -1)
            (gate, up) = (g[0], g[1])
        } else { (gate, up) = (w.linear(m, p + "img_mlp.gate_layer"), w.linear(m, p + "img_mlp.proj")) }
        return CompiledOps.gatedAdd(y, input.gate2, w.linear(CompiledOps.siluMul(gate, up), p + "img_mlp.out"))
    }
}

// MARK: - Krea 2 control LoRA

/// The widened image projection of a Krea 2 control LoRA; its block adapters are loaded like every LoRA.
public final class Krea2ControlInput {
    private let weight: MLXArray  // [features, 64]: the part for the control latent
    private let latents: MLXArray
    private var tokens: (index: Int, height: Int, width: Int, value: MLXArray)?

    /// A LoRA file whose "first" projection takes image and control latent (128 inputs)
    public static func isControlLoRA(_ url: URL) -> Bool { firstWeight(url) != nil }

    private static func firstWeight(_ url: URL) -> String? {
        guard let h = safetensorsHeader(url), h.contains("first.weight"),
              let obj = try? JSONSerialization.jsonObject(with: Data(h.utf8)) as? [String: Any] else { return nil }
        return obj.keys.first { k in
            guard k == "first.weight" || k.hasSuffix(".first.weight"), let s = (obj[k] as? [String: Any])?["shape"] as? [Int] else { return false }
            return s.count == 2 && s[1] == 128
        }
    }

    /// `latents`: control images in model space [B, 16, h, w]
    public init(lora: URL, latents: MLXArray) throws {
        guard let key = Self.firstWeight(lora), let first = try loadArrays(url: lora)[key] else {
            throw SDXLError.unsupported("\(lora.lastPathComponent) is not a Krea 2 Control LoRA.")
        }
        guard latents.ndim == 4, latents.dim(1) == 16 else { throw SDXLError.unsupported("Krea 2 Control: incompatible latent. Encode it with the Qwen Image VAE.") }
        weight = first[0..., 64...].asType(.bfloat16)
        eval(weight)
        self.latents = latents
    }

    /// What the control image adds to the image tokens [1, h·w, features]
    func tokens(index: Int, height: Int, width: Int) -> MLXArray {
        if let t = tokens, (t.index, t.height, t.width) == (index, height, width) { return t.value }
        let i = index % latents.dim(0)
        var z = latents[i ..< i + 1]
        if z.dim(2) != height || z.dim(3) != width {
            z = TorchResize.resize(z.transposed(0, 2, 3, 1), width: width, height: height, .bilinear, center: false).transposed(0, 3, 1, 2)
        }
        let h = height / 2, w = width / 2
        let t = z.asType(.bfloat16).reshaped(1, 16, h, 2, w, 2).transposed(0, 2, 4, 1, 3, 5).reshaped(1, h * w, 64)
        let v = matmul(t, weight.T).asType(.float32)
        eval(v)
        tokens = (index, height, width, v)
        return v
    }
}
