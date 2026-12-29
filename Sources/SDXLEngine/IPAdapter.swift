// IP-Adapter for SDXL (cubiq / h94 files): standard, Plus, Plus Face, FaceID, FaceID PlusV2 and Portrait.
// The image becomes a few extra tokens; every cross attention gets its own keys and values for them (AdapterAttention).

import Foundation
import MLX
import MLXNN

public final class IPAdapter {
    public let url: URL
    public var name: String { url.lastPathComponent }
    private let proj: [String: MLXArray]  // image projection, fp32
    private let layers: [String: MLXArray]  // "<n>.to_k_ip.weight", "<n>.to_q_lora.down.weight" …, fp16

    public let isFaceID: Bool, isFaceIDPlusV2: Bool, isPortrait: Bool, isPortraitUnnorm: Bool, isPlus: Bool
    /// FaceID files carry a LoRA for the UNet
    public let hasLoRA: Bool

    nonisolated(unsafe) private static var last: (key: String, adapter: IPAdapter)?

    /// The file is read once while it stays the same (execution thread only).
    public static func cached(_ url: URL) throws -> IPAdapter {
        let date = (try? FileManager.default.attributesOfItem(atPath: url.path)[.modificationDate]) as? Date
        let key = "\(url.path)|\(date?.timeIntervalSince1970 ?? 0)"
        if let l = last, l.key == key { return l.adapter }
        let a = try IPAdapter(url: url)
        last = (key, a)
        return a
    }
    public static func clearCache() { last = nil }

    public init(url: URL) throws {
        self.url = url
        let file = url.lastPathComponent, lower = file.lowercased()
        let raw = url.pathExtension.lowercased() == "safetensors" ? try loadArrays(url: url) : try PthReader.load(url)
        func part(_ p: String, _ t: DType) -> [String: MLXArray] {
            Dictionary(uniqueKeysWithValues: raw.filter { $0.key.hasPrefix(p) }.map { (String($0.key.dropFirst(p.count)), $0.value.asType(t)) })
        }
        // Portrait files name their resampler "perceiver_resampler.…"
        let pr = part("image_proj.", .float32)
        proj = Dictionary(pr.map { ($0.key.hasPrefix("perceiver_resampler.") ? String($0.key.dropFirst(20)) : $0.key, $0.value) }, uniquingKeysWith: { a, _ in a })
        layers = part("ip_adapter.", .float16)
        guard !proj.isEmpty, let k = layers["1.to_k_ip.weight"] else { throw SDXLError.unsupported("\(file) is not an IP-Adapter.") }
        guard k.dim(1) == 2048, layers["139.to_k_ip.weight"] != nil else {
            throw SDXLError.unsupported("\(file) is not an SDXL IP-Adapter.")
        }
        hasLoRA = layers["0.to_q_lora.down.weight"] != nil
        isPortraitUnnorm = lower.contains("portrait") && lower.contains("unnorm")
        isFaceIDPlusV2 = hasLoRA && proj["proj.0.weight"] != nil && proj["proj_in.weight"] != nil
        let full = proj["proj.3.weight"] != nil
        isPortrait = proj["proj.2.weight"] != nil && !full && !hasLoRA && !isPortraitUnnorm
        isFaceID = hasLoRA || isPortrait || isPortraitUnnorm || lower.contains("faceid")
        isPlus = proj["latents"] != nil && !isPortraitUnnorm && !isFaceID
        if full && !isFaceID { throw SDXLError.unsupported("\(file): Full Face IP-Adapters are unsupported.") }
        eval(Array(proj.values) + Array(layers.values))
    }

    // MARK: Image projection

    private func linear(_ x: MLXArray, _ key: String) -> MLXArray {
        let y = matmul(x, proj[key + ".weight"]!.T)
        return proj[key + ".bias"].map { y + $0 } ?? y
    }
    private func norm(_ x: MLXArray, _ key: String) -> MLXArray {
        let w = proj[key + ".weight"]!
        return MLXFast.layerNorm(x, weight: w, bias: proj[key + ".bias"] ?? MLXArray.zeros(w.shape), eps: 1e-5)
    }

    private func check(_ x: MLXArray, _ key: String, _ what: String) throws {
        guard let w = proj[key + ".weight"] else { throw SDXLError.unsupported("\(name): unknown image projection format.") }
        if x.dim(-1) == w.dim(1) { return }
        let hint = [1024: "CLIP-ViT-H-14", 1280: what == "embeds" ? "CLIP-ViT-bigG-14" : "CLIP-ViT-H-14", 1664: "CLIP-ViT-bigG-14"][w.dim(1)]
        throw SDXLError.unsupported("\(name) is incompatible with this CLIP Vision model" + (hint.map { ". Load \($0)." } ?? " (expected \(w.dim(1)) values, received \(x.dim(-1))).") )
    }

    /// Perceiver resampler: `latents` gather what they need from the image tokens `x`
    private func resample(_ input: MLXArray, latents start: MLXArray, heads: Int) -> MLXArray {
        let x = linear(input, "proj_in")
        var latents = start
        var i = 0
        while proj["layers.\(i).0.to_q.weight"] != nil {
            let p = "layers.\(i)."
            let xn = norm(x, p + "0.norm1"), ln = norm(latents, p + "0.norm2")
            func split(_ y: MLXArray) -> MLXArray { y.reshaped(y.dim(0), y.dim(1), heads, -1).transposed(0, 2, 1, 3) }
            let q = split(linear(ln, p + "0.to_q"))
            let kv = linear(concatenated([xn, ln], axis: 1), p + "0.to_kv").split(axis: -1)
            let a = MLXFast.scaledDotProductAttention(queries: q, keys: split(kv.0), values: split(kv.1), scale: 1 / Float(q.dim(3)).squareRoot(), mask: .none)
            latents = latents + linear(a.transposed(0, 2, 1, 3).flattened(start: -2, end: -1), p + "0.to_out")
            latents = latents + linear(gelu(linear(norm(latents, p + "1.0"), p + "1.1")), p + "1.3")
            i += 1
        }
        return norm(linear(latents, "proj_out"), "norm_out")
    }

    private func plusTokens(_ x: MLXArray) -> MLXArray {
        var latents = proj["latents"]!
        if latents.ndim == 2 { latents = latents.expandedDimensions(axis: 0) }
        return resample(x, latents: broadcast(latents, to: [x.dim(0), latents.dim(1), latents.dim(2)]), heads: 20)
    }

    /// Two linear layers on the face vector, then tokens
    private func faceTokens(_ face: MLXArray) -> MLXArray {
        let y = linear(gelu(linear(face, "proj.0")), "proj.2")
        return norm(y.reshaped(face.dim(0), -1, 2048), "norm")
    }

    /// Tokens for standard and Plus adapters: (image, "no image"), each [B, T, 2048]
    func tokens(_ v: CLIPVisionOutput, negative: CLIPVisionOutput?) throws -> (MLXArray, MLXArray) {
        if isFaceID { throw SDXLError.unsupported("\(name) is a FaceID model. Use Apply IP-Adapter FaceID.") }
        if isPlus {
            try check(v.penultimate, "proj_in", "penultimate")
            let n = negative?.penultimate ?? v.emptyPenultimate
            try check(n, "proj_in", "penultimate")
            return (plusTokens(v.penultimate), plusTokens(n))
        }
        try check(v.embeds, "proj", "embeds")
        let n = negative?.embeds ?? zeros(like: v.embeds)
        try check(n, "proj", "embeds")
        func project(_ x: MLXArray) -> MLXArray { norm(linear(x, "proj").reshaped(x.dim(0), -1, 2048), "norm") }
        return (project(v.embeds), project(n))
    }

    /// Tokens for the FaceID family. `face` [B, 512] (normed, raw for Portrait unnorm); `vision`: CLIP output of the aligned face
    /// crops, needed by PlusV2 (its `detail` is the weight of the picture against the pure face vector).
    func tokens(face: MLXArray, vision: CLIPVisionOutput?, detail: Float) throws -> (MLXArray, MLXArray) {
        let none = zeros(like: face)
        if isPortraitUnnorm {
            try check(face, "proj_in", "face")
            return (plusTokens(face.expandedDimensions(axis: 1)), plusTokens(none.expandedDimensions(axis: 1)))
        }
        try check(face, "proj.0", "face")
        guard isFaceIDPlusV2 else { return (faceTokens(face), faceTokens(none)) }
        guard let vision else { throw SDXLError.unsupported("\(name) also requires a CLIP Vision model (CLIP-ViT-H-14).") }
        try check(vision.penultimate, "proj_in", "penultimate")
        func plus(_ f: MLXArray, _ image: MLXArray) -> MLXArray {
            let t = faceTokens(f)
            return t + detail * resample(broadcast(image, to: [f.dim(0), image.dim(1), image.dim(2)]), latents: t, heads: 2048 / 64)
        }
        return (plus(face, vision.penultimate), plus(none, vision.emptyPenultimate))
    }

    // MARK: Layers

    /// Keys and values of the tokens for cross attention number `m` (0…69: down, up, mid)
    func keyValue(_ m: Int, _ tokens: MLXArray) -> (MLXArray, MLXArray)? {
        guard let k = layers["\(2 * m + 1).to_k_ip.weight"], let v = layers["\(2 * m + 1).to_v_ip.weight"] else { return nil }
        let t = tokens.asType(.float16)
        return (matmul(t, k.T), matmul(t, v.T))
    }

    /// Diffusers names of the 70 transformer blocks in the files' order
    static let blockNames: [String] = {
        var out: [String] = []
        for (d, n) in [(1, 2), (2, 10)] { for a in 0 ..< 2 { for t in 0 ..< n { out.append("down_blocks.\(d).attentions.\(a).transformer_blocks.\(t)") } } }
        for (u, n) in [(0, 10), (1, 2)] { for a in 0 ..< 3 { for t in 0 ..< n { out.append("up_blocks.\(u).attentions.\(a).transformer_blocks.\(t)") } } }
        for t in 0 ..< 10 { out.append("mid_block.attentions.0.transformer_blocks.\(t)") }
        return out
    }()

    /// The LoRA inside a FaceID file, named like a kohya LoRA
    func loraModules() -> [String: LoRAModule] {
        var out: [String: LoRAModule] = [:]
        for (i, block) in Self.blockNames.enumerated() {
            for (o, attn) in ["attn1", "attn2"].enumerated() {
                for (part, target) in [("q", "to_q"), ("k", "to_k"), ("v", "to_v"), ("out", "to_out.0")] {
                    let p = "\(2 * i + o).to_\(part)_lora"
                    guard let down = layers[p + ".down.weight"], let up = layers[p + ".up.weight"] else { continue }
                    var m = LoRAModule()
                    m.down = down
                    m.up = up
                    out[kohyaName("lora_unet_", "\(block).\(attn).\(target)")] = m
                }
            }
        }
        return out
    }
}

/// An IP-Adapter with its image, applied to a model.
public struct IPAdapterPatch {
    public enum Scaling: String, CaseIterable { case vOnly = "V only", kv = "K+V", kvPenalty = "K+V w/ C penalty", kMeanVPenalty = "K+mean(V) w/ C penalty" }
    public static let weightTypes = ["linear", "ease in", "ease out", "ease in-out", "reverse in-out", "style transfer", "composition",
                                     "strong style transfer", "style and composition", "strong style and composition"]

    let adapter: IPAdapter
    let cond: MLXArray, uncond: MLXArray
    public let weight: Double
    public let weightType: String
    public let scaling: Scaling
    /// `strength` is 1 here; the layer weights come from `weight` and `weightType`
    public let timing: AdapterTiming

    public init(_ adapter: IPAdapter, vision: CLIPVisionOutput, negative: CLIPVisionOutput?, weight: Double, weightType: String,
                scaling: Scaling, timing: AdapterTiming) throws {
        let (c, u) = try adapter.tokens(vision, negative: negative)
        self.init(adapter, c, u, weight, weightType, scaling, timing)
    }

    /// FaceID
    public init(_ adapter: IPAdapter, face: MLXArray, vision: CLIPVisionOutput?, detail: Double, weight: Double, weightType: String,
                scaling: Scaling, timing: AdapterTiming) throws {
        let (c, u) = try adapter.tokens(face: face, vision: vision, detail: Float(detail))
        self.init(adapter, c, u, weight, weightType, scaling, timing)
    }

    init(_ a: IPAdapter, _ c: MLXArray, _ u: MLXArray, _ w: Double, _ type: String, _ s: Scaling, _ t: AdapterTiming) {
        eval(c, u)
        adapter = a; cond = c; uncond = u; weight = w; weightType = type; scaling = s; timing = t
    }

    /// Weight of every attention block in running order: 0–3 down, 4 middle, 5–10 up (as in ComfyUI's IPAdapter Plus, where
    /// block 3 carries the composition and block 6 the style); nil = the adapter is off there.
    static func layerWeights(_ type: String, _ w: Double) -> [Double?] {
        (0 ..< 11).map { i in
            let t = Double(i) / 11, half = 5.5
            switch type {
            case "ease in": return w * (0.05 + 0.95 * (1 - t))
            case "ease out": return w * (0.05 + 0.95 * t)
            case "ease in-out": return w * (0.05 + 0.95 * (1 - abs(Double(i) - half) / half))
            case "reverse in-out": return w * (0.05 + 0.95 * (abs(Double(i) - half) / half))
            case "style transfer": return i == 6 ? w : nil
            case "composition": return i == 3 ? w : nil
            case "strong style transfer": return i == 3 ? nil : w
            case "style and composition": return i == 3 || i == 6 ? w : nil
            default: return w  // linear, strong style and composition
            }
        }
    }

    struct Prepared {
        let patch: IPAdapterPatch
        let modules: [Int]
        /// [positive, negative] in one batch of two
        let kv: [(MLXArray, MLXArray)]
        let weights: [Float]
    }

    /// Number of transformer blocks per attention block, in the files' order (down, up, mid), with the block's running number
    private static let blocks: [(index: Int, count: Int)] =
        [(0, 2), (1, 2), (2, 10), (3, 10), (5, 10), (6, 10), (7, 10), (8, 2), (9, 2), (10, 2), (4, 10)]

    /// Keys and values for picture `index` of a batch; with fewer reference images the last one is repeated.
    func prepared(index: Int) -> Prepared {
        let w = Self.layerWeights(weightType, weight)
        func pick(_ t: MLXArray) -> MLXArray { let i = min(index, t.dim(0) - 1); return t[i ..< i + 1] }
        let tokens = concatenated([pick(cond), pick(uncond)], axis: 0)
        var modules: [Int] = [], kv: [(MLXArray, MLXArray)] = []
        var m = 0
        for b in Self.blocks {
            for _ in 0 ..< b.count {
                if let x = w[b.index], abs(x) > 1e-6, let p = adapter.keyValue(m, tokens) { modules.append(m); kv.append(p) }
                m += 1
            }
        }
        eval(kv.flatMap { [$0.0, $0.1] })
        return Prepared(patch: self, modules: modules, kv: kv, weights: w.map { Float($0 ?? 0) })
    }
}
