// CLIP vision encoders for IP-Adapter (ViT-H/14 and ViT-bigG/14, transformers format), like SDMLX's MLX version.

import Foundation
import MLX
import MLXNN

public struct CLIPVisionOutput {
    /// Projected image embedding [B, D]
    public let embeds: MLXArray
    /// Hidden states before the last layer [B, 257, W]
    public let penultimate: MLXArray
    /// The same for an empty (black) image: what the "Plus" adapters were trained with as "no image"
    public let emptyPenultimate: MLXArray
}

public final class CLIPVision {
    public enum Fit: String, CaseIterable { case cropCenter = "crop center", cropTop = "crop top", pad = "fit pad", stretch }

    public let url: URL
    private let w: [String: MLXArray]
    private let layers: Int, heads = 16, patch: Int
    let imageSize: Int
    public let dType: DType
    private let exactGELU: Bool
    private var empty: MLXArray?

    public init(url: URL, dType: DType = .float16) throws {
        self.url = url
        self.dType = dType
        let name = url.lastPathComponent
        let raw = ["bin", "pt", "pth"].contains(url.pathExtension.lowercased()) ? try PthReader.load(url) : try loadArrays(url: url)
        guard let p = raw["vision_model.embeddings.patch_embedding.weight"], let pos = raw["vision_model.embeddings.position_embedding.weight"],
              raw["visual_projection.weight"] != nil else {
            throw SDXLError.unsupported("\(name) is incompatible. Expected CLIP-ViT-H-14 or CLIP-ViT-bigG-14.")
        }
        patch = p.dim(3)
        imageSize = Int(Double(pos.dim(0) - 1).squareRoot().rounded()) * patch
        layers = raw.keys.filter { $0.hasPrefix("vision_model.encoder.layers.") && $0.hasSuffix(".layer_norm1.weight") }.count
        // OpenAI's ViT-L uses the quick GELU, the LAION models (width 1280 and 1664) the exact one
        exactGELU = pos.dim(1) > 1024
        w = raw.filter { !$0.key.hasSuffix("position_ids") && ($0.key.hasPrefix("vision_model.") || $0.key.hasPrefix("visual_projection.")) }
            .mapValues { $0.asType(dType) }
        eval(Array(w.values))
    }

    private func linear(_ x: MLXArray, _ key: String) -> MLXArray {
        let y = matmul(x, w[key + ".weight"]!.T)
        return w[key + ".bias"].map { y + $0 } ?? y
    }
    private func norm(_ x: MLXArray, _ key: String) -> MLXArray {
        MLXFast.layerNorm(x, weight: w[key + ".weight"]!, bias: w[key + ".bias"]!, eps: 1e-5)
    }

    /// Pixels [B, H, W, 3] normalised, H = W = imageSize
    private func forward(_ pixels: MLXArray) -> (penultimate: MLXArray, embeds: MLXArray) {
        let b = pixels.dim(0), n = imageSize / patch
        let pw = w["vision_model.embeddings.patch_embedding.weight"]!  // [W, 3, p, p]
        let patches = pixels.asType(dType).transposed(0, 3, 1, 2).reshaped(b, 3, n, patch, n, patch).transposed(0, 2, 4, 1, 3, 5).reshaped(b, n * n, -1)
        var x = matmul(patches, pw.reshaped(pw.dim(0), -1).T)
        let cls = broadcast(w["vision_model.embeddings.class_embedding"]!.reshaped(1, 1, -1), to: [b, 1, pw.dim(0)])
        x = concatenated([cls, x], axis: 1) + w["vision_model.embeddings.position_embedding.weight"]!
        x = norm(x, "vision_model.pre_layrnorm")
        var penultimate = x
        for i in 0 ..< layers {
            let p = "vision_model.encoder.layers.\(i)."
            func split(_ y: MLXArray) -> MLXArray { y.reshaped(b, y.dim(1), heads, -1).transposed(0, 2, 1, 3) }
            let y = norm(x, p + "layer_norm1")
            let q = split(linear(y, p + "self_attn.q_proj")), k = split(linear(y, p + "self_attn.k_proj")), v = split(linear(y, p + "self_attn.v_proj"))
            let a = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(q.dim(3)).squareRoot(), mask: .none)
            x = x + linear(a.transposed(0, 2, 1, 3).reshaped(b, x.dim(1), -1), p + "self_attn.out_proj")
            let h = linear(norm(x, p + "layer_norm2"), p + "mlp.fc1")
            x = x + linear(exactGELU ? gelu(h) : h * sigmoid(1.702 * h), p + "mlp.fc2")
            if i == layers - 2 { penultimate = x }
        }
        let embeds = matmul(norm(x[0..., 0], "vision_model.post_layernorm"), w["visual_projection.weight"]!.T)
        eval(penultimate, embeds)
        return (penultimate.asType(.float32), embeds.asType(.float32))
    }

    private func normalised(_ x: MLXArray) -> MLXArray {
        // 8-bit rounding like ComfyUI's clip_preprocess
        let mean = MLXArray([0.48145466, 0.4578275, 0.40821073] as [Float]), std = MLXArray([0.26862954, 0.26130258, 0.27577711] as [Float])
        return (round(clip(x, min: 0, max: 255)) / 255 - mean) / std
    }

    func preprocess(_ image: SDXLImages, fit: Fit) -> MLXArray {
        let x = image.pixels.asType(.float32), h = image.height, wd = image.width, s = imageSize
        if h == s && wd == s { return normalised(x) }
        switch fit {
        case .stretch:
            return normalised(antialiasedBicubic(x, height: s, width: s))
        case .pad:
            let k = Double(s) / Double(max(h, wd))
            let nh = max(1, Int((Double(h) * k).rounded(.toNearestOrEven))), nw = max(1, Int((Double(wd) * k).rounded(.toNearestOrEven)))
            let t = (s - nh) / 2, l = (s - nw) / 2
            return normalised(padded(antialiasedBicubic(x, height: nh, width: nw), widths: [0, [t, s - nh - t], [l, s - nw - l], 0]))
        case .cropCenter, .cropTop:
            let k = Double(s) / Double(min(h, wd))
            let nh = Int((Double(h) * k).rounded(.toNearestOrEven)), nw = Int((Double(wd) * k).rounded(.toNearestOrEven))
            let t = fit == .cropTop ? 0 : (nh - s) / 2, l = (nw - s) / 2
            return normalised(antialiasedBicubic(x, height: nh, width: nw)[0..., t ..< t + s, l ..< l + s])
        }
    }

    public func encode(_ image: SDXLImages, fit: Fit = .cropCenter) -> CLIPVisionOutput {
        if empty == nil { empty = forward(normalised(MLXArray.zeros([1, imageSize, imageSize, 3]))).penultimate }
        let r = forward(preprocess(image, fit: fit))
        Memory.clearCache()
        return CLIPVisionOutput(embeds: r.embeds, penultimate: r.penultimate, emptyPenultimate: empty!)
    }
}

/// torch F.interpolate(mode="bicubic", antialias=True) of [B, H, W, C]: the Pillow filter (a = −0.5) without rounding.
func antialiasedBicubic(_ x: MLXArray, height: Int, width: Int) -> MLXArray {
    var y = x
    if width != x.dim(2) { y = matmul(bicubicKernel(x.dim(2), width), y) }
    if height != x.dim(1) { y = matmul(bicubicKernel(x.dim(1), height), y.transposed(0, 2, 1, 3)).transposed(0, 2, 1, 3) }
    return y
}

/// Resampling matrix [out, in] of Pillow's bicubic filter (a = −0.5, widened when shrinking).
func bicubicKernel(_ n: Int, _ o: Int) -> MLXArray {
    let scale = Double(n) / Double(o), fs = max(scale, 1), support = 2 * fs
    var m = [Float](repeating: 0, count: o * n)
    func cubic(_ v: Double) -> Double {
        let x = abs(v), a = -0.5
        if x < 1 { return ((a + 2) * x - (a + 3)) * x * x + 1 }
        return x < 2 ? (((x - 5) * x + 8) * x - 4) * a : 0
    }
    for i in 0 ..< o {
        let c = (Double(i) + 0.5) * scale
        let lo = max(0, Int(c - support + 0.5)), hi = min(n, Int(c + support + 0.5))
        let w = (lo ..< hi).map { cubic((Double($0) + 0.5 - c) / fs) }, sum = w.reduce(0, +)
        for (j, v) in w.enumerated() { m[i * n + lo + j] = Float(v / sum) }
    }
    return MLXArray(m, [o, n])
}
