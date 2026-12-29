// MiniMax H3 Image VAE, decoder: a 24-layer transformer over tiles of 16×16 latents (256×256 pixels) that overlap by at
// least 4 latents and are blended linearly. Follows ComfyUI's comfy/ldm/minimax/vae.py. The weights (about 0.8 GB) are
// read for each decode and dropped afterwards.

import Foundation
import MLX

public final class MiniMaxH3VAE {
    let url: URL

    static let mean: [Float] = [
        0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075, -0.2727581858634949, -1.3675414323806763,
        -0.2553254961967468, -0.26907554268836975, -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
        -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543, -0.30133944749832153, 0.211341992020607,
        -1.1206848621368408, 0.3581933379173279, -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264]
    static let std: [Float] = [
        1.2223774194717407, 1.2767263650894165, 1.68317747116088865, 1.7549455165863037, 1.5636216402053833, 2.194143533706665,
        0.96531379222869875, 1.05698859691619875, 0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
        0.7996809482574463, 0.44988900423049925, 0.7197399735450745, 0.69362932443618775, 2.961095094680786, 2.7694199085235595,
        3.0496184825897215, 2.1088054180145265, 3.276226282119751, 3.1627357006073, 2.28168129920959475, 2.6127843856811525]

    public static func isMiniMaxH3(_ url: URL) -> Bool {
        guard let h = safetensorsHeader(url) else { return false }
        return h.contains("\"decoder.register_tokens\"") && h.contains("\"decoder.x_embedder.weight\"") && h.contains("\"post_quant_conv.weight\"")
            && !h.contains("\"latents_mean\"")
    }

    public init(url: URL) throws {
        guard Self.isMiniMaxH3(url) else { throw SDXLError.unsupported("Expected a MiniMax H3 Image VAE: \(url.lastPathComponent)") }
        self.url = url
    }

    /// Start of each tile along one side, and the tile size.
    static func tiles(_ size: Int) -> (starts: [Int], size: Int) {
        guard size > 16 else { return ([0], size) }
        let count = (size - 4 + 11) / 12, extra = 16 * count - 4 * (count - 1) - size
        var starts = [0]
        for i in 0 ..< count - 1 { starts.append(starts[i] + 12 - extra / (count - 1) - (i < extra % (count - 1) ? 1 : 0)) }
        return (starts, 16)
    }

    private struct Decoder {
        var w: [String: MLXArray] = [:]
        let layers: Int, dim: Int, type: DType

        init(_ s: BlockStream) throws {
            layers = s.count("decoder.transformer_blocks.", probe: "attn.to_qkv.weight")
            dim = s.shape("decoder.x_embedder.weight")![0]
            for name in s.entries.keys where (name.hasPrefix("decoder.") && name != "decoder.mask_token") || name.hasPrefix("post_quant_conv.") {
                w[name] = try s.tensor(name)
            }
            type = w["decoder.x_embedder.weight"]!.dtype
        }

        func linear(_ name: String, _ x: MLXArray) -> MLXArray { matmul(x, w[name + ".weight"]!.T) + w[name + ".bias"]! }

        /// [B, h, w, 24] -> pixels [B, 16h, 16w, 3], not yet scaled back
        func callAsFunction(_ z: MLXArray) -> MLXArray {
            let b = z.dim(0), h = z.dim(1), wd = z.dim(2), c = z.dim(3), n = h * wd
            var x = matmul(z.reshaped(b, n, c), w["post_quant_conv.weight"]!.reshaped(c, c).T) + w["post_quant_conv.bias"]!
            x = linear("decoder.x_embedder", x)
            let registers = w["decoder.register_tokens"]!
            x = concatenated([x, broadcast(registers, to: [b, registers.dim(1), dim]), MLXArray.zeros([b, 1, dim], dtype: type)], axis: 1)
            let total = x.dim(1)
            var a: [Float] = []
            a.reserveCapacity(total * 16)
            for i in 0 ..< total {
                let p: [Double] = i < n ? [(Double(i / wd) + 0.5) * 2 / Double(h) - 1, (Double(i % wd) + 0.5) * 2 / Double(wd) - 1] : [0, 0]
                for v in p { for k in 0 ..< 8 { a.append(Float(2 * Double.pi * v * pow(100, -Double(k) / 8))) } }
            }
            let angles = MLXArray(a, [1, 1, total, 16]), cs = cos(angles).asType(type), sn = sin(angles).asType(type)
            func rotate(_ v: MLXArray) -> MLXArray {
                let p = v[.ellipsis, 0 ..< 16], q = v[.ellipsis, 16 ..< 32]
                return concatenated([p * cs - q * sn, p * sn + q * cs, v[.ellipsis, 32...]], axis: -1)
            }
            let ones = MLXArray.ones([64], dtype: type)
            for i in 0 ..< layers {
                let p = "decoder.transformer_blocks.\(i)."
                let parts = linear(p + "attn.to_qkv", MLXFast.rmsNorm(x, weight: w[p + "norm1.weight"]!, eps: 1e-5))
                    .reshaped(b, total, dim / 64, 192).transposed(0, 2, 1, 3).split(parts: 3, axis: -1)
                let q = rotate(MLXFast.rmsNorm(parts[0], weight: ones, eps: 1e-5)), k = rotate(MLXFast.rmsNorm(parts[1], weight: ones, eps: 1e-5))
                let o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: parts[2], scale: 0.125, mask: .none)
                x = x + linear(p + "attn.to_out", o.transposed(0, 2, 1, 3).reshaped(b, total, dim)) * w[p + "scale1"]!
                let f = linear(p + "ff.w1", MLXFast.rmsNorm(x, weight: w[p + "norm2.weight"]!, eps: 1e-5)).split(parts: 2, axis: -1)
                x = x + linear(p + "ff.w2", siluF(f[0]) * f[1]) * w[p + "scale2"]!
            }
            x = MLXFast.layerNorm(x[0..., ..<n], weight: w["decoder.norm_out.weight"]!, bias: w["decoder.norm_out.bias"]!, eps: 1e-5)
            return linear("decoder.proj_out", x).reshaped(b, h, wd, 3, 16, 16).transposed(0, 1, 4, 2, 5, 3).reshaped(b, h * 16, wd * 16, 3)
        }
    }

    /// Latent [1, 24, H/16, W/16] -> uint8 [1, H, W, 3]. One row of tiles at a time is held as floating point numbers.
    public func decode(_ latent: MLXArray) throws -> SDXLImages {
        let stream = try BlockStream(url: url)
        let decoder = try Decoder(stream)
        defer { Memory.clearCache() }
        let z = (latent[0].asType(.float32).transposed(1, 2, 0) * MLXArray(Self.std) + MLXArray(Self.mean)).asType(decoder.type)
        eval(z)
        let (ys, th) = Self.tiles(z.dim(0)), (xs, tw) = Self.tiles(z.dim(1))
        let height = z.dim(0) * 16, width = z.dim(1) * 16, tileH = th * 16, tileW = tw * 16, rowFloats = width * 3
        let scale: [Float] = [0.229, 0.224, 0.225], offset: [Float] = [0.485, 0.456, 0.406]
        var pixels = Data(count: height * rowFloats)
        var strip = [Float](repeating: 0, count: tileH * rowFloats), carry: [Float] = []  // carry: lower part of the strip above
        var finite = true
        for (i, y) in ys.enumerated() {
            for start in stride(from: 0, to: xs.count, by: 4) {
                let group = Array(xs[start ..< min(start + 4, xs.count)])
                let out = decoder(stacked(group.map { z[y ..< y + th, $0 ..< $0 + tw] }, axis: 0)).asType(.float32)
                let values = out.asArray(Float.self)
                for (g, x) in group.enumerated() {
                    let j = start + g, overlap = j > 0 ? (xs[j - 1] + tw - x) * 16 : 0
                    for r in 0 ..< tileH {
                        var from = ((g * tileH + r) * tileW) * 3, to = r * rowFloats + x * 16 * 3
                        for c in 0 ..< tileW {
                            let alpha = c < overlap ? Float(c) / Float(overlap) : 1
                            for k in 0 ..< 3 {
                                let v = values[from + k]
                                strip[to + k] = alpha < 1 ? strip[to + k] + (v - strip[to + k]) * alpha : v
                            }
                            from += 3; to += 3
                        }
                    }
                }
            }
            if i > 0 {
                let overlap = (ys[i - 1] + th - y) * 16
                for r in 0 ..< overlap {
                    let alpha = Float(r) / Float(overlap)
                    for c in r * rowFloats ..< (r + 1) * rowFloats { strip[c] = carry[c] + (strip[c] - carry[c]) * alpha }
                }
            }
            // rows above the next strip are final
            let done = i + 1 < ys.count ? (ys[i + 1] - y) * 16 : tileH
            pixels.withUnsafeMutableBytes { (p: UnsafeMutableRawBufferPointer) in
                for r in 0 ..< done {
                    let row = (y * 16 + r) * rowFloats
                    for c in 0 ..< rowFloats {
                        let v = strip[r * rowFloats + c] * scale[c % 3] + offset[c % 3]
                        if !v.isFinite { finite = false; p[row + c] = 0; continue }
                        p[row + c] = UInt8((min(max(v, 0), 1) * 255).rounded(.toNearestOrEven))
                    }
                }
            }
            carry = Array(strip[(done * rowFloats)...])
        }
        guard finite else { throw SDXLError.unsupported("MiniMax H3: image contains invalid values (VAE).") }
        return SDXLImages(pixels: MLXArray(pixels, [1, height, width, 3], dtype: .uint8))
    }
}
