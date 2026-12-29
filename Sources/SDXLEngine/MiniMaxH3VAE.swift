// MiniMax H3 Image VAE, decoder: a 24-layer transformer over tiles of 16×16 latents (256×256 pixels) that overlap by at
// least 4 latents and are blended linearly. Follows ComfyUI's comfy/ldm/minimax/vae.py. The weights (about 0.8 GB) are
// read for each decode and dropped afterwards. The convolutional encoder, for reference pictures, is at the end.

import Foundation
import MLX
import MLXRandom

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

// MARK: - Encoder, for reference pictures

extension MiniMaxH3VAE {
    /// The convolutional H3 encoder (ComfyUI EncoderFCN3D + quant_conv) for a single frame. With one frame each causal 3D
    /// convolution sees zeros before the frame, so only its last temporal tap counts (ComfyUI "causal_zero") and it runs
    /// as a 2D convolution. Spatial padding is reflect. Computed in FP32.
    private struct Encoder {
        let w: [String: MLXArray]
        let levels: Int, blocks: Int

        init(_ s: BlockStream) throws {
            var w: [String: MLXArray] = [:]
            for name in s.entries.keys where name.hasPrefix("encoder.") || name.hasPrefix("quant_conv.") {
                var t = try s.tensor(name).asType(.float32)
                if t.ndim == 5 { t = t[0..., 0..., t.dim(2) - 1].transposed(0, 2, 3, 1) }  // [out, in, T, kh, kw] -> [out, kh, kw, in]
                w[name] = t
            }
            guard w["encoder.conv_in.weight"] != nil, w["quant_conv.weight"] != nil else {
                throw SDXLError.unsupported("This MiniMax H3 Image VAE has no encoder, which reference pictures need.")
            }
            var levels = 0, blocks = 0
            while w["encoder.down.\(levels).block.0.conv1.weight"] != nil { levels += 1 }
            while w["encoder.down.0.block.\(blocks).conv1.weight"] != nil { blocks += 1 }
            self.w = w
            self.levels = levels
            self.blocks = blocks
        }

        func conv(_ name: String, _ x: MLXArray, pad: Int = 1) -> MLXArray {
            conv2d(MiniMaxH3VAE.reflectPad(x, top: pad, bottom: pad, left: pad, right: pad), w[name + ".weight"]!) + w[name + ".bias"]!
        }

        /// GroupNorm(32, eps 1e-6) then SiLU, the pre-norm of each convolution
        func normSiLU(_ name: String, _ x: MLXArray) -> MLXArray {
            let b = x.dim(0), h = x.dim(1), wd = x.dim(2), c = x.dim(3)
            let g = x.reshaped(b, h, wd, 32, c / 32)
            let normed = (g - g.mean(axes: [1, 2, 4], keepDims: true)) * rsqrt(g.variance(axes: [1, 2, 4], keepDims: true) + 1e-6)
            return siluF(normed.reshaped(b, h, wd, c) * w[name + ".weight"]! + w[name + ".bias"]!)
        }

        /// Normalized pixels [1, H, W, 3] -> moments [1, H/16, W/16, 48] (mean, then log variance)
        func callAsFunction(_ x: MLXArray) -> MLXArray {
            var h = conv("encoder.conv_in", x)
            for level in 0 ..< levels {
                for block in 0 ..< blocks {
                    let p = "encoder.down.\(level).block.\(block)."
                    let shortcut = w[p + "nin_shortcut.weight"] != nil ? conv(p + "nin_shortcut", h, pad: 0) : h
                    let inner = conv(p + "conv1", normSiLU(p + "norm1", h))
                    h = conv(p + "conv2", normSiLU(p + "norm2", inner)) + shortcut
                }
                let down = "encoder.down.\(level).downsample.conv"
                if let weight = w[down + ".weight"] {
                    // stride 2 after padding only the bottom and right edge (ComfyUI Downsample3D)
                    h = conv2d(MiniMaxH3VAE.reflectPad(h, top: 0, bottom: 1, left: 0, right: 1), weight, stride: .init(2)) + w[down + ".bias"]!
                }
            }
            h = conv("encoder.conv_out", normSiLU("encoder.norm_out", h))
            return conv("quant_conv", h, pad: 0)
        }
    }

    /// Reflect padding of [B, H, W, C] (PyTorch mode "reflect": the edge row is not repeated).
    static func reflectPad(_ x: MLXArray, top: Int, bottom: Int, left: Int, right: Int) -> MLXArray {
        func indices(_ n: Int, _ before: Int, _ after: Int) -> MLXArray {
            MLXArray((-before ..< n + after).map { Int32($0 < 0 ? -$0 : ($0 >= n ? 2 * (n - 1) - $0 : $0)) })
        }
        var y = x
        if top + bottom > 0 { y = y.take(indices(y.dim(1), top, bottom), axis: 1) }
        if left + right > 0 { y = y.take(indices(y.dim(2), left, right), axis: 2) }
        return y
    }

    /// Pixels [H, W, 3] in [0, 1] -> posterior mean and log variance [1, 24, H/16, W/16]. Like ComfyUI's tiled_encode:
    /// tiles of 256 pixels that overlap by at least 64 pixels, blended linearly in latent space, each tile blended with
    /// the unblended tiles above and to the left.
    public func encodeMoments(_ image: MLXArray) throws -> (mean: MLXArray, logvar: MLXArray) {
        let height = image.dim(0), width = image.dim(1)
        guard height % 16 == 0, width % 16 == 0 else {
            throw SDXLError.unsupported("MiniMax H3: picture sides must be multiples of 16 for the VAE (\(width)×\(height)).")
        }
        let encoder = try Encoder(try BlockStream(url: url))
        defer { Memory.clearCache() }
        let pixels = ((image.asType(.float32) - MLXArray([0.485, 0.456, 0.406] as [Float])) / MLXArray([0.229, 0.224, 0.225] as [Float]))
            .expandedDimensions(axis: 0)
        let (ys, th) = Self.tiles(height / 16), (xs, tw) = Self.tiles(width / 16)
        let tiles: [[MLXArray]] = ys.map { y in
            xs.map { x in
                let moments = encoder(pixels[0..., y * 16 ..< (y + th) * 16, x * 16 ..< (x + tw) * 16])
                eval(moments)
                return moments
            }
        }
        func blend(_ a: MLXArray, _ b: MLXArray, _ extent: Int, axis: Int) -> MLXArray {
            let e = min(a.dim(axis), b.dim(axis), extent)
            guard e > 0 else { return b }
            var shape = [1, 1, 1, 1]
            shape[axis] = e
            let weight = (MLXArray(0 ..< e).asType(.float32) / Float(e)).reshaped(shape)
            let tail = a.split(indices: [a.dim(axis) - e], axis: axis)[1], head = b.split(indices: [e], axis: axis)
            return concatenated([tail * (1 - weight) + head[0] * weight, head[1]], axis: axis)
        }
        var rows: [MLXArray] = []
        for i in ys.indices {
            var row: [MLXArray] = []
            for j in xs.indices {
                var tile = tiles[i][j]
                if i > 0 { tile = blend(tiles[i - 1][j], tile, ys[i - 1] + th - ys[i], axis: 1) }
                if j > 0 { tile = blend(tiles[i][j - 1], tile, xs[j - 1] + tw - xs[j], axis: 2) }
                if i + 1 < ys.count { tile = tile[0..., ..<(ys[i + 1] - ys[i])] }
                if j + 1 < xs.count { tile = tile[0..., 0..., ..<(xs[j + 1] - xs[j])] }
                row.append(tile)
            }
            rows.append(concatenated(row, axis: 2))
        }
        let moments = concatenated(rows, axis: 1).transposed(0, 3, 1, 2)
        eval(moments)
        return (moments[0..., ..<24], moments[0..., 24...])
    }

    /// Normalized latent [1, 24, H/16, W/16] of a reference picture: a posterior sample with noise from a fixed seed,
    /// like ComfyUI (whose PyTorch generator gives other values), or the posterior mean with `sample: false`.
    public func encode(_ image: MLXArray, sample: Bool = true) throws -> MLXArray {
        let (mean, logvar) = try encodeMoments(image)
        var z = mean
        if sample { z = mean + exp(0.5 * clip(logvar, min: -30, max: 20)) * MLXRandom.normal(mean.shape, key: MLXRandom.key(42)) }
        return (z - MLXArray(Self.mean).reshaped(1, 24, 1, 1)) / MLXArray(Self.std).reshaped(1, 24, 1, 1)
    }
}
