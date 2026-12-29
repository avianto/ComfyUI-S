// LTX-2 video VAE decoder (128-channel latents, 32× space, 8× time, patch 4, pixel norm, depth-to-space upsampling)
// following ltx_core_mlx/model/video_vae. Tensors are channels-last [B, F, H, W, C].

import Foundation
import MLX

public final class LTX2VideoDecoder {
    let w: [String: MLXArray]
    let dtype: DType = .bfloat16
    /// (spatial, temporal) factors of the depth-to-space blocks 1, 3, 5, 7
    let upsample: [(Int, Int)] = [(2, 2), (2, 2), (1, 2), (2, 1)]
    let causal = false

    public init(url: URL) throws {
        var out: [String: MLXArray] = [:]
        for (k, v) in try LTX2Checkpoint.arrays(url, component: "vae_decoder") {
            out[k.hasPrefix("vae_decoder_conv.") ? String(k.dropFirst(17)) : k.hasPrefix("vae_decoder.") ? String(k.dropFirst(12)) : k] = v.asType(.bfloat16)
        }
        guard out["conv_in.conv.weight"] != nil else { throw SDXLError.unsupported("Expected an LTX-2 video decoder: \(url.lastPathComponent)") }
        eval(Array(out.values))
        w = out
    }

    func pixelNorm(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: MLXArray.ones([x.dim(-1)], dtype: x.dtype), eps: 1e-8)
    }

    /// 3×3×3 conv; time padded by repeating the first (and, non-causal, last) frame, space with zeros.
    func conv(_ x: MLXArray, _ name: String) -> MLXArray {
        let weight = w[name + ".conv.weight"]!, bias = w[name + ".conv.bias"]!
        let tk = weight.dim(1)
        var x = x
        if tk > 1 {
            if causal {
                x = concatenated([repeated(x[0..., ..<1], count: tk - 1, axis: 1), x], axis: 1)
            } else {
                let p = (tk - 1) / 2
                x = concatenated([repeated(x[0..., ..<1], count: p, axis: 1), x, repeated(x[0..., (x.dim(1) - 1)...], count: p, axis: 1)], axis: 1)
            }
        }
        let ph = weight.dim(2) / 2, pw = weight.dim(3) / 2
        func run(_ x: MLXArray) -> MLXArray {
            let x = ph > 0 || pw > 0 ? MLX.padded(x, widths: [0, 0, .init((ph, ph)), .init((pw, pw)), 0]) : x
            return conv3d(x, weight) + bias
        }
        // conv3d unfolds its input (×kernel volume): at full resolution with ~120 frames that alone is 40+ GB. The same
        // convolution over a few output frames at a time (with the tk - 1 frames of context) gives the identical result.
        let outFrames = x.dim(1) - (tk - 1)
        let frameUnfolded = x.dim(2) * x.dim(3) * x.dim(4) * weight.dim(1) * weight.dim(2) * weight.dim(3) * 2
        let chunk = max(1, Self.chunkBytes / max(frameUnfolded, 1))
        if chunk >= outFrames { return run(x) }
        var parts: [MLXArray] = []
        var s = 0
        while s < outFrames {
            let e = min(outFrames, s + chunk)
            let part = run(x[0..., s ..< e + tk - 1])
            eval(part)
            parts.append(part)
            s = e
        }
        Memory.clearCache()
        return concatenated(parts, axis: 1)
    }

    /// working-set bound per convolution chunk (LTX_VAE_CHUNK_MB, default 2 GB)
    nonisolated(unsafe) public static var chunkBytes = (Int(ProcessInfo.processInfo.environment["LTX_VAE_CHUNK_MB"] ?? "") ?? 2048) << 20

    func res(_ x: MLXArray, _ p: String) -> MLXArray {
        var h = conv(siluF(pixelNorm(x)), p + ".conv1")
        h = conv(siluF(pixelNorm(h)), p + ".conv2")
        return h + x
    }

    static func pixelShuffle(_ x: MLXArray, spatial s: Int, temporal t: Int) -> MLXArray {
        let b = x.dim(0), d = x.dim(1), h = x.dim(2), wd = x.dim(3), c = x.dim(4) / (s * s * t)
        return x.reshaped(b, d, h, wd, c, t, s, s).transposed(0, 1, 5, 2, 6, 3, 7, 4).reshaped(b, d * t, h * s, wd * s, c)
    }

    /// normalized latent [1, 128, F, H, W] -> RGB uint8 frames [F', H·32, W·32, 3]
    public func decode(_ latent: MLXArray) -> MLXArray {
        var x = latent.asType(dtype).transposed(0, 2, 3, 4, 1)
        x = x * w["per_channel_statistics.std"]!.reshaped(1, 1, 1, 1, -1) + w["per_channel_statistics.mean"]!.reshaped(1, 1, 1, 1, -1)
        x = conv(x, "conv_in")
        eval(x)
        var up = 0
        for i in 0 ..< 9 {
            let p = "up_blocks.\(i)"
            if i % 2 == 0 {
                var j = 0
                while w["\(p).res_blocks.\(j).conv1.conv.weight"] != nil { x = res(x, "\(p).res_blocks.\(j)"); eval(x); j += 1 }
            } else {
                x = conv(x, p + ".conv")
                let (s, t) = upsample[up]
                x = Self.pixelShuffle(x, spatial: s, temporal: t)
                if t > 1 { x = x[0..., 1...] }
                up += 1
                eval(x)
                Memory.clearCache()
            }
        }
        x = conv(siluF(pixelNorm(x)), "conv_out")  // [1, F, H, W, 48]
        // unpatchify 4×4: channels (c, ps_w, ps_h) -> pixels
        let b = x.dim(0), f = x.dim(1), h = x.dim(2), wd = x.dim(3)
        x = x.reshaped(b, f, h, wd, 3, 4, 4).transposed(0, 1, 2, 6, 3, 5, 4).reshaped(b, f, h * 4, wd * 4, 3)
        let px = (clip((x[0].asType(.float32) + 1) / 2, min: 0, max: 1) * 255).round().asType(.uint8)
        eval(px)
        return px
    }
}

/// LTX-2 video VAE encoder (causal), for image conditioning and the second stage.
public final class LTX2VideoEncoder {
    let w: [String: MLXArray]
    let dtype: DType = .bfloat16
    let strides: [Int: (Int, Int, Int)] = [1: (1, 2, 2), 3: (2, 1, 1), 5: (2, 2, 2), 7: (2, 2, 2)]
    let outChannels: [Int: Int] = [1: 256, 3: 512, 5: 1024, 7: 1024]

    public init(url: URL) throws {
        var out: [String: MLXArray] = [:]
        for (k, v) in try LTX2Checkpoint.arrays(url, component: "vae_encoder") { out[k.hasPrefix("vae_encoder_conv.") ? String(k.dropFirst(17)) : k.hasPrefix("vae_encoder.") ? String(k.dropFirst(12)) : k] = v.asType(.bfloat16) }
        guard out["conv_in.conv.weight"] != nil else { throw SDXLError.unsupported("Expected an LTX-2 video encoder: \(url.lastPathComponent)") }
        eval(Array(out.values))
        w = out
    }

    var mean: MLXArray { w["per_channel_statistics._mean_of_means"]! }
    var std: MLXArray { w["per_channel_statistics._std_of_means"]! }

    func pixelNorm(_ x: MLXArray) -> MLXArray { MLXFast.rmsNorm(x, weight: MLXArray.ones([x.dim(-1)], dtype: x.dtype), eps: 1e-8) }

    func conv(_ x: MLXArray, _ name: String) -> MLXArray {
        let weight = w[name + ".conv.weight"]!, bias = w[name + ".conv.bias"]!
        let tk = weight.dim(1)
        var x = x
        if tk > 1 { x = concatenated([repeated(x[0..., ..<1], count: tk - 1, axis: 1), x], axis: 1) }
        x = MLX.padded(x, widths: [0, 0, 1, 1, 0])
        return conv3d(x, weight) + bias
    }

    func res(_ x: MLXArray, _ p: String) -> MLXArray {
        var h = conv(siluF(pixelNorm(x)), p + ".conv1")
        h = conv(siluF(pixelNorm(h)), p + ".conv2")
        return h + x
    }

    static func spaceToDepth(_ x: MLXArray, _ s: (Int, Int, Int)) -> MLXArray {
        let b = x.dim(0), d = x.dim(1) / s.0, h = x.dim(2) / s.1, wd = x.dim(3) / s.2, c = x.dim(4)
        return x.reshaped(b, d, s.0, h, s.1, wd, s.2, c).transposed(0, 1, 3, 5, 7, 2, 4, 6).reshaped(b, d, h, wd, c * s.0 * s.1 * s.2)
    }

    func down(_ x0: MLXArray, _ i: Int) -> MLXArray {
        let s = strides[i]!, out = outChannels[i]!
        var x = x0
        if s.0 == 2 { x = concatenated([x[0..., ..<1], x], axis: 1) }
        var xin = Self.spaceToDepth(x, s)
        let group = x.dim(4) * s.0 * s.1 * s.2 / out
        if group > 1 {
            let sh = xin.shape
            xin = xin.reshaped(sh[0], sh[1], sh[2], sh[3], out, group).mean(axis: -1)
        }
        return Self.spaceToDepth(conv(x, "down_blocks.\(i).conv"), s) + xin
    }

    /// RGB [-1, 1] video [1, F, H, W, 3] (F = 8k+1) -> normalized latent [1, 128, F', H/32, W/32]
    public func encode(_ pixels: MLXArray) -> MLXArray {
        var x = pixels.asType(dtype)
        let b = x.dim(0), f = x.dim(1), h = x.dim(2), wd = x.dim(3)
        // patchify 4×4 -> channels (c, pw, ph)
        x = x.reshaped(b, f, h / 4, 4, wd / 4, 4, 3).transposed(0, 1, 2, 4, 6, 5, 3).reshaped(b, f, h / 4, wd / 4, 48)
        x = conv(x, "conv_in")
        for i in 0 ..< 9 {
            if i % 2 == 0 {
                var j = 0
                while w["down_blocks.\(i).res_blocks.\(j).conv1.conv.weight"] != nil { x = res(x, "down_blocks.\(i).res_blocks.\(j)"); j += 1 }
            } else {
                x = down(x, i)
            }
            eval(x)
        }
        x = conv(siluF(pixelNorm(x)), "conv_out")[.ellipsis, ..<128]
        x = (x - mean.reshaped(1, 1, 1, 1, -1)) / std.reshaped(1, 1, 1, 1, -1)
        let z = x.transposed(0, 4, 1, 2, 3)
        eval(z)
        return z
    }
}

/// LTX spatial upsampling on denormalized video latents. Time is unchanged.
public final class LTX2Upsampler {
    public enum Scale: String {
        case x2 = "2×", x1_5 = "1.5×"

        /// Invert ceil(3n/2) for the rational filter. For 3k+1 targets the
        /// smallest sufficient input produces one extra row/column at the end.
        func inputSize(_ target: Int) -> Int {
            switch self {
            case .x2: return target / 2
            case .x1_5: return (2 * target + 1) / 3
            }
        }
    }

    /// Check the projection and filter in the header without loading any weights.
    public static func scale(of url: URL) -> Scale? {
        guard let header = try? BlockStream(url: url),
              let first = header.entries.keys.first(where: { $0 == "initial_conv.weight" || $0.hasSuffix(".initial_conv.weight") }) else { return nil }
        let prefix = String(first.dropLast("initial_conv.weight".count))
        func shape(_ name: String) -> [Int]? { header.shape(prefix + name) }
        guard shape("initial_conv.bias") == [1024], shape("final_conv.bias") == [128],
              shape("post_upsample_res_blocks.3.norm2.weight") == [1024] else { return nil }
        if shape("upsampler.0.weight")?.first == 4096 { return .x2 }
        if shape("upsampler.conv.weight")?.first == 9216, shape("upsampler.blur_down.kernel")?.reduce(1, *) == 25 { return .x1_5 }
        return nil
    }

    let w: [String: MLXArray]
    let scale: Scale

    public init(url: URL, scale: Scale = .x2) throws {
        self.scale = scale
        var out: [String: MLXArray] = [:]
        for (k, v) in try loadArrays(url: url) {
            var key = k
            for p in ["initial_conv", "initial_norm", "res_blocks", "post_upsample_res_blocks", "upsampler", "final_conv"] {
                if let r = k.range(of: "." + p + ".") ?? (k.hasPrefix(p + ".") ? k.range(of: p + ".") : nil) {
                    key = String(k[k.index(r.lowerBound, offsetBy: k[r.lowerBound] == "." ? 1 : 0)...]); break
                }
            }
            var t = v
            // ComfyUI / PyTorch files: conv weights [O, I, (D,) kH, kW] -> MLX channels last [O, (D,) kH, kW, I]
            if key.hasSuffix(".weight"), t.ndim == 5, t.dim(4) == 3, t.dim(1) != 3 { t = t.transposed(0, 2, 3, 4, 1) }
            if key.hasSuffix(".weight"), t.ndim == 4, t.dim(3) == 3, t.dim(1) != 3 { t = t.transposed(0, 2, 3, 1) }
            out[key] = t.asType(.bfloat16)
        }
        // Validate every layer before the first GPU operation. A renamed or
        // incomplete file must fail cleanly rather than trap in a convolution.
        func check(_ name: String, _ shape: [Int]) throws {
            guard out[name + ".weight"]?.shape == shape, out[name + ".bias"]?.shape == [shape[0]] else {
                throw SDXLError.unsupported("Invalid LTX \(scale.rawValue) upsampler layer \(name) in \(url.lastPathComponent).")
            }
        }
        try check("initial_conv", [1024, 3, 3, 3, 128])
        try check("initial_norm", [1024])
        try check("final_conv", [128, 3, 3, 3, 1024])
        for prefix in ["res_blocks", "post_upsample_res_blocks"] {
            for i in 0 ..< 4 {
                for j in 1 ... 2 {
                    try check("\(prefix).\(i).conv\(j)", [1024, 3, 3, 3, 1024])
                    try check("\(prefix).\(i).norm\(j)", [1024])
                }
            }
        }
        switch scale {
        case .x2: try check("upsampler.0", [4096, 3, 3, 1024])
        case .x1_5:
            try check("upsampler.conv", [9216, 3, 3, 1024])
            guard out["upsampler.blur_down.kernel"]?.size == 25 else {
                throw SDXLError.unsupported("Missing LTX 1.5× antialiasing filter in \(url.lastPathComponent).")
            }
        }
        eval(Array(out.values))
        w = out
    }

    func conv3(_ x: MLXArray, _ n: String) -> MLXArray {
        conv3d(MLX.padded(x, widths: [0, 1, 1, 1, 0]), w[n + ".weight"]!) + w[n + ".bias"]!
    }

    func groupNorm(_ x: MLXArray, _ n: String, groups: Int = 32) -> MLXArray {
        let sh = x.shape, c = sh.last!
        let f = x.asType(.float32).reshaped(sh[0], -1, groups, c / groups)
        let mean = f.mean(axes: [1, 3], keepDims: true)
        let v = ((f - mean) * (f - mean)).mean(axes: [1, 3], keepDims: true)
        let y = ((f - mean) * rsqrt(v + 1e-5)).reshaped(sh)
        return (y * w[n + ".weight"]!.asType(.float32) + w[n + ".bias"]!.asType(.float32)).asType(x.dtype)
    }

    func res(_ x: MLXArray, _ p: String) -> MLXArray {
        var h = siluF(groupNorm(conv3(x, p + ".conv1"), p + ".norm1"))
        h = groupNorm(conv3(h, p + ".conv2"), p + ".norm2")
        return siluF(h + x)
    }

    /// [B, 128, F, H, W] -> [B, 128, F, ceil(scale*H), ceil(scale*W)]
    public func callAsFunction(_ latent: MLXArray) -> MLXArray {
        var x = latent.asType(.bfloat16).transposed(0, 2, 3, 4, 1)
        x = siluF(groupNorm(conv3(x, "initial_conv"), "initial_norm"))
        for i in 0 ..< 4 { x = res(x, "res_blocks.\(i)"); eval(x) }
        let b = x.dim(0), d = x.dim(1), h = x.dim(2), wd = x.dim(3), c = x.dim(4)
        let factor = scale == .x2 ? 2 : 3
        let projection = scale == .x2 ? "upsampler.0" : "upsampler.conv"
        let flat = x.reshaped(b * d, h, wd, c)
        var y = conv2d(MLX.padded(flat, widths: [0, 1, 1, 0]), w[projection + ".weight"]!) + w[projection + ".bias"]!
        y = y.reshaped(b * d, h, wd, c, factor, factor).transposed(0, 1, 4, 2, 5, 3)
            .reshaped(b * d, h * factor, wd * factor, c)
        if scale == .x1_5 {
            // Lightricks SpatialRationalResampler: learned 3× shuffle followed
            // by the checkpoint's 5×5 low-pass filter at stride 2 per channel.
            let kernel = broadcast(w["upsampler.blur_down.kernel"]!.reshaped(1, 5, 5, 1), to: [c, 5, 5, 1])
            y = conv2d(y, kernel, stride: 2, padding: 2, groups: c)
        }
        x = y.reshaped(b, d, y.dim(1), y.dim(2), c)
        for i in 0 ..< 4 { x = res(x, "post_upsample_res_blocks.\(i)"); eval(x) }
        x = conv3(x, "final_conv")
        return x.transposed(0, 4, 1, 2, 3)
    }
}
