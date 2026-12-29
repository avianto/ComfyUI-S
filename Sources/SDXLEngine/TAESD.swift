// Tiny AutoEncoder decoder (madebyollin TAESD, as comfy/taesd/taesd.py) for live previews: taesdxl (SDXL, 4 channels),
// taef1 (FLUX.1 latents, here Z-Image, 16 channels) and taef2 (FLUX.2 / MOSS, 128 packed channels -> 32 at twice the size,
// with GroupNorm "pool" in the first three blocks) and taeqi2_1 (Qwen Image 2.1, 64 channels at 1/16 size: wider stages
// 256/128/64 and a 2x2 pixel shuffle to RGBA at the end, ComfyUI DecoderF16). Much closer to the final picture than latent2rgb, at full image size.

import Foundation
import MLX
import MLXNN

/// A small decoder for live previews: latent NHWC [1, h, w, inputChannels] in model space -> uint8 [H, W, 3].
public protocol PreviewDecoder: AnyObject {
    var inputChannels: Int { get }
    func decode(_ latent: MLXArray) -> MLXArray
}

public final class TAESDDecoder: PreviewDecoder {
    public var inputChannels: Int { packedFlux2 ? 128 : latentChannels }
    var w: [String: MLXArray] = [:]
    /// Input channels after unpacking (4, 16 or 32).
    public let latentChannels: Int
    let packedFlux2: Bool
    /// ComfyUI DecoderF16 (taeqi2_1): last conv gives 4 image channels x 2x2, pixel shuffle doubles the size
    let pixelShuffle: Bool

    public init(url: URL) throws {
        let sd: [String: MLXArray] = url.pathExtension.lowercased() == "safetensors" ? try loadArrays(url: url) : try PthReader.load(url)
        for (k, v) in sd {
            let key = k.hasPrefix("taesd_decoder.") ? String(k.dropFirst("taesd_decoder.".count)) : k
            // conv weights [O, I, kh, kw] -> MLX [O, kh, kw, I]; half precision is plenty for a preview
            w[key] = (v.ndim == 4 ? v.transposed(0, 2, 3, 1) : v).asType(.float16)
        }
        guard let first = w["1.weight"], w["19.weight"] != nil else {
            throw SDXLError.unsupported("\(url.lastPathComponent) is not a TAESD decoder.")
        }
        latentChannels = first.dim(3)
        packedFlux2 = latentChannels == 32 && w["3.pool.0.weight"] != nil
        pixelShuffle = w["19.weight"]!.dim(0) == 16
        eval(Array(w.values))
    }

    private func conv(_ x: MLXArray, _ p: String, padding: Int = 1) -> MLXArray {
        let y = conv2d(x, w[p + ".weight"]!, padding: .init(padding))
        if let b = w[p + ".bias"] { return y + b }
        return y
    }

    private func groupNorm(_ x: MLXArray, _ p: String, groups: Int = 4, eps: Float = 1e-5) -> MLXArray {
        let (n, h, wd, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        let g = x.asType(.float32).reshaped(n, h * wd, groups, c / groups)
        let mean = g.mean(axes: [1, 3], keepDims: true)
        let v = ((g - mean) * (g - mean)).mean(axes: [1, 3], keepDims: true)
        let y = ((g - mean) * rsqrt(v + eps)).reshaped(n, h, wd, c).asType(x.dtype)
        return y * w[p + ".weight"]! + w[p + ".bias"]!
    }

    private func block(_ x: MLXArray, _ i: Int) -> MLXArray {
        var x = x
        if w["\(i).pool.0.weight"] != nil {
            var p = conv(x, "\(i).pool.0", padding: 0)
            p = relu(groupNorm(p, "\(i).pool.1"))
            x = x + conv(p, "\(i).pool.3", padding: 0)
        }
        var y = relu(conv(x, "\(i).conv.0"))
        y = relu(conv(y, "\(i).conv.2"))
        y = conv(y, "\(i).conv.4")
        return relu(y + x)
    }

    private func upsample(_ x: MLXArray) -> MLXArray {
        let (n, h, wd, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        return broadcast(x.reshaped(n, h, 1, wd, 1, c), to: [n, h, 2, wd, 2, c]).reshaped(n, h * 2, wd * 2, c)
    }

    /// Latent (NHWC [1, h, w, C] in the model's latent space) -> uint8 [H, W, 3].
    public func decode(_ latent: MLXArray) -> MLXArray {
        compiled(latent[0 ..< 1].asType(.float16))
    }

    /// Compile for faster previews.
    private lazy var compiled: (MLXArray) -> MLXArray = compile { [unowned self] (x: MLXArray) -> MLXArray in self.raw(x) }

    private func raw(_ input: MLXArray) -> MLXArray {
        var x = input
        if packedFlux2 {
            // [1, h, w, 128] -> [1, 2h, 2w, 32] (ComfyUI DecoderFlux2: channel c*4 + dy*2 + dx)
            let (h, wd) = (x.dim(1), x.dim(2))
            x = x.reshaped(1, h, wd, 32, 2, 2).transposed(0, 1, 4, 2, 5, 3).reshaped(1, h * 2, wd * 2, 32)
        }
        x = tanh(x / 3) * 3
        x = relu(conv(x, "1"))
        for i in 3 ... 5 { x = block(x, i) }
        x = conv(upsample(x), "7")
        for i in 8 ... 10 { x = block(x, i) }
        x = conv(upsample(x), "12")
        for i in 13 ... 15 { x = block(x, i) }
        x = conv(upsample(x), "17")
        x = block(x, 18)
        x = conv(x, "19")
        if pixelShuffle {
            // [1, h, w, 16] -> [1, 2h, 2w, 4] (torch PixelShuffle: channel c*4 + dy*2 + dx)
            let (h, wd) = (x.dim(1), x.dim(2))
            x = x.reshaped(1, h, wd, 4, 2, 2).transposed(0, 1, 4, 2, 5, 3).reshaped(1, h * 2, wd * 2, 4)
        }
        // decoder output is 0...1 (comfy maps it to -1...1 and back)
        return (clip(x[0, 0..., 0..., 0 ..< 3].asType(.float32), min: 0, max: 1) * 255).round().asType(.uint8)
    }
}
