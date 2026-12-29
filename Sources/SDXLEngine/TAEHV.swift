// Tiny AutoEncoder for video latents (madebyollin TAEHV, as comfy/taesd/taehv.py), decoder only, for live previews of
// Wan 2.1 latents (Krea 2, 16 channels, 8x spatial, 4x temporal) and LTX 2.3/2.5 (128 channels, 32x, 8x).
// The first latent expands to four frames for Wan or eight for LTX. Only the last survives startup trimming.
// Runs "parallel" like ComfyUI's apply_model_with_memblocks: a MemBlock sees the previous frame's input (zeros for the first).

import Foundation
import MLX
import MLXNN

public final class TAEHVDecoder: PreviewDecoder {
    var w: [String: MLXArray] = [:]
    public let latentChannels: Int
    public var inputChannels: Int { latentChannels }

    public init(url: URL, ltx: Bool = false) throws {
        let sd: [String: MLXArray] = url.pathExtension.lowercased() == "safetensors" ? try loadArrays(url: url) : try PthReader.load(url)
        for (k, v) in sd where k.hasPrefix("decoder.") {
            w[String(k.dropFirst("decoder.".count))] = (v.ndim == 4 ? v.transposed(0, 2, 3, 1) : v).asType(.float16)
        }
        if ltx {
            latentChannels = 128
            // Validate before the first MLX operation, including user-supplied decoder files.
            // Wide uses different blocks and is not interchangeable with the standard weights.
            func check(_ key: String, _ out: Int, _ input: Int, _ kernel: Int = 3, bias: Bool = true) throws {
                guard w[key + ".weight"]?.shape == [out, kernel, kernel, input],
                      w[key + ".bias"]?.shape == (bias ? [out] : nil) else {
                    throw SDXLError.unsupported("Invalid TAELTX2.3 decoder (\(key)).")
                }
            }
            try check("1", 256, 128)
            for (base, c, next) in [(3, 256, 128), (9, 128, 64), (15, 64, 64)] {
                for i in base...(base + 2) {
                    try check("\(i).conv.0", c, 2 * c)
                    try check("\(i).conv.2", c, c)
                    try check("\(i).conv.4", c, c)
                }
                try check("\(base + 4).conv", 2 * c, c, 1, bias: false)
                try check("\(base + 5)", next, c, bias: false)
            }
            try check("22", 48, 64)
        } else {
            guard let first = w["1.weight"], let last = w["22.weight"], last.dim(0) == 3 else {
                throw SDXLError.unsupported("\(url.lastPathComponent) is not a TAEHV decoder for Wan 2.1.")
            }
            latentChannels = first.dim(3)
        }
        eval(Array(w.values))
    }

    private func conv(_ x: MLXArray, _ p: String, padding: Int = 1) -> MLXArray {
        let y = conv2d(x, w[p + ".weight"]!, padding: .init(padding))
        if let b = w[p + ".bias"] { return y + b }
        return y
    }

    /// x: [T, h, w, C] frames in time order
    private func memBlock(_ x: MLXArray, _ i: Int) -> MLXArray {
        let t = x.dim(0)
        let past = t == 1 ? zeros(like: x) : concatenated([zeros(like: x[0 ..< 1]), x[0 ..< (t - 1)]], axis: 0)
        var y = relu(conv(concatenated([x, past], axis: 3), "\(i).conv.0"))
        y = relu(conv(y, "\(i).conv.2"))
        y = conv(y, "\(i).conv.4")
        return relu(y + x)
    }

    private func upsample(_ x: MLXArray) -> MLXArray {
        let (n, h, wd, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        return broadcast(x.reshaped(n, h, 1, wd, 1, c), to: [n, h, 2, wd, 2, c]).reshaped(n, h * 2, wd * 2, c)
    }

    /// TGrow: 1x1 conv to stride*C channels, each frame becomes `stride` frames (channel chunk k = frame k)
    private func tGrow(_ x: MLXArray, _ i: Int) -> MLXArray {
        let y = conv2d(x, w["\(i).conv.weight"]!)
        let (t, h, wd, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        let s = y.dim(3) / c
        return y.reshaped(t, h, wd, s, c).transposed(0, 3, 1, 2, 4).reshaped(t * s, h, wd, c)
    }

    /// One latent frame [1, h, w, C] -> uint8 RGB [H, W, 3].
    public func decode(_ latent: MLXArray) -> MLXArray {
        decodeFrames(latent[0 ..< 1])[0]
    }

    /// [T,h,w,C] -> [T,H,W,3]. One RGB frame per latent, with temporal context.
    public func decodeFrames(_ latent: MLXArray) -> MLXArray {
        compiled(latent.asType(.float16))
    }

    private lazy var compiled: (MLXArray) -> MLXArray = compile { [unowned self] (x: MLXArray) -> MLXArray in self.raw(x) }

    private func raw(_ input: MLXArray) -> MLXArray {
        var x = tanh(input / 3) * 3
        x = relu(conv(x, "1"))
        for i in 3 ... 5 { x = memBlock(x, i) }
        x = conv(tGrow(upsample(x), 7), "8")
        for i in 9 ... 11 { x = memBlock(x, i) }
        x = conv(tGrow(upsample(x), 13), "14")
        for i in 15 ... 17 { x = memBlock(x, i) }
        // No more temporal blocks. Keep the final frame in each group (LTX frames
        // 0, 8, 16, ... after trimming the seven startup frames) before upscaling.
        let t = input.dim(0)
        x = x.reshaped(t, -1, x.dim(1), x.dim(2), x.dim(3))[0..., -1]
        x = tGrow(upsample(x), 19).reshaped(t, -1, x.dim(1) * 2, x.dim(2) * 2, x.dim(3))[0..., -1]
        x = relu(conv(x, "20"))
        x = conv(x, "22")
        if latentChannels == 128 {
            let h = x.dim(1), w = x.dim(2)
            x = x.reshaped(t, h, w, 3, 4, 4).transposed(0, 1, 4, 2, 5, 3).reshaped(t, h * 4, w * 4, 3)
        }
        return (clip(x.asType(.float32), min: 0, max: 1) * 255).round().asType(.uint8)
    }
}
