// LTX-2 audio: VAE decoder (latent [1, 8, T, 16] -> stereo mel [1, 2, T', 64]) and the BigVGAN vocoder with bandwidth
// extension (16 kHz -> 48 kHz), following ltx_core_mlx/model/audio_vae. All in FP32 like the reference.

import Foundation
import MLX

public final class LTX2AudioDecoder {
    let w: [String: MLXArray]

    public init(url: URL) throws {
        var out: [String: MLXArray] = [:]
        for (k, v) in try LTX2Checkpoint.arrays(url, component: "audio_vae") {
            let key = k.hasPrefix("audio_vae.") ? String(k.dropFirst(10)) : k
            if key.hasPrefix("encoder.") { continue }
            out[key] = v.asType(.float32)
        }
        guard out["decoder.conv_in.conv.weight"] != nil else { throw SDXLError.unsupported("Expected an LTX-2 audio VAE: \(url.lastPathComponent)") }
        eval(Array(out.values))
        w = out
    }

    func pixelNorm(_ x: MLXArray) -> MLXArray { MLXFast.rmsNorm(x, weight: MLXArray.ones([x.dim(-1)]), eps: 1e-6) }

    /// causal (along time = height) 2D conv, NHWC
    func conv(_ x: MLXArray, _ name: String) -> MLXArray {
        let weight = w[name + ".conv.weight"]!, bias = w[name + ".conv.bias"]!
        let k = weight.dim(1)
        var x = x
        if k > 1 { x = MLX.padded(x, widths: [0, .init((k - 1, 0)), .init((k / 2, k / 2)), 0]) }
        return conv2d(x, weight) + bias
    }

    func res(_ x: MLXArray, _ p: String) -> MLXArray {
        var h = conv(siluF(pixelNorm(x)), p + ".conv1")
        h = conv(siluF(pixelNorm(h)), p + ".conv2")
        let short = w[p + ".nin_shortcut.conv.weight"] != nil ? conv(x, p + ".nin_shortcut") : x
        return h + short
    }

    /// latent [1, 8, T, 16] (normalized) -> mel [1, 2, T', 64]
    public func decode(_ latent: MLXArray) -> MLXArray {
        let b = latent.dim(0), c1 = latent.dim(1), t = latent.dim(2), c2 = latent.dim(3)
        var flat = latent.asType(.float32).transposed(0, 2, 1, 3).reshaped(b, t, c1 * c2)
        flat = flat * w["per_channel_statistics._std_of_means"]!.reshaped(1, 1, -1) + w["per_channel_statistics._mean_of_means"]!.reshaped(1, 1, -1)
        var x = flat.reshaped(b, t, c1, c2).transposed(0, 1, 3, 2)  // NHWC (T, 16, 8)
        x = conv(x, "decoder.conv_in")
        x = res(x, "decoder.mid.block_1")
        x = res(x, "decoder.mid.block_2")
        for i in stride(from: 2, through: 0, by: -1) {
            let p = "decoder.up.\(i)"
            for j in 0 ..< 3 { x = res(x, "\(p).block.\(j)") }
            if w["\(p).upsample.conv.conv.weight"] != nil {
                x = repeated(repeated(x, count: 2, axis: 1), count: 2, axis: 2)
                x = conv(x, "\(p).upsample.conv")[0..., 1...]
            }
            eval(x)
        }
        x = conv(siluF(pixelNorm(x)), "decoder.conv_out")
        return x.transposed(0, 3, 1, 2)
    }
}

public final class LTX2Vocoder {
    let w: [String: MLXArray]

    public init(url: URL) throws {
        var out: [String: MLXArray] = [:]
        for (k, v) in try LTX2Checkpoint.arrays(url, component: "vocoder") { out[k.hasPrefix("vocoder.") ? String(k.dropFirst(8)) : k] = v.asType(.float32) }
        guard out["conv_pre.weight"] != nil else { throw SDXLError.unsupported("Expected an LTX-2 vocoder: \(url.lastPathComponent)") }
        eval(Array(out.values))
        w = out
    }

    /// x [B, T, C]
    func snake(_ x: MLXArray, _ p: String) -> MLXArray {
        let a = exp(w[p + ".alpha"]!).reshaped(1, 1, -1), b = exp(w[p + ".beta"]!).reshaped(1, 1, -1)
        let s = sin(a * x)
        return x + (1 / (b + 1e-9)) * s * s
    }

    func depthwise(_ x: MLXArray, filter: MLXArray, stride: Int) -> MLXArray {
        let b = x.dim(0), t = x.dim(1), c = x.dim(2)
        let y = conv1d(x.transposed(0, 2, 1).reshaped(b * c, t, 1), filter, stride: stride)
        return y.reshaped(b, c, -1).transposed(0, 2, 1)
    }

    /// anti-aliased activation: 2× upsample (zero stuffing + lowpass), SnakeBeta, lowpass + 2× downsample
    func act(_ x: MLXArray, _ p: String) -> MLXArray {
        let b = x.dim(0), t = x.dim(1), c = x.dim(2)
        let up = w[p + ".upsample.filter"]!, k = up.dim(1)
        var z = stacked([x, MLXArray.zeros(x.shape)], axis: 2).reshaped(b, t * 2, c)
        z = concatenated([repeated(z[0..., ..<1], count: k / 2, axis: 1), z, repeated(z[0..., (z.dim(1) - 1)...], count: k / 2 - 1, axis: 1)], axis: 1)
        z = depthwise(z, filter: up, stride: 1) * 2
        z = snake(z, p + ".act")
        let down = w[p + ".downsample.lowpass.filter"]!, kd = down.dim(1)
        let even = kd % 2 == 0 ? 1 : 0
        z = concatenated([repeated(z[0..., ..<1], count: kd / 2 - even, axis: 1), z, repeated(z[0..., (z.dim(1) - 1)...], count: kd / 2, axis: 1)], axis: 1)
        return depthwise(z, filter: down, stride: 2)
    }

    func conv(_ x: MLXArray, _ name: String, padding: Int, dilation: Int = 1) -> MLXArray {
        var y = conv1d(x, w[name + ".weight"]!, stride: 1, padding: padding, dilation: dilation)
        if let b = w[name + ".bias"] { y = y + b }
        return y
    }

    func amp(_ x: MLXArray, _ p: String, kernel: Int) -> MLXArray {
        var x = x
        for (i, d) in [1, 3, 5].enumerated() {
            let r = x
            x = act(x, "\(p).acts1.\(i)")
            x = conv(x, "\(p).convs1.\(i)", padding: (kernel * d - d) / 2, dilation: d)
            x = act(x, "\(p).acts2.\(i)")
            x = conv(x, "\(p).convs2.\(i)", padding: kernel / 2)
            x = x + r
        }
        return x
    }

    /// BigVGAN: mel features [B, T, 128] -> waveform [B, T·hop, 2]
    func generator(_ mel: MLXArray, prefix p: String, rates: [Int], kernels: [Int], tanhOut: Bool) -> MLXArray {
        var x = conv(mel, p + "conv_pre", padding: 3)
        for (i, (r, k)) in zip(rates, kernels).enumerated() {
            let wt = w["\(p)ups.\(i).weight"]!
            x = convTransposed1d(x, wt, stride: r, padding: (k - r) / 2) + w["\(p)ups.\(i).bias"]!
            var xs: MLXArray?
            for (j, rk) in [3, 7, 11].enumerated() {
                let y = amp(x, "\(p)resblocks.\(i * 3 + j)", kernel: rk)
                xs = xs.map { $0 + y } ?? y
            }
            x = xs! / 3
            eval(x)
        }
        x = act(x, p + "act_post")
        x = conv(x, p + "conv_post", padding: 3)
        return tanhOut ? tanh(x) : x
    }

    static func hannSincKernel(ratio: Int) -> [Float] {
        let rolloff = 0.99, width = Int(ceil(6 / rolloff)), size = 2 * width * ratio + 1
        return (0 ..< size).map { i in
            let t = (Double(i) / Double(ratio) - Double(width)) * rolloff
            let tc = min(max(t, -6), 6)
            let window = pow(cos(tc * .pi / 6 / 2), 2)
            let sinc = t == 0 ? 1 : sin(.pi * t) / (.pi * t)
            return Float(sinc * window * rolloff / Double(ratio))
        }
    }

    /// 3× Hann-windowed sinc resampler of [B, T]
    func resample3(_ x: MLXArray) -> MLXArray {
        let ratio = 3, width = 7, b = x.dim(0), t = x.dim(1)
        let kern = Self.hannSincKernel(ratio: ratio)
        let k = kern.count
        let xp = concatenated([repeated(x[0..., ..<1], count: width, axis: 1), x, repeated(x[0..., (t - 1)...], count: width, axis: 1)], axis: 1)
        let tp = xp.dim(1)
        var up = stacked([xp] + Array(repeating: MLXArray.zeros(xp.shape), count: ratio - 1), axis: 2).reshaped(b, tp * ratio)
        up = up[0..., ..<((tp - 1) * ratio + 1)].expandedDimensions(axis: -1)
        up = MLX.padded(up, widths: [0, .init((k - 1, k - 1)), 0])
        var r = conv1d(up, MLXArray(kern, [1, k, 1])).squeezed(axis: -1) * Float(ratio)
        let padLeft = 2 * width * ratio, padRight = k - ratio
        r = r[0..., padLeft ..< (r.dim(1) - padRight)]
        return r[0..., ..<(t * ratio)]
    }

    /// stereo mel [1, 2, T, 64] -> 48 kHz stereo waveform [2, N] in [-1, 1]
    public func callAsFunction(_ mel: MLXArray) -> MLXArray {
        let b = mel.dim(0), c = mel.dim(1), t = mel.dim(2), m = mel.dim(3)
        let melIn = mel.asType(.float32).transposed(0, 1, 3, 2).reshaped(b, c * m, t).transposed(0, 2, 1)
        var wav16 = generator(melIn, prefix: "", rates: [5, 2, 2, 2, 2, 2], kernels: [11, 4, 4, 4, 4, 4], tanhOut: true).transposed(0, 2, 1)  // [B, 2, T16]
        let len16 = wav16.dim(-1), hop = 80
        if len16 % hop != 0 { wav16 = MLX.padded(wav16, widths: [0, 0, .init((0, hop - len16 % hop))]) }
        // log-mel of each channel (conv STFT, magnitude, mel basis)
        let flat = wav16.reshaped(b * c, -1).expandedDimensions(axis: -1)
        let padded = MLX.padded(flat, widths: [0, .init((512 - hop, 0)), 0])
        let stft = conv1d(padded, w["mel_stft.stft_fn.forward_basis"]!, stride: hop)  // [B·2, T', 514]
        let re = stft[0..., 0..., ..<257], im = stft[0..., 0..., 257...]
        let mag = sqrt(re * re + im * im + 1e-9)
        let bweMel = log(maximum(matmul(mag, w["mel_stft.mel_basis"]!.T), 1e-5))  // [B·2, T', 64]
        let tf = bweMel.dim(1)
        let bweIn = bweMel.reshaped(b, c, tf, m).transposed(0, 1, 3, 2).reshaped(b, c * m, tf).transposed(0, 2, 1)
        let residual = generator(bweIn, prefix: "bwe_generator.", rates: [6, 5, 2, 2, 2], kernels: [12, 11, 4, 4, 4], tanhOut: false).transposed(0, 2, 1)
        let skip = stacked((0 ..< c).map { resample3(wav16[0..., $0]) }, axis: 1)
        let n = min(skip.dim(-1), residual.dim(-1), len16 * 3)
        let out = clip(skip[0..., 0..., ..<n] + residual[0..., 0..., ..<n], min: -1, max: 1)
        eval(out)
        return out[0]
    }
}
