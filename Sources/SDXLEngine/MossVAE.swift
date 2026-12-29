// FLUX.2 small VAE decoder as used by MOSS Image (packed 128-channel latents, batch-norm statistics).

import Foundation
import MLX
import MLXNN

public final class Flux2SmallVAE {
    let vae: Autoencoder
    let encoderVAE: Autoencoder?
    let mean: MLXArray, variance: MLXArray

    /// [-1, 1] NHWC image -> packed latent [1, 128, h, w] (2×2 patchify + batch-norm statistics).
    public func encode(_ px: MLXArray) throws -> MLXArray {
        guard let encoderVAE else { throw SDXLError.unsupported("This VAE has no encoder.") }
        let (m, _) = encoderVAE.encode(px)  // [1, 2h, 2w, 32]
        let b = m.dim(0), h = m.dim(1) / 2, w = m.dim(2) / 2
        var z = m.transposed(0, 3, 1, 2).reshaped(b, 32, h, 2, w, 2).transposed(0, 1, 3, 5, 2, 4).reshaped(b, 128, h, w)
        z = (z - mean.reshaped(1, 128, 1, 1)) / sqrt(variance.reshaped(1, 128, 1, 1) + 1e-4)
        return z
    }

    public init(url: URL) throws {
        var arrays = try loadArrays(url: url)
        // FLUX.2 LDM files keep the (post-)quant convs inside encoder/decoder
        for (inner, outer) in [("decoder.post_quant_conv", "post_quant_conv"), ("encoder.quant_conv", "quant_conv")] {
            for suffix in [".weight", ".bias"] where arrays[inner + suffix] != nil && arrays[outer + suffix] == nil {
                arrays[outer + suffix] = arrays.removeValue(forKey: inner + suffix)
            }
        }
        let width = arrays["decoder.conv_in.weight"]!.dim(0) / 4  // 96 (small) or 128 (full)
        let json = """
        {"in_channels":3,"out_channels":3,"latent_channels":32,"block_out_channels":[\(width),\(2 * width),\(4 * width),\(4 * width)],
         "layers_per_block":2,"norm_num_groups":32,"scaling_factor":1.0}
        """
        let config = try JSONDecoder().decode(AutoencoderConfiguration.self, from: Data(json.utf8))
        vae = Autoencoder(configuration: config)
        // Decoder only: the encoder of this checkpoint has other widths
        // diffusers names (MOSS small VAE) or original LDM names (FLUX.2 VAE)
        func ldm(_ k: String) -> String {
            let parts = k.split(separator: ".")
            guard parts.count > 1, ["up", "down", "mid", "norm_out"].contains(String(parts[1])) else { return k }
            return diffusersVAEKey(k) ?? k
        }
        var weights = arrays.filter { $0.key.hasPrefix("decoder.") || $0.key.hasPrefix("post_quant_conv") }
            .flatMap { vaeRemap(key: ldm($0.key), value: $0.value.asType(Self.decodeDType)) }
        if arrays["post_quant_conv.weight"] == nil {
            weights.append(("post_quant_proj.weight", MLXArray.eye(32)))
            weights.append(("post_quant_proj.bias", MLXArray.zeros([32])))
        }
        try vae.update(parameters: ModuleParameters.unflattened(weights), verify: .none)
        // The encoder has full widths (128...); load it as its own autoencoder
        if let ew = arrays["encoder.conv_in.weight"]?.dim(0) {
            let ejson = """
            {"in_channels":3,"out_channels":3,"latent_channels":32,"block_out_channels":[\(ew),\(2 * ew),\(4 * ew),\(4 * ew)],
             "layers_per_block":2,"norm_num_groups":32,"scaling_factor":1.0}
            """
            let enc = Autoencoder(configuration: try JSONDecoder().decode(AutoencoderConfiguration.self, from: Data(ejson.utf8)))
            var ew8: [(String, MLXArray)] = []
            for (k, v) in arrays where k.hasPrefix("encoder.") || k.hasPrefix("quant_conv") {
                let key = ldm(k)
                ew8 += vaeRemap(key: key, value: v.asType(.float32))
            }
            if arrays["quant_conv.weight"] == nil {
                ew8.append(("quant_proj.weight", MLXArray.eye(64)))
                ew8.append(("quant_proj.bias", MLXArray.zeros([64])))
            }
            try enc.update(parameters: ModuleParameters.unflattened(ew8), verify: .none)
            eval(enc)
            encoderVAE = enc
        } else {
            encoderVAE = nil
        }
        mean = arrays["bn.running_mean"]!.asType(.float32)
        variance = arrays["bn.running_var"]!.asType(.float32)
        eval(vae, mean, variance)
    }

    static let decodeDType: DType = ProcessInfo.processInfo.environment["MOSS_VAE_BF16"] == "0" ? .float32 : .bfloat16  // bf16: 1.5 -> 1.0 s, 49 dB vs FP32

    /// Packed latent [1, 128, h, w] -> uint8 image [1, 16h, 16w, 3]
    public func decode(_ packed: MLXArray) -> SDXLImages {
        let b = packed.dim(0), c = packed.dim(1), h = packed.dim(2), w = packed.dim(3)
        var z = packed.asType(.float32) * sqrt(variance.reshaped(1, c, 1, 1) + 1e-4) + mean.reshaped(1, c, 1, 1)
        // unpatchify 2×2: [b, c/4, 2, 2, h, w] -> [b, c/4, 2h, 2w], then NHWC
        z = z.reshaped(b, c / 4, 2, 2, h, w).transposed(0, 1, 4, 2, 5, 3).reshaped(b, c / 4, 2 * h, 2 * w)
        z = z.transposed(0, 2, 3, 1).asType(Self.decodeDType)
        let previous = vaeStepwiseEval
        vaeStepwiseEval = true
        let img = vae.decode(z)
        vaeStepwiseEval = previous
        let raster = (clip(img / 2 + 0.5, min: 0, max: 1) * 255).round().asType(.uint8)
        eval(raster)
        return SDXLImages(pixels: raster)
    }
}
