// RGB SPAN (Swift Parameter-free Attention Network), inference in NHWC layout.
import MLX

struct SPANUpscaler {
    private struct Layer {
        let kernel: MLXArray
        let bias: MLXArray

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            if kernel.dim(1) == 1 { return conv2d(x, kernel) + bias }
            return conv2d(x, kernel, padding: 1) + bias
        }
    }

    private struct Block {
        let first, second, third: Layer

        func callAsFunction(_ x: MLXArray) -> (output: MLXArray, feature: MLXArray) {
            // The first SiLU is in-place in the reference, so the feature is activated.
            let feature = siluF(first(x))
            let residual = third(siluF(second(feature)))
            return ((residual + x) * (sigmoid(residual) - 0.5), feature)
        }
    }

    let scale: Int
    private let normalize: Bool
    private let input, tail, mix, output: Layer
    private let blocks: [Block]

    init(_ sd: [String: MLXArray]) throws {
        guard let channels = sd["conv_1.sk.weight"]?.shape.first, channels > 0,
              let planes = sd["upsampler.0.weight"]?.shape.first, planes > 0 else {
            throw SDXLError.unsupported("Missing SPAN input or output weights")
        }
        let factor = Int(Double(planes / 3).squareRoot())
        guard planes == 3 * factor * factor else {
            throw SDXLError.unsupported("Expected an RGB SPAN upscaler")
        }
        scale = factor
        normalize = sd["no_norm"] == nil

        func layer(_ name: String, _ from: Int, _ to: Int, _ size: Int) throws -> Layer {
            guard let w = sd[name + ".weight"], w.shape == [to, from, size, size],
                  let b = sd[name + ".bias"], b.shape == [to] else {
                throw SDXLError.unsupported("Missing or invalid SPAN layer: \(name)")
            }
            return Layer(kernel: w.transposed(0, 2, 3, 1).asType(.float32), bias: b.asType(.float32))
        }

        // Conv3XC: fuse 1x1 -> 3x3 -> 1x1 and the skip once at load time.
        // Checkpoints can contain stale eval_conv tensors (e.g. 2xNomosUni).
        func fused(_ name: String, _ from: Int) throws -> Layer {
            let a = try layer(name + ".conv.0", from, from * 2, 1)
            let b = try layer(name + ".conv.1", from * 2, channels * 2, 3)
            let c = try layer(name + ".conv.2", channels * 2, channels, 1)
            let skip = try layer(name + ".sk", from, channels, 1)
            let ab = matmul(b.kernel, a.kernel.reshaped(from * 2, from))
            let abBias = sum(b.kernel * a.bias, axes: [1, 2, 3]) + b.bias
            let projection = c.kernel.reshaped(channels, channels * 2)
            let main = matmul(projection, ab.reshaped(channels * 2, 9 * from))
            let kernel = main.reshaped(channels, 3, 3, from) + padded(skip.kernel, widths: [0, [1, 1], [1, 1], 0])
            let bias = matmul(projection, abBias) + c.bias + skip.bias
            eval(kernel, bias)
            return Layer(kernel: kernel, bias: bias)
        }

        input = try fused("conv_1", 3)
        blocks = try (1...6).map { i in
            let prefix = "block_\(i)."
            return try Block(first: fused(prefix + "c1_r", channels),
                             second: fused(prefix + "c2_r", channels),
                             third: fused(prefix + "c3_r", channels))
        }
        tail = try fused("conv_2", channels)
        mix = try layer("conv_cat", 4 * channels, channels, 1)
        output = try layer("upsampler.0", channels, planes, 3)
    }

    func forward(_ image: MLXArray) -> MLXArray {
        let rgb = normalize ? (image - MLXArray([Float(0.4488), 0.4371, 0.4040])) * 255 : image
        let initial = input(rgb)
        let first = blocks[0](initial).output
        var x = first
        for block in blocks[1..<5] { x = block(x).output }
        let last = blocks[5](x)
        return output(mix(concatenated([initial, tail(last.output), first, last.feature], axis: 3)))
    }
}
