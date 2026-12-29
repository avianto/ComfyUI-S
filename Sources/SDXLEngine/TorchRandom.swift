// torch.randn on the CPU generator, reproduced bit for bit in spirit (MT19937, 24-bit uniform floats,
// 16-wide Box-Muller of ATen's normal_fill). ComfyUI builds its initial noise this way, so the same seed
// gives the same image as in ComfyUI/SDMLX.

import Foundation
import MLX

struct MT19937 {
    private var state = [UInt32](repeating: 0, count: 624)
    private var index = 624

    init(seed: UInt64) {
        state[0] = UInt32(truncatingIfNeeded: seed)
        for i in 1 ..< 624 {
            state[i] = 1_812_433_253 &* (state[i - 1] ^ (state[i - 1] >> 30)) &+ UInt32(i)
        }
    }

    mutating func next() -> UInt32 {
        if index >= 624 {
            for i in 0 ..< 624 {
                let y = (state[i] & 0x8000_0000) | (state[(i + 1) % 624] & 0x7FFF_FFFF)
                var v = state[(i + 397) % 624] ^ (y >> 1)
                if y & 1 != 0 { v ^= 0x9908_B0DF }
                state[i] = v
            }
            index = 0
        }
        var y = state[index]
        index += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C_5680
        y ^= (y << 15) & 0xEFC6_0000
        y ^= y >> 18
        return y
    }

    /// at::uniform_real_distribution<float>(0, 1)
    mutating func uniformFloat() -> Float {
        Float(next() & ((1 << 24) - 1)) * Float(1.0 / 16_777_216.0)
    }
}

public enum TorchRandom {
    /// torch.randn(shape, generator=torch.Generator('cpu').manual_seed(seed)) for float32.
    public static func randn(_ shape: [Int], seed: UInt64) -> MLXArray {
        let size = shape.reduce(1, *)
        var gen = MT19937(seed: seed)
        var data = [Float](repeating: 0, count: size)
        func fill16(_ base: Int) {
            for j in 0 ..< 8 {
                let u1 = 1 - data[base + j], u2 = data[base + j + 8]
                let radius = (-2 * log(u1)).squareRoot()
                let theta = 2 * Float.pi * u2
                data[base + j] = radius * cos(theta)
                data[base + j + 8] = radius * sin(theta)
            }
        }
        if size >= 16 {
            for i in 0 ..< size { data[i] = gen.uniformFloat() }
            var i = 0
            while i + 16 <= size { fill16(i); i += 16 }
            if size % 16 != 0 {
                let base = size - 16
                for k in 0 ..< 16 { data[base + k] = gen.uniformFloat() }
                fill16(base)
            }
        } else {
            // Small tensors use the scalar normal distribution (double Box-Muller, cached second value).
            var cached: Double?
            for i in 0 ..< size {
                if let c = cached { data[i] = Float(c); cached = nil; continue }
                let a = Double(UInt64(gen.next()) << 32 | UInt64(gen.next()))
                let u1 = (a.truncatingRemainder(dividingBy: 9_007_199_254_740_992)) / 9_007_199_254_740_992
                let b = Double(UInt64(gen.next()) << 32 | UInt64(gen.next()))
                let u2 = (b.truncatingRemainder(dividingBy: 9_007_199_254_740_992)) / 9_007_199_254_740_992
                let r = (-2 * Foundation.log(1 - u2)).squareRoot()
                data[i] = Float(r * Foundation.cos(2 * .pi * u1))
                cached = r * Foundation.sin(2 * .pi * u1)
            }
        }
        return MLXArray(data, shape)
    }
}
