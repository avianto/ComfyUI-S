// CPU decoders for the GGUF block formats (llama.cpp ggml-quants.c). Q4_0, Q4_1 and Q4_K are exactly affine 4-bit
// per 32 values and are returned as MLX quantized weights; the others are decoded to BF16.

import Foundation
import MLX

enum GGUFDecode {
    @inline(__always) static func f16(_ p: UnsafeRawBufferPointer, _ o: Int) -> Float {
        Float(Float16(bitPattern: UInt16(p[o]) | UInt16(p[o + 1]) << 8))
    }

    /// 6-bit scale/min pairs of Q4_K / Q5_K (get_scale_min_k4).
    @inline(__always) static func scaleMin(_ j: Int, _ q: UnsafeRawBufferPointer, _ o: Int) -> (Float, Float) {
        if j < 4 { return (Float(q[o + j] & 63), Float(q[o + j + 4] & 63)) }
        let d = (q[o + j + 4] & 0xF) | ((q[o + j - 4] >> 6) << 4)
        let m = (q[o + j + 4] >> 4) | ((q[o + j] >> 6) << 4)
        return (Float(d), Float(m))
    }

    /// Affine 4-bit form (codes 0...15, scale and bias per 32 values) for Q4_0, Q4_1, Q4_K.
    static func affine4(_ type: GGMLType, _ p: UnsafeRawBufferPointer, blocks: Int,
                        codes: inout [UInt8], scales: inout [Float], biases: inout [Float]) {
        switch type {
        case .q4_0, .q4_1:
            let bytes = type == .q4_0 ? 18 : 20
            for b in 0 ..< blocks {
                let o = b * bytes
                let d = f16(p, o)
                let m: Float = type == .q4_0 ? -8 * d : f16(p, o + 2)
                let qs = o + (type == .q4_0 ? 2 : 4)
                for j in 0 ..< 16 {
                    codes[b * 32 + j] = p[qs + j] & 0xF
                    codes[b * 32 + j + 16] = p[qs + j] >> 4
                }
                scales[b] = d; biases[b] = m
            }
        case .q4_K:
            for b in 0 ..< blocks {
                let o = b * 144
                let d = f16(p, o), dmin = f16(p, o + 2)
                let sc = o + 4, qs = o + 16
                for j in 0 ..< 4 {
                    let (s1, m1) = scaleMin(2 * j, p, sc), (s2, m2) = scaleMin(2 * j + 1, p, sc)
                    let g = b * 8 + 2 * j
                    scales[g] = d * s1; biases[g] = -dmin * m1
                    scales[g + 1] = d * s2; biases[g + 1] = -dmin * m2
                    for l in 0 ..< 32 {
                        let q = p[qs + 32 * j + l]
                        codes[b * 256 + 64 * j + l] = q & 0xF
                        codes[b * 256 + 64 * j + 32 + l] = q >> 4
                    }
                }
            }
        default:
            break
        }
    }

    /// Decodes any supported block format to floats.
    static func decode(_ type: GGMLType, _ p: UnsafeRawBufferPointer, blocks: Int) -> [Float] {
        switch type {
        case .q4_0, .q4_1, .q4_K:
            let per = type == .q4_K ? 256 : 32
            var codes = [UInt8](repeating: 0, count: blocks * per)
            var scales = [Float](repeating: 0, count: blocks * per / 32), biases = scales
            affine4(type, p, blocks: blocks, codes: &codes, scales: &scales, biases: &biases)
            return (0 ..< codes.count).map { scales[$0 / 32] * Float(codes[$0]) + biases[$0 / 32] }
        case .q5_0, .q5_1:
            let bytes = type == .q5_0 ? 22 : 24
            var out = [Float](repeating: 0, count: blocks * 32)
            for b in 0 ..< blocks {
                let o = b * bytes
                let d = f16(p, o)
                let m: Float = type == .q5_0 ? -16 * d : f16(p, o + 2)
                let hOff = o + (type == .q5_0 ? 2 : 4)
                let qh = UInt32(p[hOff]) | UInt32(p[hOff + 1]) << 8 | UInt32(p[hOff + 2]) << 16 | UInt32(p[hOff + 3]) << 24
                let qs = hOff + 4
                for j in 0 ..< 16 {
                    let h0 = UInt8(((qh >> UInt32(j)) << 4) & 0x10), h1 = UInt8((qh >> UInt32(j + 12)) & 0x10)
                    out[b * 32 + j] = d * Float((p[qs + j] & 0xF) | h0) + m
                    out[b * 32 + j + 16] = d * Float((p[qs + j] >> 4) | h1) + m
                }
            }
            return out
        case .q5_K:
            var out = [Float](repeating: 0, count: blocks * 256)
            for b in 0 ..< blocks {
                let o = b * 176
                let d = f16(p, o), dmin = f16(p, o + 2)
                let sc = o + 4, qh = o + 16, qs = o + 48
                for j in 0 ..< 4 {
                    let (s1, m1) = scaleMin(2 * j, p, sc), (s2, m2) = scaleMin(2 * j + 1, p, sc)
                    let u1 = UInt8(1 << (2 * j)), u2 = UInt8(2 << (2 * j))
                    for l in 0 ..< 32 {
                        let q = p[qs + 32 * j + l], h = p[qh + l]
                        out[b * 256 + 64 * j + l] = d * s1 * Float((q & 0xF) + (h & u1 != 0 ? 16 : 0)) - dmin * m1
                        out[b * 256 + 64 * j + 32 + l] = d * s2 * Float((q >> 4) + (h & u2 != 0 ? 16 : 0)) - dmin * m2
                    }
                }
            }
            return out
        case .q6_K:
            var out = [Float](repeating: 0, count: blocks * 256)
            for b in 0 ..< blocks {
                let o = b * 210
                let d = f16(p, o + 208)
                for half in 0 ..< 2 {
                    let ql = o + 64 * half, qh = o + 128 + 32 * half, sc = o + 192 + 8 * half
                    let y = b * 256 + 128 * half
                    for l in 0 ..< 32 {
                        let isub = l / 16
                        let q1 = Int(p[ql + l] & 0xF) | Int((p[qh + l] >> 0) & 3) << 4
                        let q2 = Int(p[ql + l + 32] & 0xF) | Int((p[qh + l] >> 2) & 3) << 4
                        let q3 = Int(p[ql + l] >> 4) | Int((p[qh + l] >> 4) & 3) << 4
                        let q4 = Int(p[ql + l + 32] >> 4) | Int((p[qh + l] >> 6) & 3) << 4
                        func s(_ i: Int) -> Float { Float(Int8(bitPattern: p[sc + i])) }
                        out[y + l] = d * s(isub) * Float(q1 - 32)
                        out[y + l + 32] = d * s(isub + 2) * Float(q2 - 32)
                        out[y + l + 64] = d * s(isub + 4) * Float(q3 - 32)
                        out[y + l + 96] = d * s(isub + 6) * Float(q4 - 32)
                    }
                }
            }
            return out
        case .q2_K:
            var out = [Float](repeating: 0, count: blocks * 256)
            for b in 0 ..< blocks {
                let o = b * 84
                let sc = o, qs = o + 16
                let d = f16(p, o + 80), dmin = f16(p, o + 82)
                var isc = 0
                for half in 0 ..< 2 {
                    let q = qs + 32 * half
                    for j in 0 ..< 4 {
                        let shift = UInt8(2 * j)
                        for sub in 0 ..< 2 {
                            let s = p[sc + isc]; isc += 1
                            let dl = d * Float(s & 0xF), ml = dmin * Float(s >> 4)
                            for l in 0 ..< 16 {
                                out[b * 256 + 128 * half + 32 * j + 16 * sub + l] = dl * Float((p[q + 16 * sub + l] >> shift) & 3) - ml
                            }
                        }
                    }
                }
            }
            return out
        case .q3_K:
            var out = [Float](repeating: 0, count: blocks * 256)
            for b in 0 ..< blocks {
                let o = b * 110
                let hm = o, qs = o + 32, scb = o + 96
                let d = f16(p, o + 108)
                func u32(_ i: Int) -> UInt32 {
                    UInt32(p[scb + i]) | UInt32(p[scb + i + 1]) << 8 | UInt32(p[scb + i + 2]) << 16 | UInt32(p[scb + i + 3]) << 24
                }
                var aux = [u32(0), u32(4), u32(8), 0]
                let k1: UInt32 = 0x0303_0303, k2: UInt32 = 0x0F0F_0F0F
                let tmp = aux[2]
                aux[2] = ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4)
                aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4)
                aux[0] = (aux[0] & k2) | (((tmp >> 0) & k1) << 4)
                aux[1] = (aux[1] & k2) | (((tmp >> 2) & k1) << 4)
                func scale(_ i: Int) -> Float { Float(Int8(bitPattern: UInt8((aux[i / 4] >> UInt32(8 * (i % 4))) & 0xFF))) - 32 }
                var isc = 0
                var m: UInt8 = 1
                for half in 0 ..< 2 {
                    let q = qs + 32 * half
                    for j in 0 ..< 4 {
                        let shift = UInt8(2 * j)
                        for sub in 0 ..< 2 {
                            let dl = d * scale(isc); isc += 1
                            for l in 0 ..< 16 {
                                let li = 16 * sub + l
                                let v = Int((p[q + li] >> shift) & 3) - (p[hm + li] & m != 0 ? 0 : 4)
                                out[b * 256 + 128 * half + 32 * j + li] = dl * Float(v)
                            }
                        }
                        m <<= 1
                    }
                }
            }
            return out
        default:
            return []
        }
    }
}
