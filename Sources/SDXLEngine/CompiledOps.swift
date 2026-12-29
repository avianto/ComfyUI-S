// Fused elementwise helpers (MLX compile): the chains around the big matmuls of the DiT blocks (norm + RoPE,
// SiLU gate, gated residual, LayerNorm with modulation) become one kernel each instead of several passes over
// memory. Compiled per shape (shapes are fixed across the steps of a run); disable with COMFYSWIFT_COMPILE=0.

import Foundation
import MLX

enum CompiledOps {
    static let enabled = ProcessInfo.processInfo.environment["COMFYSWIFT_COMPILE"] != "0"

    /// silu(g) · u
    static let siluMulC = compile { (g: MLXArray, u: MLXArray) -> MLXArray in g * sigmoid(g) * u }
    static func siluMul(_ g: MLXArray, _ u: MLXArray) -> MLXArray { enabled ? siluMulC(g, u) : g * sigmoid(g) * u }

    /// x + gate · y
    static let gatedAddC = compile { (x: MLXArray, gate: MLXArray, y: MLXArray) -> MLXArray in x + gate * y }
    static func gatedAdd(_ x: MLXArray, _ gate: MLXArray, _ y: MLXArray) -> MLXArray { enabled ? gatedAddC(x, gate, y) : x + gate * y }

    /// LayerNorm (no affine, FP32) · scale, in the input dtype
    static let lnScaleC = compile { (x: MLXArray, scale: MLXArray) -> MLXArray in
        MLXFast.layerNorm(x.asType(.float32), weight: nil, bias: nil, eps: 1e-6).asType(x.dtype) * scale
    }
    static func lnScale(_ x: MLXArray, _ scale: MLXArray) -> MLXArray {
        enabled ? lnScaleC(x, scale) : MLXFast.layerNorm(x.asType(.float32), weight: nil, bias: nil, eps: 1e-6).asType(x.dtype) * scale
    }

    /// Qwen 2.1: RMS norm (FP32) then interleaved-pair RoPE, x [B, L, H, D], cos/sin [L, D/2]
    static func qwenNormRopeRaw(_ x: MLXArray, _ w: MLXArray, _ c: MLXArray, _ s: MLXArray) -> MLXArray {
        let n = MLXFast.rmsNorm(x.asType(.float32), weight: w.asType(.float32), eps: 1e-6)
        let f = n.reshaped(x.dim(0), x.dim(1), x.dim(2), -1, 2)
        let re = f[.ellipsis, 0], im = f[.ellipsis, 1]
        let cc = c.reshaped(1, c.dim(0), 1, c.dim(1)), ss = s.reshaped(1, s.dim(0), 1, s.dim(1))
        return stacked([re * cc - im * ss, re * ss + im * cc], axis: -1).reshaped(x.shape).asType(x.dtype)
    }
    static let qwenNormRopeC = compile { (a: [MLXArray]) -> [MLXArray] in [qwenNormRopeRaw(a[0], a[1], a[2], a[3])] }
    static func qwenNormRope(_ x: MLXArray, _ w: MLXArray, _ c: MLXArray, _ s: MLXArray) -> MLXArray {
        enabled ? qwenNormRopeC([x, w, c, s])[0] : qwenNormRopeRaw(x, w, c, s)
    }
}


/// Fused attention for head sizes 256/512 with masks (needs the MLX patch in patches/apply.py on M5 GPUs).
/// COMFYSWIFT_EXPLICIT_ATTN=1 switches back to the explicit FP32 computation (for comparisons).
public enum FusedAttention {
    public static let enabled = ProcessInfo.processInfo.environment["COMFYSWIFT_EXPLICIT_ATTN"] != "1"
    /// Gemma 3 (LTX text encoder / generator) stays explicit by default: its greedy output drifts with the fused
    /// kernel (different rounding), and the explicit FP32 path is the one checked against ComfyUI.
    public static let gemma = enabled && ProcessInfo.processInfo.environment["COMFYSWIFT_FUSED_GEMMA"] == "1"
}
