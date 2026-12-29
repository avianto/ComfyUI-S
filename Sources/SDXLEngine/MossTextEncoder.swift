// Qwen3.5 text encoder for MOSS Image (final normalized hidden states), following SDMLX's native-Comfy
// contract: FP32 activations, INT8 (+ConvRot) weights used directly via quantized matmul, no dense copies.

import Foundation
import MLX
import MLXNN

/// Linear layer from a Comfy-quantized or dense checkpoint tensor; FP32 in, FP32 out.
final class ComfyLinear {
    let dense: MLXArray?
    let packed: MLXArray?, scales: MLXArray?, biases: MLXArray?
    let rotation: MLXArray?  // Hadamard block for ConvRot inputs

    init(weights w: [String: MLXArray], base: String) throws {
        guard let weight = w[base + ".weight"] else { throw SDXLError.missingFile(base + ".weight") }
        if weight.dtype == .int8, let scale = w[base + ".weight_scale"] {
            let desc = w[base + ".comfy_quant"].map { String(decoding: $0.asArray(UInt8.self), as: UTF8.self) } ?? ""
            let n = weight.dim(0), k = weight.dim(1)
            let row = broadcast(scale.asType(.float32).reshaped(-1, 1), to: [n, 1])
            // affine int8: value = scale·(u − 128) with u = q + 128 (uint8), packed four per uint32
            let u = (weight.asType(.int16) + 128).asType(.uint8)
            packed = u.view(dtype: .uint32)
            scales = repeated(row, count: k / 64, axis: 1)
            biases = scales! * -128
            if desc.contains("\"convrot\": true") || desc.contains("\"convrot\":true") {
                var size = 256
                if let r = desc.range(of: #"convrot_groupsize"\s*:\s*(\d+)"#, options: .regularExpression) {
                    size = Int(desc[r].split(separator: ":").last!.trimmingCharacters(in: .whitespaces)) ?? 256
                }
                rotation = hadamardMatrix(size)
            } else {
                rotation = nil
            }
            dense = nil
        } else {
            dense = weight.asType(.bfloat16).asType(.float32)  // Comfy stores in the model dtype, computes in FP32
            packed = nil; scales = nil; biases = nil; rotation = nil
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let v = x.asType(.float32)
        if let dense { return matmul(v, dense.T) }
        var input = v
        if let h = rotation {
            // x·W_effᵀ with W_eff = W'·Hᵀ (blockwise) equals (x·H)·W'ᵀ
            let s = h.dim(0)
            input = matmul(v.reshaped(-1, v.dim(-1) / s, s), h).reshaped(v.shape)
        }
        return quantizedMM(input, packed!, scales: scales!, biases: biases!, transpose: true, groupSize: 64, bits: 8)
    }
}

/// Regular Hadamard matrix (Kronecker powers of the 4×4 core), normalised, as in SDMLX tensor_io.
public func hadamardMatrix(_ size: Int) -> MLXArray {
    let h4: [[Float]] = [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]
    var h = h4
    while h.count < size {
        var next = [[Float]](repeating: [Float](repeating: 0, count: h.count * 4), count: h.count * 4)
        for i in 0 ..< h.count { for j in 0 ..< h.count { for a in 0 ..< 4 { for b in 0 ..< 4 {
            next[i * 4 + a][j * 4 + b] = h[i][j] * h4[a][b]
        } } } }
        h = next
    }
    return MLXArray(h.flatMap { $0 }, [size, size]) / Float(Double(size).squareRoot())
}

public final class MossTextEncoder {
    /// Raw checkpoint tensors. Linear weights are removed once their quantized copy exists (else the INT8 file is held twice).
    var w: [String: MLXArray]
    let tokenizer: QwenTokenizer
    let layers = 32, hidden = 4096, heads = 16, kvHeads = 4, headDim = 256, ropeDim = 64
    let ropeTheta: Double = 10_000_000
    let lHeadsK = 16, lHeadsV = 32, lHeadK = 128, lHeadV = 128
    var linears: [String: ComfyLinear] = [:]
    let weightsURL: URL
    final class VisionBox { var v: Qwen3VLVision? }
    let visionBox = VisionBox()
    /// M-RoPE tables for an image-grounded prefill (nil: plain positions)
    var ropeOverride: (MLXArray, MLXArray)?

    public init(weights url: URL, tokenizerJSON: URL) throws {
        weightsURL = url
        var arrays: [String: MLXArray] = [:]
        for (k, v) in try loadComfyArrays(url) {
            if k.hasPrefix("model.language_model.") { arrays[String(k.dropFirst("model.language_model.".count))] = v }
            else if k.hasPrefix("lm_head.") { arrays[k] = v }  // for text generation (prompt enhancer)
        }
        w = arrays
        tokenizer = try QwenTokenizer(tokenizerJSON: tokenizerJSON)
    }

    func lin(_ base: String) -> ComfyLinear {
        if let l = linears[base] { return l }
        let l = try! ComfyLinear(weights: w, base: base)
        linears[base] = l
        if l.packed != nil || l.dense != nil {
            // ComfyLinear holds its own repacked (uint8) or dense copy: drop the checkpoint tensor (~9.7 GB for MOSS)
            w[base + ".weight"] = nil
            w[base + ".weight_scale"] = nil
        }
        return l
    }

    /// Norm with HF "1 + weight" gain (stored dtype), FP32 math.
    func norm(_ x: MLXArray, _ key: String) -> MLXArray {
        let g = (w[key]!.asType(.bfloat16) + MLXArray(Float(1)).asType(.bfloat16)).asType(.float32)
        return MLXFast.rmsNorm(x.asType(.float32), weight: g, eps: 1e-6)
    }

    /// SDMLX comfy_token_ids: the MOSS caption template.
    public func tokens(_ prompt: String) -> [Int32] { tokenizer.encode(template(prompt)) }

    func template(_ prompt: String) -> String {
        prompt.hasPrefix("<|im_start|>") ? prompt
            : "<|im_start|>user\n" + prompt.trimmingCharacters(in: .whitespacesAndNewlines) + "<|im_end|>\n<|im_start|>assistant\n<think>\n"
    }

    public func encode(_ prompt: String) -> MLXArray { encode(ids: tokens(prompt)) }

    /// Final normalized hidden states [1, T, 4096] (FP32).
    public func encode(ids: [Int32], observer: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        let t = ids.count
        // Embedding rows (INT8 · scale, rounded through the model dtype)
        let idArr = MLXArray(ids)
        var x: MLXArray
        let emb = w["embed_tokens.weight"]!
        if emb.dtype == .int8 {
            let sc = w["embed_tokens.weight_scale"]!.asType(.float32)
            var rows = emb.take(idArr, axis: 0).asType(.float32) * (sc.ndim == 0 ? sc : sc.take(idArr, axis: 0))
            // inverse ConvRot on the rows (regular Hadamard is symmetric)
            let h = hadamardMatrix(256)
            rows = matmul(rows.reshaped(t, hidden / 256, 256), h.T).reshaped(t, hidden)
            x = rows.asType(.bfloat16).asType(.float32).reshaped(1, t, hidden)
        } else {
            x = emb.take(idArr, axis: 0).asType(.bfloat16).asType(.float32).reshaped(1, t, hidden)
        }
        eval(x)
        return encode(embeds: x, observer: observer)
    }

    /// `positions`: M-RoPE tables when images are part of the prompt
    func encode(embeds: MLXArray, positions: (MLXArray, MLXArray)? = nil, observer: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        var x = embeds
        let t = x.dim(1)
        observer?("embed", x)

        // Causal mask for the full-attention layers
        let causal = MLXArray(0 ..< t).reshaped(1, t) .> MLXArray(0 ..< t).reshaped(t, 1)
        let maskBias = which(causal, MLXArray(-Float.greatestFiniteMagnitude / 4), MLXArray(Float(0))).reshaped(1, 1, t, t)
        let (cosT, sinT) = positions ?? rope(t)

        for i in 0 ..< layers {
            let p = "layers.\(i)."
            let h = norm(x, p + "input_layernorm.weight")
            let mixed = (i % 4 == 3) ? attention(h, p, cos: cosT, sin: sinT, mask: maskBias) : deltaNet(h, p)
            x = x + mixed
            let y = norm(x, p + "post_attention_layernorm.weight")
            let g = lin(p + "mlp.gate_proj")(y), u = lin(p + "mlp.up_proj")(y)
            x = x + lin(p + "mlp.down_proj")((g / (1 + exp(-g))) * u)
            eval(x)
            observer?("layer.\(i)", x)
        }
        let out = norm(x, "norm.weight")
        eval(out)
        observer?("final", out)
        return out
    }

    func rope(_ t: Int) -> (MLXArray, MLXArray) {
        let half = ropeDim / 2
        let inv = (0 ..< half).map { Float(1 / pow(ropeTheta, Double(2 * $0) / Double(ropeDim))) }
        let pos = MLXArray(0 ..< t).asType(.float32).reshaped(t, 1)
        let freqs = pos * MLXArray(inv).reshaped(1, half)
        let emb = concatenated([freqs, freqs], axis: -1)  // [t, 64]
        return (cos(emb), sin(emb))
    }

    func applyRope(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        // x [B, H, T, D]; rotate the first 64 dims (rotate_half), keep the rest
        let rot = x[0..., 0..., 0..., ..<ropeDim], pass = x[0..., 0..., 0..., ropeDim...]
        let halves = rot.split(parts: 2, axis: -1)
        let rotated = rot * cos + concatenated([-halves[1], halves[0]], axis: -1) * sin
        return concatenated([rotated, pass], axis: -1)
    }

    private func attention(_ x: MLXArray, _ p: String, cos: MLXArray, sin: MLXArray, mask: MLXArray) -> MLXArray {
        let b = x.dim(0), t = x.dim(1)
        let qg = lin(p + "self_attn.q_proj")(x).reshaped(b, t, heads, 2 * headDim).split(parts: 2, axis: -1)
        let gate = qg[1].reshaped(b, t, -1)
        var q = norm(qg[0], p + "self_attn.q_norm.weight").transposed(0, 2, 1, 3)
        var k = norm(lin(p + "self_attn.k_proj")(x).reshaped(b, t, kvHeads, headDim), p + "self_attn.k_norm.weight").transposed(0, 2, 1, 3)
        var v = lin(p + "self_attn.v_proj")(x).reshaped(b, t, kvHeads, headDim).transposed(0, 2, 1, 3)
        q = applyRope(q, cos: cos, sin: sin)
        k = applyRope(k, cos: cos, sin: sin)
        k = repeated(k, count: heads / kvHeads, axis: 1)
        v = repeated(v, count: heads / kvHeads, axis: 1)
        let scores = matmul(q, k.swappedAxes(-1, -2)) * Float(1 / Double(headDim).squareRoot()) + mask
        let out = matmul(softmax(scores, axis: -1), v).transposed(0, 2, 1, 3).reshaped(b, t, -1)
        return lin(p + "self_attn.o_proj")(out * (1 / (1 + exp(-gate))))
    }

    private func deltaNet(_ x: MLXArray, _ p: String) -> MLXArray {
        let b = x.dim(0), t = x.dim(1)
        let keyDim = lHeadsK * lHeadK, valueDim = lHeadsV * lHeadV, convDim = 2 * keyDim + valueDim
        let mixed = lin(p + "linear_attn.in_proj_qkv")(x)  // [b, t, convDim]
        let z = lin(p + "linear_attn.in_proj_z")(x).reshaped(b, t, lHeadsV, lHeadV)
        let bGate = lin(p + "linear_attn.in_proj_b")(x)
        let aGate = lin(p + "linear_attn.in_proj_a")(x)
        // Causal depthwise conv (kernel 4) with zero history, then SiLU
        let kw = w[p + "linear_attn.conv1d.weight"]!.asType(.bfloat16).asType(.float32).reshaped(convDim, -1)  // [C, 4]
        let ks = kw.dim(1)
        let padded = concatenated([MLXArray.zeros([b, ks - 1, convDim]), mixed], axis: 1)
        var conv = MLXArray.zeros([b, t, convDim])
        for j in 0 ..< ks { conv = conv + padded[0..., j ..< j + t, 0...] * kw[0..., j].reshaped(1, 1, convDim) }
        conv = conv / (1 + exp(-conv))
        let parts = conv.split(indices: [keyDim, 2 * keyDim], axis: -1)
        func l2(_ v: MLXArray) -> MLXArray { v / maximum(sqrt((v * v).sum(axis: -1, keepDims: true)), 1e-12) }
        var q = l2(parts[0].reshaped(b, t, lHeadsK, lHeadK)) * Float(1 / Double(lHeadK).squareRoot())
        var k = l2(parts[1].reshaped(b, t, lHeadsK, lHeadK))
        let v = parts[2].reshaped(b, t, lHeadsV, lHeadV)
        let rep = lHeadsV / lHeadsK
        q = repeated(q, count: rep, axis: 2); k = repeated(k, count: rep, axis: 2)
        let aLog = w[p + "linear_attn.A_log"]!.asType(.bfloat16).asType(.float32)
        let dtBias = w[p + "linear_attn.dt_bias"]!.asType(.bfloat16).asType(.float32)
        let sp = log1p(exp(aGate + dtBias))  // softplus
        let decay = exp(-exp(aLog) * sp)  // [b, t, Hv]
        let beta = 1 / (1 + exp(-bGate))
        // Gated delta rule, one token at a time (prompts are short)
        var state = MLXArray.zeros([b, lHeadsV, lHeadV, lHeadK])
        var outs: [MLXArray] = []
        for i in 0 ..< t {
            let qi = q[0..., i], ki = k[0..., i], vi = v[0..., i]  // [b, H, D]
            state = state * decay[0..., i].reshaped(b, lHeadsV, 1, 1)
            let kvMem = matmul(state, ki.expandedDimensions(axis: -1)).squeezed(axis: -1)  // [b,H,Dv]
            let delta = (vi - kvMem) * beta[0..., i].reshaped(b, lHeadsV, 1)
            state = state + delta.expandedDimensions(axis: -1) * ki.expandedDimensions(axis: -2)
            outs.append(matmul(state, qi.expandedDimensions(axis: -1)).squeezed(axis: -1))
            if i % 16 == 15 { eval(state) }
        }
        let o = stacked(outs, axis: 1)  // [b, t, Hv, Dv]
        // Gated RMS norm (BF16 boundary of the reference ignored here: activations stay FP32)
        let g = w[p + "linear_attn.norm.weight"]!.asType(.bfloat16).asType(.float32)
        let normed = MLXFast.rmsNorm(o, weight: g, eps: 1e-6)
        let gated = normed * (z / (1 + exp(-z)))
        return lin(p + "linear_attn.out_proj")(gated.reshaped(b, t, -1))
    }
}
