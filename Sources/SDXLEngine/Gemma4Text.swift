// Gemma 4 text tower of the LTX-2.5 packages (ltx_core_mlx text_encoders/gemma/gemma4.py): sliding and full attention
// layers (full: head dim 512, one KV head, keys = values, proportional RoPE over a quarter of the head), q/k/v RMS
// norms with attention scale 1, norm sandwich around attention and MLP, per-layer scalar. Returns the 49 hidden states
// (embeddings, every layer; the last one after the final norm) for the LTX feature extractor.

import Foundation
import MLX

public final class Gemma4Text {
    let w: [String: StoredWeight]
    let hidden: Int, layers: Int, heads: Int
    let headDim: Int, globalHeadDim: Int
    let kvHeads: Int, globalKVHeads: Int
    let slidingWindow: Int
    let layerTypes: [Bool]  // true = sliding
    let localTheta: Float, globalTheta: Float, partialRotary: Float
    let eps: Float = 1e-6
    public let padToken: Int32

    public static func isPackage(_ dir: URL) -> Bool {
        FileManager.default.fileExists(atPath: dir.appending(path: "text_encoder.safetensors").path)
            && FileManager.default.fileExists(atPath: dir.appending(path: "text_encoder_config.json").path)
    }

    public init(package dir: URL) throws {
        guard let d = try? Data(contentsOf: dir.appending(path: "text_encoder_config.json")),
              let j = try JSONSerialization.jsonObject(with: d) as? [String: Any] else {
            throw SDXLError.unsupported("Missing Gemma 4 configuration in \(dir.lastPathComponent)")
        }
        let t = (j["text_config"] as? [String: Any]) ?? j
        func int(_ k: String, _ d: Int) -> Int { t[k] as? Int ?? d }
        hidden = int("hidden_size", 3840); heads = int("num_attention_heads", 16)
        headDim = int("head_dim", 256); globalHeadDim = int("global_head_dim", 512)
        kvHeads = int("num_key_value_heads", 8); globalKVHeads = int("num_global_key_value_heads", 1)
        slidingWindow = int("sliding_window", 1024)
        padToken = Int32(int("pad_token_id", 0))
        let types = (t["layer_types"] as? [String]) ?? []
        layerTypes = types.map { $0 == "sliding_attention" }
        let rope = t["rope_parameters"] as? [String: [String: Any]] ?? [:]
        localTheta = Float(rope["sliding_attention"]?["rope_theta"] as? Double ?? 10000)
        globalTheta = Float(rope["full_attention"]?["rope_theta"] as? Double ?? 1_000_000)
        partialRotary = Float(rope["full_attention"]?["partial_rotary_factor"] as? Double ?? 0.25)
        w = try loadStoredWeights(dir.appending(path: "text_encoder.safetensors"), stripPrefixes: ["text_encoder.model."],
                                  skipPrefixes: ["text_encoder.vision_model.", "text_encoder.audio_projector.", "text_encoder.multi_modal_projector.",
                                                 "text_encoder.text_embedding_projection."])
        guard w["embed_tokens.weight"] != nil else { throw SDXLError.unsupported("No Gemma 4 text model in \(dir.lastPathComponent)") }
        var n = 0
        while w["layers.\(n).self_attn.q_proj.weight"] != nil { n += 1 }
        layers = n
        guard layerTypes.count == n else { throw SDXLError.unsupported("Gemma 4: layer_types does not match \(n) layers") }
        for v in w.values { v.evaluate() }
    }

    func norm(_ x: MLXArray, _ name: String?) -> MLXArray {
        let f = x.asType(.float32)
        var y = f * rsqrt((f * f).mean(axis: -1, keepDims: true) + eps)
        if let name { y = y * w.vector(name, .float32) }
        return y.asType(x.dtype)
    }

    /// cos/sin [1, T, 1, dim] (rotate-half layout); proportional: only the first `angles` frequencies rotate
    func ropeTables(_ n: Int, dim: Int, theta: Float, angles: Int) -> (MLXArray, MLXArray) {
        let half = dim / 2
        let inv = (0 ..< half).map { i -> Float in i < angles ? 1 / pow(theta, Float(2 * i) / Float(dim)) : 0 }
        let f = MLXArray(0 ..< n).asType(.float32).reshaped(n, 1) * MLXArray(inv).reshaped(1, half)
        let e = concatenated([f, f], axis: -1).reshaped(1, n, 1, dim)
        return (cos(e), sin(e))
    }

    /// ids (left padded) + valid mask -> [embedding, layer 1 ... layer L (last after the final norm)] [1, T, hidden] BF16
    public func allHiddenStates(_ ids: [Int32], valid: [Bool]) -> [MLXArray] {
        let t = ids.count
        var x = w["embed_tokens.weight"]!.rows(MLXArray(ids)).reshaped(1, t, hidden).asType(.bfloat16)
        x = x * MLXArray(Float(hidden).squareRoot()).asType(.bfloat16)
        var outs = [x]
        // causal (+ window) + key padding; fully masked rows (left padding) see themselves
        func mask(window: Int?) -> MLXArray {
            var m = [Float](repeating: -1e30, count: t * t)
            for q in 0 ..< t {
                var any = false
                for k in 0 ... q where valid[k] && (window == nil || k > q - window!) { m[q * t + k] = 0; any = true }
                if !any { m[q * t + q] = 0 }
            }
            return MLXArray(m, [1, 1, t, t])
        }
        let fullMask = mask(window: nil), slidingMask = mask(window: slidingWindow)
        let local = ropeTables(t, dim: headDim, theta: localTheta, angles: headDim / 2)
        let global = ropeTables(t, dim: globalHeadDim, theta: globalTheta, angles: Int(partialRotary * Float(globalHeadDim) / 2))
        func rope(_ v: MLXArray, _ tab: (MLXArray, MLXArray)) -> MLXArray {
            let h = v.split(parts: 2, axis: -1)
            return v * tab.0.asType(v.dtype) + concatenated([-h[1], h[0]], axis: -1) * tab.1.asType(v.dtype)
        }
        for i in 0 ..< layers {
            let p = "layers.\(i)."
            let sliding = layerTypes[i]
            let hd = sliding ? headDim : globalHeadDim, kvh = sliding ? kvHeads : globalKVHeads
            let tab = sliding ? local : global
            let h = norm(x, p + "input_layernorm.weight")
            var q = w.linear(h, p + "self_attn.q_proj").reshaped(1, t, heads, hd)
            q = rope(norm(q, p + "self_attn.q_norm.weight"), tab).transposed(0, 2, 1, 3)
            let kRaw = w.linear(h, p + "self_attn.k_proj").reshaped(1, t, kvh, hd)
            let vRaw = w[p + "self_attn.v_proj.weight"] != nil ? w.linear(h, p + "self_attn.v_proj").reshaped(1, t, kvh, hd) : kRaw
            let k = rope(norm(kRaw, p + "self_attn.k_norm.weight"), tab).transposed(0, 2, 1, 3)
            let v = norm(vRaw, nil).transposed(0, 2, 1, 3)
            let rep = heads / kvh
            let kk = rep > 1 ? repeated(k, count: rep, axis: 1) : k, vv = rep > 1 ? repeated(v, count: rep, axis: 1) : v
            // explicit attention (scale 1): fused SDPA has no kernel for head dim 512
            let scores = matmul(q.asType(.float32), kk.asType(.float32).transposed(0, 1, 3, 2)) + (sliding ? slidingMask : fullMask)
            let a = matmul(softmax(scores, axis: -1).asType(v.dtype), vv)
            let o = w.linear(a.transposed(0, 2, 1, 3).reshaped(1, t, heads * hd), p + "self_attn.o_proj")
            x = x + norm(o, p + "post_attention_layernorm.weight")
            let y = norm(x, p + "pre_feedforward_layernorm.weight")
            let f = w.linear(geluTanh(w.linear(y, p + "mlp.gate_proj")) * w.linear(y, p + "mlp.up_proj"), p + "mlp.down_proj")
            x = x + norm(f, p + "post_feedforward_layernorm.weight")
            x = x * w.vector(p + "layer_scalar", .bfloat16)
            eval(x)
            outs.append(x)
        }
        outs[outs.count - 1] = norm(outs[outs.count - 1], "norm.weight")
        return outs
    }
}
