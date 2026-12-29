// Text generation with the Qwen3 / Qwen3-VL text encoders (prompt enhancer, ComfyUI TextGenerate): prefill, then
// token by token with a KV cache. The language-model head is lm_head when present, else the tied embedding.

import Foundation
import MLX

extension ZImageTextEncoder {
    public var canGenerate: Bool { w["lm_head.weight"] != nil || w["embed_tokens.weight"] != nil }

    /// Runs `ids` (positions from `start`) through all layers with the KV cache; returns next-token logits (FP32).
    func generateStep(_ ids: [Int32], start: Int, cache: inout [(MLXArray, MLXArray)?]) -> MLXArray {
        let t = ids.count
        var x = w["embed_tokens.weight"]!.rows(MLXArray(ids)).reshaped(1, t, -1)
        let inv = MLXArray((0 ..< headDim / 2).map { 1 / pow(ropeBase, Float(2 * $0) / Float(headDim)) })
        let freqs = MLXArray(start ..< start + t).asType(.float32).reshaped(t, 1) * inv.reshaped(1, -1)
        let emb = concatenated([freqs, freqs], axis: -1)
        let rc = cos(emb), rs = sin(emb)
        func rope(_ v: MLXArray) -> MLXArray {
            let f = v.asType(.float32), halves = f.split(parts: 2, axis: -1)
            return (f * rc + concatenated([-halves[1], halves[0]], axis: -1) * rs).asType(v.dtype)
        }
        for i in 0 ..< layers {
            let p = "layers.\(i)."
            let h = rmsNormF32(x, w.vector(p + "input_layernorm.weight"))
            let q = rope(rmsNormF32(w.linear(h, p + "self_attn.q_proj").reshaped(1, t, heads, headDim), w.vector(p + "self_attn.q_norm.weight")).transposed(0, 2, 1, 3))
            var k = rope(rmsNormF32(w.linear(h, p + "self_attn.k_proj").reshaped(1, t, kvHeads, headDim), w.vector(p + "self_attn.k_norm.weight")).transposed(0, 2, 1, 3))
            var v = w.linear(h, p + "self_attn.v_proj").reshaped(1, t, kvHeads, headDim).transposed(0, 2, 1, 3)
            if let (pk, pv) = cache[i] { k = concatenated([pk, k], axis: 2); v = concatenated([pv, v], axis: 2) }
            cache[i] = (k, v)
            let a = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(headDim).squareRoot(),
                                                      mask: t > 1 ? .causal : .none)
            x = x + w.linear(a.transposed(0, 2, 1, 3).reshaped(1, t, -1), p + "self_attn.o_proj")
            let y = rmsNormF32(x, w.vector(p + "post_attention_layernorm.weight"))
            x = x + w.linear(siluF(w.linear(y, p + "mlp.gate_proj")) * w.linear(y, p + "mlp.up_proj"), p + "mlp.down_proj")
            if t > 1 { eval(x) }
        }
        let last = rmsNormF32(x[0..., (t - 1)...], w.vector("norm.weight"))
        let head = w["lm_head.weight"] ?? w["embed_tokens.weight"]!
        let logits = head.linear(last).reshaped(-1).asType(.float32)
        eval(logits)
        for i in 0 ..< layers { if let (k, v) = cache[i] { eval(k, v) } }
        return logits
    }

    /// ComfyUI TextGenerate. `template`: the chat template with "{}" for the prompt (system turn replaced when
    /// `systemPrompt` is set); nil uses the plain Qwen3 chat template (with an empty think block unless `thinking`).
    public func generate(prompt: String, systemPrompt: String = "", thinking: Bool, maxTokens: Int, sampling: TextSampling,
                         useTemplate: Bool = true, template: String? = nil, progress: (Int, Int) -> Bool) throws -> String {
        var text = prompt
        if useTemplate && !prompt.hasPrefix("<|im_start|>") {
            if let template {
                text = template.replacingOccurrences(of: "{}", with: prompt)
            } else {
                text = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n" + (thinking ? "" : "<think>\n\n</think>\n\n")
            }
            if !systemPrompt.isEmpty, let r = text.range(of: "<|im_start|>user") {
                text = "<|im_start|>system\n" + systemPrompt + "<|im_end|>\n" + text[r.lowerBound...]
            }
        }
        let promptIDs = tokenizer.encode(text)
        let stops = Set(["<|im_end|>", "<|endoftext|>"].compactMap { tokenizer.token($0) })
        var cache = [(MLXArray, MLXArray)?](repeating: nil, count: layers)
        var rng = SplitMix64(seed: sampling.seed)
        var seen = Set(promptIDs)
        var out: [Int32] = []
        var logits = generateStep(promptIDs, start: 0, cache: &cache)
        var pos = promptIDs.count
        for step in 0 ..< maxTokens {
            var l = logits.asArray(Float.self)
            if sampling.repetitionPenalty != 1 || sampling.presencePenalty != 0 {
                for id in seen where Int(id) < l.count {
                    var v = l[Int(id)]
                    if sampling.repetitionPenalty != 1 { v = v < 0 ? v * sampling.repetitionPenalty : v / sampling.repetitionPenalty }
                    l[Int(id)] = v - sampling.presencePenalty
                }
            }
            let next = sampling.doSample && sampling.temperature > 0 ? MossTextEncoder.sample(l, sampling, &rng) : Int32(l.indices.max { l[$0] < l[$1] }!)
            out.append(next)
            seen.insert(next)
            if stops.contains(next) { break }
            if !progress(step + 1, maxTokens) { throw SDXLError.interrupted }
            logits = generateStep([next], start: pos, cache: &cache)
            pos += 1
        }
        if let last = out.last, stops.contains(last) { out.removeLast() }
        return tokenizer.decode(out)
    }
}

/// ComfyUI's Krea 2 conditioning template (also its TextGenerate template).
public let krea2Template = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
