// Text generation with the LTX-2.3 Gemma 3 package (SDMLX gemma3_prompt.py): Comfy's Gemma3_12BTokenizer contract
// (chat template, BOS, left padded to 1024 tokens, no padding mask), then token by token with a KV cache; sliding
// layers see the last 1024 keys. Stops at <end_of_turn>. Penalties only look at the generated tokens.

import Foundation
import MLX

extension GemmaTokenizer {
    /// ids -> text (SentencePiece pieces, "▁" = space, <0xNN> byte fallback)
    public func decode(_ ids: [Int32]) -> String {
        if reverse.isEmpty { for (k, v) in vocab { reverse[v] = k } }
        var bytes: [UInt8] = []
        for id in ids {
            guard let p = reverse[id] else { continue }
            if p.count == 6, p.hasPrefix("<0x"), p.hasSuffix(">"), let b = UInt8(p.dropFirst(3).dropLast(), radix: 16) {
                bytes.append(b)
            } else {
                bytes += Array(p.replacingOccurrences(of: "▁", with: " ").utf8)
            }
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    public func token(_ s: String) -> Int32? { vocab[s] ?? special.first { $0.0 == s }?.1 }
}

extension Gemma3Text {
    struct KV { var k: MLXArray?; var v: MLXArray? }

    /// hidden [1, t, H] (already scaled) at positions start..<start+t -> next-token logits FP32
    func step(_ input: MLXArray, start: Int, cache: inout [KV], window: Int) -> MLXArray {
        var x = input
        let t = x.dim(1)
        func tables(theta: Float, scale: Float) -> (MLXArray, MLXArray) {
            let half = headDim / 2
            let inv = MLXArray((0 ..< half).map { 1 / pow(theta, Float(2 * $0) / Float(headDim)) })
            let f = (MLXArray(start ..< start + t).asType(.float32) / scale).reshaped(t, 1) * inv.reshaped(1, half)
            let e = concatenated([f, f], axis: -1)
            return (cos(e), sin(e))
        }
        let local = tables(theta: localTheta, scale: 1), global = tables(theta: globalTheta, scale: globalScale)
        func rope(_ v: MLXArray, _ tab: (MLXArray, MLXArray)) -> MLXArray {
            let f = v.asType(.float32), h = f.split(parts: 2, axis: -1)
            return (f * tab.0 + concatenated([-h[1], h[0]], axis: -1) * tab.1).asType(v.dtype)
        }
        // causal (+ window) masks: global layers see every key, sliding layers keep at most `window` cached keys
        func mask(first: Int, total: Int, sliding: Bool) -> MLXArray {
            let qp = MLXArray(start ..< start + t).reshaped(t, 1), kp = MLXArray(first ..< first + total).reshaped(1, total)
            var bad = kp .> qp
            if sliding { bad = bad .|| ((qp - kp) .>= Int32(window)) }
            return MLX.where(bad, MLXArray(Float(-1e9)), MLXArray(Float(0))).reshaped(1, 1, t, total)
        }
        let localCached = min(start, window)
        let globalMask = mask(first: 0, total: start + t, sliding: false)
        let localMask = mask(first: start - localCached, total: localCached + t, sliding: true)
        for i in 0 ..< layers {
            let p = "layers.\(i)."
            let isGlobal = (i + 1) % slidingPattern == 0
            let h = norm(x, p + "input_layernorm.weight")
            var q = w.linear(h, p + "self_attn.q_proj").reshaped(1, t, heads, headDim).transposed(0, 2, 1, 3)
            var k = w.linear(h, p + "self_attn.k_proj").reshaped(1, t, kvHeads, headDim).transposed(0, 2, 1, 3)
            var v = w.linear(h, p + "self_attn.v_proj").reshaped(1, t, kvHeads, headDim).transposed(0, 2, 1, 3)
            q = rope(norm(q, p + "self_attn.q_norm.weight"), isGlobal ? global : local)
            k = rope(norm(k, p + "self_attn.k_norm.weight"), isGlobal ? global : local)
            if let pk = cache[i].k, let pv = cache[i].v { k = concatenated([pk, k], axis: 2); v = concatenated([pv, v], axis: 2) }
            let total = k.dim(2), first = start + t - total  // absolute position of the first cached key
            // keep the sliding layers' cache to the window
            if !isGlobal && total > window {
                let drop = total - window
                cache[i] = KV(k: k[0..., 0..., drop...], v: v[0..., 0..., drop...])
            } else {
                cache[i] = KV(k: k, v: v)
            }
            let mask = isGlobal ? globalMask : localMask
            precondition(mask.dim(3) == total && first >= 0)
            let a: MLXArray
            if t == 1 {
                // decode: fused attention without a mask, like mlx_vlm
                a = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / queryScale.squareRoot(), mask: .none)
            } else if FusedAttention.gemma {
                a = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / queryScale.squareRoot(),
                                                      mask: .array(mask.asType(q.dtype)))
            } else {
                // prefill fallback: explicit attention
                let rep = heads / kvHeads
                let kk = repeated(k, count: rep, axis: 1), vv = repeated(v, count: rep, axis: 1)
                let scores = matmul(q.asType(.float32), kk.asType(.float32).transposed(0, 1, 3, 2)) * (1 / queryScale.squareRoot()) + mask
                a = matmul(softmax(scores, axis: -1).asType(v.dtype), vv)
            }
            let r = w.linear(a.transposed(0, 2, 1, 3).reshaped(1, t, -1), p + "self_attn.o_proj")
            x = x + norm(r, p + "post_attention_layernorm.weight")
            let y = norm(x, p + "pre_feedforward_layernorm.weight")
            let f = w.linear(geluTanh(w.linear(y, p + "mlp.gate_proj")) * w.linear(y, p + "mlp.up_proj"), p + "mlp.down_proj")
            x = x + norm(f, p + "post_feedforward_layernorm.weight")
            if t > 1 { eval(x) }
        }
        let last = MLXFast.rmsNorm(x[0..., (t - 1)...], weight: (w.vector("norm.weight", .float32) + 1).asType(x.dtype), eps: eps)
        let logits = w.linear(last, "embed_tokens").reshaped(-1).asType(.float32)
        eval(logits)
        for c in cache { if let k = c.k, let v = c.v { eval(k, v) } }
        return logits
    }

    /// Comfy Gemma3 scaled text embeddings (FP32 · √hidden, then BF16)
    func scaledEmbeddings(_ ids: [Int32]) -> MLXArray {
        let e = w["embed_tokens.weight"]!.rows(MLXArray(ids)).asType(.float32).reshaped(1, ids.count, hidden)
        return (e * Float(hidden).squareRoot()).asType(.bfloat16)
    }
}

/// SDMLX Generate Prompt with the LTX-2.3 Gemma 3 package.
public final class Gemma3Generator {
    let tokenizer: GemmaTokenizer
    let model: Gemma3Text
    let window = 1024

    public init(dir: URL) throws {
        tokenizer = try GemmaTokenizer(url: dir.appending(path: "tokenizer.json"))
        model = try Gemma3Text(dir: dir)
        directory = dir
    }

    var vision: Gemma3Vision?
    let directory: URL

    /// `images`: RGB [H, W, 3] in [0, 1], already area-resized to about 896² (Comfy Gemma3 tokenizer)
    public func generate(prompt: String, systemPrompt: String, maxTokens: Int, sampling: TextSampling, useTemplate: Bool,
                         images: [MLXArray] = [], progress: (Int, Int) -> Bool) throws -> String {
        var text = prompt
        let soft = "<image_soft_token>"
        if useTemplate && !prompt.hasPrefix("<start_of_turn>") {
            if !systemPrompt.isEmpty {
                // SDMLX gemma3_prompt: own template when a system prompt is connected
                let media = String(repeating: "\n" + soft, count: images.count)
                let after = images.isEmpty ? "" : "\n"
                text = "<start_of_turn>system\n\(systemPrompt)<end_of_turn>\n<start_of_turn>user\n\(media)\(prompt)<end_of_turn>\n\(after)<start_of_turn>model\n"
            } else if images.isEmpty {
                text = "<start_of_turn>system\nYou are a helpful assistant.<end_of_turn>\n<start_of_turn>user\n\(prompt)<end_of_turn>\n<start_of_turn>model\n"
            } else {
                let blocks = Array(repeating: soft, count: images.count).joined(separator: "\n\n\n\n")
                text = "<start_of_turn>system\nYou are a helpful assistant.<end_of_turn>\n<start_of_turn>user\n\n\(blocks)\(prompt)<end_of_turn>\n\n<start_of_turn>model\n"
            }
        }
        var ids = tokenizer.encode(text)
        // Comfy's Gemma3_12BTokenizer loses a <start_of_turn> directly after <bos> (the chat template's first one)
        let startOfTurn = tokenizer.token("<start_of_turn>") ?? 105
        if ids.count > 1, ids[0] == tokenizer.bos, ids[1] == startOfTurn { ids.remove(at: 1) }
        if ids.count < 1024 { ids = Array(repeating: tokenizer.pad, count: 1024 - ids.count) + ids }
        // each image token becomes 256 projected image embeddings (not scaled)
        let softID = tokenizer.token(soft) ?? 262144
        var features: [MLXArray] = []
        if ids.contains(softID) && !images.isEmpty {
            if vision == nil { vision = try Gemma3Vision(dir: directory) }
            features = images.map { vision!.encode($0) }
        }
        var expanded: [Int32] = [], spans: [Int] = []
        for id in ids {
            if id == softID, spans.count < features.count { spans.append(expanded.count); expanded += Array(repeating: 0, count: 256) }
            else { expanded.append(id) }
        }
        ids = expanded
        if let f = ProcessInfo.processInfo.environment["GEMMA_DUMP_IDS"] {
            try? JSONSerialization.data(withJSONObject: ids.map(Int.init)).write(to: URL(fileURLWithPath: f))
        }
        let endOfTurn = tokenizer.token("<end_of_turn>") ?? 106
        var cache = [Gemma3Text.KV](repeating: .init(), count: model.layers)
        var rng = SplitMix64(seed: sampling.seed)
        var generated: [Int32] = []
        var embeds = model.scaledEmbeddings(ids).asType(.float32)
        if !spans.isEmpty {
            var parts: [MLXArray] = [], cursor = 0
            for (start, f) in zip(spans, features) {
                if start > cursor { parts.append(embeds[0..., cursor ..< start]) }
                parts.append(f.expandedDimensions(axis: 0))
                cursor = start + 256
            }
            if cursor < ids.count { parts.append(embeds[0..., cursor...]) }
            embeds = concatenated(parts, axis: 1)
        }
        var logits = model.step(embeds.asType(.bfloat16), start: 0, cache: &cache, window: window)
        var pos = ids.count
        for i in 0 ..< maxTokens {
            var l = logits.asArray(Float.self)
            if sampling.doSample, !generated.isEmpty {
                for id in Set(generated) where Int(id) < l.count {
                    var v = l[Int(id)]
                    if sampling.repetitionPenalty != 1 { v = v < 0 ? v * sampling.repetitionPenalty : v / sampling.repetitionPenalty }
                    l[Int(id)] = v - sampling.presencePenalty
                }
            }
            let next = sampling.doSample ? MossTextEncoder.sample(l, sampling, &rng) : Int32(l.indices.max { l[$0] < l[$1] }!)
            if next == endOfTurn { break }
            generated.append(next)
            if !progress(i + 1, maxTokens) { throw SDXLError.interrupted }
            logits = model.step(model.scaledEmbeddings([next]), start: pos, cache: &cache, window: window)
            pos += 1
        }
        return tokenizer.decode(generated)
    }
}

/// Gemma 3 image path (mlx_vlm gemma3 SigLIP tower + multimodal projector, FP32 like the Suite) and Comfy's
/// clip_preprocess (bicubic to the short side 896, center crop, 8-bit rounding, mean/std 0.5).
public final class Gemma3Vision {
    let w: [String: MLXArray]
    let hidden: Int, heads = 16, depth: Int, patch = 14, size = 896

    public init(dir: URL) throws {
        var out: [String: MLXArray] = [:]
        let files = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil).filter { $0.pathExtension == "safetensors" }
        for f in files {
            for (k, v) in try loadArrays(url: f) {
                if k.hasPrefix("vision_tower.vision_model.") { out[String(k.dropFirst("vision_tower.vision_model.".count))] = v.asType(.float32) }
                else if k.hasPrefix("multi_modal_projector.") { out[String(k.dropFirst("multi_modal_projector.".count))] = v.asType(.float32) }
            }
        }
        guard let pe = out["embeddings.patch_embedding.weight"] else { throw SDXLError.unsupported("Gemma 3 package has no vision encoder") }
        hidden = pe.dim(0)
        var d = 0
        while out["encoder.layers.\(d).self_attn.q_proj.weight"] != nil { d += 1 }
        depth = d
        eval(Array(out.values))
        w = out
    }

    func lin(_ x: MLXArray, _ n: String) -> MLXArray { matmul(x, w[n + ".weight"]!.T) + w[n + ".bias"]! }
    func ln(_ x: MLXArray, _ n: String, eps: Float) -> MLXArray { MLXFast.layerNorm(x, weight: w[n + ".weight"]!, bias: w[n + ".bias"]!, eps: eps) }

    /// PyTorch bicubic (A = −0.75, align_corners false, border clamp) of [H, W, 3]
    static func bicubic(_ img: MLXArray, height: Int, width: Int) -> MLXArray {
        func weights(_ n: Int, _ inN: Int) -> (MLXArray, MLXArray) {
            let scale = Double(inN) / Double(n)
            var idx: [Int32] = [], wt: [Float] = []
            func cubic(_ x: Double) -> Double {
                let a = -0.75, t = abs(x)
                if t <= 1 { return ((a + 2) * t - (a + 3)) * t * t + 1 }
                if t < 2 { return ((a * t - 5 * a) * t + 8 * a) * t - 4 * a }
                return 0
            }
            for o in 0 ..< n {
                let src = (Double(o) + 0.5) * scale - 0.5
                let f = floor(src), frac = src - f
                for j in -1 ... 2 {
                    idx.append(Int32(min(max(Int(f) + j, 0), inN - 1)))
                    wt.append(Float(cubic(Double(j) - frac)))
                }
            }
            return (MLXArray(idx), MLXArray(wt, [n, 4]))
        }
        let ih = img.dim(0), iw = img.dim(1)
        let (yi, yw) = weights(height, ih), (xi, xw) = weights(width, iw)
        let rows = (img.take(yi, axis: 0).reshaped(height, 4, iw, 3) * yw.reshaped(height, 4, 1, 1)).sum(axis: 1)
        return (rows.take(xi, axis: 1).reshaped(height, width, 4, 3) * xw.reshaped(1, width, 4, 1)).sum(axis: 2)
    }

    /// image [H, W, 3] in [0, 1] (already area-resized to about 896² like Comfy's Gemma3 tokenizer) -> [256, textHidden]
    public func encode(_ image: MLXArray) -> MLXArray {
        let h = image.dim(0), wd = image.dim(1)
        var x = image.asType(.float32)
        if !(h == size && wd == size) {
            let scale = Double(size) / Double(min(h, wd))
            let sh = Int((scale * Double(h)).rounded(.toNearestOrEven)), sw = Int((scale * Double(wd)).rounded(.toNearestOrEven))
            x = Self.bicubic(x, height: sh, width: sw)
            let top = (sh - size) / 2, left = (sw - size) / 2
            x = x[top ..< top + size, left ..< left + size]
        }
        x = (clip(255 * x, min: 0, max: 255).round() / 255 - 0.5) / 0.5
        // 14×14 patches in weight order (kh, kw, c)
        let g = size / patch
        let p = x.reshaped(g, patch, g, patch, 3).transposed(0, 2, 1, 3, 4).reshaped(g * g, patch * patch * 3)
        var v = matmul(p, w["embeddings.patch_embedding.weight"]!.reshaped(hidden, -1).T) + w["embeddings.patch_embedding.bias"]!
        v = v + w["embeddings.position_embedding.weight"]!
        let hd = hidden / heads, n = g * g
        for i in 0 ..< depth {
            let pf = "encoder.layers.\(i)."
            let a = ln(v, pf + "layer_norm1", eps: 1e-6)
            let q = lin(a, pf + "self_attn.q_proj").reshaped(1, n, heads, hd).transposed(0, 2, 1, 3)
            let k = lin(a, pf + "self_attn.k_proj").reshaped(1, n, heads, hd).transposed(0, 2, 1, 3)
            let vv = lin(a, pf + "self_attn.v_proj").reshaped(1, n, heads, hd).transposed(0, 2, 1, 3)
            let o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: vv, scale: 1 / Float(hd).squareRoot(), mask: .none)
            v = v + lin(o.transposed(0, 2, 1, 3).reshaped(n, hidden), pf + "self_attn.out_proj")
            let m = lin(ln(v, pf + "layer_norm2", eps: 1e-6), pf + "mlp.fc1")
            v = v + lin(0.5 * m * (1 + erf(m / Float(2).squareRoot())), pf + "mlp.fc2")
            eval(v)
        }
        v = ln(v, "post_layernorm", eps: 1e-5)
        // 4×4 average pool to 16×16 tokens, Gemma RMS norm, projection
        let t = 16, k = g / t
        let pooled = v.reshaped(t, k, t, k, hidden).mean(axes: [1, 3]).reshaped(t * t, hidden)
        let normed = MLXFast.rmsNorm(pooled, weight: 1 + w["mm_soft_emb_norm.weight"]!, eps: 1e-6)
        let out = matmul(normed, w["mm_input_projection_weight"]!)
        eval(out)
        return out
    }
}
