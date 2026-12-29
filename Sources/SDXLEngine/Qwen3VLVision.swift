// Qwen3-VL vision tower (ViT with interpolated learned positions, 2D RoPE, 2×2 patch merger, DeepStack mergers) and
// image-grounded prompts for the Qwen3-VL text encoders (interleaved M-RoPE, DeepStack injection). Follows ComfyUI's
// comfy/text_encoders/qwen3vl.py + qwen35.py and the SDMLX Suite's Krea grounding.

import Foundation
import MLX

public final class Qwen3VLVision {
    let w: [String: MLXArray]
    let hidden: Int, heads = 16, depth: Int, patch = 16, merge = 2, gridSide: Int
    let deepstackIndexes: [Int]

    /// Loads the "visual." tensors of a Qwen3-VL checkpoint (ComfyUI or HF names).
    /// FP32 by default. QWEN_VISION_BF16=1 (server: --qwen-vision bf16): BF16, ~40 % faster on large images, images change slightly.
    /// `lora`: adapters merged into the dense weights, by module name below "visual." (e.g. "blocks.0.attn.qkv").
    public init(url: URL, lora: [String: [LoRAPair]] = [:]) throws {
        var out: [String: MLXArray] = [:]
        for (k, v) in try loadArrays(url: url) {
            guard let r = k.range(of: "visual.") else { continue }
            out[String(k[r.upperBound...])] = v
        }
        for (name, pairs) in lora {
            guard let wt = out[name + ".weight"] else { continue }
            var d = wt.asType(.float32)
            for p in pairs { d = d + p.delta() }
            out[name + ".weight"] = d.asType(wt.dtype)
        }
        guard let pe = out["patch_embed.proj.weight"], let pos = out["pos_embed.weight"] else {
            throw SDXLError.unsupported("This text encoder has no vision encoder (Qwen3-VL visual): \(url.lastPathComponent)")
        }
        hidden = pe.dim(0)
        out["patch_embed.proj.weight"] = pe.reshaped(hidden, -1)  // [out, C·T·16·16]
        var d = 0
        while out["blocks.\(d).attn.qkv.weight"] != nil { d += 1 }
        depth = d
        gridSide = Int(Double(pos.dim(0)).squareRoot())
        var ds = 0
        while out["deepstack_merger_list.\(ds).linear_fc1.weight"] != nil { ds += 1 }
        deepstackIndexes = ds == 0 ? [] : (depth == 24 ? [5, 11, 17] : [8, 16, 24])
        let vt: DType = ProcessInfo.processInfo.environment["QWEN_VISION_BF16"] == "1" ? .bfloat16 : .float32
        for (k, v) in out { out[k] = v.asType(vt) }
        eval(Array(out.values))
        w = out
    }

    /// Linear layers that are not stored densely (int8 Comfy layers of the MOSS encoder)
    var linears: [String: (MLXArray) -> MLXArray] = [:]

    /// Qwen3.5 vision tower from already-mapped tensors (names below "visual." / "vision_tower."): dense weights in the
    /// HF layout (patch_embed [out, C, T, 16, 16]); `linears` for layers kept quantized.
    public init(weights: [String: MLXArray], linears: [String: (MLXArray) -> MLXArray] = [:]) throws {
        var out = weights
        guard let pe = out["patch_embed.proj.weight"], out["pos_embed.weight"] != nil else {
            throw SDXLError.unsupported("This model has no vision encoder.")
        }
        hidden = pe.dim(0)
        out["patch_embed.proj.weight"] = pe.reshaped(hidden, -1)
        var d = 0
        while out["blocks.\(d).attn.qkv.weight"] != nil || linears["blocks.\(d).attn.qkv"] != nil { d += 1 }
        depth = d
        gridSide = Int(Double(out["pos_embed.weight"]!.dim(0)).squareRoot())
        deepstackIndexes = []
        for (k, v) in out where v.dtype != .int8 && v.dtype != .uint8 && v.dtype != .uint32 { out[k] = v.asType(.float32) }
        eval(Array(out.values))
        w = out
        self.linears = linears
    }

    func lin(_ x: MLXArray, _ name: String) -> MLXArray {
        if let f = linears[name] {
            var y = f(x)
            if let b = w[name + ".bias"] { y = y + b }
            return y
        }
        var y = matmul(x, w[name + ".weight"]!.T)
        if let b = w[name + ".bias"] { y = y + b }
        return y
    }

    func layerNorm(_ x: MLXArray, _ name: String) -> MLXArray {
        MLXFast.layerNorm(x.asType(.float32), weight: w[name + ".weight"]!.asType(.float32), bias: w[name + ".bias"]?.asType(.float32), eps: 1e-6)
            .asType(x.dtype)
    }

    /// ComfyUI smart_resize (factor 32, 3136 ... 12845056 pixels)
    static func smartResize(_ height: Int, _ width: Int) -> (Int, Int) {
        let f = 32.0, minP = 3136.0, maxP = 12_845_056.0
        var h = (Double(height) / f).rounded(.toNearestOrEven) * f, wd = (Double(width) / f).rounded(.toNearestOrEven) * f
        if h * wd > maxP {
            let beta = (Double(height * width) / maxP).squareRoot()
            h = max(f, (Double(height) / beta / f).rounded(.down) * f); wd = max(f, (Double(width) / beta / f).rounded(.down) * f)
        } else if h * wd < minP {
            let beta = (minP / Double(height * width)).squareRoot()
            h = (Double(height) * beta / f).rounded(.up) * f; wd = (Double(width) * beta / f).rounded(.up) * f
        }
        return (Int(h), Int(wd))
    }

    /// Bilinear resize (align_corners = false, no antialias) of [H, W, C] FP32.
    public static func bilinear(_ img: MLXArray, height: Int, width: Int) -> MLXArray {
        let ih = img.dim(0), iw = img.dim(1)
        func coords(_ n: Int, _ inN: Int) -> (MLXArray, MLXArray, MLXArray) {
            let scale = Float(inN) / Float(n)
            let src = (0 ..< n).map { max(0, (Float($0) + 0.5) * scale - 0.5) }
            let i0 = src.map { min(inN - 1, Int($0)) }, i1 = i0.map { min(inN - 1, $0 + 1) }
            let frac = zip(src, i0).map { $0 - Float($1) }
            return (MLXArray(i0.map(Int32.init)), MLXArray(i1.map(Int32.init)), MLXArray(frac))
        }
        let (y0, y1, fy) = coords(height, ih), (x0, x1, fx) = coords(width, iw)
        let top = img.take(y0, axis: 0), bottom = img.take(y1, axis: 0)
        let rows = top + (bottom - top) * fy.reshaped(-1, 1, 1)
        let left = rows.take(x0, axis: 1), right = rows.take(x1, axis: 1)
        return left + (right - left) * fx.reshaped(1, -1, 1)
    }

    /// RGB [H, W, 3] in [0, 1] -> (merged tokens [N, out], DeepStack features, grid (gh, gw) in patches)
    public func encode(_ image: MLXArray) -> (MLXArray, [MLXArray], (Int, Int)) {
        let (hh, ww) = Self.smartResize(image.dim(0), image.dim(1))
        let x = (Self.bilinear(image.asType(.float32), height: hh, width: ww) - 0.5) / 0.5  // [hh, ww, 3]
        let gh = hh / patch, gw = ww / patch
        // patches in merge order: [gh/2, gw/2, 2, 2] x [C, T(2, duplicated), 16, 16]
        let chw = x.transposed(2, 0, 1)  // [3, hh, ww]
        let t2 = stacked([chw, chw], axis: 0)  // [T, C, H, W]
        let p = t2.reshaped(2, 3, gh / 2, 2, patch, gw / 2, 2, patch).transposed(2, 5, 3, 6, 1, 0, 4, 7).reshaped(gh * gw, -1)
        var v = lin(p.asType(w["patch_embed.proj.weight"]!.dtype), "patch_embed.proj")

        // learned positions, bilinearly interpolated on the 48×48 grid, then permuted to merge order
        func lin01(_ n: Int) -> [Float] { (0 ..< n).map { n == 1 ? 0 : Float($0) * Float(gridSide - 1) / Float(n - 1) } }
        let hs = lin01(gh), ws = lin01(gw)
        var idx = [[Int32]](repeating: [], count: 4), wts = [[Float]](repeating: [], count: 4)
        for hv in hs {
            let hf = Int(hv), hc = min(hf + 1, gridSide - 1), dh = hv - Float(hf)
            for wv in ws {
                let wf = Int(wv), wc = min(wf + 1, gridSide - 1), dw = wv - Float(wf)
                idx[0].append(Int32(hf * gridSide + wf)); wts[0].append((1 - dh) * (1 - dw))
                idx[1].append(Int32(hf * gridSide + wc)); wts[1].append((1 - dh) * dw)
                idx[2].append(Int32(hc * gridSide + wf)); wts[2].append(dh * (1 - dw))
                idx[3].append(Int32(hc * gridSide + wc)); wts[3].append(dh * dw)
            }
        }
        let table = w["pos_embed.weight"]!
        var pos = MLXArray.zeros([gh * gw, hidden], dtype: table.dtype)
        for j in 0 ..< 4 { pos = pos + table.take(MLXArray(idx[j]), axis: 0) * MLXArray(wts[j]).asType(table.dtype).reshaped(-1, 1) }
        pos = pos.reshaped(gh / 2, 2, gw / 2, 2, hidden).transposed(0, 2, 1, 3, 4).reshaped(gh * gw, hidden)
        v = v + pos

        // 2D RoPE (row | col frequencies, rotate-half), FP32
        let headDim = hidden / heads, rd = headDim / 2
        let inv = (0 ..< rd / 2).map { 1 / pow(Float(10000), Float(2 * $0) / Float(rd)) }
        var rows: [Float] = [], cols: [Float] = []
        for br in 0 ..< gh / 2 { for bc in 0 ..< gw / 2 { for ir in 0 ..< 2 { for ic in 0 ..< 2 { rows.append(Float(br * 2 + ir)); cols.append(Float(bc * 2 + ic)) } } } }
        let invA = MLXArray(inv).reshaped(1, -1)
        let rot = concatenated([MLXArray(rows).reshaped(-1, 1) * invA, MLXArray(cols).reshaped(-1, 1) * invA], axis: -1)
        let emb = concatenated([rot, rot], axis: -1)  // [N, headDim]
        let rc = cos(emb).reshaped(-1, 1, headDim), rs = sin(emb).reshaped(-1, 1, headDim)
        func rope(_ a: MLXArray) -> MLXArray {
            let f = a.asType(.float32), half = f.split(parts: 2, axis: -1)
            return (f * rc + concatenated([-half[1], half[0]], axis: -1) * rs).asType(a.dtype)
        }
        let n = gh * gw
        var deepstack: [MLXArray] = []
        for i in 0 ..< depth {
            let pfx = "blocks.\(i)."
            let qkv = lin(layerNorm(v, pfx + "norm1"), pfx + "attn.qkv").reshaped(n, 3, heads, headDim)
            let q = rope(qkv[0..., 0]), k = rope(qkv[0..., 1]), vv = qkv[0..., 2]
            let o = MLXFast.scaledDotProductAttention(queries: q.transposed(1, 0, 2).expandedDimensions(axis: 0),
                                                      keys: k.transposed(1, 0, 2).expandedDimensions(axis: 0),
                                                      values: vv.transposed(1, 0, 2).expandedDimensions(axis: 0),
                                                      scale: 1 / Float(headDim).squareRoot(), mask: .none)
            v = v + lin(o[0].transposed(1, 0, 2).reshaped(n, hidden), pfx + "attn.proj")
            v = v + lin(geluTanh(lin(layerNorm(v, pfx + "norm2"), pfx + "mlp.linear_fc1")), pfx + "mlp.linear_fc2")
            if let di = deepstackIndexes.firstIndex(of: i) {
                let m = "deepstack_merger_list.\(di)."
                let merged = layerNorm(v.reshaped(-1, hidden * 4), m + "norm")
                deepstack.append(lin(geluExact(lin(merged, m + "linear_fc1")), m + "linear_fc2"))
            }
            eval(v)
        }
        let merged = layerNorm(v, "merger.norm").reshaped(-1, hidden * 4)
        let out = lin(geluExact(lin(merged, "merger.linear_fc1")), "merger.linear_fc2")
        eval(out)
        return (out, deepstack, (gh, gw))
    }
}

@inline(__always) func geluExact(_ x: MLXArray) -> MLXArray {
    let f = x.asType(.float32)
    return (0.5 * f * (1 + erf(f / Float(2).squareRoot()))).asType(x.dtype)
}

extension Qwen3VLVision {
    /// Splices the image tokens into the prompt embeddings [1, L, D] and builds the interleaved M-RoPE tables and the
    /// DeepStack additions. `spans`: the image token runs of the prompt; `visual`: `encode` output per span.
    static func ground(_ embeddings: MLXArray, spans: [(start: Int, count: Int, gh: Int, gw: Int)], visual: [(MLXArray, [MLXArray], (Int, Int))],
                       headDim: Int, ropeBase: Float) -> (x: MLXArray, rc: MLXArray, rs: MLXArray, deep: [MLXArray], nextPosition: Int) {
        let l = embeddings.dim(1)
        var x = embeddings
        // embeddings with the image tokens spliced in
        var parts: [MLXArray] = [], cursor = 0
        for (s, v) in zip(spans, visual) {
            if s.start > cursor { parts.append(x[0..., cursor ..< s.start]) }
            parts.append(v.0.asType(x.dtype).expandedDimensions(axis: 0))
            cursor = s.start + s.count
        }
        if cursor < l { parts.append(x[0..., cursor...]) }
        if !spans.isEmpty { x = concatenated(parts, axis: 1) }
        // M-RoPE positions [3, L] (ComfyUI qwen2vl_mrope_position_ids)
        var pos = [[Float]](repeating: (0 ..< l).map(Float.init), count: 3)
        var offset = 0
        for s in spans {
            let end = s.start + s.count, maxLen = max(s.gh, s.gw) / 2, base = s.start + offset
            for i in end ..< l { for a in 0 ..< 3 { pos[a][i] = Float(base + maxLen + (i - end)) } }
            let mh = s.gh / 2, mw = s.gw / 2
            for j in 0 ..< s.count {
                pos[0][s.start + j] = Float(base)
                pos[1][s.start + j] = Float(base + j / mw)
                pos[2][s.start + j] = Float(base + j % mw)
            }
            _ = mh
            offset += maxLen - s.count
        }
        // interleaved M-RoPE frequencies: T by default, H on d % 3 == 1, W on d % 3 == 2 (d < 60)
        let half = headDim / 2
        let inv = (0 ..< half).map { 1 / pow(ropeBase, Float(2 * $0) / Float(headDim)) }
        var freqs = [Float](repeating: 0, count: l * half)
        for i in 0 ..< l {
            for d in 0 ..< half {
                let axis = d < 60 ? (d % 3 == 1 ? 1 : (d % 3 == 2 ? 2 : 0)) : 0
                freqs[i * half + d] = pos[axis][i] * inv[d]
            }
        }
        let f = MLXArray(freqs, [l, half])
        let emb = concatenated([f, f], axis: -1)
        let rc = cos(emb), rs = sin(emb)
        // DeepStack additions per layer (0, 1, 2), scattered to the image positions
        var deep: [MLXArray] = []
        if !spans.isEmpty {
            for li in 0 ..< (visual.first?.1.count ?? 0) {
                var add = [MLXArray](), c = 0
                for (s, v) in zip(spans, visual) {
                    if s.start > c { add.append(MLXArray.zeros([s.start - c, x.dim(2)], dtype: x.dtype)) }
                    add.append(v.1[li].asType(x.dtype)); c = s.start + s.count
                }
                if c < l { add.append(MLXArray.zeros([l - c, x.dim(2)], dtype: x.dtype)) }
                deep.append(concatenated(add, axis: 0).expandedDimensions(axis: 0))
            }
        }
        return (x, rc, rs, deep, l == 0 ? 0 : Int(pos[0][l - 1]) + 1)
    }
}

extension ZImageTextEncoder {
    struct GroundedInputs {
        let x: MLXArray, rc: MLXArray, rs: MLXArray
        let deep: [MLXArray]
        let ids: [Int32]
        /// M-RoPE position of the next token (text after the prompt: all three axes equal)
        let nextPosition: Int
    }

    /// Embeddings (image tokens spliced in), M-RoPE tables and DeepStack additions of an image-grounded chat text.
    func groundedInputs(text: String, images: [MLXArray], vision: Qwen3VLVision) -> GroundedInputs {
        var visual: [(MLXArray, [MLXArray], (Int, Int))] = images.map { vision.encode($0) }
        let raw = tokenizer.encode(text)
        var ids: [Int32] = [], spans: [(start: Int, count: Int, gh: Int, gw: Int)] = []
        for tok in raw {
            if tok == 151655, spans.count < visual.count {
                let (gh, gw) = visual[spans.count].2
                spans.append((ids.count, gh * gw / 4, gh, gw))
                ids += Array(repeating: tok, count: gh * gw / 4)
            } else { ids.append(tok) }
        }
        visual = Array(visual.prefix(spans.count))
        let x = w["embed_tokens.weight"]!.rows(MLXArray(ids)).reshaped(1, ids.count, -1)
        let g = Qwen3VLVision.ground(x, spans: spans, visual: visual, headDim: headDim, ropeBase: ropeBase)
        return GroundedInputs(x: g.x, rc: g.rc, rs: g.rs, deep: g.deep, ids: ids, nextPosition: g.nextPosition)
    }

    /// Hidden states of an image-grounded prompt. `text` is the full chat text with one
    /// "<|vision_start|><|image_pad|><|vision_end|>" block per image; each <|image_pad|> becomes the image's tokens.
    /// Returns the states after the wanted layers and the token ids (after expansion).
    func groundedHiddenStates(text: String, images: [MLXArray], vision: Qwen3VLVision, layers wanted: [Int]) -> ([MLXArray], [Int32]) {
        let g = groundedInputs(text: text, images: images, vision: vision)
        var x = g.x
        let ids = g.ids, l = ids.count, deep = g.deep, rc = g.rc, rs = g.rs
        func rope(_ v: MLXArray) -> MLXArray {
            let fv = v.asType(.float32), halves = fv.split(parts: 2, axis: -1)
            return (fv * rc + concatenated([-halves[1], halves[0]], axis: -1) * rs).asType(v.dtype)
        }
        var outs: [MLXArray] = []
        for i in 0 ... (wanted.max() ?? outputLayer) {
            let p = "layers.\(i)."
            let h = rmsNormF32(x, w.vector(p + "input_layernorm.weight"))
            let q = rope(rmsNormF32(w.linear(h, p + "self_attn.q_proj").reshaped(1, l, heads, headDim), w.vector(p + "self_attn.q_norm.weight")).transposed(0, 2, 1, 3))
            let k = rope(rmsNormF32(w.linear(h, p + "self_attn.k_proj").reshaped(1, l, kvHeads, headDim), w.vector(p + "self_attn.k_norm.weight")).transposed(0, 2, 1, 3))
            let v = w.linear(h, p + "self_attn.v_proj").reshaped(1, l, kvHeads, headDim).transposed(0, 2, 1, 3)
            let a = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(headDim).squareRoot(), mask: .causal)
            x = x + w.linear(a.transposed(0, 2, 1, 3).reshaped(1, l, -1), p + "self_attn.o_proj")
            let y = rmsNormF32(x, w.vector(p + "post_attention_layernorm.weight"))
            x = x + w.linear(siluF(w.linear(y, p + "mlp.gate_proj")) * w.linear(y, p + "mlp.up_proj"), p + "mlp.down_proj")
            if i < deep.count { x = x + deep[i] }
            eval(x)
            if wanted.contains(i) { outs.append(x) }
        }
        return (outs, ids)
    }

    /// Krea 2 conditioning with reference images in the prompt (ComfyUI TextEncodeQwenImageEditPlus template or the
    /// SDMLX grounding templates); same 12 taps and prefix trim as `krea2Context`.
    public func krea2GroundedContext(_ text: String, images: [MLXArray], vision: Qwen3VLVision) -> MLXArray {
        let taps = stride(from: 1, through: 34, by: 3).map { $0 }
        let (outs, ids) = groundedHiddenStates(text: text, images: images, vision: vision, layers: taps)
        var starts = 0, templateEnd = 0
        for (i, id) in ids.enumerated() where id == 151644 && starts < 2 { templateEnd = i; starts += 1 }
        if ids.count > templateEnd + 3, ids[templateEnd + 1] == 872, ids[templateEnd + 2] == 198 { templateEnd += 3 }
        let t = ids.count - templateEnd
        return MLX.stacked(outs.map { $0[0..., templateEnd...] }, axis: 2).reshaped(1, t, -1)
    }
}
