// Krea 2 in Swift, following ComfyUI's comfy/ldm/krea2: a single-stream DiT (6144 wide, 28 blocks, GQA 48/12 heads,
// sigmoid-gated attention, SwiGLU, AdaLN-single modulation, 3-axis RoPE theta 1000, patch 2 on 16-channel latents).
// Text: Qwen3-VL-4B hidden states 2, 5, ..., 35 (12 taps), fused by the model's own txtfusion adapter.
// VAE: the Qwen Image / Wan 2.1 VAE (16 channels, /8), here for single images.

import Foundation
import MLX

@inline(__always) func geluTanh(_ x: MLXArray) -> MLXArray {
    0.5 * x * (1 + tanh(Float(0.7978845608028654) * (x + 0.044715 * x * x * x)))
}

public final class Krea2Transformer {
    var w: [String: StoredWeight]
    var base: [String: StoredWeight]
    let features: Int, heads: Int, kvHeads: Int, layers: Int
    let headDim = 128, channels = 16, patch = 2
    let txtLayers: Int, txtDim: Int, txtHeads: Int
    let dtype: DType = .bfloat16
    let axes: [Int]
    private var projections: AneProjectionCache?
    private var onePlus: [String: MLXArray] = [:]

    public init(url: URL) throws {
        var weights = try BlockStream.transformerWeights(url, quantizeFP8: true)
        guard let first = weights["first.weight"], let proj = weights["txtfusion.projector.weight"] else {
            throw SDXLError.unsupported("Expected a Krea 2 model: \(url.lastPathComponent)")
        }
        for (k, v) in weights {
            try RunCancellation.check()
            if case .dense(let a) = v, a.ndim >= 1, a.dtype != .bfloat16 { let c = a.asType(.bfloat16); eval(c); weights[k] = .dense(c) }
        }
        try Int8GPU.convert(&weights)
        w = weights
        base = weights
        features = first.shape[0]
        heads = weights["blocks.0.attn.wq.weight"]!.shape[0] / headDim
        kvHeads = weights["blocks.0.attn.wk.weight"]!.shape[0] / headDim
        var n = 0
        while weights["blocks.\(n).mod.lin"] != nil { n += 1 }
        layers = n
        txtLayers = proj.shape[1]
        txtDim = weights["txtfusion.layerwise_blocks.0.prenorm.scale"]!.shape[0]
        txtHeads = weights["txtfusion.layerwise_blocks.0.attn.wq.weight"]!.shape[0] / headDim
        axes = [headDim - 12 * (headDim / 16), 6 * (headDim / 16), 6 * (headDim / 16)]
        for v in w.values { v.evaluate() }
    }

    public static func isKrea2(_ url: URL) -> Bool {
        func matches(_ shape: (String) -> [Int]?) -> Bool {
            shape("txtfusion.projector.weight") == [1, 12] && shape("blocks.0.mod.lin") == [36864]
                && shape("first.weight") == [6144, 64] && shape("last.linear.weight") == [64, 6144]
        }
        if GGUFFile.isGGUF(url) {
            guard let g = try? GGUFFile(url: url) else { return false }
            return matches { g.tensor($0)?.shape }
        }
        // Avoid parsing unrelated model headers in full. BlockStream checks
        // tensor offsets against the file length without loading any weights.
        guard safetensorsHeader(url)?.contains("txtfusion.projector.weight") == true,
              let index = try? BlockStream(url: url) else { return false }
        return ["", "model.diffusion_model.", "diffusion_model."].contains { prefix in
            matches { index.shape(prefix + $0) }
        }
    }

    /// HF and Comfy Qwen3-VL layouts. Both 4B and 8B have 36 language layers,
    /// but Krea 2 expects 2560 features and a vision tower for grounded edits.
    public static func isTextEncoder(_ url: URL) -> Bool {
        guard let index = try? BlockStream(url: url) else { return false }
        return isTextEncoder(index)
    }

    public static func isTextEncoder(_ index: BlockStream) -> Bool {
        return ["", "model.", "qwen3vl_4b.transformer.model.", "text_encoders.qwen3vl_4b.transformer.model."].contains { p in
            let text = p + (index.has(p + "language_model.embed_tokens.weight") ? "language_model." : "")
            return index.shape(text + "layers.35.input_layernorm.weight") == [2560]
                && index.has(text + "embed_tokens.weight") && index.has(p + "visual.patch_embed.proj.weight")
                && index.has(p + "visual.pos_embed.weight") && index.has(p + "visual.blocks.0.attn.qkv.weight")
        }
    }

    private var applied: (id: String, counts: (Int, Int))?

    /// `id` identifies the adapter set: the same set is not applied (merged) again.
    func setLoRAs(_ loras: [String: [LoRAPair]], id: String = UUID().uuidString) -> (Int, Int) {
        if let a = applied, a.id == id { return a.counts }
        defer { applied = (id, (lastApplied, lastUnmatched)) }
        referenceKV = nil  // computed with the previous LoRAs
        w = base
        let known = base.keys.filter { $0.hasSuffix(".weight") }.map { String($0.dropLast(7)) }
        var applied = 0, unmatched = 0
        for (key, pairs) in FlowLoRA.resolveKohya(Self.fromDiffusers(loras), known: known) {
            if let b = base[key + ".weight"] { w[key + ".weight"] = b.withLoRA(pairs); applied += 1 } else { unmatched += 1 }
        }
        lastApplied = applied; lastUnmatched = unmatched
        return (applied, unmatched)
    }
    private var lastApplied = 0, lastUnmatched = 0

    /// Diffusers module names (transformer_blocks.N.attn.to_q, text_fusion..., ff.gate) -> ComfyUI names (comfy.utils.krea2_to_diffusers)
    static func fromDiffusers(_ loras: [String: [LoRAPair]]) -> [String: [LoRAPair]] {
        let block: [(String, String)] = [("attn.to_q", "attn.wq"), ("attn.to_k", "attn.wk"), ("attn.to_v", "attn.wv"),
                                         ("attn.to_gate", "attn.gate"), ("attn.to_out.0", "attn.wo"), ("attn.to_out", "attn.wo"),
                                         ("ff.gate", "mlp.gate"), ("ff.up", "mlp.up"), ("ff.down", "mlp.down")]
        let basic: [String: String] = ["img_in": "first", "time_embed.linear_1": "tmlp.0", "time_embed.linear_2": "tmlp.2",
                                       "time_mod_proj": "tproj.1", "txt_in.linear_1": "txtmlp.1", "txt_in.linear_2": "txtmlp.3",
                                       "text_fusion.projector": "txtfusion.projector", "final_layer.linear": "last.linear"]
        var out: [String: [LoRAPair]] = [:]
        for (k, v) in loras {
            var key = k
            if let b = basic[key] { key = b } else {
                for (d, c) in [("transformer_blocks.", "blocks."), ("text_fusion.", "txtfusion.")] where key.hasPrefix(d) {
                    key = c + key.dropFirst(d.count)
                    for (from, to) in block where key.hasSuffix("." + from) { key = String(key.dropLast(from.count)) + to; break }
                    break
                }
            }
            out[key, default: []] += v
        }
        return out
    }

    func prepareNeuralEngine(policy: MemoryPolicy) {
        let next = AneProjectionCache.prepared(projections, for: .krea2, policy: policy)
        if next !== projections { referenceKV = nil }
        projections = next
    }

    func lin(_ x: MLXArray, _ name: String, bias: Bool = false) -> MLXArray {
        // Fuse a single runtime LoRA into the INT8 output. Keep bias and adapter stacks in their original order.
        if Int8GPU.enabled, !bias, case .lora(let base, let pairs)? = w[name + ".weight"],
           pairs.count == 1, Int8GPU.parts(base) != nil {
            let delta = pairs[0].apply(x)
            return Int8GPU.linear(x, base, adding: delta) ?? (base.linear(x) + delta)
        }
        return w.linear(x, name, bias: bias, ane: projections)
    }

    /// RMSNorm with the (1 + scale) convention, FP32.
    func norm(_ x: MLXArray, _ name: String, eps: Float = 1e-5) -> MLXArray {
        if onePlus[name] == nil { onePlus[name] = w.vector(name) + 1 }
        return MLXFast.rmsNorm(x.asType(.float32), weight: onePlus[name]!, eps: eps)
    }

    /// Sigmoid-gated GQA attention with per-head QK norm; RoPE when angles are given. x [B, L, D] (BF16).
    /// `extraKV`: keys/values appended after the sequence's own (cached references); `capture` receives this call's K/V.
    func attention(_ x: MLXArray, _ p: String, heads h: Int, kvHeads kv: Int, rope: (MLXArray, MLXArray)?,
                   mask: MLXFast.ScaledDotProductAttentionMaskMode = .none, extraKV: (MLXArray, MLXArray)? = nil,
                   capture: ((MLXArray, MLXArray)) -> Void = { _ in }) -> MLXArray {
        let b = x.dim(0), l = x.dim(1)
        var q = norm(lin(x, p + "wq").reshaped(b, l, h, headDim), p + "qknorm.qnorm.scale").asType(dtype)
        var k = norm(lin(x, p + "wk").reshaped(b, l, kv, headDim), p + "qknorm.knorm.scale").asType(dtype)
        let v = lin(x, p + "wv").reshaped(b, l, kv, headDim)
        let gate = lin(x, p + "gate")
        if let (rc, rs) = rope {
            q = Qwen21Transformer.applyRope(q, cos: rc, sin: rs)
            k = Qwen21Transformer.applyRope(k, cos: rc, sin: rs)
        }
        var kt = k.transposed(0, 2, 1, 3), vt = v.transposed(0, 2, 1, 3)
        capture((kt, vt))
        if let (ek, ev) = extraKV { kt = concatenated([kt, ek.asType(kt.dtype)], axis: 2); vt = concatenated([vt, ev.asType(vt.dtype)], axis: 2) }
        let o = MLXFast.scaledDotProductAttention(queries: q.transposed(0, 2, 1, 3), keys: kt, values: vt,
                                                  scale: 1 / Float(headDim).squareRoot(), mask: mask)
            .transposed(0, 2, 1, 3).reshaped(b, l, h * headDim)
        return lin(o * sigmoid(gate), p + "wo")
    }

    func mlp(_ x: MLXArray, _ p: String) -> MLXArray {
        lin(siluF(lin(x, p + "gate")) * lin(x, p + "up"), p + "down")
    }

    func fusionBlock(_ x: MLXArray, _ p: String) -> MLXArray {
        var x = x
        x = x + attention(norm(x, p + "prenorm.scale").asType(dtype), p + "attn.", heads: txtHeads, kvHeads: txtHeads, rope: nil).asType(.float32)
        x = x + mlp(norm(x, p + "postnorm.scale").asType(dtype), p + "mlp.").asType(.float32)
        return x
    }

    /// context [1, T, txtLayers·txtDim] -> fused text tokens [1, T, features] (FP32)
    func text(_ context: MLXArray) -> MLXArray {
        let t = context.dim(1)
        // layerwise blocks attend across the 12 taps of each token (batch = tokens)
        var x = context.asType(.float32).reshaped(t, txtLayers, txtDim)
        for i in 0 ..< 2 { x = fusionBlock(x, "txtfusion.layerwise_blocks.\(i)."); eval(x) }
        x = lin(x.transposed(0, 2, 1).asType(dtype), "txtfusion.projector").reshaped(1, t, txtDim).asType(.float32)
        for i in 0 ..< 2 { x = fusionBlock(x, "txtfusion.refiner_blocks.\(i)."); eval(x) }
        let h = lin(norm(x, "txtmlp.0.scale").asType(dtype), "txtmlp.1", bias: true)
        return lin(geluTanh(h), "txtmlp.3", bias: true).asType(.float32)
    }

    /// RoPE angles for ids [L, 3] -> [L, headDim/2] (ComfyUI EmbedND, theta 1000)
    func ropeAngles(_ ids: [[Float]]) -> MLXArray {
        var parts: [MLXArray] = []
        for (axis, d) in axes.enumerated() {
            let omega = MLXArray((0 ..< d / 2).map { 1 / pow(Float(1000), Float(2 * $0) / Float(d)) })
            parts.append(MLXArray(ids.map { $0[axis] }).reshaped(-1, 1) * omega.reshaped(1, -1))
        }
        return concatenated(parts, axis: -1)
    }

    /// Patchified reference tokens [1, N, 64] and their positions ([i+1, row, col], optionally centred on the target grid).
    func packReferences(_ refs: Krea2References, targetGrid: (Int, Int)) -> (MLXArray, [[Float]], [(Int, Int)]) {
        var tokens: [MLXArray] = [], grids: [(Int, Int)] = []
        let cycle = refs.mode != .identity
        for r0 in refs.latents {
            var r = r0[0 ..< 1].asType(dtype)
            // odd sizes: Ostris pads circularly (first row/col), Identity Edit replicates the last one
            if r.dim(2) % 2 == 1 { r = concatenated([r, cycle ? r[0..., 0..., ..<1] : r[0..., 0..., (r.dim(2) - 1)...]], axis: 2) }
            if r.dim(3) % 2 == 1 { r = concatenated([r, cycle ? r[0..., 0..., 0..., ..<1] : r[0..., 0..., 0..., (r.dim(3) - 1)...]], axis: 3) }
            let gh = r.dim(2) / 2, gw = r.dim(3) / 2
            tokens.append(r.reshaped(1, channels, gh, 2, gw, 2).transposed(0, 2, 4, 1, 3, 5).reshaped(1, gh * gw, channels * 4))
            grids.append((gh, gw))
        }
        return (concatenated(tokens, axis: 1), refs.positions(grids: grids, targetGrid: targetGrid), grids)
    }

    func timeVectors(_ sigma: Float) -> (MLXArray, MLXArray) {
        let half = 128
        let freqs = exp(-log(Float(10000)) * MLXArray(0 ..< half).asType(.float32) / Float(half))
        let args = MLXArray([sigma * 1000]).reshaped(1, 1) * freqs.reshaped(1, half)
        let tEmb = concatenated([cos(args), sin(args)], axis: -1).asType(dtype)
        let tv = lin(geluTanh(lin(tEmb, "tmlp.0", bias: true)), "tmlp.2", bias: true)  // [1, F]
        return (tv, lin(geluTanh(tv), "tproj.1", bias: true).asType(.float32))  // [1, 6F]
    }

    /// One block; `mods` gives the modulation per token segment ([(length, tvec)]).
    func block(_ x: MLXArray, _ i: Int, mods: [(Int, MLXArray)], rope: (MLXArray, MLXArray), mask: MLXFast.ScaledDotProductAttentionMaskMode = .none,
               extraKV: (MLXArray, MLXArray)? = nil, capture: ((MLXArray, MLXArray)) -> Void = { _ in }) -> MLXArray {
        let p = "blocks.\(i)."
        let lin6 = w.vector(p + "mod.lin").reshaped(1, -1)
        let ms = mods.map { (n, tv) in ((lin6 + tv).split(parts: 6, axis: -1).map { $0.reshaped(1, 1, -1) }, n) }
        func seg(_ a: MLXArray, _ f: ([MLXArray]) -> (MLXArray, MLXArray)) -> MLXArray {
            if ms.count == 1 { let (sc, sh) = f(ms[0].0); return (1 + sc) * a + sh }
            var parts: [MLXArray] = [], o = 0
            for (m, n) in ms { let (sc, sh) = f(m); parts.append((1 + sc) * a[0..., o ..< o + n] + sh); o += n }
            return concatenated(parts, axis: 1)
        }
        func gated(_ a: MLXArray, _ g: Int) -> MLXArray {
            if ms.count == 1 { return ms[0].0[g] * a }
            var parts: [MLXArray] = [], o = 0
            for (m, n) in ms { parts.append(m[g] * a[0..., o ..< o + n]); o += n }
            return concatenated(parts, axis: 1)
        }
        var x = x
        let pre = seg(norm(x, p + "prenorm.scale")) { ($0[0], $0[1]) }.asType(dtype)
        x = x + gated(attention(pre, p + "attn.", heads: heads, kvHeads: kvHeads, rope: rope, mask: mask, extraKV: extraKV, capture: capture).asType(.float32), 2)
        let post = seg(norm(x, p + "postnorm.scale")) { ($0[3], $0[4]) }.asType(dtype)
        return x + gated(mlp(post, p + "mlp.").asType(.float32), 5)
    }

    /// Cached reference K/V (ReID / Ostris cached): references alone at t = 0 through all blocks.
    var referenceKV: (key: String, kv: [(MLXArray, MLXArray)])?

    /// latent [1, 16, H, W] (Wan 2.1 normalized), sigma, context [1, T, 12·2560] -> velocity [1, 16, H, W] FP32
    public func callAsFunction(_ latent: MLXArray, sigma: Float, context: MLXArray, references: Krea2References? = nil,
                               skipLayers: Set<Int> = [], control: MLXArray? = nil) -> MLXArray {
        let hh = latent.dim(2), ww = latent.dim(3)
        let h = hh / patch, wd = ww / patch, n = h * wd
        let img0 = latent.asType(dtype).reshaped(1, channels, h, patch, wd, patch).transposed(0, 2, 4, 1, 3, 5).reshaped(1, n, channels * patch * patch)
        var img = lin(img0, "first", bias: true).asType(.float32)
        if let control { img = img + control }
        let (tv, tvec) = timeVectors(sigma)

        let txt = text(context)
        let t = txt.dim(1)
        let txtIds: [[Float]] = Array(repeating: [0, 0, 0], count: t)
        var imgIds: [[Float]] = []
        for y in 0 ..< h { for xx in 0 ..< wd { imgIds.append([0, Float(y), Float(xx)]) } }
        func rope(_ ids: [[Float]]) -> (MLXArray, MLXArray) { let a = ropeAngles(ids); return (cos(a), sin(a)) }

        var x: MLXArray, start = t
        if let refs = references, !refs.latents.isEmpty {
            let (tokens, refIds, grids) = packReferences(refs, targetGrid: (h, wd))
            let ref = lin(tokens, "first", bias: true).asType(.float32)
            let nr = ref.dim(1)
            switch refs.mode {
            case .timestepZero:
                // [txt, target, refs]; the references see the t = 0 modulation (ComfyUI index_timestep_zero, Ostris joint)
                let (_, tvec0) = timeVectors(0)
                x = concatenated([txt, img, ref], axis: 1)
                let r = rope(txtIds + imgIds + refIds)
                for i in 0 ..< layers where !skipLayers.contains(i) {
                    if RunCancellation.requested { return latent }
                    x = block(x, i, mods: [(t + n, tvec), (nr, tvec0)], rope: r)
                    eval(x)
                }
            case .identity:
                // [txt, refs, target], optional logit boost of the reference keys for target queries
                x = concatenated([txt, ref, img], axis: 1)
                start = t + nr
                let r = rope(txtIds + refIds + imgIds)
                var mask: MLXFast.ScaledDotProductAttentionMaskMode = .none
                if let bias = refs.bias(textLength: t, grids: grids, targetLength: n) { mask = .array(bias.asType(dtype)) }
                for i in 0 ..< layers where !skipLayers.contains(i) {
                    if RunCancellation.requested { return latent }
                    x = block(x, i, mods: [(t + nr + n, tvec)], rope: r, mask: mask)
                    eval(x)
                }
            case .cached:
                let key = refs.latents.map { "\($0.shape)\($0.sum().item(Float.self))" }.joined(separator: "|")
                    + (refs.registered ? "@\(h)x\(wd)" : "")
                if referenceKV?.key != key {
                    let (_, tvec0) = timeVectors(0)
                    var v = ref, kv: [(MLXArray, MLXArray)] = []
                    let rr = rope(refIds)
                    for i in 0 ..< layers {
                        if RunCancellation.requested { return latent }
                        v = block(v, i, mods: [(nr, tvec0)], rope: rr) { kv.append(($0.0, $0.1)); eval($0.0, $0.1) }
                        eval(v)
                    }
                    referenceKV = (key, kv)
                }
                x = concatenated([txt, img], axis: 1)
                let r = rope(txtIds + imgIds)
                for i in 0 ..< layers where !skipLayers.contains(i) {
                    if RunCancellation.requested { return latent }
                    x = block(x, i, mods: [(t + n, tvec)], rope: r, extraKV: referenceKV!.kv[i])
                    eval(x)
                }
            }
        } else {
            x = concatenated([txt, img], axis: 1)
            let r = rope(txtIds + imgIds)
            for i in 0 ..< layers where !skipLayers.contains(i) {
                if RunCancellation.requested { return latent }
                x = block(x, i, mods: [(t + n, tvec)], rope: r)
                eval(x)
            }
        }
        let lm = w.vector("last.modulation.lin") + tv.asType(.float32)  // [2, F]
        let scale = lm[0].reshaped(1, 1, -1), shift = lm[1].reshaped(1, 1, -1)
        let y = lin(((1 + scale) * norm(x[0..., start ..< (start + n)], "last.norm.scale") + shift).asType(dtype), "last.linear", bias: true)
        return y.asType(.float32).reshaped(1, h, wd, channels, patch, patch).transposed(0, 3, 1, 4, 2, 5).reshaped(1, channels, hh, ww)
    }
}

/// Reference images for Krea 2 (Ostris / Identity Edit / ComfyUI index_timestep_zero). Latents are normalized [1, 16, h, w].
public struct Krea2References {
    public enum Mode { case timestepZero, identity, cached }
    public var latents: [MLXArray]
    public var mode: Mode
    public var centered = false
    /// AnyPaint: reference positions spread over the whole target grid instead of starting at (0, 0)
    public var registered = false
    public var boost: Float = 1, boostA: Float = 1
    /// comfyui-krea2edit 2.0 ref_position (last reference) / ref_position_a (earlier references): on the target grid as
    /// trained, right of the target (and of earlier `beside` references), or all tokens on the target's centre.
    public enum Placement: String { case aligned, beside, bag }
    public var placement = Placement.aligned, placementA = Placement.aligned
    /// spatial mask for the last reference's boost ([1, H, W] or [H, W])
    public var boostMask: MLXArray?
    public init(latents: [MLXArray], mode: Mode) { self.latents = latents; self.mode = mode }

    /// Positions [reference number, row, column] of all reference tokens, reference after reference.
    public func positions(grids: [(Int, Int)], targetGrid: (Int, Int)) -> [[Float]] {
        var ids: [[Float]] = []
        var besideX = Float(targetGrid.1)  // next free column right of the target
        for (i, (gh, gw)) in grids.enumerated() {
            let frame = Float(i + 1)
            if registered {
                // AnyPaint: the reference lies over the whole target canvas (token centres, bbox [0, 0, 1, 1])
                let sy = Float(targetGrid.0) / Float(gh), sx = Float(targetGrid.1) / Float(gw)
                for y in 0 ..< gh { for x in 0 ..< gw { ids.append([frame, (Float(y) + 0.5) * sy - 0.5, (Float(x) + 0.5) * sx - 0.5]) } }
                continue
            }
            let oy: Float = centered ? max(0, Float(targetGrid.0 - gh) / 2) : 0, ox: Float = centered ? max(0, Float(targetGrid.1 - gw) / 2) : 0
            switch i == grids.count - 1 ? placement : placementA {
            case .aligned:
                for y in 0 ..< gh { for x in 0 ..< gw { ids.append([frame, Float(y) + oy, Float(x) + ox]) } }
            case .beside:
                for y in 0 ..< gh { for x in 0 ..< gw { ids.append([frame, Float(y) + oy, Float(x) + besideX]) } }
                besideX += Float(gw)
            case .bag:
                ids += Array(repeating: [frame, Float(targetGrid.0 - 1) / 2, Float(targetGrid.1 - 1) / 2], count: gh * gw)
            }
        }
        return ids
    }

    /// Logit bias for target queries over reference keys: log(boost) (last reference: `boost`, others: `boostA`).
    func bias(textLength: Int, grids: [(Int, Int)], targetLength: Int) -> MLXArray? {
        let boosts = Array(repeating: boostA, count: max(0, grids.count - 1)) + [boost]
        if boosts.allSatisfy({ $0 == 1 }) { return nil }
        let lengths = grids.map { $0.0 * $0.1 }
        let start = textLength + lengths.reduce(0, +)
        var row = [Float](repeating: 0, count: start + targetLength)
        var offset = textLength
        for (i, (len, b)) in zip(lengths, boosts).enumerated() {
            var cols = [Bool](repeating: true, count: len)
            if i == grids.count - 1, var m = boostMask {
                if m.ndim == 2 { m = m.expandedDimensions(axis: 0) }
                // area resize to the reference grid, > 0.5
                let g = MaskOps.area(m[0 ..< 1].asType(.float32), height: grids[i].0, width: grids[i].1).reshaped(-1).asArray(Float.self)
                cols = g.map { $0 > 0.5 }
            }
            for j in 0 ..< len where cols[j] { row[offset + j] = log(max(b, 1e-4)) }
            offset += len
        }
        let total = row.count
        let query = (MLXArray(0 ..< total) .>= MLXArray(Int32(start))).asType(.float32)
        return query.reshaped(1, 1, total, 1) * MLXArray(row).reshaped(1, 1, 1, total)
    }
}

// MARK: - Qwen Image / Wan 2.1 VAE (single frame)

public final class WanImageVAE {
    static let mean: [Float] = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
                                0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921]
    static let std: [Float] = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
                               3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.916]
    let w: [String: MLXArray]
    let dtype: DType = ProcessInfo.processInfo.environment["WAN_VAE_BF16"] == "1" ? .bfloat16 : .float32

    public static func isWanImageVAE(_ url: URL) -> Bool {
        guard let h = safetensorsHeader(url) else { return false }
        if h.contains("decoder.up_blocks.") && h.contains("\"post_quant_conv.weight\"") && h.contains("[16,16,1,1,1]") { return true }
        return h.contains("decoder.upsamples.") && h.contains("\"conv2.weight\"") && h.contains("[16,16,1,1,1]")
    }

    /// Diffusers AutoencoderKLQwenImage key -> original Wan 2.1 key (the layout this class reads).
    static func wanKey(_ k: String) -> String {
        var parts = k.split(separator: ".").map(String.init)
        func resnet(_ rest: [String]) -> [String] {
            let map = ["norm1": ["residual", "0"], "conv1": ["residual", "2"], "norm2": ["residual", "3"],
                       "conv2": ["residual", "6"], "conv_shortcut": ["shortcut"]]
            guard let first = rest.first, let m = map[first] else { return rest }
            return m + rest.dropFirst()
        }
        switch parts.first {
        case "quant_conv": parts[0] = "conv1"
        case "post_quant_conv": parts[0] = "conv2"
        case "encoder", "decoder":
            let side = parts[0], rest = Array(parts.dropFirst())
            switch rest.first {
            case "conv_in": parts = [side, "conv1"] + rest.dropFirst()
            case "norm_out": parts = [side, "head", "0"] + rest.dropFirst()
            case "conv_out": parts = [side, "head", "2"] + rest.dropFirst()
            case "mid_block":
                // mid_block.resnets.0 -> middle.0, attentions.0 -> middle.1, resnets.1 -> middle.2
                guard rest.count > 3, let i = Int(rest[2]) else { break }
                if rest[1] == "attentions" { parts = [side, "middle", "1"] + rest.dropFirst(3) }
                else { parts = [side, "middle", String(i * 2)] + resnet(Array(rest.dropFirst(3))) }
            case "down_blocks":
                guard rest.count > 2 else { break }
                parts = [side, "downsamples", rest[1]] + resnet(Array(rest.dropFirst(2)))
            case "up_blocks":
                // up_blocks.b.resnets.r -> upsamples.(4b + r), up_blocks.b.upsamplers.0 -> upsamples.(4b + 3)
                guard rest.count > 4, let b = Int(rest[1]), let r = Int(rest[3]) else { break }
                let idx = rest[2] == "upsamplers" ? 4 * b + 3 : 4 * b + r
                parts = [side, "upsamples", String(idx)] + resnet(Array(rest.dropFirst(4)))
            default: break
            }
        default: break
        }
        return parts.joined(separator: ".")
    }

    public init(url: URL) throws {
        var arrays: [String: MLXArray] = [:]
        let loadedArrays = try loadArrays(url: url)
        let diffusers = loadedArrays["post_quant_conv.weight"] != nil
        for (key, v) in loadedArrays {
            let k = diffusers ? Self.wanKey(key) : key
            if k.contains("time_conv") { continue }  // temporal path, unused for a single frame
            var a = v.asType(dtype)
            // causal 3D conv on one frame (zero history): only the last temporal kernel slice contributes
            if a.ndim == 5 { a = a[0..., 0..., a.dim(2) - 1] }
            if a.ndim == 4 && !k.hasSuffix("gamma") { a = a.transposed(0, 2, 3, 1) }  // MLX conv: [out, kh, kw, in]
            if k.hasSuffix("gamma") { a = a.reshaped(-1) }
            arrays[k] = a
        }
        guard arrays["decoder.conv1.weight"]?.dim(3) == 16, arrays["conv2.weight"] != nil else {
            throw SDXLError.unsupported("Expected a Qwen Image/Wan 2.1 VAE: \(url.lastPathComponent)")
        }
        w = arrays
    }

    func conv(_ x: MLXArray, _ name: String, padding: Int = 1, stride: Int = 1) -> MLXArray {
        let weight = w[name + ".weight"]!, bias = w[name + ".bias"]!
        if padding == 1, stride == 1, weight.dim(1) == 3, x.size * 9 * 4 > tapBytes {
            let b = x.dim(0), h = x.dim(1), wd = x.dim(2), c = x.dim(3), o = weight.dim(0)
            let padded = MLX.padded(x, widths: [0, 1, 1, 0])
            var acc = MLXArray.zeros([b * h * wd, o], dtype: x.dtype) + bias
            for dy in 0 ..< 3 {
                for dx in 0 ..< 3 {
                    let tap = contiguous(padded[0..., dy ..< dy + h, dx ..< dx + wd]).reshaped(-1, c)
                    acc = addMM(acc, tap, weight[0..., dy, dx, 0...].T)
                    eval(acc)
                }
            }
            return acc.reshaped(b, h, wd, o)
        }
        return conv2d(x, weight, stride: .init(stride), padding: .init(padding)) + bias
    }

    func norm(_ x: MLXArray, _ gamma: String) -> MLXArray {
        let c = x.dim(-1)
        let f = x.asType(.float32)
        let l2 = sqrt((f * f).sum(axis: -1, keepDims: true))
        return (f / maximum(l2, 1e-12) * Float(Double(c).squareRoot()) * w[gamma]!.asType(.float32)).asType(x.dtype)
    }

    func res(_ x: MLXArray, _ p: String) -> MLXArray {
        let shortcut = w[p + ".shortcut.weight"] != nil ? conv(x, p + ".shortcut", padding: 0) : x
        var h = conv(siluF(norm(x, p + ".residual.0.gamma")), p + ".residual.2")
        h = conv(siluF(norm(h, p + ".residual.3.gamma")), p + ".residual.6")
        return h + shortcut
    }

    func attention(_ x: MLXArray, _ p: String) -> MLXArray {
        let b = x.dim(0), hh = x.dim(1), ww = x.dim(2), c = x.dim(3)
        let qkv = conv(norm(x, p + ".norm.gamma"), p + ".to_qkv", padding: 0).reshaped(b, 1, hh * ww, 3 * c)
        let parts = qkv.split(parts: 3, axis: -1)
        // one head of 384 channels has no fused kernel: MLX builds the whole [n, n] matrix (2 megapixels: over 4 GB).
        // Every query row is independent, so larger images go through in groups of rows.
        let n = hh * ww, group = 2048
        func attend(_ q: MLXArray) -> MLXArray {
            MLXFast.scaledDotProductAttention(queries: q, keys: parts[1], values: parts[2], scale: 1 / Float(c).squareRoot(), mask: .none)
        }
        let o: MLXArray
        if n > 4096 {
            eval(parts)
            o = concatenated(stride(from: 0, to: n, by: group).map { at in
                let y = attend(parts[0][0..., 0..., at ..< min(n, at + group), 0...])
                eval(y)
                return y
            }, axis: 2)
        } else {
            o = attend(parts[0])
        }
        return conv(o.reshaped(b, hh, ww, c), p + ".proj", padding: 0) + x
    }

    /// normalized latent [1, 16, h, w] -> RGB uint8 [1, H, W, 3]
    public func decode(_ latent: MLXArray) -> SDXLImages {
        var x = latent.asType(.float32).transposed(0, 2, 3, 1)
        x = (x * MLXArray(Self.std) + MLXArray(Self.mean)).asType(dtype)
        x = conv(x, "conv2", padding: 0)
        x = conv(x, "decoder.conv1")
        x = res(x, "decoder.middle.0")
        x = attention(x, "decoder.middle.1")
        x = res(x, "decoder.middle.2")
        eval(x)
        var count = 0
        while w["decoder.upsamples.\(count).resample.1.weight"] != nil || w["decoder.upsamples.\(count).residual.2.weight"] != nil { count += 1 }
        // The last two stages hold nearly all of the decoder's memory. They only look at neighbouring pixels (no
        // attention, norms per pixel), so large images run through them in horizontal bands. Each band carries every row
        // its convolutions can reach, so the bands fit together without blending.
        let resamples = (0 ..< count).filter { w["decoder.upsamples.\($0).resample.1.weight"] != nil }
        guard resamples.count >= 2, latent.dim(2) * latent.dim(3) * 64 > bandPixels else {
            return SDXLImages(pixels: pixels(upsample(x, 0 ..< count)))
        }
        let from = resamples[resamples.count - 2]
        x = upsample(x, 0 ..< from)
        // rows of context, from the output back to the bands' input
        var halo = 1  // head
        for i in (from ..< count).reversed() { halo = resamples.contains(i) ? (halo + 1 + 1) / 2 : halo + 2 }
        let rows = x.dim(1), factor = 4
        let step = max(8, bandPixels / (x.dim(2) * factor * factor))
        var parts: [MLXArray] = []
        for start in stride(from: 0, to: rows, by: step) {
            let end = min(rows, start + step), a = max(0, start - halo), b = min(rows, end + halo)
            let px = pixels(upsample(contiguous(x[0..., a ..< b]), from ..< count))
            let part = contiguous(px[0..., (start - a) * factor ..< (end - a) * factor])
            eval(part)
            parts.append(part)
            Memory.clearCache()
        }
        let px = concatenated(parts, axis: 1)
        eval(px)
        return SDXLImages(pixels: px)
    }

    /// Convolutions whose unfolded input is larger than this run as nine matrix products. 0: all of them. MLX's own
    /// 3×3 convolution is no faster here and less exact (single pixels were up to 40/255 off).
    var tapBytes = 0

    /// Output pixels per band of the decoder's last stages.
    var bandPixels = 1 << 19

    private func upsample(_ x: MLXArray, _ blocks: Range<Int>) -> MLXArray {
        var x = x
        for i in blocks {
            let p = "decoder.upsamples.\(i)"
            if w[p + ".resample.1.weight"] != nil {
                x = conv(repeated(repeated(x, count: 2, axis: 1), count: 2, axis: 2), p + ".resample.1")
            } else {
                x = res(x, p)
            }
            eval(x)
            Memory.clearCache()
        }
        return x
    }

    private func pixels(_ x: MLXArray) -> MLXArray {
        let y = conv(siluF(norm(x, "decoder.head.0.gamma")), "decoder.head.2").asType(.float32)
        let px = (clip((y + 1) / 2, min: 0, max: 1) * 255).round().asType(.uint8)
        eval(px)
        return px
    }

    /// [-1, 1] RGB NHWC -> normalized latent [1, 16, h, w] (the mean of the encoder's distribution)
    public func encode(_ px: MLXArray) throws -> MLXArray {
        guard w["encoder.conv1.weight"] != nil else { throw SDXLError.unsupported("This VAE has no encoder.") }
        var x = conv(px.asType(dtype), "encoder.conv1")
        var i = 0
        while true {
            let p = "encoder.downsamples.\(i)"
            if w[p + ".resample.1.weight"] != nil {
                x = conv(MLX.padded(x, widths: [0, [0, 1], [0, 1], 0]), p + ".resample.1", padding: 0, stride: 2)
            } else if w[p + ".residual.2.weight"] != nil {
                x = res(x, p)
            } else { break }
            eval(x)
            Memory.clearCache()
            i += 1
        }
        x = res(x, "encoder.middle.0")
        x = attention(x, "encoder.middle.1")
        x = res(x, "encoder.middle.2")
        x = conv(siluF(norm(x, "encoder.head.0.gamma")), "encoder.head.2")
        x = conv(x, "conv1", padding: 0)[0..., 0..., 0..., ..<16].asType(.float32)
        x = (x - MLXArray(Self.mean)) / MLXArray(Self.std)
        return x.transposed(0, 3, 1, 2)
    }
}

// MARK: - Text

extension ZImageTextEncoder {
    /// Krea 2 conditioning: Qwen-Image system template, hidden_states 2, 5, ..., 35 (after layers 1, 4, ..., 34, no
    /// final norm), the system + "<|im_start|>user\n" prefix stripped -> [1, T, 12·2560].
    public func krea2Context(_ prompt: String) -> MLXArray {
        let ids = tokenizer.encode(krea2Template.replacingOccurrences(of: "{}", with: prompt))
        // ComfyUI: template_end = position of the second <|im_start|>, plus "user\n" when it follows
        var starts = 0, templateEnd = 0
        for (i, id) in ids.enumerated() where id == 151644 && starts < 2 { templateEnd = i; starts += 1 }
        if ids.count > templateEnd + 3, ids[templateEnd + 1] == 872, ids[templateEnd + 2] == 198 { templateEnd += 3 }
        let taps = stride(from: 1, through: 34, by: 3).map { $0 }  // hidden_states[2, 5, ..., 35]
        let outs = hiddenStates(ids: ids, layers: taps, validTokens: ids.count)
        let t = ids.count - templateEnd
        let stacked = MLX.stacked(outs.map { $0[0..., templateEnd...] }, axis: 2)  // [1, T, 12, 2560]
        return stacked.reshaped(1, t, -1)
    }
}

// MARK: - Pipeline

public final class Krea2Model: FlowImageModel, ScheduledFlowModel, FlowBatchAware {
    public var batchIndex = 0
    /// Control LoRA of the next sampling run
    public var control: Krea2ControlInput?
    private func controlTokens(_ x: MLXArray) -> MLXArray? { control?.tokens(index: batchIndex, height: x.dim(2), width: x.dim(3)) }
    public let family = "krea2"
    public let displayName = "Krea 2"
    public var policy: MemoryPolicy = .balanced
    public let latentChannels = 16
    public let latentFactor = 8
    public let defaultScheduler = "simple"
    public static let schedulers = FlowSampler.schedulers
    public let transformerURL: URL, textEncoderURL: URL?, vaeURL: URL?, tokenizerDir: URL
    private var transformerStore: Krea2Transformer?
    private var textEncoder: ZImageTextEncoder?
    private var vision: Qwen3VLVision?
    private var vae: WanImageVAE?
    private(set) var loraTimeline = FlowLoRATimeline()
    private var loraSpecs: [LoRASpec] = []
    private var loraData: [String: [LoRAPair]] = [:]
    /// ComfyUI ModelSamplingFlux shift (mu) for Krea 2
    static let mu = 1.15

    public init(transformer: URL, textEncoder: URL?, vae: URL?, tokenizerDir: URL) throws {
        guard Krea2Transformer.isKrea2(transformer) else { throw SDXLError.unsupported("Expected a Krea 2 model: \(transformer.lastPathComponent)") }
        transformerURL = transformer; textEncoderURL = textEncoder; vaeURL = vae; self.tokenizerDir = tokenizerDir
    }

    func transformer() throws -> Krea2Transformer {
        if let t = transformerStore { return t }
        if policy.unloadTextEncoders { releaseTextEncoder() }
        let t = try Krea2Transformer(url: transformerURL)
        _ = t.setLoRAs(loraData, id: loraID)
        transformerStore = t
        return t
    }

    func invalidateLoRACaches() { transformerStore?.referenceKV = nil }

    public func prepareForSampling() throws { try transformer().prepareNeuralEngine(policy: policy) }

    public func setLoRAs(_ specs: [LoRASpec]) throws -> (applied: Int, unmatched: Int) {
        if specs != loraSpecs {
            let timeline = FlowLoRATimeline()
            loraData = try timeline.readAll(specs)
            loraTimeline = timeline
            loraSpecs = specs
            loraID = UUID().uuidString
        }
        return try transformer().setLoRAs(loraData, id: loraID)
    }
    // A changed curve also replaces the pairs, even for the same file and unit strength.
    private var loraID = UUID().uuidString

    public func encodeText(_ text: String) throws -> MLXArray {
        guard let textEncoderURL else { throw SDXLError.unsupported("Model loaded without a text encoder. Connect CLIPLoader.") }
        if policy.unloadTextEncoders, transformerStore != nil { transformerStore = nil; Memory.clearCache() }
        if textEncoder == nil { textEncoder = try ZImageTextEncoder(weights: textEncoderURL, tokenizerDir: tokenizerDir) }
        let c = textEncoder!.krea2Context(text)
        eval(c)
        return c
    }

    /// Prompt with reference images (full chat text with one vision block per image), like StandaloneTextEncoder.grounded:
    /// for the Universal Loader, whose CLIP is this model.
    public func encodeGrounded(_ text: String, images: [MLXArray]) throws -> MLXArray {
        guard let textEncoderURL else { throw SDXLError.unsupported("Model loaded without a text encoder. Connect CLIPLoader.") }
        if policy.unloadTextEncoders, transformerStore != nil { transformerStore = nil; Memory.clearCache() }
        if textEncoder == nil { textEncoder = try ZImageTextEncoder(weights: textEncoderURL, tokenizerDir: tokenizerDir) }
        if vision == nil { vision = try Qwen3VLVision(url: textEncoderURL) }
        let c = textEncoder!.krea2GroundedContext(text, images: images, vision: vision!)
        eval(c)
        return c
    }

    public func releaseTextEncoder() { textEncoder = nil; vision = nil; Memory.clearCache() }

    public func sigmas(_ scheduler: String, steps: Int, shift: Double?) throws -> [Float] {
        if let shift { return try FlowSampler.comfyCurve(scheduler, steps: steps, timesteps: 1000) { timeSNRShift(shift, $0) } }
        let mu = exp(Self.mu)
        return try FlowSampler.comfyCurve(scheduler, steps: steps, timesteps: 10000) { t in mu / (mu + (1 / t - 1)) }
    }

    public func percentToSigma(_ percent: Double, shift: Double?) -> Float {
        if percent <= 0 { return 1 }
        if percent >= 1 { return 0 }
        let t = 1 - percent
        if let shift { return Float(timeSNRShift(shift, t)) }
        let mu = exp(Self.mu)
        return Float(mu / (mu + (1 / t - 1)))
    }

    public func velocity(_ x: MLXArray, sigma: Float, context: MLXArray, skipLayers: Set<Int>) -> MLXArray {
        try! transformer()(x, sigma: sigma, context: context, references: referencePlan, skipLayers: skipLayers, control: controlTokens(x))
    }

    /// Reference plan of the next sampling (SDMLX Krea Edit patches); conditioning references use `referenceMode`.
    public var referencePlan: Krea2References?
    public var supportsReferences: Bool { true }
    public func velocity(_ x: MLXArray, sigma: Float, context: MLXArray, references: [MLXArray], skipLayers: Set<Int>) -> MLXArray {
        var plan = referencePlan
        if !references.isEmpty {
            if plan == nil { plan = Krea2References(latents: references, mode: .timestepZero) }
            else if plan!.latents.isEmpty { plan!.latents = references }
        }
        return try! transformer()(x, sigma: sigma, context: context, references: plan, skipLayers: skipLayers, control: controlTokens(x))
    }

    func loadVAE() throws -> WanImageVAE {
        guard let vaeURL else { throw SDXLError.unsupported("Model loaded without a VAE. Connect VAELoader.") }
        if vae == nil { vae = try WanImageVAE(url: vaeURL) }
        return vae!
    }

    public func encodePixels(_ pixels: MLXArray) throws -> MLXArray { try loadVAE().encode(pixels) }

    public func encodeImages(_ images: SDXLImages) throws -> MLXArray {
        let v = try loadVAE()
        return try concatenated((0 ..< images.count).map { try v.encode(vaeInput(images, index: $0)) }, axis: 0)
    }

    public func decode(_ latent: MLXArray) throws -> SDXLImages {
        if policy.unloadTextEncoders { releaseTextEncoder() }
        let v = try loadVAE()
        var images: [MLXArray] = []
        for b in 0 ..< latent.dim(0) { images.append(v.decode(latent[b ..< b + 1]).pixels); Memory.clearCache() }
        return SDXLImages(pixels: concatenated(images, axis: 0))
    }
}
