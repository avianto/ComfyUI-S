// Qwen Image 2.1 reference editing: prompts with reference images (Qwen3-VL), and the block-causal transformer pass
// with reference latents between the text tokens. Follows SDMLX's qwen21_native/edit.py and Qwen21Transformer.edit.

import Foundation
import MLX

/// Encodes prompts together with reference images [H, W, 3] in 0…1 (sides divisible by 32).
public protocol Qwen21ReferenceEncoding: AnyObject {
    /// `latents`: the references are also passed as VAE latents; their vision tokens then leave the context and
    /// `slots` holds the text positions where the latents are inserted.
    func encodeReferences(_ prompts: [String], images: [MLXArray], latents: Bool) throws -> [(context: MLXArray, slots: [Int])]
}

public struct Qwen21PromptLayout {
    public var ids: [Int32] = []
    /// M-RoPE positions (frame, height, width) per token
    public var positions: [[Float]] = [[], [], []]
    var spans: [(start: Int, count: Int)] = []
    public var keep: [Int32] = []
    public var slots: [Int] = []

    /// `grids`: vision patches (rows, columns) per reference image.
    public init(_ prompt: String, grids: [(Int, Int)], latents: Bool, tokenizer: QwenTokenizer) {
        let refs = grids.indices.map { "<image\($0 + 1)><|vision_start|><|image_pad|><|vision_end|>" }.joined(separator: " ")
        let text = Qwen21TextEncoder.systemPrefix + "<|im_start|>user\n" + refs + (prompt.isEmpty ? " " : prompt)
            + "<|im_end|>\n<|im_start|>assistant\n"
        for token in tokenizer.encode(text) {
            if token == 151655, spans.count < grids.count {
                let (gh, gw) = grids[spans.count]
                spans.append((ids.count, gh * gw / 4))
                ids += Array(repeating: token, count: gh * gw / 4)
            } else { ids.append(token) }
        }
        let n = ids.count
        positions = [[Float]](repeating: (0 ..< n).map(Float.init), count: 3)
        var offset = 0
        for (s, g) in zip(spans, grids) {
            let h = g.0 / 2, w = g.1 / 2, base = s.start + offset, end = s.start + s.count
            for i in end ..< n { for a in 0 ..< 3 { positions[a][i] = Float(base + max(h, w) + i - end) } }
            for j in 0 ..< s.count {
                positions[0][s.start + j] = Float(base)
                positions[1][s.start + j] = Float(base + j / w)
                positions[2][s.start + j] = Float(base + j % w)
            }
            offset += max(h, w) - s.count
        }
        // the system prompt is dropped; with latents also the vision tokens
        let starts = ids.indices.filter { ids[$0] == 151644 }
        let drop = starts.count > 1 ? starts[1] : 0
        var kept = [Bool](repeating: true, count: n)
        for i in 0 ..< drop { kept[i] = false }
        if latents {
            for s in spans {
                for i in s.start ..< s.start + s.count { kept[i] = false }
                slots.append(kept[..<s.start].filter { $0 }.count)
            }
        }
        keep = (0 ..< n).filter { kept[$0] }.map(Int32.init)
    }
}

extension Qwen21TextEncoder {
    /// `visual`: output of `Qwen3VLVision.encode` per reference image.
    func encode(_ prompt: String, visual: [(MLXArray, [MLXArray], (Int, Int))], latents: Bool) -> (context: MLXArray, slots: [Int]) {
        let layout = Qwen21PromptLayout(prompt, grids: visual.map(\.2), latents: latents, tokenizer: tokenizer)
        let t = layout.ids.count
        let text = w["embed_tokens.weight"]!.rows(MLXArray(layout.ids)).reshaped(1, t, -1)
        /// image features at the image positions, `fill` elsewhere
        func spliced(_ features: [MLXArray], fill: (Range<Int>) -> MLXArray) -> MLXArray {
            var parts: [MLXArray] = [], cursor = 0
            for (s, f) in zip(layout.spans, features) {
                if s.start > cursor { parts.append(fill(cursor ..< s.start)) }
                parts.append(f.asType(text.dtype).expandedDimensions(axis: 0))
                cursor = s.start + s.count
            }
            if cursor < t { parts.append(fill(cursor ..< t)) }
            return concatenated(parts, axis: 1)
        }
        let x = spliced(visual.map(\.0)) { text[0..., $0] }
        let deep = (0 ..< (visual.first?.1.count ?? 0)).map { i in
            spliced(visual.map { $0.1[i] }) { MLXArray.zeros([1, $0.count, text.dim(2)], dtype: text.dtype) }
        }
        // interleaved M-RoPE (sections 24, 20, 20): height on d % 3 == 1, width on d % 3 == 2 (d < 60), else frame
        let half = headDim / 2
        let inv = (0 ..< half).map { 1 / pow(ropeBase, Float(2 * $0) / Float(headDim)) }
        var freqs = [Float](repeating: 0, count: t * half)
        for i in 0 ..< t { for d in 0 ..< half { freqs[i * half + d] = layout.positions[d < 60 ? d % 3 : 0][i] * inv[d] } }
        let hidden = decoder(x, frequencies: MLXArray(freqs, [t, half]), deepstack: deep)
        return (hidden.take(MLXArray(layout.keep), axis: 1), layout.slots)
    }

    /// The vision tower (about 1 GB) is only in memory while the images are read.
    static func encodeReferences(_ prompts: [String], images: [MLXArray], latents: Bool, weights: URL,
                                 encoder: () throws -> Qwen21TextEncoder) throws -> [(context: MLXArray, slots: [Int])] {
        let visual: [(MLXArray, [MLXArray], (Int, Int))]
        do {
            let vision = try Qwen3VLVision(url: weights)  // FP32; --qwen-vision bf16 (QWEN_VISION_BF16=1): faster, images change slightly
            visual = images.map { vision.encode($0) }
            eval(visual.flatMap { [$0.0] + $0.1 })
        }
        Memory.clearCache()
        let te = try encoder()
        return prompts.map {
            let r = te.encode($0, visual: visual, latents: latents)
            eval(r.context)
            return r
        }
    }
}

/// Keys and values of the text and reference tokens. They do not depend on the timestep or the image being made
/// (causal, t = 0 modulation), so each run computes them once per prompt.
final class Qwen21PrefixCache {
    let context: MLXArray, skip: Set<Int>
    var kv: [Int: (MLXArray, MLXArray)] = [:]
    var rope: (MLXArray, MLXArray)?
    let keeps: Bool
    init(context: MLXArray, skip: Set<Int>, keeps: Bool = true) { self.context = context; self.skip = skip; self.keeps = keeps }
}

extension Qwen21Transformer {
    /// Sequence of text pieces and reference images, then the target: rotary positions and segments.
    static func editLayout(textLength: Int, references: [(Int, Int)], slots: [Int], target: (Int, Int))
        -> (positions: [[Float]], segments: [(range: Range<Int>, causal: Bool)], text: [Range<Int>], prefix: Int) {
        var axes: [[Float]] = [[], [], []], segments: [(Range<Int>, Bool)] = [], pieces: [Range<Int>] = []
        var position = 0, length = 0
        let bounds = [0] + slots + [textLength]
        for (i, (h, w)) in (references + [target]).enumerated() {
            let piece = bounds[i] ..< bounds[i + 1]
            pieces.append(piece)
            if !piece.isEmpty {
                for p in position ..< position + piece.count { for a in 0 ..< 3 { axes[a].append(Float(p)) } }
                segments.append((length ..< length + piece.count, true))
                position += piece.count
                length += piece.count
            }
            let oy = 0.5 * Float(h % 2 - target.0 % 2), ox = 0.5 * Float(w % 2 - target.1 % 2)
            for y in 0 ..< h {
                for x in 0 ..< w {
                    axes[0].append(Float(position))
                    axes[1].append(Float(y - (h - h / 2)) + oy)
                    axes[2].append(Float(x - (w - w / 2)) + ox)
                }
            }
            segments.append((length ..< length + h * w, false))
            position += max(h, w)
            length += h * w
        }
        return (axes, segments, pieces, length - target.0 * target.1)
    }

    /// Like `callAsFunction`, with reference latents [1, 64, h, w] inserted at the text positions `slots`.
    func edit(_ latent: MLXArray, sigma: Float, context: MLXArray, references: [MLXArray], slots: [Int],
              cache: Qwen21PrefixCache, controls: [(net: Qwen21ControlNet, condition: MLXArray, strength: Float)] = []) -> MLXArray {
        let h = latent.dim(2), wd = latent.dim(3), n = h * wd
        func tokens(_ z: MLXArray) -> MLXArray {
            l(z.asType(.bfloat16).transposed(0, 2, 3, 1).reshaped(1, z.dim(2) * z.dim(3), 64), "img_in")
        }
        var x = tokens(latent)
        var prefix = 0
        var segments: [(range: Range<Int>, causal: Bool)] = []
        let rc: MLXArray, rs: MLXArray
        let ready = cache.rope != nil
        if let rope = cache.rope {
            (rc, rs) = rope
        } else {
            let layout = Self.editLayout(textLength: context.dim(1), references: references.map { ($0.dim(2), $0.dim(3)) },
                                         slots: slots, target: (h, wd))
            segments = layout.segments
            prefix = layout.prefix
            let text = projectText(context)
            var parts: [MLXArray] = []
            for (i, piece) in layout.text.enumerated() {
                if !piece.isEmpty { parts.append(text[0..., piece]) }
                parts.append(i < references.count ? tokens(references[i]) : x)
            }
            x = concatenated(parts, axis: 1)
            let angles = concatenated(zip(layout.positions, axes).map { p, d in
                MLXArray(p).reshaped(-1, 1) * MLXArray((0 ..< d / 2).map { 1 / pow(Float(10000), Float(2 * $0) / Float(d)) }).reshaped(1, -1)
            }, axis: -1)
            rc = cos(angles); rs = sin(angles)
        }
        let (temb, modulation) = timeEmbedding(sigma)
        func select(_ m: MLXArray) -> MLXArray {
            let image = broadcast(m[0 ..< 1].reshaped(1, 1, -1), to: [1, n, m.dim(-1)])
            return prefix == 0 ? image : concatenated([broadcast(m[1 ..< 2].reshaped(1, 1, -1), to: [1, prefix, m.dim(-1)]), image], axis: 1)
        }
        let mods = modulation.split(parts: 2, axis: -1)
        let m1 = select(mods[0]).split(parts: 2, axis: -1), m2 = select(mods[1]).split(parts: 2, axis: -1)
        let scale1 = 1 + m1[0], gate1 = tanh(m1[1]), scale2 = 1 + m2[0], gate2 = tanh(m2[1])
        let scale = 1 / Float(headDim).squareRoot(), len = x.dim(1)
        // with a ControlNet the prefix changes from step to step: the caller passes a fresh cache that keeps nothing
        let input = Qwen21BlockInput(rc: rc, rs: rs, scale1: scale1, gate1: gate1, scale2: scale2, gate2: gate2, segments: segments, prefix: prefix)
        let control = controls.map { Qwen21ControlState($0.net, condition: $0.condition, strength: $0.strength, input: input) }
        for b in 0 ..< blocks {
            if RunCancellation.requested { return latent }
            for c in control { c.willRun(b, x) }
            defer { for c in control { x = c.didRun(b, x) } }
            if cache.skip.contains(b) { continue }
            let p = "transformer_blocks.\(b)."
            let a = CompiledOps.lnScale(x, scale1)
            let q = CompiledOps.qwenNormRope(l(a, p + "attn.to_q").reshaped(1, len, heads, headDim), normWeight(p + "attn.norm_q"), rc, rs).transposed(0, 2, 1, 3)
            var k = CompiledOps.qwenNormRope(l(a, p + "attn.to_k").reshaped(1, len, heads, headDim), normWeight(p + "attn.norm_k"), rc, rs).transposed(0, 2, 1, 3)
            var v = l(a, p + "attn.to_v").reshaped(1, len, heads, headDim).transposed(0, 2, 1, 3)
            let attn: MLXArray
            if ready, let (pk, pv) = cache.kv[b] {
                k = concatenated([pk, k], axis: 2)
                v = concatenated([pv, v], axis: 2)
                attn = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
            } else {
                // block-causal: every segment sees what came before; text is causal in itself, images see themselves fully
                attn = concatenated(segments.map { s in
                    MLXFast.scaledDotProductAttention(queries: q[0..., 0..., s.range], keys: k[0..., 0..., ..<s.range.upperBound],
                                                      values: v[0..., 0..., ..<s.range.upperBound], scale: scale,
                                                      mask: s.causal ? .causal : .none)
                }, axis: 2)
                if cache.keeps {
                    let kv = (contiguous(k[0..., 0..., ..<prefix]), contiguous(v[0..., 0..., ..<prefix]))
                    eval(kv.0, kv.1)
                    cache.kv[b] = kv
                }
            }
            x = CompiledOps.gatedAdd(x, gate1, l(attn.transposed(0, 2, 1, 3).reshaped(1, len, -1), p + "attn.to_out.0"))
            let m = CompiledOps.lnScale(x, scale2)
            let gateUp = mlpInputs(m, p)
            let hidden = CompiledOps.siluMul(gateUp.0, gateUp.1)
            x = CompiledOps.gatedAdd(x, gate2, l(hidden, p + "img_mlp.out"))
            eval(x)
        }
        if !ready, cache.keeps {
            let target = (contiguous(rc[prefix...]), contiguous(rs[prefix...]))
            eval(target.0, target.1)
            cache.rope = target
        }
        let outScale = l(siluF(temb[0 ..< 1]), "norm_out.linear").reshaped(1, 1, -1)
        let out = l(plainLayerNorm(x[0..., prefix...]) * (1 + outScale), "proj_out")
        return out.reshaped(1, h, wd, 64).transposed(0, 3, 1, 2).asType(.float32)
    }
}
