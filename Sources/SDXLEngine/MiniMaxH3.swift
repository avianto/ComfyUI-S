// MiniMax H3 Image in Swift: text to image, and editing with reference pictures. Follows ComfyUI's
// comfy/ldm/minimax/model.py and comfy/text_encoders/minimax.py; the block-wise streaming follows h3-image-mlx
// (https://github.com/Anionex/h3-image-mlx, Apache-2.0).
//
// Text: Qwen3-VL-32B cut after layer 50 (27 GB, INT8). It runs once per prompt and is always streamed from disk.
// Pictures in the prompt go through its vision tower (FP32, 2.4 GB) for that call.
// Image: 50 blocks, width 5376 (21 GB, INT8), six steps without CFG; streamed for every step. Reference latents are
// packed between the text and the image.
// VAE: a transformer decoder that works in tiles, and a convolutional encoder for references (MiniMaxH3VAE.swift).

import Foundation
import MLX
import MLXRandom

// MARK: - Shared pieces

/// Number format of the activations. BF16; the CPU test also runs with 32 bits, because MLX sums up in BF16 on the CPU.
nonisolated(unsafe) var h3Float: DType = .bfloat16

/// One plain product with a streamed weight. (Not Dictionary.linear: its Neural Engine cache goes by name, and all blocks
/// of a stream share the same names.)
private func h3Linear(_ w: [String: StoredWeight], _ name: String, _ x: MLXArray) -> MLXArray {
    guard let m = w[name + ".weight"] else { fatalError("Missing weight: \(name).weight") }
    let y = m.linear(x)
    if let b = w[name + ".bias"] { return y + b.dense(y.dtype) }
    return y
}

private func h3Norm(_ x: MLXArray, _ w: [String: StoredWeight], _ name: String, eps: Float) -> MLXArray {
    guard let m = w[name + ".weight"] else { fatalError("Missing weight: \(name).weight") }
    return MLXFast.rmsNorm(x, weight: m.dense(x.dtype), eps: eps)
}

/// The two-blocks-in-flight evaluation: block n is queued while block n − 1 still runs, so at most two blocks of weights
/// are held by the GPU.
private struct InFlight {
    private var previous: MLXArray?
    mutating func push(_ x: MLXArray) {
        asyncEval([x])
        if let previous { eval(previous) }
        previous = x
    }
}

// MARK: - Text encoder

public final class MiniMaxH3TextEncoder {
    let url: URL
    private let tokenizer: QwenTokenizer?
    var int8GPU = Int8GPU.enabled
    public static let maximumTokens = 4096

    public convenience init(weights: URL, tokenizerDir: URL) throws {
        try self.init(weights: weights, tokenizer: QwenTokenizer(directory: tokenizerDir))
    }

    init(weights: URL, tokenizer: QwenTokenizer?) throws {
        url = weights
        self.tokenizer = tokenizer
    }

    public static func isMiniMaxH3(_ url: URL) -> Bool {
        guard let h = safetensorsHeader(url) else { return false }
        return h.contains("model.layers.49.mlp.down_proj.weight") && !h.contains("model.layers.50.")
            && h.range(of: #"model\.embed_tokens\.weight":\{[^}]*,\s*5120\]"#, options: .regularExpression) != nil
    }

    /// Hidden state after the last stored layer, without a final norm: [1, T, 5120]. The prompt goes in as it is, without
    /// a chat template.
    public func encode(_ prompt: String) throws -> MLXArray {
        var ids = tokenizer?.encode(prompt) ?? []
        if ids.isEmpty { ids = [151643] }
        guard ids.count <= Self.maximumTokens else {
            throw SDXLError.unsupported("MiniMax H3: prompt too long (\(ids.count) tokens, maximum \(Self.maximumTokens)).")
        }
        return try encode(ids: ids)
    }

    typealias PictureSpan = (start: Int, count: Int, gh: Int, gw: Int)

    /// Hidden states and adaLN token tags (picture blocks 0, text 1) of "Picture n: " + a vision block per picture,
    /// then the prompt (ComfyUI MiniMaxH3Tokenizer with picture_label "Picture %d: "). `pictures`: [H, W, 3] in [0, 1]
    /// at the size the vision tower should see. The vision tower is read for this call and dropped afterwards.
    public func encode(_ prompt: String, pictures: [MLXArray]) throws -> (states: MLXArray, tags: [Int32]) {
        guard !pictures.isEmpty else {
            let states = try encode(prompt)
            return (states, [Int32](repeating: 1, count: states.dim(1)))
        }
        let vision = try Qwen3VLVision(url: url)
        let visual = pictures.map { vision.encode($0) }
        let layout = try pictureLayout(prompt, grids: visual.map { $0.2 })
        return (try encode(ids: layout.ids, spans: layout.spans, visual: visual), layout.tags)
    }

    func pictureLayout(_ prompt: String, grids: [(Int, Int)]) throws -> (ids: [Int32], spans: [PictureSpan], tags: [Int32]) {
        guard let tokenizer else { throw SDXLError.unsupported("MiniMax H3: pictures need the tokenizer.") }
        let promptIds = tokenizer.encode(prompt)
        guard promptIds.count <= Self.maximumTokens else {
            throw SDXLError.unsupported("MiniMax H3: prompt too long (\(promptIds.count) tokens, maximum \(Self.maximumTokens)).")
        }
        var ids: [Int32] = [], spans: [PictureSpan] = []
        for (i, (gh, gw)) in grids.enumerated() {
            ids += tokenizer.encode("Picture \(i + 1): ") + [Self.visionStart]
            spans.append((ids.count, gh * gw / 4, gh, gw))
            ids += [Int32](repeating: Self.imagePad, count: gh * gw / 4) + [Self.visionEnd]
        }
        ids += promptIds
        var tags = [Int32](repeating: 1, count: ids.count)
        // the whole vision block, including <|vision_start|> and <|vision_end|> (ComfyUI token_tags_from_embeds_info)
        for s in spans { for i in s.start - 1 ... s.start + s.count { tags[i] = 0 } }
        return (ids, spans, tags)
    }

    static let visionStart: Int32 = 151652, visionEnd: Int32 = 151653, imagePad: Int32 = 151655

    /// `spans` and `visual` (Qwen3VLVision.encode output per span) splice pictures in with M-RoPE and DeepStack.
    func encode(ids: [Int32], spans: [PictureSpan] = [], visual: [(MLXArray, [MLXArray], (Int, Int))] = []) throws -> MLXArray {
        let stream = try BlockStream(url: url)
        stream.int8GPU = int8GPU
        defer { stream.finish(); Memory.clearCache() }
        let layers = stream.count("model.layers.", probe: "input_layernorm.weight")
        guard layers > 0, let qs = stream.shape("model.layers.0.self_attn.q_proj.weight"), let ks = stream.shape("model.layers.0.self_attn.k_proj.weight") else {
            throw SDXLError.unsupported("Expected a MiniMax H3 text encoder: \(url.lastPathComponent)")
        }
        let headDim = 128, heads = qs[0] / headDim, kvHeads = ks[0] / headDim, t = ids.count
        var x = try stream.rows("model.embed_tokens.weight", ids).asType(h3Float).reshaped(1, t, -1)
        var grounding: (rc: MLXArray, rs: MLXArray, deep: [MLXArray])?
        if !spans.isEmpty {
            let g = Qwen3VLVision.ground(x, spans: spans, visual: visual, headDim: headDim, ropeBase: 5_000_000)
            x = g.x
            grounding = (g.rc, g.rs, g.deep)
        }
        var flight = InFlight()
        for i in 0 ..< layers {
            let w = try stream.block("model.layers.\(i).")
            if i + 1 < layers { stream.prefetch("model.layers.\(i + 1).") }
            func split(_ name: String, _ n: Int, _ h: MLXArray) -> MLXArray {
                h3Linear(w, "self_attn.\(name)_proj", h).reshaped(1, t, n, headDim).transposed(0, 2, 1, 3)
            }
            func rope(_ v: MLXArray) -> MLXArray {
                guard let grounding else { return MLXFast.RoPE(v, dimensions: headDim, traditional: false, base: 5_000_000, scale: 1, offset: 0) }
                let f = v.asType(.float32), halves = f.split(parts: 2, axis: -1)
                return (f * grounding.rc + concatenated([-halves[1], halves[0]], axis: -1) * grounding.rs).asType(v.dtype)
            }
            let h = h3Norm(x, w, "input_layernorm", eps: 1e-6)
            let q = rope(h3Norm(split("q", heads, h), w, "self_attn.q_norm", eps: 1e-6))
            let k = rope(h3Norm(split("k", kvHeads, h), w, "self_attn.k_norm", eps: 1e-6))
            let a = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: split("v", kvHeads, h),
                                                      scale: 1 / Float(headDim).squareRoot(), mask: .causal)
            x = x + h3Linear(w, "self_attn.o_proj", a.transposed(0, 2, 1, 3).reshaped(1, t, -1))
            let y = h3Norm(x, w, "post_attention_layernorm", eps: 1e-6)
            x = x + h3Linear(w, "mlp.down_proj", siluF(h3Linear(w, "mlp.gate_proj", y)) * h3Linear(w, "mlp.up_proj", y))
            if let grounding, i < grounding.deep.count { x = x + grounding.deep[i] }
            flight.push(x)
        }
        eval(x)
        return x
    }
}

// MARK: - Transformer

public final class MiniMaxH3Transformer {
    let stream: BlockStream
    let dim: Int, heads: Int, headDim: Int, layers: Int, refinerLayers: Int
    /// Sigma grid the output heads were distilled on: 1 … 0, one interval per head.
    public let grid: [Float]
    /// Tensors outside the blocks and all modulation projections (about 90 MB), kept in memory.
    private let fixed: [String: StoredWeight]
    private let timeTable: [Float], timeRows: Int, timeWidth: Int
    private var loras: [String: [LoRAPair]] = [:]
    /// Feed-forward layers run over this many tokens at a time: at 4096² their inputs alone would take 1.4 GB.
    private static let feedForwardTokens = 4096

    public static func isMiniMaxH3(_ url: URL) -> Bool {
        guard !GGUFFile.isGGUF(url), let h = safetensorsHeader(url) else { return false }
        // the video model and its image variant with an audio stream (P-H3-Image) are other models
        return h.contains("\"video_patch_proj.weight\"") && h.contains("\"condition_proj.weight\"") && h.contains("\"adaln_t_table\"")
            && !h.contains("\"audio_patch_proj.weight\"")
    }

    public init(url: URL) throws {
        let s = try BlockStream(url: url)
        stream = s
        layers = s.count("blocks.", probe: "norm1.weight")
        refinerLayers = s.count("token_refiner.blocks.", probe: "norm1.weight")
        guard layers > 0, let patch = s.shape("video_patch_proj.weight"), patch.count == 2, patch[1] == 96,
              let qn = s.shape("blocks.0.attn.q_norm.weight"), let qkv = s.shape("blocks.0.attn.qkv_proj.weight"),
              let table = s.shape("adaln_t_table"), table.count == 2, table[0] > 1, s.has("final_layer.video_out.weight") else {
            throw SDXLError.unsupported("Expected a MiniMax H3 Image model: \(url.lastPathComponent)")
        }
        dim = patch[0]; headDim = qn[0]; heads = qkv[0] / 3 / qn[0]
        timeRows = table[0]; timeWidth = table[1]
        timeTable = try s.tensor("adaln_t_table").asType(.float32).asArray(Float.self)
        guard let config = s.metadata["config"]?.data(using: .utf8), let j = try? JSONSerialization.jsonObject(with: config) as? [String: Any],
              let t = j["transformer"] as? [String: Any], let g = t["pdd_sigmas"] as? [Double], g.count > 1 else {
            throw SDXLError.unsupported("\(url.lastPathComponent) is missing the step schedule (pdd_sigmas).")
        }
        grid = g.map { Float($0) }
        guard s.shape("final_layer.video_out.weight")![0] == 96 * (g.count - 1) else {
            throw SDXLError.unsupported("Output heads do not match the step schedule: \(url.lastPathComponent)")
        }
        var w: [String: StoredWeight] = [:]
        for name in s.entries.keys where name != "adaln_t_table" {
            let inBlock = name.hasPrefix("blocks.") || name.hasPrefix("token_refiner.blocks.")
            if (!inBlock && !name.hasPrefix("condition_proj.")) || (name.hasPrefix("blocks.") && name.contains(".adaln_proj.")) {
                w[name] = .dense(try s.tensor(name))
            }
        }
        fixed = w
    }

    /// LoRAs run beside the streamed weights (they cannot be merged into a file that stays on disk).
    func setLoRAs(_ data: [String: [LoRAPair]]) -> (Int, Int) {
        let known = stream.entries.keys.filter {
            ($0.hasPrefix("blocks.") || $0.hasPrefix("token_refiner.blocks.")) &&
                $0.hasSuffix(".weight") && !$0.contains(".adaln_proj.")
        }.map { String($0.dropLast(7)) }
        let resolved = FlowLoRA.resolveKohya(data, known: known), names = Set(known)
        loras = resolved.filter { names.contains($0.key) }
        return (loras.count, resolved.count - loras.count)
    }

    /// Only modify the local copy. The stream may reuse unmodified blocks with another LoRA.
    private func applyLoRAs(to weights: inout [String: StoredWeight], prefix: String) {
        guard !loras.isEmpty else { return }
        for key in weights.keys where key.hasSuffix(".weight") {
            if let pairs = loras[prefix + key.dropLast(7)] {
                weights[key] = weights[key]!.withLoRA(pairs)
            }
        }
    }

    /// What stays the same over all steps of one run.
    final class Prepared {
        let context: MLXArray, text: MLXArray
        var rope: (grids: [Int], cos: MLXArray, sin: MLXArray)?
        init(context: MLXArray, text: MLXArray) { self.context = context; self.text = text }
    }

    /// Projects and refines the text: [1, T, 5120] -> [1, T, dim].
    func prepare(_ context: MLXArray) throws -> Prepared {
        var x = h3Linear(try stream.block("condition_proj.", keep: false).prefixed("p."), "p", context.asType(h3Float))
        eval(x)
        for i in 0 ..< refinerLayers {
            let prefix = "token_refiner.blocks.\(i)."
            var w = try stream.block(prefix, keep: false)
            applyLoRAs(to: &w, prefix: prefix)
            x = x + attention(w, h3Norm(x, w, "norm1", eps: 1e-5), rope: nil)
            x = x + feedForward(w, h3Norm(x, w, "norm2", eps: 1e-5))
            eval(x)
        }
        x = h3Norm(x, fixed, "token_refiner.final_norm", eps: 1e-5)
        eval(x)
        return Prepared(context: context, text: x)
    }

    private func attention(_ w: [String: StoredWeight], _ x: MLXArray, rope: (cos: MLXArray, sin: MLXArray)?) -> MLXArray {
        let n = x.dim(1)
        let parts = h3Linear(w, "attn.qkv_proj", x).reshaped(1, n, 3, heads, headDim).transposed(2, 0, 3, 1, 4)
        var q = h3Norm(parts[0], w, "attn.q_norm", eps: 1e-5), k = h3Norm(parts[1], w, "attn.k_norm", eps: 1e-5)
        if let rope { q = Self.rotate([q, rope.cos, rope.sin])[0]; k = Self.rotate([k, rope.cos, rope.sin])[0] }
        let a = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: parts[2], scale: 1 / Float(headDim).squareRoot(), mask: .none)
        return h3Linear(w, "attn.out_proj", a.transposed(0, 2, 1, 3).reshaped(1, n, heads * headDim))
    }

    private func feedForward(_ w: [String: StoredWeight], _ x: MLXArray) -> MLXArray {
        func run(_ x: MLXArray) -> MLXArray { h3Linear(w, "mlp.fc2", Self.swiglu(h3Linear(w, "mlp.fc1", x))) }
        let n = x.dim(1), part = Self.feedForwardTokens
        if n <= part * 5 / 4 { return run(x) }
        return concatenated(stride(from: 0, to: n, by: part).map { run(x[0..., $0 ..< min($0 + part, n)]) }, axis: 1)
    }

    // Elementwise steps, each fused into one GPU pass
    private static let swiglu: (MLXArray) -> MLXArray = compile { (x: MLXArray) -> MLXArray in
        let p = x.split(parts: 2, axis: -1)
        return p[0] * sigmoid(p[0]) * p[1]
    }
    /// Split-half rotation of the first 2·n channels; the rest stays.
    private static let rotate: ([MLXArray]) -> [MLXArray] = compile { (a: [MLXArray]) -> [MLXArray] in
        let x = a[0], c = a[1], s = a[2], n = c.dim(-1)
        let u = x[.ellipsis, 0 ..< n], v = x[.ellipsis, n ..< 2 * n]
        return [concatenated([u * c - v * s, u * s + v * c, x[.ellipsis, (2 * n)...]], axis: -1)]
    }
    /// x · (1 + scale) + shift with a scale and shift each for text, image and reference rows (in that order);
    /// a[1]: image or picture row (tag 0), a[2]: reference row
    private static let modulate: ([MLXArray]) -> [MLXArray] = compile { (a: [MLXArray]) -> [MLXArray] in
        [a[0] * (1 + which(a[1], which(a[2], a[5], a[4]), a[3])) + which(a[1], which(a[2], a[8], a[7]), a[6])]
    }
    private static let addGated: ([MLXArray]) -> [MLXArray] = compile { (a: [MLXArray]) -> [MLXArray] in
        [a[0] + a[1] * which(a[2], which(a[3], a[6], a[5]), a[4])]
    }

    /// Point of the time curve at t = 1 − sigma, linear between the table's rows.
    private func timeCoordinates(_ sigma: Float) -> MLXArray {
        let pos = min(max(1 - sigma, 0), 1) * Float(timeRows - 1), i = min(Int(pos), timeRows - 2), f = pos - Float(i)
        return MLXArray((0 ..< timeWidth).map { c -> Float in
            let a = timeTable[i * timeWidth + c]
            return a + (timeTable[(i + 1) * timeWidth + c] - a) * f
        }, [1, timeWidth])
    }

    private func modulation(_ name: String, _ coordinates: MLXArray, rows: Int, parts: Int) -> MLXArray {
        let w = fixed[name + ".adaln_proj.linear.weight"]!.dense(.float32), b = fixed[name + ".adaln_proj.linear.bias"]!.dense(.float32)
        return (matmul(coordinates, w.T) + b).reshaped(rows, parts, dim)
    }

    /// Rotary angles of [text | references | image]: text counts along the first axis. Each picture sits on a grid whose
    /// size depends only on its aspect ratio, reference k at time text + k and the image behind the references
    /// (ComfyUI PackedLayout).
    private func angles(text: Int, grids: [(rows: Int, columns: Int)]) -> (cos: MLXArray, sin: MLXArray) {
        var p: [Float] = []
        p.reserveCapacity((text + grids.reduce(0) { $0 + $1.rows * $1.columns }) * 3)
        for i in 0 ..< text { p += [Float(i), 0, 0] }
        for (k, grid) in grids.enumerated() {
            let area = (Double(grid.rows) * Double(grid.columns)).squareRoot()
            func axis(_ n: Int) -> [Float] {
                let ratio = Double(n) / area
                return (0 ..< n).map { Float((Double($0) * (ratio / Double(n)) + (1 - ratio) / 2) * 32) }
            }
            let ys = axis(grid.rows), xs = axis(grid.columns)
            for y in ys { for x in xs { p += [Float(text + k), y, x] } }
        }
        let n = p.count / 3
        let a = (MLXArray(p, [n, 3, 1]) * fixed["rope.inv_freq"]!.dense(.float32)).reshaped(1, 1, n, -1)
        return (cos(a).asType(h3Float), sin(a).asType(h3Float))
    }

    /// Output head for the step sigma -> next: head 0 plus the offsets of the grid intervals the step spans, weighted by
    /// their length (ComfyUI _pdd_head).
    private func head(_ sigma: Float, _ next: Float) -> (weight: MLXArray, bias: MLXArray) {
        let n = grid.count - 1
        func nearest(_ s: Float) -> Int { (0 ... n).min { abs(grid[$0] - s) < abs(grid[$1] - s) }! }
        let from = min(nearest(sigma), n - 1), to = max(nearest(next), from + 1)
        let w = fixed["final_layer.video_out.weight"]!.dense(.float32).reshaped(n, 96, dim)
        let b = fixed["final_layer.video_out.bias"]!.dense(.float32).reshaped(n, 96)
        var weight = w[0], bias = b[0]
        let span = grid[from] - grid[to]
        for k in max(from, 1) ..< max(to, 1) {
            let part = (grid[k] - grid[k + 1]) / span
            weight = weight + part * w[k]
            bias = bias + part * b[k]
        }
        return (weight, bias)
    }

    /// ComfyUI velocity for a latent [1, 24, H/16, W/16]. `next`: sigma after this step.
    /// `references`: normalized reference latents [1, 24, h, w] with even sides. They are packed between the text and the
    /// image at every step, at time max(t, 0.999), mixed with `conditionNoise` of fixed noise (ComfyUI
    /// visual_cond_noise_aug 0.999; 0 turns it off). `tags`: adaLN tags of the text rows (picture blocks 0, text 1).
    func callAsFunction(_ latent: MLXArray, sigma: Float, next: Float, prepared: Prepared, references: [MLXArray] = [],
                        tags: [Int32]? = nil, conditionNoise: Float = 0.001, skipLayers: Set<Int> = []) throws -> MLXArray {
        // odd latent sides are continued from the other edge (ComfyUI pad_to_patch_size, circular)
        let h0 = latent.dim(2), w0 = latent.dim(3)
        var z = latent.asType(.float32)
        if h0 % 2 == 1 { z = concatenated([z, z[0..., 0..., ..<1]], axis: 2) }
        if w0 % 2 == 1 { z = concatenated([z, z[0..., 0..., 0..., ..<1]], axis: 3) }
        let rows = z.dim(2) / 2, columns = z.dim(3) / 2, textCount = prepared.text.dim(1)
        if let tags, tags.count != textCount {
            throw SDXLError.unsupported("MiniMax H3: \(tags.count) token tags for \(textCount) text tokens.")
        }
        var patches: [MLXArray] = [], grids: [(rows: Int, columns: Int)] = []
        for reference in references {
            guard reference.ndim == 4, reference.dim(1) == 24, reference.dim(2) % 2 == 0, reference.dim(3) % 2 == 0 else {
                throw SDXLError.unsupported("MiniMax H3: reference latents must be [1, 24, h, w] with even sides (\(reference.shape)).")
            }
            let g = (rows: reference.dim(2) / 2, columns: reference.dim(3) / 2)
            var p = reference.asType(.float32).reshaped(24, g.rows, 2, g.columns, 2).transposed(1, 3, 0, 2, 4).reshaped(1, g.rows * g.columns, 96)
            // every reference restarts the same noise, as in ComfyUI
            if conditionNoise > 0 { p = p * (1 - conditionNoise) + MLXRandom.normal(p.shape, key: MLXRandom.key(0)) * conditionNoise }
            patches.append(p)
            grids.append(g)
        }
        let targetStart = textCount + grids.reduce(0) { $0 + $1.rows * $1.columns }, count = targetStart + rows * columns
        patches.append(z.reshaped(24, rows, 2, columns, 2).transposed(1, 3, 0, 2, 4).reshaped(1, rows * columns, 96))
        grids.append((rows, columns))
        let gridKey = grids.flatMap { [$0.rows, $0.columns] }
        if prepared.rope?.grids != gridKey {
            let a = angles(text: textCount, grids: grids)
            eval(a.cos, a.sin)
            prepared.rope = (gridKey, a.cos, a.sin)
        }
        let rope = (cos: prepared.rope!.cos, sin: prepared.rope!.sin)
        var visualRows = [Bool](repeating: true, count: count)
        for i in 0 ..< textCount { visualRows[i] = tags?[i] == 0 }
        let isVisual = MLXArray(visualRows).reshaped(1, count, 1)
        let index = MLXArray(0 ..< count)
        let isReference = ((index .>= MLXArray(Int32(textCount))) .&& (index .< MLXArray(Int32(targetStart)))).reshaped(1, count, 1)
        // modulation rows: time * 3 + tag (image 0, text 1); references run at t = max(t, 0.999)
        let time = timeCoordinates(sigma)
        let coordinates = references.isEmpty ? time : concatenated([time, timeCoordinates(1 - max(1 - sigma, 0.999))], axis: 0)
        let referenceRow = references.isEmpty ? 0 : 3
        var x = concatenated([prepared.text, h3Linear(fixed, "video_patch_proj", concatenated(patches, axis: 1)).asType(h3Float)], axis: 1)
        let order = (0 ..< layers).filter { !skipLayers.contains($0) }
        var flight = InFlight()
        for (position, i) in order.enumerated() {
            let prefix = "blocks.\(i)."
            var w = try stream.block(prefix, skip: ".adaln_proj.")
            // the next block, or the first one again when another step follows
            if position + 1 < order.count { stream.prefetch("blocks.\(order[position + 1]).", skip: ".adaln_proj.") }
            else if next > 0 { stream.prefetch("blocks.\(order[0]).", skip: ".adaln_proj.") }
            applyLoRAs(to: &w, prefix: prefix)
            // rows per time: image 0, text 1, audio 2; parts: shift, scale, gate of the attention, then of the feed-forward
            let m = modulation("blocks.\(i)", coordinates, rows: references.isEmpty ? 3 : 6, parts: 6).asType(h3Float)
            func part(_ k: Int) -> [MLXArray] { [m[1, k], m[0, k], m[referenceRow, k]] }
            var h = Self.modulate([h3Norm(x, w, "norm1", eps: 1e-5), isVisual, isReference] + part(1) + part(0))[0]
            x = Self.addGated([x, attention(w, h, rope: rope), isVisual, isReference] + part(2))[0]
            h = Self.modulate([h3Norm(x, w, "norm2", eps: 1e-5), isVisual, isReference] + part(4) + part(3))[0]
            x = Self.addGated([x, feedForward(w, h), isVisual, isReference] + part(5))[0]
            flight.push(x)
        }
        let last = modulation("final_layer", time, rows: 1, parts: 2)
        let y = h3Norm(x[0..., targetStart...], fixed, "final_layer.norm", eps: 1e-5).asType(.float32) * (1 + last[0, 1]) + last[0, 0]
        let (weight, bias) = head(sigma, next)
        let out = (matmul(y, weight.T) + bias).reshaped(rows, columns, 24, 2, 2).transposed(2, 0, 3, 1, 4).reshaped(1, 24, rows * 2, columns * 2)
        let v = -out[0..., 0..., ..<h0, ..<w0]
        eval(v)
        return v
    }
}

private extension Dictionary where Key == String, Value == StoredWeight {
    func prefixed(_ p: String) -> [String: StoredWeight] { Dictionary(uniqueKeysWithValues: map { (p + $0.key, $0.value) }) }
}

// MARK: - Pipeline

public final class MiniMaxH3Model: FlowImageModel, ScheduledFlowModel {
    public let family = "minimax_h3"
    public let displayName = "MiniMax H3 Image"
    public var policy: MemoryPolicy = .balanced
    public let latentChannels = 24
    public let latentFactor = 16
    public let defaultScheduler = "simple"
    public static let nativeScheduler = "minimax_h3"
    public static let schedulers = FlowSampler.schedulers + [nativeScheduler]
    public let transformerURL: URL, textEncoderURL: URL?, vaeURL: URL?, tokenizerDir: URL
    private let transformer: MiniMaxH3Transformer
    private var prepared: [MiniMaxH3Transformer.Prepared] = []
    private var schedule: [Float] = []
    private var failure: Error?
    private(set) var loraTimeline = FlowLoRATimeline()
    private var loraSpecs: [LoRASpec] = []
    private var loraCounts = (0, 0)

    public init(transformer: URL, textEncoder: URL?, vae: URL?, tokenizerDir: URL) throws {
        for u in [transformer, textEncoder, vae].compactMap({ $0 }) where !FileManager.default.fileExists(atPath: u.path) {
            throw SDXLError.missingFile(u.path)
        }
        transformerURL = transformer; textEncoderURL = textEncoder; vaeURL = vae; self.tokenizerDir = tokenizerDir
        self.transformer = try MiniMaxH3Transformer(url: transformer)
    }

    /// The blocks are always streamed: with free RAM macOS keeps the file in its cache, where a pass over the whole model
    /// takes half a second and the memory stays available to other apps. COMFYSWIFT_H3_STREAM=0 keeps the model instead.
    var keepsModel: Bool { ProcessInfo.processInfo.environment["COMFYSWIFT_H3_STREAM"] == "0" }

    public func encodeText(_ text: String) throws -> MLXArray {
        guard let textEncoderURL else { throw SDXLError.unsupported("Model loaded without a text encoder. Connect CLIPLoader.") }
        return try MiniMaxH3TextEncoder(weights: textEncoderURL, tokenizerDir: tokenizerDir).encode(text)
    }

    /// A prompt with pictures: hidden states and adaLN token tags (MiniMaxH3TextEncoder.encode(_:pictures:)).
    public func encodeText(_ text: String, pictures: [MLXArray]) throws -> (states: MLXArray, tags: [Int32]) {
        guard let textEncoderURL else { throw SDXLError.unsupported("Model loaded without a text encoder. Connect CLIPLoader.") }
        return try MiniMaxH3TextEncoder(weights: textEncoderURL, tokenizerDir: tokenizerDir).encode(text, pictures: pictures)
    }

    /// The text encoder never stays in memory.
    public func releaseTextEncoder() {}

    public func sigmas(_ scheduler: String, steps: Int, shift: Double?) throws -> [Float] {
        if scheduler == Self.nativeScheduler {
            // Use each distilled interval exactly once, without resampling the 1000-point Simple table.
            let grid = transformer.grid
            guard steps == grid.count - 1 else {
                throw SDXLError.unsupported("This checkpoint requires exactly \(grid.count - 1) steps with the minimax_h3 scheduler. Set Steps to \(grid.count - 1) and Denoise to 1, or use the simple scheduler for other step counts.")
            }
            return grid
        }
        return try FlowSampler.comfyCurve(scheduler, steps: steps, timesteps: 1000) { Double(sigma(at: $0)) }
    }

    /// ComfyUI's model sampling is linear between the grid points; a flow shift has no effect.
    private func sigma(at t: Double) -> Double {
        let g = transformer.grid, n = g.count - 1, pos = min(max(t, 0), 1) * Double(n), i = min(Int(pos), n - 1)
        let a = Double(g[n - i]), b = Double(g[n - i - 1])
        return a + (b - a) * (pos - Double(i))
    }

    public func percentToSigma(_ percent: Double, shift: Double?) -> Float {
        if percent <= 0 { return 1 }
        if percent >= 1 { return 0 }
        return Float(sigma(at: 1 - percent))
    }

    public func setLoRAs(_ specs: [LoRASpec]) throws -> (applied: Int, unmatched: Int) {
        if specs != loraSpecs {
            let timeline = FlowLoRATimeline()
            let data = try timeline.readAll(specs)
            loraTimeline = timeline
            loraCounts = transformer.setLoRAs(data)
            // Refined text depends on the active adapters even when the prompt stays the same.
            prepared.removeAll()
            loraSpecs = specs
        }
        return loraCounts
    }

    func invalidateLoRACaches() { prepared.removeAll() }

    public func prepareForSampling() throws {
        prepared = []; failure = nil; schedule = []
        transformer.stream.resident = keepsModel
        transformer.stream.resetStatistics()
    }

    public func setSigmaSchedule(_ sigmas: [Float]) { schedule = sigmas }

    public func checkSampling() throws { if let failure { throw failure } }

    public func finishSampling() {
        prepared = []
        transformer.stream.finish()
        Memory.clearCache()
        let s = transformer.stream
        if s.bytesRead > 0 {
            print(String(format: "  MiniMax H3: read %.1f GB from disk, waited %.1f s%@", Double(s.bytesRead) / 1e9, s.waited,
                         s.resident ? " (model stays in memory)" : " (block by block)"))
        }
    }

    public var supportsReferences: Bool { true }

    /// adaLN tags of each text context whose prompt holds pictures (picture blocks 0, text 1), set before sampling.
    /// A context without an entry is all text.
    public var tokenTags: [(context: MLXArray, tags: [Int32])] = []

    public func velocity(_ x: MLXArray, sigma: Float, context: MLXArray, skipLayers: Set<Int>) -> MLXArray {
        velocity(x, sigma: sigma, context: context, references: [], skipLayers: skipLayers)
    }

    public func velocity(_ x: MLXArray, sigma: Float, context: MLXArray, references: [MLXArray], skipLayers: Set<Int>) -> MLXArray {
        guard failure == nil else { return zeros(like: x) }
        do {
            let p: MiniMaxH3Transformer.Prepared
            if let known = prepared.first(where: { $0.context === context }) { p = known } else {
                p = try transformer.prepare(context)
                prepared.append(p)
            }
            // the sigma after this step, as ComfyUI finds it: the schedule's entry behind the nearest one
            var next: Float = 0
            if let i = schedule.indices.min(by: { abs(schedule[$0] - sigma) < abs(schedule[$1] - sigma) }) { next = schedule[min(i + 1, schedule.count - 1)] }
            let tags = tokenTags.first(where: { $0.context === context })?.tags
            return try transformer(x, sigma: sigma, next: next, prepared: p, references: references, tags: tags, skipLayers: skipLayers)
        } catch {
            // reported by checkSampling after this step
            failure = error
            return zeros(like: x)
        }
    }

    public func decode(_ latent: MLXArray) throws -> SDXLImages {
        guard let vaeURL else { throw SDXLError.unsupported("Model loaded without a VAE. Connect VAELoader.") }
        let v = try MiniMaxH3VAE(url: vaeURL)
        return try .joined((0 ..< latent.dim(0)).map { try v.decode(latent[$0 ..< $0 + 1]) })
    }
}

// MARK: - Test against reference results (small random weights, Tools/minimax-h3/make_ref.py), on the CPU only

public enum MiniMaxH3Debug {
    /// Checks the real files without computing anything: recognition, layout, and how fast the blocks come from the disk.
    public static func files(transformer: URL, textEncoder: URL, vae: URL, tokenizerDir: URL, prompt: String) throws -> String {
        var lines = ["Detected: image model \(MiniMaxH3Transformer.isMiniMaxH3(transformer)), text \(MiniMaxH3TextEncoder.isMiniMaxH3(textEncoder)), VAE \(MiniMaxH3VAE.isMiniMaxH3(vae))"]
        lines.append("Tokens: \(try QwenTokenizer(directory: tokenizerDir).encode(prompt))")
        let t = try MiniMaxH3Transformer(url: transformer)
        lines.append("Image model: \(t.layers) blocks, width \(t.dim), \(t.heads) heads, stages \(t.grid)")
        for (name, stream, prefix) in [("Image model", t.stream, "blocks."), ("text encoder", try BlockStream(url: textEncoder), "model.layers.")] {
            let n = stream.count(prefix, probe: name == "Image model" ? "norm1.weight" : "input_layernorm.weight")
            for pass in 1 ... 2 {
                stream.resetStatistics()
                let t0 = Date()
                for i in 0 ..< n {
                    _ = try stream.block("\(prefix)\(i).", skip: ".adaln_proj.")
                    if i + 1 < n { stream.prefetch("\(prefix)\(i + 1).", skip: ".adaln_proj.") }
                }
                let s = Date().timeIntervalSince(t0)
                lines.append(String(format: "%@, pass %d: %d blocks, %.1f GB in %.1f s (%.1f GB/s)", name, pass, n, Double(stream.bytesRead) / 1e9, s,
                                    Double(stream.bytesRead) / 1e9 / s))
            }
            stream.finish()
        }
        lines.append(String(format: "Peak MLX memory: %.2f GB", Double(Memory.peakMemory) / 1e9))
        return lines.joined(separator: "\n")
    }

    /// On the CPU. (Device.setDefault is ignored once MLX is in use, so the scoped form.)
    public static func run(directory: URL) throws -> String {
        defer { h3Float = .bfloat16 }
        return try [DType.bfloat16, .float32].map { type in
            h3Float = type
            return try "Computing with \(type)\n" + Device.withDefaultDevice(.cpu) { try compareAll(directory) }
        }.joined(separator: "\n")
    }

    private static func compareAll(_ directory: URL) throws -> String {
        let r = try loadArrays(url: directory.appending(path: "ref.safetensors"), stream: .cpu)
        var lines: [String] = ["Device: \(Device.defaultDevice())"]
        func compare(_ name: String, _ got: MLXArray, _ want: MLXArray) {
            let d = abs(got.asType(.float32) - want.asType(.float32))
            lines.append(String(format: "%@ %@: max %.4f, mean %.4f (relative)", name, "\(got.shape)", (d.max() / abs(want).max()).item(Float.self),
                                (d.mean() / abs(want).mean()).item(Float.self)))
        }
        let model = try MiniMaxH3Model(transformer: directory.appending(path: "dit.safetensors"), textEncoder: nil, vae: nil, tokenizerDir: directory)
        let native = try model.sigmas(MiniMaxH3Model.nativeScheduler, steps: 6, shift: nil)
        let simple = try model.sigmas("simple", steps: 6, shift: nil)
        let uniPC = try FlowGuidance().kSamplerSigmas(model, sampler: "uni_pc", scheduler: MiniMaxH3Model.nativeScheduler, steps: 6)
        guard native == [1, 0.9675237, 0.8875485, 0.75, 0.5327739, 0.23200887, 0], simple != native, uniPC == native,
              (try? model.sigmas(MiniMaxH3Model.nativeScheduler, steps: 5, shift: nil)) == nil else {
            throw SDXLError.unsupported("MiniMax H3: incorrect step schedule in reference test.")
        }
        lines.append("Verified the exact six steps of the minimax_h3 scheduler")
        let t = try MiniMaxH3Transformer(url: directory.appending(path: "dit.safetensors"))
        t.stream.int8GPU = false
        for resident in [false, true] {
            t.stream.resident = resident
            let p = try t.prepare(r["context"]!)
            let g = t.grid
            for (name, sigma, next) in [("first", g[0], g[1]), ("third", g[2], g[3]), ("last", g[5], g[6]), ("wide", Float(0.75), Float(0))] {
                compare("Image model \(name)\(resident ? " (in memory)" : "")", try t(r["latent"]!, sigma: sigma, next: next, prepared: p), r["out_" + name]!)
            }
            t.stream.finish()
        }
        if let want = r["refined_lora"] {
            let baseline = try t.prepare(r["context"]!).text
            let spec = LoRASpec(path: directory.appending(path: "refiner.safetensors").path, strength: 0.75)
            let counts = t.setLoRAs(try FlowLoRA.read(spec))
            let got = try t.prepare(r["context"]!).text
            compare("Token Refiner with LoRA", got, want)
            _ = t.setLoRAs([:])
            let reset = try t.prepare(r["context"]!).text
            let error = abs(got.asType(.float32) - want).mean().item(Float.self)
            let effect = abs(baseline.asType(.float32) - want).mean().item(Float.self)
            guard counts == (2, 0), error < effect * 0.25, abs(reset - baseline).max().item(Float.self) == 0 else {
                throw SDXLError.unsupported("MiniMax H3: Token Refiner LoRA differs from the reference.")
            }
        }
        let enc = try MiniMaxH3TextEncoder(weights: directory.appending(path: "text.safetensors"), tokenizer: nil)
        enc.int8GPU = false
        compare("Text", try enc.encode(ids: r["ids"]!.asArray(Int32.self)), r["text"]!)
        let v = try MiniMaxH3VAE(url: directory.appending(path: "vae.safetensors"))
        for k in ["", "_small"] { compare("VAE\(k)", try v.decode(r["vae_latent" + k]!).pixels, r["vae_pixels" + k]!) }
        return lines.joined(separator: "\n")
    }
}
