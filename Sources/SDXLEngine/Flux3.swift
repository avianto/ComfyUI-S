// FLUX 3 Image Klein Distilled. T2I uses the image and text streams only.
// Architecture: black-forest-labs/flux-3-image-klein, src/flux3/dit.py.
// Scheduling and padding follow the ComfyUI Flux3 model and tokenizer.
import Foundation
import MLX

extension ZImageTextEncoder {
    func flux3Context(_ text: String) -> MLXArray {
        let prompt = text.hasPrefix("<|im_start|>") ? text : "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n"
        var ids = Array(tokenizer.encode(prompt).prefix(4096))
        let count = ids.count
        let length = min(4096, (count + 79) / 80 * 80)
        ids += Array(repeating: 151643, count: length - count)
        // The image transformer sees the padding tokens too. Qwen masks them
        // as keys, but their queries must use position 1.
        let layers = stride(from: 3, through: 31, by: 4).map { $0 }
        return concatenated(hiddenStates(ids: ids, layers: layers, validTokens: count, paddingPosition: 1), axis: -1)
    }
}

private final class Flux3Transformer {
    private var weights: [String: StoredWeight]
    private var ane: AneProjectionCache?
    private var weightsReady = false
    private let prefix: String
    private let projectionShapes: [String: [Int]]
    private var adapters: [String: [LoRAPair]] = [:]
    private static let projections = ["q_proj", "k_proj", "v_proj"]
    let fusedQKV: Bool
    private typealias Rotation = (cos: MLXArray, sin: MLXArray)
    private struct Modulation {
        let shift: MLXArray, scale: MLXArray, gate: MLXArray
    }

    // Validate every weight used by the requested streams before sampling.
    static func matches(_ header: BlockStream, prefix: String, editing: Bool = false) -> Bool {
        let fused = header.has(prefix + "single_blocks.0.qkv.weight")
        func has(_ key: String, _ shape: [Int], _ dtype: String = "BF16") -> Bool {
            guard let item = header.entries[prefix + key], item.dtype == dtype, item.shape == shape else { return false }
            let bytes = dtype == "BF16" ? 2 : (dtype == "F32" ? 4 : 1)
            return item.length == shape.reduce(bytes, *)
        }
        // Only the attention and feed-forward matrices use ConvRot. The outer
        // projections, time embeddings and normalization stay in BF16.
        func projection(_ name: String, _ shape: [Int]) -> Bool {
            if !fused { return has(name + ".weight", shape) }
            guard has(name + ".weight", shape, "I8"), has(name + ".weight_scale", [shape[0], 1], "F32"),
                  let info = header.quantizationDescriptor(prefix + name) else { return false }
            return info["format"] as? String == "int8_tensorwise" && info["convrot"] as? Bool == true
                && info["convrot_groupsize"] as? Int == 256
        }
        guard has("ref_time_in.in_layer.weight", [3072, 256]),
              has("emb_in.image.weight", [3072, 128]), has("txt_in.weight", [3072, 20480]),
              has("final_layer.image.adaLN_modulation.1.weight", [6144, 3072]),
              has("final_layer.image.linear.weight", [128, 3072]) else { return false }
        for time in ["time_in", "ref_time_in"] {
            guard has(time + ".in_layer.weight", [3072, 256]), has(time + ".out_layer.weight", [3072, 3072]) else { return false }
        }
        var modes = ["txt", "image"]
        var streams = [("content_mode_blocks.image", 5), ("txt_mode_blocks", 5), ("single_blocks", 28)]
        if editing {
            guard has("emb_in.image_cond.weight", [3072, 128]) else { return false }
            modes.append("image_cond")
            streams.append(("content_mode_blocks.image_cond", 5))
        }
        for stage in ["early", "single"] {
            for mode in modes where !has("\(stage)_stream_modulations.\(mode).lin.weight", [9216, 3072]) { return false }
        }
        for (stream, depth) in streams {
            for i in 0 ..< depth {
                let key = "\(stream).\(i)."
                if fused {
                    guard projection(key + "qkv", [9216, 3072]) else { return false }
                } else {
                    for proj in ["q_proj", "k_proj", "v_proj"] where !projection(key + proj, [3072, 3072]) { return false }
                }
                guard projection(key + "attn_out", [3072, 3072]),
                      projection(key + "mlp_in", [18432, 3072]), projection(key + "mlp_out", [3072, 9216]),
                      has(key + "norm.query_norm.scale", [128]), has(key + "norm.key_norm.scale", [128]) else { return false }
            }
        }
        return true
    }

    static let prefixes = ["model.diffusion_model.", "diffusion_model.", ""]
    private static let editPrefixes = ["content_mode_blocks.image_cond.", "emb_in.image_cond.",
                                       "early_stream_modulations.image_cond.", "single_stream_modulations.image_cond."]
    init(_ url: URL) throws {
        let header = try BlockStream(url: url)
        guard let prefix = Self.prefixes.first(where: { Self.matches(header, prefix: $0) }) else {
            throw SDXLError.unsupported("Expected FLUX 3 Image Klein Distilled BF16 or INT8 ConvRot.")
        }
        self.prefix = prefix
        fusedQKV = header.has(prefix + "single_blocks.0.qkv.weight")
        // Include the edit-only projections without reading their tensors for a T2I run.
        // Expose split Q/K/V names to adapters even when the checkpoint packs them.
        var shapes = [String: [Int]]()
        for (key, entry) in header.entries where key.hasPrefix(prefix) && key.hasSuffix(".weight") && entry.shape.count == 2 {
            let path = String(key.dropFirst(prefix.count).dropLast(".weight".count))
            if path.hasSuffix(".qkv") {
                for part in Self.projections { shapes[String(path.dropLast(3)) + part] = [entry.shape[0] / 3, entry.shape[1]] }
            } else {
                shapes[path] = entry.shape
            }
        }
        projectionShapes = shapes
        weights = try loadStoredWeights(url, stripPrefixes: prefix.isEmpty ? [] : [prefix],
            skipPrefixes: Self.editPrefixes.map { prefix + $0 })
    }

    func setLoRAs(_ specs: [LoRASpec], timeline: FlowLoRATimeline) throws -> (applied: Int, unmatched: Int) {
        var next = [String: [LoRAPair]]()
        var applied = 0, unmatched = 0
        let fusedNames = projectionShapes.keys.filter { $0.hasSuffix(".q_proj") }.map { String($0.dropLast(6)) + "qkv" }
        let known = Array(projectionShapes.keys) + fusedNames
        for spec in specs where spec.strength != 0 {
            guard spec.strength.isFinite, spec.region == nil, !spec.insideIPAdapter else {
                throw SDXLError.unsupported("FLUX 3 requires a model LoRA without regional masks or IP-Adapter weights.")
            }
            let name = (spec.path as NSString).lastPathComponent
            let data = FlowLoRA.resolveKohya(try timeline.read(spec), known: known)
            let before = applied
            for (key, pairs) in data {
                let fused = key.hasSuffix(".qkv")
                let targets = fused ? Self.projections.map { String(key.dropLast(3)) + $0 } : [key]
                guard let shape = projectionShapes[targets[0]], targets.allSatisfy({ projectionShapes[$0] == shape }) else {
                    unmatched += 1
                    continue
                }
                for pair in pairs {
                    guard case .lowRank(let a, let b) = pair.kind,
                          a.ndim == 2, b.ndim == 2, a.dim(0) > 0, a.dim(0) == b.dim(1),
                          a.dim(1) == shape[1], b.dim(0) == shape[0] * targets.count, pair.scale.isFinite else {
                        throw SDXLError.unsupported("Incompatible FLUX 3 LoRA projection in \(name): \(key).")
                    }
                    for (i, target) in targets.enumerated() {
                        let rows = i * shape[0] ..< (i + 1) * shape[0]
                        next[target, default: []].append(fused ? pair.rows(rows) : pair)
                    }
                }
                applied += 1
            }
            guard applied > before else { throw SDXLError.unsupported("No matching FLUX 3 LoRA layers in \(name).") }
        }
        // Only publish after validating the entire stack. An empty stack restores the original weights.
        adapters = next
        return (applied, unmatched)
    }

    private func adapted(_ y: MLXArray, _ x: MLXArray, _ key: String) -> MLXArray {
        guard let pairs = adapters[key] else { return y }
        return pairs.reduce(y) { $0 + $1.apply(x) }
    }

    func prepareNeuralEngine(policy: MemoryPolicy) {
        let model: ImageANEPolicy = fusedQKV ? .flux3INT8 : .flux3BF16
        ane = AneProjectionCache.prepared(ane, for: model, policy: policy) {
            guard !weightsReady else { return }
            for w in weights.values { w.evaluate() }
            weightsReady = true
        }
    }

    private func linear(_ x: MLXArray, _ key: String) -> MLXArray {
        adapted(weights.linear(x, key, ane: ane), x, key)
    }

    // Keep text-only loads small. Publish the entire reference stream together
    // so a failed read cannot leave a partially initialized cached transformer.
    func prepareEdit(_ url: URL) throws {
        guard weights["emb_in.image_cond.weight"] == nil else { return }
        let reader = try BlockStream(url: url)
        guard Self.matches(reader, prefix: prefix, editing: true),
              fusedQKV == reader.has(prefix + "single_blocks.0.qkv.weight") else {
            throw SDXLError.unsupported("FLUX 3 editing needs a complete Klein Distilled checkpoint with image conditioning.")
        }
        var extra: [String: StoredWeight] = [:]
        for group in Self.editPrefixes {
            for (key, weight) in try reader.block(prefix + group) {
                weight.evaluate()
                extra[group + key] = weight
            }
        }
        weights.merge(extra) { _, new in new }
    }

    private func time(_ values: [Float], _ key: String) -> MLXArray {
        let t = (MLXArray(values).asType(.bfloat16) * 1000).asType(.float32).reshaped(-1, 1)
        let freq = exp(-log(Float(10000)) * MLXArray(0 ..< 128).asType(.float32) / 128)
        let a = t * freq
        let v = concatenated([cos(a), sin(a)], axis: -1).asType(.bfloat16)
        return linear(siluF(linear(v, key + ".in_layer")), key + ".out_layer")
    }

    private func modulation(_ vec: MLXArray, _ key: String) -> Modulation {
        let v = linear(siluF(vec), key + ".lin").reshaped(1, 1, -1).split(parts: 3, axis: -1)
        return Modulation(shift: v[0], scale: v[1], gate: v[2])
    }

    private func rotation(_ rows: Int, _ cols: Int, _ refs: [MLXArray], _ text: Int) -> Rotation {
        // Each grid has its own origin. Axis four distinguishes target (0),
        // ordered reference images (-1, -2, ...) and text positions (0, 1, ...).
        func grid(_ h: Int, _ w: Int, _ index: Int) -> MLXArray {
            let xy = 0 ..< h * w
            let y = MLXArray(xy.map { Float($0 / w) * 0.5 })
            let x = MLXArray(xy.map { Float($0 % w) * 0.5 })
            let zero = MLXArray.zeros([h * w])
            return stacked([zero, y, x, zero + Float(index)], axis: 1)
        }
        var parts = [grid(rows, cols, 0)]
        for (i, ref) in refs.enumerated() { parts.append(grid(ref.dim(2), ref.dim(3), -1 - i)) }
        let z = MLXArray.zeros([text])
        parts.append(stacked([z, z, z, MLXArray(0 ..< text).asType(.float32)], axis: 1))
        let ids = concatenated(parts, axis: 0)
        let basis = MLXArray((0 ..< 16).map { pow(Float(10000), -Float($0) / 16) })
        let phase = (ids.expandedDimensions(axis: 2) * basis).reshaped(ids.dim(0), 64)
        return (cos(phase), sin(phase))
    }

    private func block(_ x: MLXArray, _ p: String, _ pe: Rotation,
                       _ spans: [(Range<Int>, Modulation)]) -> MLXArray {
        let n = x.dim(1)
        let norm = MLXFast.layerNorm(x, weight: nil, bias: nil, eps: 1e-6)
        func apply(_ value: MLXArray, _ f: (MLXArray, Modulation) -> MLXArray) -> MLXArray {
            if spans.count == 1 { return f(value, spans[0].1) }
            return concatenated(spans.map { f(value[0..., $0.0], $0.1) }, axis: 1)
        }
        let h = apply(norm) { $0 * (1 + $1.scale) + $1.shift }
        // The INT8 checkpoint packs Q, K, V in that order. Split the result
        // along features before head reshaping so the weight stays compressed.
        let qkv: [MLXArray]
        if fusedQKV {
            // Apply deltas to the corresponding output slice, using the original,
            // unrotated input. The ConvRot base stays compressed.
            let parts = weights.linear(h, p + "qkv", ane: ane).split(parts: 3, axis: -1)
            qkv = zip(parts, Self.projections).map { adapted($0, h, p + $1) }
        } else {
            qkv = Self.projections.map { linear(h, p + $0) }
        }
        func project(_ index: Int, norm: String? = nil) -> MLXArray {
            var v = qkv[index].reshaped(1, n, 24, 128)
            if let norm {
                let scale = weights.vector(p + "norm." + norm + "_norm.scale", .bfloat16)
                v = MLXFast.rmsNorm(v, weight: scale, eps: 1e-6)
                v = Qwen21Transformer.applyRope(v, cos: pe.cos, sin: pe.sin)
            }
            return v.transposed(0, 2, 1, 3)
        }
        let attn = MLXFast.scaledDotProductAttention(queries: project(0, norm: "query"), keys: project(1, norm: "key"),
            values: project(2), scale: 1 / Float(128).squareRoot(), mask: .none).transposed(0, 2, 1, 3).reshaped(1, n, 3072)
        let mlp = linear(h, p + "mlp_in").split(parts: 2, axis: -1)
        let out = linear(attn, p + "attn_out") + linear(siluF(mlp[0]) * mlp[1], p + "mlp_out")
        return x + apply(out) { $0 * $1.gate }
    }

    func callAsFunction(_ latent: MLXArray, sigma: Float, next: Float, context: MLXArray, references: [MLXArray], skipLayers: Set<Int>) -> MLXArray {
        let h = latent.dim(2), w = latent.dim(3), n = h * w
        let r = references.reduce(0) { $0 + $1.dim(2) * $1.dim(3) }
        let startText = n + r
        let pe = rotation(h, w, references, context.dim(1))
        let imagePE = (pe.cos[..<n], pe.sin[..<n])
        let textPE = (pe.cos[startText...], pe.sin[startText...])
        // The next sigma affects all streams, including text and references at t = 0.
        let vec = time([sigma, 0], "time_in") + time([next], "ref_time_in")
        let imageVec = vec[0 ..< 1], textVec = vec[1 ..< 2]
        let imageMod = modulation(imageVec, "early_stream_modulations.image")
        let textMod = modulation(textVec, "early_stream_modulations.txt")
        var image = linear(latent.reshaped(1, 128, n).transposed(0, 2, 1).asType(.bfloat16), "emb_in.image")
        var txt = linear(context.asType(.bfloat16), "txt_in")
        for i in 0 ..< 5 {
            image = block(image, "content_mode_blocks.image.\(i).", imagePE, [(0 ..< n, imageMod)])
            txt = block(txt, "txt_mode_blocks.\(i).", textPE, [(0 ..< context.dim(1), textMod)])
        }
        var parts = [image]
        var spans = [(0 ..< n, modulation(imageVec, "single_stream_modulations.image"))]
        if r > 0 {
            let refPE = (pe.cos[n ..< startText], pe.sin[n ..< startText])
            let refMod = modulation(textVec, "early_stream_modulations.image_cond")
            let tokens = references.map { $0.reshaped(1, 128, -1).transposed(0, 2, 1) }
            var ref = linear(concatenated(tokens, axis: 1).asType(.bfloat16), "emb_in.image_cond")
            for i in 0 ..< 5 {
                ref = block(ref, "content_mode_blocks.image_cond.\(i).", refPE, [(0 ..< r, refMod)])
            }
            parts.append(ref)
            spans.append((n ..< startText, modulation(textVec, "single_stream_modulations.image_cond")))
        }
        parts.append(txt)
        spans.append((startText ..< startText + context.dim(1), modulation(textVec, "single_stream_modulations.txt")))
        var x = concatenated(parts, axis: 1)
        for i in 0 ..< 28 where !skipLayers.contains(i) {
            if RunCancellation.requested { return latent }
            x = block(x, "single_blocks.\(i).", pe, spans)
            if i % 4 == 3 { eval(x) }
        }
        let last = "final_layer.image."
        let params = linear(siluF(imageVec), last + "adaLN_modulation.1").split(parts: 2, axis: -1)
        let result = MLXFast.layerNorm(x[0..., ..<n], weight: nil, bias: nil, eps: 1e-6) * (1 + params[1]) + params[0]
        return linear(result, last + "linear").transposed(0, 2, 1).reshaped(1, 128, h, w).asType(.float32)
    }
}

public final class Flux3Model: FlowImageModel, ScheduledFlowModel {
    public let family = "flux3"
    public let displayName = "FLUX 3 Image Klein Distilled"
    public var policy: MemoryPolicy = .balanced
    public let latentChannels = 128
    public let latentFactor = 16
    public let defaultScheduler = "simple"
    public static let schedulers = FlowSampler.schedulers
    public let transformerURL: URL, textEncoderURL: URL?, vaeURL: URL?
    private let tokenizerDir: URL
    private var transformer: Flux3Transformer?
    private(set) var loraTimeline = FlowLoRATimeline()
    private var loraSpecs: [LoRASpec] = []
    private var textEncoder: ZImageTextEncoder?
    private var vae: Flux2SmallVAE?
    private var schedule: [Float] = []

    public enum Precision { case bf16, int8ConvRot }

    public static func distilledPrecision(_ url: URL) -> Precision? {
        guard safetensorsHeader(url)?.contains("ref_time_in.in_layer.weight") == true,
              let header = try? BlockStream(url: url),
              let prefix = Flux3Transformer.prefixes.first(where: { Flux3Transformer.matches(header, prefix: $0) }) else { return nil }
        return header.has(prefix + "single_blocks.0.qkv.weight") ? .int8ConvRot : .bf16
    }

    public init(transformer: URL, textEncoder: URL?, vae: URL?, tokenizerDir: URL) {
        transformerURL = transformer; textEncoderURL = textEncoder; vaeURL = vae; self.tokenizerDir = tokenizerDir
    }

    public func prepareForSampling() throws {
        if transformer == nil { transformer = try Flux3Transformer(transformerURL) }
        transformer?.prepareNeuralEngine(policy: policy)
    }

    public var supportsReferences: Bool { true }

    func prepareEdit(positive: [MLXArray], negative: [MLXArray]) throws {
        guard !positive.isEmpty || !negative.isEmpty else { return }
        guard !positive.isEmpty else { throw SDXLError.unsupported("Connect FLUX 3 reference images to positive conditioning.") }
        guard max(positive.count, negative.count) <= 10 else {
            throw SDXLError.unsupported("FLUX 3 supports up to ten reference images.")
        }
        for ref in positive + negative {
            guard ref.ndim == 4, ref.dim(0) > 0, ref.dim(1) == 128, ref.dim(2) > 0, ref.dim(3) > 0 else {
                throw SDXLError.unsupported("FLUX 3 references must be images encoded with the full FLUX.2 VAE.")
            }
        }
        guard let transformer else { throw SDXLError.unsupported("Prepare the FLUX 3 model before loading references.") }
        try transformer.prepareEdit(transformerURL)
        transformer.prepareNeuralEngine(policy: policy)  // include the extra reference weights
    }

    public func setLoRAs(_ specs: [LoRASpec]) throws -> (applied: Int, unmatched: Int) {
        if specs == loraSpecs { return (specs.isEmpty ? 0 : -1, 0) }
        try prepareForSampling()
        guard let transformer else { throw SDXLError.unsupported("FLUX 3 transformer is unavailable.") }
        let timeline = FlowLoRATimeline()
        let result = try transformer.setLoRAs(specs, timeline: timeline)
        loraTimeline = timeline
        loraSpecs = specs
        return result
    }

    public func encodeText(_ text: String) throws -> MLXArray {
        guard let textEncoderURL else { throw SDXLError.unsupported("FLUX 3 needs a Qwen3-VL-4B text encoder.") }
        if policy.unloadTextEncoders {
            transformer = nil
            loraSpecs = []
            loraTimeline = FlowLoRATimeline()
            Memory.clearCache()
        }
        if textEncoder == nil { textEncoder = try ZImageTextEncoder(weights: textEncoderURL, tokenizerDir: tokenizerDir) }
        let c = textEncoder!.flux3Context(text)
        eval(c)
        return c
    }

    public func releaseTextEncoder() { textEncoder = nil; Memory.clearCache() }
    public func setSigmaSchedule(_ sigmas: [Float]) { schedule = sigmas }
    public func finishSampling() { schedule = [] }

    // ComfyUI ModelSamplingFlux uses a 10,000-entry table with mu = ln(6.93).
    public func sigmas(_ scheduler: String, steps: Int, shift: Double?) throws -> [Float] {
        try FlowSampler.comfyCurve(scheduler, steps: steps, timesteps: shift == nil ? 10000 : 1000) {
            timeSNRShift(shift ?? exp(1.93586), $0)
        }
    }

    public func percentToSigma(_ percent: Double, shift: Double?) -> Float {
        Float(timeSNRShift(shift ?? exp(1.93586), min(1, max(0, 1 - percent))))
    }

    public func velocity(_ x: MLXArray, sigma: Float, context: MLXArray, skipLayers: Set<Int>) -> MLXArray {
        velocity(x, sigma: sigma, context: context, references: [], skipLayers: skipLayers)
    }

    public func velocity(_ x: MLXArray, sigma: Float, context: MLXArray, references: [MLXArray], skipLayers: Set<Int>) -> MLXArray {
        let i = schedule.indices.min { abs(schedule[$0] - sigma) < abs(schedule[$1] - sigma) }
        let next = i.map { schedule[min($0 + 1, schedule.count - 1)] } ?? 0
        return transformer!(x, sigma: sigma, next: next, context: context, references: references, skipLayers: skipLayers)
    }

    private func autoencoder() throws -> Flux2SmallVAE {
        guard let vaeURL else { throw SDXLError.unsupported("FLUX 3 needs the FLUX.2 VAE.") }
        if let vae { return vae }
        let loaded = try Flux2SmallVAE(url: vaeURL)
        vae = loaded
        return loaded
    }

    public func encodeImages(_ images: SDXLImages) throws -> MLXArray {
        guard images.width >= 16, images.height >= 16 else {
            throw SDXLError.unsupported("FLUX 3 reference images must be at least 16 × 16 pixels.")
        }
        var refs: [MLXArray] = []
        for b in 0 ..< images.count {
            let ref = try encodePixels(vaeInput(images, index: b))
            eval(ref)
            refs.append(ref)
            Memory.clearCache()
        }
        return concatenated(refs, axis: 0)
    }

    public func encodePixels(_ pixels: MLXArray) throws -> MLXArray {
        try autoencoder().encode(pixels)
    }

    public func decode(_ latent: MLXArray) throws -> SDXLImages {
        let decoder = try autoencoder()
        var images: [SDXLImages] = []
        for b in 0 ..< latent.dim(0) { images.append(decoder.decode(latent[b ..< b + 1])); Memory.clearCache() }
        return .joined(images)
    }
}
