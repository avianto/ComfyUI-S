// MOSS Image pipeline: SDMLX MOSS package (BF16 transformer) + shared Qwen3.5 text encoder + FLUX.2 small VAE.
// Text to image with flow Euler sampling, ComfyUI noise (torch CPU randn) and the moss/simple/normal schedulers.

import Foundation
import MLX

/// What the MOSS edit and control nodes attach to a prompt.
public struct MossConditioning {
    /// How the reference images enter the model; every edit LoRA was trained with one of these.
    public enum References {
        case isolated  // they only see each other (kept for the whole run), on the image's text position
        case isolatedAtTextStart
        case joint  // in the sequence at t = 0, seeing everything
        case jointSameTime
    }
    public struct Control {
        /// [color | depth] latents [B, 256, h, w], strength already applied
        var latents: MLXArray
        var start: Double, end: Double
        public init(latents: MLXArray, start: Double, end: Double) { self.latents = latents; self.start = start; self.end = end }
    }
    public var references: References?
    /// added to the attention scores of each text token
    public var textBias: [Float]?
    public var controls: [Control] = []
    public init(references: References? = nil, textBias: [Float]? = nil) { self.references = references; self.textBias = textBias }
}

/// Models that treat the positive and the negative prompt differently
protocol FlowBranchAware: AnyObject { var negativeBranch: Bool { get set } }

public final class MossModel: FlowImageModel, ScheduledFlowModel, FlowBatchAware, FlowBranchAware {
    public let family = "moss-image"
    public let displayName = "MOSS"
    public let latentChannels = 128
    public let latentFactor = 16
    public let defaultScheduler = "moss"
    public let transformerURL: URL, textEncoderURL: URL?, vaeURL: URL?, tokenizerURL: URL
    public var policy: MemoryPolicy = .balanced
    public static let schedulers = ["moss"] + FlowSampler.schedulers
    public static let samplers = ["euler"]
    public static let shift: Double = 5

    private var transformer: MossTransformer
    private var textEncoder: MossTextEncoder?
    private var vae: Flux2SmallVAE?

    public init(transformer: URL, textEncoder: URL?, vae: URL?, tokenizer: URL) throws {
        for u in [transformer, textEncoder, vae, tokenizer].compactMap({ $0 }) where !FileManager.default.fileExists(atPath: u.path) {
            throw SDXLError.missingFile(u.path)
        }
        transformerURL = transformer; textEncoderURL = textEncoder; vaeURL = vae; tokenizerURL = tokenizer
        self.transformer = try MossTransformer.load(transformer)
    }

    /// SDMLX MOSS package (manifest package_format sdmlx-moss-image-*); shared parts live in the models root.
    public static func isMossPackage(_ url: URL) -> Bool {
        guard let d = try? Data(contentsOf: url.appending(path: "manifest.json")),
              let m = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return false }
        return (m["base_model_family"] as? String) == "moss-image"
    }

    /// Resolves transformer, text encoder and VAE of a package. modelsRoot is ComfyUI's models folder.
    public static func packageParts(_ url: URL, modelsRoot: URL) throws -> (transformer: URL, textEncoder: URL, vae: URL) {
        let d = try Data(contentsOf: url.appending(path: "manifest.json"))
        guard let m = try JSONSerialization.jsonObject(with: d) as? [String: Any],
              let comps = m["components"] as? [String: Any], let t = comps["transformer"] as? String
        else { throw SDXLError.unsupported("Missing transformer in MOSS package: \(url.lastPathComponent)") }
        let shared = m["shared_components"] as? [String: [String: Any]] ?? [:]
        func part(_ key: String, _ fallbackCategory: String, _ fallbackName: String) -> URL {
            let category = shared[key]?["category"] as? String ?? fallbackCategory
            let name = shared[key]?["name"] as? String ?? fallbackName
            return modelsRoot.appending(path: category).appending(path: name)
        }
        return (url.appending(path: t),
                part("text_encoder", "text_encoders", "mossImage_sft_txt_int8.safetensors"),
                part("vae", "vae", "moss_image_small_vae.safetensors"))
    }

    // MARK: Text

    public func encodeText(_ text: String) throws -> MLXArray {
        guard let textEncoderURL else { throw SDXLError.unsupported("Model loaded without a text encoder. Connect CLIPLoader.") }
        if textEncoder == nil { textEncoder = try MossTextEncoder(weights: textEncoderURL, tokenizerJSON: tokenizerURL) }
        let c = textEncoder!.encode(text)
        eval(c)
        return c
    }

    public func encodeGrounded(_ text: String, images: [MLXArray]) throws -> MossGroundedText {
        guard let textEncoderURL else { throw SDXLError.unsupported("Model loaded without a text encoder. Connect CLIPLoader.") }
        if textEncoder == nil { textEncoder = try MossTextEncoder(weights: textEncoderURL, tokenizerJSON: tokenizerURL) }
        return try textEncoder!.encodeGrounded(text, images: images)
    }

    /// Frees the text encoder (it is reloaded for the next prompt), as SDMLX does before sampling.
    public func releaseTextEncoder() {
        textEncoder = nil
        Memory.clearCache()
    }

    // MARK: Schedules

    public func sigmas(_ scheduler: String, steps: Int, shift: Double?) throws -> [Float] {
        try Self.curve(scheduler, steps: steps, shift: shift ?? Self.shift)
    }

    private(set) var loraTimeline = FlowLoRATimeline()
    private var loraSpecs: [LoRASpec] = []

    /// Only the active transformer is retained. A failed conversion never replaces it.
    public private(set) var cachedPatchKey: String?
    public func useSpeedPatch(_ key: String, weights: [String: StoredWeight]) throws {
        let next = try MossTransformer.load(weights: weights)
        replaceTransformer(next, key: key)
    }

    public func restoreBase() throws {
        guard cachedPatchKey != nil else { return }
        // The global ANE cache retains per-layer buffers even after a transformer swap.
        AneLinearCache.clear()
        Memory.clearCache()
        let base = try MossTransformer.load(transformerURL)
        replaceTransformer(base, key: nil)
    }

    private func replaceTransformer(_ next: MossTransformer, key: String?) {
        transformer = next
        cachedPatchKey = key
        loraTimeline = FlowLoRATimeline()
        loraSpecs = []
        referenceCache = []; editCache = []; controlCache = []
        Memory.clearCache()
    }

    public func setLoRAs(_ specs: [LoRASpec]) throws -> (applied: Int, unmatched: Int) {
        if specs == loraSpecs { return (specs.isEmpty ? 0 : -1, 0) }
        var data: [String: [LoRAPair]] = [:]
        var regional: [(region: LoRARegion, data: [String: [LoRAPair]])] = []
        var embedder: (weight: MLXArray, bias: MLXArray)?
        let timeline = FlowLoRATimeline()
        for s in specs {
            let d = try timeline.read(s)
            if let e = try Self.controlEmbedder(URL(fileURLWithPath: s.path)) {
                if s.region != nil { throw SDXLError.unsupported("A Control LoRA cannot be limited to a box.") }
                embedder = e
            }
            if let r = s.region {
                if regional.contains(where: { $0.region.number == r.number && $0.region != r }) {
                    throw SDXLError.unsupported("Regional LoRA: all LoRAs for box \(r.number) require the same feather and skirt settings.")
                }
                regional.append((r, d))
            } else {
                for (k, v) in d { data[k, default: []] += v }
            }
        }
        let result = transformer.setLoRAs(data, regional: regional)
        if let i = result.regional.firstIndex(of: 0) {
            _ = transformer.setLoRAs([:])
            transformer.controlEmbedder = nil
            loraTimeline = FlowLoRATimeline()
            loraSpecs = []
            throw SDXLError.unsupported("The LoRA for box \(regional[i].region.number) is incompatible with MOSS.")
        }
        transformer.controlEmbedder = embedder
        loraTimeline = timeline
        loraSpecs = specs
        return (result.applied + result.regional.reduce(0, +), result.unmatched)
    }

    /// The widened image projection of a color/depth control adapter (full weights next to the LoRA), nil for other files
    static func controlEmbedder(_ url: URL) throws -> (weight: MLXArray, bias: MLXArray)? {
        guard let h = safetensorsHeader(url), h.contains("video_embedder.weight") || h.contains("video_embedder.set_weight") else { return nil }
        let a = try loadArrays(url: url)
        func find(_ names: [String]) -> MLXArray? { a.first { k, _ in names.contains { k == $0 || k == "diffusion_model." + $0 } }?.value }
        guard let w = find(["video_embedder.weight", "video_embedder.set_weight"]), w.ndim == 2,
              let b = find(["video_embedder.bias", "video_embedder.bias.set_weight"]) else { return nil }
        let out = (w.asType(.bfloat16), b.asType(.bfloat16))
        eval(out.0, out.1)
        return out
    }

    /// true while a color/depth control adapter is loaded
    public var hasControlAdapter: Bool { transformer.controlChannels > 0 }

    public func percentToSigma(_ percent: Double, shift: Double?) -> Float {
        if percent <= 0 { return 1 }
        if percent >= 1 { return 0 }
        return Float(timeSNRShift(shift ?? Self.shift, 1 - percent))
    }

    public func velocity(_ x: MLXArray, sigma: Float, context: MLXArray, skipLayers: Set<Int>) -> MLXArray {
        transformer(x, timestep: sigma * 1000, context: context, skipLayers: skipLayers)
    }

    // AnyPaint: one clean reference latent, seen by every block
    public var supportsReferences: Bool { true }
    /// Keep the reference's keys and values for the whole run (AnyPaint "kv_cache")
    public var cacheReference = true
    private var referenceCache: [(latent: MLXArray, textLength: Int, size: [Int], kv: [MossKV])] = []

    /// Edit and control inputs of the positive and negative prompt, for one sampling run
    public var conditioning: (positive: MossConditioning?, negative: MossConditioning?)
    /// sigma of a sampling percent in this run (ModelSampling shift included)
    public var controlSigma: ((Double) -> Float)?
    public var batchIndex = 0
    var negativeBranch = false
    private var editCache: [(latents: [MLXArray], kv: [MossKV])] = []
    private var controlCache: [(latents: MLXArray, index: Int, size: [Int], tokens: MLXArray)] = []

    func invalidateLoRACaches() {
        referenceCache = []; editCache = []; controlCache = []
        transformer.invalidatePromptCache()
    }

    public func prepareForSampling() throws {
        referenceCache = []; editCache = []; controlCache = []; negativeBranch = false
        transformer.beginSampling()
    }

    public func finishSampling() {
        transformer.endSampling()
        guard !(referenceCache.isEmpty && editCache.isEmpty && controlCache.isEmpty) else { return }
        referenceCache = []; editCache = []; controlCache = []
        Memory.clearCache()
    }

    private func controlTokens(_ c: MossConditioning, sigma: Float, size: [Int]) -> MLXArray? {
        // the last control whose range covers this step, like ComfyUI
        guard let hit = c.controls.last(where: { c in
            let high = controlSigma?(c.start) ?? percentToSigma(c.start, shift: nil), low = controlSigma?(c.end) ?? percentToSigma(c.end, shift: nil)
            return low < high && sigma <= high + 1e-6 && sigma >= low - 1e-6
        }) else { return nil }
        let index = batchIndex % hit.latents.dim(0)
        if let t = controlCache.first(where: { $0.latents === hit.latents && $0.index == index && $0.size == size }) { return t.tokens }
        let z = TorchResize.resize(hit.latents[index ..< index + 1].transposed(0, 2, 3, 1), width: size[1], height: size[0], .bilinear, center: true)
            .transposed(0, 3, 1, 2)
        guard let t = transformer.controlTokens(z) else { return nil }
        eval(t)
        if controlCache.count > 3 { controlCache.removeFirst() }
        controlCache.append((hit.latents, index, size, t))
        return t
    }

    public func velocity(_ x: MLXArray, sigma: Float, context: MLXArray, references: [MLXArray], skipLayers: Set<Int>) -> MLXArray {
        let size = [x.dim(2), x.dim(3)], length = context.dim(1)
        let c = (negativeBranch ? conditioning.negative : conditioning.positive)
        var extras = MossTransformer.Extras()
        var kv: [MossKV]?
        if let c {
            extras.textBias = c.textBias
            extras.control = controlTokens(c, sigma: sigma, size: size)
        }
        if let method = c?.references, !references.isEmpty {
            if method != .isolatedAtTextStart { extras.offset = -length }
            switch method {
            case .joint, .jointSameTime:
                extras.joint = references
                extras.jointAtZero = method == .joint
            case .isolated, .isolatedAtTextStart:
                if let hit = editCache.first(where: { $0.latents.count == references.count && zip($0.latents, references).allSatisfy { $0 === $1 } }) { kv = hit.kv } else {
                    kv = transformer.referenceKeysValues(references)
                    if editCache.count > 1 { editCache.removeFirst() }
                    editCache.append((references, kv!))
                }
            }
        } else if let latent = references.first {
            if let hit = referenceCache.first(where: { $0.latent === latent && $0.textLength == length && $0.size == size }) { kv = hit.kv } else {
                kv = transformer.referenceKeysValues(latent, height: size[0], width: size[1], textLength: length)
                if cacheReference {
                    if referenceCache.count > 1 { referenceCache.removeFirst() }  // positive and negative of one image
                    referenceCache.append((latent, length, size, kv!))
                }
            }
        }
        return transformer(x, timestep: sigma * 1000, context: context, skipLayers: skipLayers, reference: kv, extras: extras)
    }

    static func flowSigma(_ t: Double) -> Double { shift * t / (1 + (shift - 1) * t) }

    /// Sigma curve with a trailing 0, like SDMLX's sampling_curve.
    public static func curve(_ scheduler: String, steps: Int, shift: Double = 5) throws -> [Float] {
        guard steps >= 1 else { throw SDXLError.unsupported("MOSS requires at least one step.") }
        switch scheduler {
        case "moss":
            // SDMLX sampling.sigmas: shifted float32 linspace snapped to the 1000-step training grid
            let lower = Float(shift / (1000 + shift - 1))
            func linspace(_ a: Float, _ b: Float, _ n: Int) -> [Float] {
                if n == 1 { return [a] }
                let step = (b - a) / Float(n - 1)
                return (0 ..< n).map { i in i < n / 2 ? a + step * Float(i) : b - step * Float(n - 1 - i) }
            }
            let s = Float(shift)
            let requested = linspace(1, lower, steps).map { s * $0 / (1 + (s - 1) * $0) }
            let training = Array(linspace(1, 0.001, 1000).reversed())  // shift 1: identity
            var values: [Float] = []
            for r in requested {
                var upper = training.firstIndex { $0 >= r } ?? 999
                upper = min(upper, 999)
                let lowerIdx = max(upper - 1, 0)
                let v = abs(r - training[lowerIdx]) <= abs(training[upper] - r) ? training[lowerIdx] : training[upper]
                if values.last != v { values.append(v) }
            }
            return values + [0]
        case "simple":
            let table = (1 ... 1000).map { timeSNRShift(shift, Double($0) / 1000) }
            let ss = Double(table.count) / Double(steps)
            return (0 ..< steps).map { Float(table[table.count - 1 - Int(Double($0) * ss)]) } + [0]
        case "normal", "sgm_uniform":
            let start = 1.0, end = timeSNRShift(shift, 0.001)  // timesteps of sigma_max and sigma_min (multiplier 1)
            let n = scheduler == "sgm_uniform" ? steps + 1 : steps
            var ts = (0 ..< n).map { start + (end - start) * Double($0) / Double(max(n - 1, 1)) }
            if scheduler == "sgm_uniform" { ts.removeLast() }
            return ts.map { Float(timeSNRShift(shift, $0)) } + [0]
        default:
            let table = (1 ... 1000).map { timeSNRShift(shift, Double($0) / 1000) }
            if let s = Schedules.curve(scheduler, steps: steps, table: table) { return s.map { Float($0) } }
            throw SDXLError.unsupported("Scheduler \(scheduler) is unsupported for MOSS in Swift.")
        }
    }

    // MARK: VAE

    public func encodeImages(_ images: SDXLImages) throws -> MLXArray {
        guard let vaeURL else { throw SDXLError.unsupported("Model loaded without a VAE. Connect VAELoader.") }
        if vae == nil { vae = try Flux2SmallVAE(url: vaeURL) }
        return try concatenated((0 ..< images.count).map { try vae!.encode(vaeInput(images, index: $0)) }, axis: 0)
    }

    public func decode(_ packed: MLXArray) throws -> SDXLImages {
        guard let vaeURL else { throw SDXLError.unsupported("Model loaded without a VAE. Connect VAELoader.") }
        if vae == nil { vae = try Flux2SmallVAE(url: vaeURL) }
        var images: [MLXArray] = []
        for b in 0 ..< packed.dim(0) {
            let img = vae!.decode(packed[b ..< b + 1]).pixels
            eval(img)
            images.append(img)
            Memory.clearCache()
        }
        return SDXLImages(pixels: concatenated(images, axis: 0))
    }
}
