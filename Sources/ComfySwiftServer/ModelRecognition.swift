// Template requirements and the universal loader share these checks. A file name
// only affects the order in which compatible files are considered.
import Foundation
import SDXLEngine

typealias ModelLocation = (url: URL, rel: String)

enum ModelPart: String {
    case qwen4 = "qwen3_4b", qwen8 = "qwen3_8b", vl4 = "qwen3vl_4b", vl8 = "qwen3vl_8b"
    case moss = "moss_te", h3 = "h3_te"
    case flux = "flux_vae", flux2 = "flux2_vae", small = "flux2_small_vae"
    case wan = "qwen_vae", qwen21 = "qwen21_vae", h3VAE = "h3_vae"

    var encoder: Bool {
        switch self {
        case .qwen4, .qwen8, .vl4, .vl8, .moss, .h3: return true
        default: return false
        }
    }

    func accepts(_ other: ModelPart) -> Bool {
        self == other || (self == .small && other == .flux2) || (self == .flux2 && other == .small)
    }

    var preferred: [String] {
        switch self {
        case .qwen4: return ["qwen_3_4b.safetensors", "qwen_3_4b_fp8_mixed.safetensors"]
        case .qwen8: return ["qwen_3_8b_fp8mixed.safetensors", "qwen_3_8b.safetensors"]
        case .vl4: return ["qwen3vl_4b_fp8_scaled.safetensors"]
        case .vl8: return ["qwen3vl_8b_bf16.safetensors", "qwen3vl_8b_int8_convrot.safetensors"]
        case .moss: return ["qwen3.5_9b_int8_convrot.safetensors", "mossimage_sft_txt_int8.safetensors"]
        case .h3: return ["qwen3vl_32b_minimax_h3_int8_convrot.safetensors"]
        case .flux: return ["ae.safetensors", "flux_vae.safetensors"]
        case .flux2: return ["flux2-vae.safetensors"]
        case .small: return ["full_encoder_small_decoder.safetensors", "flux2-vae_small.safetensors", "moss_image_small_vae.safetensors"]
        case .wan: return ["qwen_image_vae.safetensors", "krea2_turbo_vae.safetensors"]
        case .qwen21: return ["qwen_image_2.1_vae_bf16.safetensors"]
        case .h3VAE: return ["minimax_h3_image_vae_fp16.safetensors"]
        }
    }

    static func identify(_ url: URL) -> ModelPart? {
        if GGUFFile.isGGUF(url) {
            guard let g = try? GGUFFile(url: url), g.architecture?.hasPrefix("qwen3vl") != true else { return nil }
            return plainQwen { g.tensors[$0]?.shape }
        }
        guard let h = try? BlockStream(url: url) else { return nil }
        if h.has("decoder.register_tokens"), MiniMaxH3VAE.isMiniMaxH3(url) { return .h3VAE }
        if h.has("encoder.conv1.weight"), h.shape("decoder.conv1.weight") == [1152,64,1,3,3],
           Qwen21VAE.isQwen21VAE(url) { return .qwen21 }
        // Exclude decoder-only and 2x upscaling VAEs with the same latent width.
        if (h.has("encoder.conv1.weight") && h.shape("decoder.head.2.weight")?.first == 3)
            || (h.has("encoder.conv_in.weight") && h.shape("decoder.conv_out.weight")?.first == 3) {
            if WanImageVAE.isWanImageVAE(url) { return .wan }
        }
        if h.has("encoder.conv_in.weight"), let decoder = h.shape("decoder.conv_in.weight") {
            if h.shape("bn.running_mean") == [128], h.has("bn.running_var") {
                if decoder == [384,32,3,3] { return .small }
                if decoder == [512,32,3,3] { return .flux2 }
            }
            if decoder == [512,16,3,3], h.has("decoder.up.0.block.0.conv1.weight") { return .flux }
            return nil
        }
        if h.has("model.layers.49.mlp.down_proj.weight"), MiniMaxH3TextEncoder.isMiniMaxH3(url) { return .h3 }
        if h.shape("model.language_model.layers.0.linear_attn.in_proj_qkv.weight") == [8192,4096],
           h.has("model.language_model.embed_tokens.weight"), h.has("model.visual.patch_embed.proj.weight") { return .moss }
        if Krea2Transformer.isTextEncoder(h) { return .vl4 }
        for p in ["", "model."] where h.has(p + "visual.patch_embed.proj.weight") {
            guard h.has(p + "visual.blocks.0.attn.qkv.weight"), h.has(p + "visual.pos_embed.weight") else { return nil }
            for t in ["", "model.", "model.language_model."] where h.has(t + "embed_tokens.weight") {
                if h.shape(t + "layers.35.input_layernorm.weight") == [4096], h.has(t + "layers.35.mlp.down_proj.weight"),
                   !h.has(t + "layers.36.input_layernorm.weight") { return .vl8 }
            }
            return nil
        }
        return plainQwen(h.shape)
    }

    private static func plainQwen(_ shape: (String) -> [Int]?) -> ModelPart? {
        for p in ["", "model.", "qwen3_4b.transformer.model.", "text_encoders.qwen3_4b.transformer.model.",
                  "qwen3_8b.transformer.model.", "text_encoders.qwen3_8b.transformer.model."] {
            guard shape(p + "embed_tokens.weight") != nil, shape(p + "layers.34.mlp.down_proj.weight") != nil,
                  shape(p + "layers.0.self_attn.q_norm.weight") != nil, shape(p + "layers.36.input_layernorm.weight") == nil else { continue }
            switch shape(p + "layers.35.input_layernorm.weight") {
            case [2560]: return .qwen4
            case [4096]: return .qwen8
            default: continue
            }
        }
        return nil
    }
}

extension Environment {
    func compatibleFile(in dir: URL, files: [String], preferred: [String], matches: (URL) -> Bool) -> ModelLocation? {
        let candidates = files.filter { !$0.split(separator: "/").dropLast().contains { $0.hasSuffix(".sdmlx") } }
        let ordered = preferred.flatMap { name in candidates.filter { ($0 as NSString).lastPathComponent.lowercased() == name.lowercased() } }
        var checked = Set<String>()
        for rel in ordered + candidates where checked.insert(rel).inserted {
            if let url = modelURL(dir, rel), matches(url) { return (url, rel) }
        }
        return nil
    }

    func resolvePart(_ part: ModelPart) -> ModelLocation? {
        let dir = part.encoder ? textEncodersDir : vaeDir
        let names = part.encoder ? textEncoderFiles() : files(below: dir, extensions: ["safetensors"])
        func find(_ kind: ModelPart) -> ModelLocation? {
            compatibleFile(in: dir, files: names, preferred: kind.preferred) { self.partKind($0) == kind }
        }
        if let file = find(part) { return file }
        // Both decoder widths use the same packed 32-channel latent and Flux2SmallVAE.
        if part == .small { return find(.flux2) }
        if part == .flux2 { return find(.small) }
        return nil
    }

    func flowParts(_ family: String, _ url: URL, bundled: ModelContainer? = nil) -> (textEncoder: URL?, vae: URL?) {
        let parts: (ModelPart, ModelPart)
        switch family {
        case "moss": parts = (.moss, .small)
        case "qwen21": parts = (.vl8, .qwen21)
        case "zimage": parts = (.qwen4, .flux)
        case "flux2": parts = (flux2TextWidth(url) == 7680 ? .qwen4 : .qwen8, .small)
        case "minimax_h3": parts = (.h3, .h3VAE)
        case "ideogram4": parts = (.vl8, .flux2)
        case "flux3": parts = (.vl4, .flux2)
        case "krea2": parts = (.vl4, .wan)
        default: return (nil, nil)
        }
        func resolve(_ kind: ModelPart, _ name: String) -> URL? {
            if let url = bundled?.part(name), let actual = partKind(url), kind.accepts(actual) { return url }
            return resolvePart(kind)?.url
        }
        return (resolve(parts.0, "text_encoder"), resolve(parts.1, "vae"))
    }
}

extension Environment {
    /// Resolve only models the template's actual loader can open. UNETLoader
    /// expects a bare file. The universal loader can also select SDMLX packages.
    func templateCheckpoint(_ m: CatalogModel) -> ModelLocation? {
        guard let file = m.files.first else { return nil }
        let unet = m.id == "ideogram46" || m.id == "h3_image"
        func matches(_ url: URL) -> Bool {
            guard let family = flowFamily(url) else { return false }
            switch m.id {
            case "h3_image": return family == "minimax_h3"
            case "ideogram46": return family == "ideogram4" && Ideogram4Transformer.isIdeogram46(url)
            case "flux3_distilled_bf16": return family == "flux3" && Flux3Model.distilledPrecision(url) == .bf16
            case "flux3_distilled_int8": return family == "flux3" && Flux3Model.distilledPrecision(url) == .int8ConvRot
            case "krea2_turbo": return family == "krea2"
            case "zimage_turbo": return family == "zimage"
            case "qwen21": return family == "qwen21"
            case "moss_sft": return family == "moss"
            case "klein4b": return family == "flux2" && flux2TextWidth(url) == 7680
            case "klein9b", "klein9b_kv":
                guard family == "flux2", flux2TextWidth(url) == 12288 else { return false }
                // KV and regular 9B have the same text width. Do not infer KV from width.
                let metadata: [String: String]
                let stream: BlockStream?
                if GGUFFile.isGGUF(url) {
                    stream = nil
                    metadata = (try? GGUFFile(url: url))?.metadata.compactMapValues { $0 as? String } ?? [:]
                } else {
                    guard let header = try? BlockStream(url: url) else { return false }
                    stream = header
                    metadata = header.metadata
                }
                if let variant = metadata["variant"] ?? metadata["modelspec.title"] ?? metadata["general.name"] {
                    let label = variant.lowercased()
                    if label.contains("kv") { return m.id == "klein9b_kv" }
                    if label.contains("klein") && label.contains("9b") { return m.id == "klein9b" }
                }
                if m.id == "klein9b", let stream, Flux2Transformer.isStandardKlein9BBF16(stream) { return true }
                // The two catalog FP8 releases have different byte counts.
                return (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) == file.size
            default: return false
            }
        }
        let preferred = [file.name] + (m.id == "krea2_turbo" ? ["krea2_turbo_1.0.safetensors", "krea2_turbo.safetensors"] : [])
        let names = unet ? unetFiles() : files(below: diffusionModelsDir, extensions: ["safetensors", "gguf"])
        let direct = compatibleFile(in: diffusionModelsDir, files: names, preferred: preferred, matches: matches)
        if unet { return direct ?? compatibleFile(in: modelsRoot.appending(path: "unet"), files: names, preferred: preferred, matches: matches) }
        if let direct, preferred.contains(direct.url.lastPathComponent.lowercased()) { return direct }

        let packages: [String]
        switch m.id {
        case "qwen21": packages = qwen21Packages()
        case "moss_sft": packages = mossPackages()
        case "klein4b", "klein9b", "klein9b_kv": packages = flux2Packages()
        default: packages = []
        }
        // Prefer a packaged copy of the requested base release over an unrelated fine-tune.
        let base = (file.name as NSString).deletingPathExtension + ".sdmlx"
        func preferredPackage(_ rel: String) -> Bool {
            let name = (rel as NSString).lastPathComponent.lowercased()
            return name == base.lowercased() || (m.id == "moss_sft" && name == "mossimage_sft_bf16.sdmlx")
        }
        for rel in packages.sorted(by: { preferredPackage($0) && !preferredPackage($1) }) {
            if let direct, !preferredPackage(rel) { return direct }
            guard let root = sdmlxPackageURL(rel), let manifest = Self.manifest(root) else { continue }
            let transformer: URL?
            switch m.id {
            case "moss_sft": transformer = (try? MossModel.packageParts(root, modelsRoot: modelsRoot))?.transformer
            case "qwen21":
                let path = (manifest["transformer_checkpoint"] as? JSON)?["path"] as? String
                transformer = path.map { root.appending(path: $0) }
            default:
                let path = ((manifest["components"] as? JSON)?["transformer"] as? JSON)?["path"] as? String
                transformer = path.map { $0.hasPrefix("/") ? URL(fileURLWithPath: $0) : root.appending(path: $0) }
            }
            if let transformer, matches(transformer) { return (root, rel) }
        }
        if let direct { return direct }
        for rel in containers().keys.sorted() {
            if let box = try? container(rel), box.family != "ltx2", let model = box.part("model"), matches(model) {
                return (box.root, rel)
            }
        }
        return nil
    }

    func gemmaPackages() -> [String] {
        var names = Set<String>()
        for root in sdmlxRoots {
            let dir = root.appending(path: "text_encoders").resolvingSymlinksInPath()
            let base = dir.standardizedFileURL.path + "/"
            guard let scan = FileManager.default.enumerator(at: dir, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) else { continue }
            for case let url as URL in scan where url.pathExtension == "sdmlx" {
                scan.skipDescendants()
                names.insert("text_encoders/" + url.standardizedFileURL.path.dropFirst(base.count))
            }
        }
        return names.sorted()
    }

    func gemma3Package() -> ModelLocation? {
        for rel in gemmaPackages() {
            guard let root = sdmlxPackageURL(rel), let data = try? Data(contentsOf: root.appending(path: "config.json")),
                  let j = parseJSON(data) as? JSON, j["model_type"] as? String == "gemma3",
                  asInt((j["text_config"] as? JSON)?["hidden_size"]) == 3840,
                  let files = try? FileManager.default.contentsOfDirectory(atPath: root.path),
                  files.contains("tokenizer.json"), files.contains(where: { $0.hasSuffix(".safetensors") }) else { continue }
            // Some 4-bit conversions keep an index for the original five shards.
            // Gemma3Text reads the actual shards, so check their combined headers.
            let shards = files.filter { $0.hasSuffix(".safetensors") }
            let headers = shards.compactMap { try? BlockStream(url: root.appending(path: $0)) }
            guard headers.count == shards.count else { continue }
            let valid = ["language_model.model.", "model.language_model."].contains { p in
                headers.contains { $0.has(p + "embed_tokens.weight") }
                    && headers.contains { $0.shape(p + "norm.weight") == [3840] }
                    && (0..<48).allSatisfy { layer in
                        headers.contains { $0.has(p + "layers.\(layer).self_attn.q_proj.weight") }
                    }
            }
            guard valid else { continue }
            return (root, rel)
        }
        return nil
    }

    func ltx23Model(dev: Bool) -> ModelLocation? {
        for rel in ltxPackages() {
            guard let package = ltx23Package(rel),
                  package.transformer.contains(dev ? "dev" : "distilled") else { continue }
            return (package.url, rel)
        }
        // A complete 2.3 fine-tune may omit the variant. Prefer an explicit
        // match, then allow an unlabelled checkpoint for Dev workflows only.
        // Never infer Distilled from the shared tensor layout.
        var fallback: ModelLocation?
        func matches(_ file: URL, location: ModelLocation) -> Bool {
            guard let h = try? BlockStream(url: file),
                  let version = h.metadata["model_version"],
                  version == "2.3" || version.hasPrefix("2.3.") else { return false }
            let variant = h.metadata["variant"]?.lowercased() ?? ""
            let label = variant.isEmpty ? (h.metadata["modelspec.title"]?.lowercased() ?? "") : variant
            if label.contains("distill") { return !dev }
            if label.contains("dev") { return dev }
            if dev && variant.isEmpty && !label.contains("dmd") && fallback == nil { fallback = location }
            return false
        }
        for rel in ltxDiffusionModels() {
            if let url = modelURL(diffusionModelsDir, rel), matches(url, location: (url, rel)) { return (url, rel) }
        }
        for (rel, family) in containers().sorted(by: { $0.key < $1.key }) where family == "ltx2" {
            if let box = try? container(rel), let file = box.part("model"), LTX2Checkpoint.isCheckpoint(file),
               matches(file, location: (box.root, rel)) { return (box.root, rel) }
        }
        return fallback
    }
}
