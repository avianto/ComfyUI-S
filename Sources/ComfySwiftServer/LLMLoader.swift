import Foundation
import MLX
import SDXLEngine

/// Capabilities of our generation path, not of the upstream model in general.
/// In particular, single-file Qwen3-VL encoders currently generate text only.
struct LLMSource {
    enum Kind { case qwen2VL, qwen35, qwen3, moss, gemma3 }
    let url: URL
    let kind: Kind
    let vision: Bool
    var mtp = false
    var thinking: Bool { kind != .qwen2VL && kind != .gemma3 }

    var capabilities: String {
        var labels = ["Text"]
        if vision { labels.append("Vision") }
        if thinking { labels.append("Thinking") }
        if mtp { labels.append("MTP") }
        return labels.joined(separator: " · ")
    }

    static func singleFile(_ url: URL) -> LLMSource? {
        switch ModelPart.identify(url) {
        case .moss:
            guard let h = try? BlockStream(url: url), h.has("lm_head.weight"),
                  h.has("model.language_model.layers.31.mlp.down_proj.weight") else { return nil }
            return LLMSource(url: url, kind: .moss, vision: true)
        case .qwen4, .qwen8, .vl4, .vl8:
            return LLMSource(url: url, kind: .qwen3, vision: false)
        default: return nil
        }
    }

    /// Only read metadata. A directory with config.json owns all its shards.
    static func package(_ dir: URL) -> LLMSource? {
        let fm = FileManager.default
        func exists(_ name: String) -> Bool { fm.fileExists(atPath: dir.appending(path: name).path) }
        guard exists("tokenizer.json"), let data = try? Data(contentsOf: dir.appending(path: "config.json")),
              let cfg = parseJSON(data) as? JSON, let type = cfg["model_type"] as? String,
              ["qwen2_vl", "qwen3_5", "qwen4_moe", "gemma3"].contains(type),
              let files = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) else { return nil }
        let text = cfg["text_config"] as? JSON ?? cfg
        guard let hidden = text["hidden_size"] as? Int, let depth = text["num_hidden_layers"] as? Int,
              depth > 0, depth <= 96 else { return nil }
        let shards = files.filter { $0.pathExtension == "safetensors" && (type == "gemma3" || $0.lastPathComponent.hasPrefix("model")) }
        guard !shards.isEmpty, let headers = try? shards.map({ try BlockStream(url: $0) }) else { return nil }
        func has(_ k: String) -> Bool { headers.contains { $0.has(k) } }
        // Converted Gemma packages often retain the original BF16 file index.
        // Match every layer in the actual shards, just like the native loader.
        func complete(_ prefix: String, _ key: String) -> Bool {
            (0..<depth).allSatisfy { has(prefix + "layers.\($0)." + key) }
        }
        if type != "gemma3" && exists("model.safetensors.index.json") {
            guard let index = try? Data(contentsOf: dir.appending(path: "model.safetensors.index.json")),
                  let json = parseJSON(index) as? JSON, let map = json["weight_map"] as? [String: String],
                  Set(map.values).isSubset(of: Set(shards.map(\.lastPathComponent))) else { return nil }
        }
        switch type {
        case "qwen2_vl":
            guard exists("preprocessor_config.json"), cfg["quantization"] == nil, cfg["quantization_config"] == nil,
                  cfg["hidden_size"] as? Int == hidden, cfg["num_hidden_layers"] as? Int == depth,
                  has("model.embed_tokens.weight"), complete("model.", "self_attn.q_proj.weight"),
                  has("visual.patch_embed.proj.weight"), has("visual.merger.mlp.2.weight") else { return nil }
            return LLMSource(url: dir, kind: .qwen2VL, vision: true)
        case "gemma3":
            guard hidden == 3840, depth == 48, has("language_model.model.embed_tokens.weight"),
                  complete("language_model.model.", "self_attn.q_proj.weight") else { return nil }
            return LLMSource(url: dir, kind: .gemma3, vision: has("vision_tower.vision_model.embeddings.patch_embedding.weight")
                             && has("multi_modal_projector.mm_input_projection_weight"))
        case "qwen3_5", "qwen4_moe":
            let isFour = type == "qwen4_moe"
            guard isFour ? (hidden == 2048 && depth == 40) : [2560, 4096, 5120].contains(hidden),
                  ["language_model.model.", "model.language_model."].contains(where: {
                      has($0 + "embed_tokens.weight") && complete($0, isFour ? "mlp.shared_expert_gate.weight" : "input_layernorm.weight")
                  }) else { return nil }
            let vision = has("vision_tower.patch_embed.proj.weight") || has("model.visual.patch_embed.proj.weight")
            let draft = isFour && (text["mtp"] as? JSON)?["hybrid"] as? Bool == true
                && has("mtp.fc_hidden.weight") && has("mtp.layers.0.self_attn.q_proj.weight")
            return LLMSource(url: dir, kind: .qwen35, vision: vision, mtp: draft)
        default: return nil
        }
    }

    func encoder(in env: Environment) -> StandaloneTextEncoder {
        // Keep the existing native model caches, samplers and Qwen 4 MTP path.
        // Generate only. Do not silently use this model as diffusion conditioning.
        var backend: StandaloneTextEncoder?
        var caption: Qwen2Caption?
        let encoder = StandaloneTextEncoder(family: kind == .gemma3 ? "gemma3" : "llm", onRelease: {
            backend = nil
            caption = nil
        }) {
            throw NodeError("Connect SDMLX LLM Loader to Generate Prompt or Generate Text. Use CLIP Loader for conditioning.")
        }
        let mossTokenizer = env.mossTokenizer, tokenizer = env.qwen21Tokenizer
        encoder.generator = { prompt, system, think, limit, sampling, template, images, progress in
            guard images.isEmpty || vision else {
                throw NodeError("This model supports text only. Select a model marked Vision in SDMLX LLM Loader.")
            }
            if kind == .qwen2VL {
                let current = try caption ?? Qwen2Caption(url)
                caption = current
                return try current.generate(prompt, system: system, template: template, images: images,
                                            maxTokens: limit, sampling: sampling, progress: progress)
            }
            if kind == .gemma3, !images.isEmpty, !template || prompt.hasPrefix("<start_of_turn>"),
               prompt.components(separatedBy: "<image_soft_token>").count - 1 != images.count {
                throw NodeError("Enable use_default_template or include one Gemma placeholder per image.")
            }
            if backend == nil {
                switch kind {
                case .qwen35: backend = .qwen35(directory: url)
                case .qwen3: backend = .flux2(weights: url, tokenizerDir: tokenizer)
                case .moss: backend = .moss(weights: url, tokenizer: mossTokenizer)
                case .gemma3: backend = .gemma3(directory: url)
                case .qwen2VL: break
                }
            }
            guard let generate = backend?.generator else { throw NodeError("No compatible language model found.") }
            return try generate(prompt, system, think && thinking, limit, sampling, template, images, progress)
        }
        return encoder
    }
}

extension Environment {
    func languageModels() -> [String: LLMSource] {
        let fm = FileManager.default
        var sources = [String: LLMSource]()
        var visited = Set<String>()
        let roots = equivalents(modelsRoot.appending(path: "LLM")) + equivalents(textEncodersDir)
            + sdmlxRoots.map { $0.appending(path: "text_encoders") }
        for root in roots {
            let base = root.resolvingSymlinksInPath().standardizedFileURL
            guard visited.insert(base.path).inserted,
                  let scan = fm.enumerator(at: base, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles]) else { continue }
            for case let url as URL in scan {
                let source: LLMSource?
                if (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true {
                    guard fm.fileExists(atPath: url.appending(path: "config.json").path) || url.pathExtension == "sdmlx" else { continue }
                    scan.skipDescendants()
                    source = LLMSource.package(url)
                } else {
                    guard ["safetensors", "gguf"].contains(url.pathExtension.lowercased()) else { continue }
                    source = LLMSource.singleFile(url)
                }
                guard let source else { continue }
                let rel = String(url.standardizedFileURL.path.dropFirst(base.path.count + 1))
                let name = "\(rel) [\(source.capabilities)]"
                if sources[name] == nil { sources[name] = source }
            }
        }
        return sources
    }
}

func llmLoader(_ env: Environment) -> NodeDef {
    let sources = env.languageModels()
    let names = sources.keys.sorted { $0.localizedStandardCompare($1) == .orderedAscending }
    let empty = "No supported models found in models/LLM or text_encoders"
    return NodeDef(name: "SDMLX_LLMLoader", displayName: "🍏 SDMLX LLM Loader", category: "SDMLX/Loaders",
                   pythonModule: "custom_nodes.sdmlx",
                   description: "Local language models for Generate Prompt and Generate Text. Choose Vision for image captions. Thinking and MTP are optional model features.",
                   required: [("model_name", [names.isEmpty ? [empty] : names])],
                   outputs: ["CLIP"], outputNames: ["clip"], looseCombos: ["model_name"],
                   run: { inputs, context in
        let name = stringInput(inputs, "model_name") ?? ""
        guard let source = sources[name] else { throw NodeError("Choose a supported language model from models/LLM or text_encoders.") }
        return NodeResult(outputs: [.flowClip(context.env.loadLanguageModel(source))])
    })
}
