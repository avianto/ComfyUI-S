// A saved workflow can come from a different folder layout, including Windows.
// Search only the choices offered by that particular loader. Do not guess from
// part of a name, remove an extension or choose the first of several matches.
import Foundation

enum ModelPath {
    enum Match: Equatable {
        case found(String), missing, ambiguous
    }

    static func match(_ saved: String, in choices: [String], universal: Bool = false) -> Match {
        guard !saved.isEmpty, saved != "None", !saved.contains("\0") else { return .missing }
        let path = saved.replacingOccurrences(of: "\\", with: "/")
        let parts = path.split(separator: "/")
        guard !parts.contains(".."), !path.hasSuffix("/"), let last = parts.last, last != "." else { return .missing }
        if choices.contains(path) { return .found(path) }
        let lower = path.lowercased()
        let leaf = last.lowercased()
        let root = universal ? ["diffusion_models/", "sdmlx/"].first(where: { lower.hasPrefix($0) }) : nil
        var samePath = Set<String>(), sameFile = Set<String>()
        for choice in choices {
            let candidate = choice.lowercased()
            if let root, !candidate.hasPrefix(root) { continue }
            if candidate == lower { samePath.insert(choice) }
            if candidate == leaf || candidate.hasSuffix("/" + leaf) { sameFile.insert(choice) }
        }
        let matches = samePath.isEmpty ? sameFile : samePath
        if matches.count == 1, let only = matches.first { return .found(only) }
        return matches.isEmpty ? .missing : .ambiguous
    }

    static let fields: Set<String> = [
        "ckpt_name", "package_name", "model_name", "unet_name", "clip_name", "text_encoder_name",
        "vae_name", "lora_name", "faceid_lora", "identity_projector", "control_net_name",
        "ipadapter_name", "clip_vision_name", "upscale_model_name"
    ]
}

extension NodeDef {
    mutating func registerModelChoices() {
        for (key, spec) in required + optional {
            guard ModelPath.fields.contains(key) || (name == "SDMLX_MultiLoraLoader" && key.hasPrefix("lora_")),
                  let names = spec.first as? [String] else { continue }
            modelChoices[key] = names
        }
    }

    func modelMatch(_ key: String, _ path: String) -> ModelPath.Match {
        guard let choices = modelChoices[key] else { return .missing }
        // The space after " / " belongs to the menu label. Compare the relative
        // paths within that family so moves to and from the root work as well.
        if (key == "clip_name" || key == "text_encoder_name"), path.hasPrefix("Qwen"),
           let separator = path.range(of: " / "), !textEncoderConfigs.isEmpty {
            let prefix = String(path[..<separator.upperBound])
            let relatives = textEncoderConfigs.keys.compactMap { label in
                label.hasPrefix(prefix) ? String(label.dropFirst(prefix.count)) : nil
            }
            if !relatives.isEmpty {
                switch ModelPath.match(String(path[separator.upperBound...]), in: relatives) {
                case .found(let current): return .found(prefix + current)
                case .missing: return .missing
                case .ambiguous: return .ambiguous
                }
            }
        }
        return ModelPath.match(path, in: choices, universal: name == "SDMLX_CheckpointLoader")
    }

    /// Normalize literal selections before validation and linked strings after their producers have run.
    func resolveModels(_ inputs: JSON, executing: Bool = false) throws -> JSON {
        guard !modelChoices.isEmpty else { return inputs }
        var result = inputs
        for key in modelChoices.keys {
            guard let path = stringInput(inputs, key) else { continue }
            switch modelMatch(key, path) {
            case .found(let current):
                if current != path || inputs[key] is Value { result[key] = current }
            case .ambiguous where executing:
                if key.hasPrefix("lora_") || key == "faceid_lora" {
                    if asBool(inputs["enabled"]) == false || asDouble(inputs["strength"]) == 0 { continue }
                    if name == "SDMLX_MultiLoraLoader", let slot = Int(key.dropFirst(5)),
                       slot > (asInt(inputs["slot_count"]) ?? 1) || asBool(inputs["enabled_\(slot)"]) == false ||
                        asDouble(inputs["strength_\(slot)"]) == 0 { continue }
                }
                throw NodeError("Multiple models match ‘\(path)’. Select the intended file in \(displayName).")
            default: break
            }
        }
        return result
    }
}

extension NodeDef {
    /// Cached menus may still list the previous folder after a move in Finder.
    /// Check only known selections, never arbitrary paths from the workflow.
    func staleModelPath(_ key: String, _ path: String, env: Environment) -> Bool {
        guard modelChoices[key]?.contains(path) == true, !path.hasPrefix("Install "),
              !path.hasPrefix("Auto download"), !path.hasPrefix("<") else { return false }
        // Check the file that identified this Qwen package during the menu scan.
        // A missing config still triggers the usual relocation search, even for extensionless folders.
        if (key == "clip_name" || key == "text_encoder_name"), let config = textEncoderConfigs[path] {
            return !FileManager.default.fileExists(atPath: config.path)
        }
        let ext = (path as NSString).pathExtension.lowercased()
        guard ["safetensors", "gguf", "sdmlx", "sft", "ckpt", "pth", "bin", "pt"].contains(ext) else { return false }
        if (key == "ckpt_name" || key == "text_encoder_name") && path.hasPrefix("sdmlx/") {
            return env.sdmlxPackageURL(String(path.dropFirst(6))) == nil
        }
        let dirs: [URL]
        switch key {
        case "package_name": return env.sdmlxPackageURL(path) == nil
        case "ckpt_name" where path.hasPrefix("diffusion_models/"):
            return env.modelURL(env.diffusionModelsDir, String(path.dropFirst(17))) == nil
        case "ckpt_name": dirs = [env.checkpointsDir]
        case "clip_name", "text_encoder_name": dirs = [env.textEncodersDir]
        case "vae_name": dirs = [env.vaeDir]
        case "control_net_name": dirs = [env.controlNetDir]
        case "ipadapter_name": dirs = [env.ipAdapterDir, env.controlNetDir]
        case "clip_vision_name": dirs = [env.clipVisionDir]
        case "name" where name == "ModelPatchLoader": dirs = [env.modelPatchesDir]
        case "model_name" where name == "UpscaleModelLoader", "upscale_model_name":
            dirs = [env.modelsRoot.appending(path: "upscale_models")]
        case "unet_name", "model_name": dirs = [env.diffusionModelsDir, env.modelsRoot.appending(path: "unet")]
        default: dirs = [env.lorasDir]
        }
        return !dirs.contains { env.modelURL($0, path) != nil }
    }
}
