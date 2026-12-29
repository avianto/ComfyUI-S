// The ComfyUI-S model container: one folder "<name>.sdmlx" that holds everything a model needs.
// Format: docs/Container-Format.md

import Foundation
import MLX
import SDXLEngine

struct ModelContainer {
    static let format = "sdmlx-container"
    let root: URL
    let manifest: JSON

    init?(_ url: URL) {
        guard let m = Environment.manifest(url), m["format"] as? String == Self.format else { return nil }
        root = url; manifest = m
    }

    var family: String { manifest["family"] as? String ?? "" }
    /// File or folder of a part (model, text_encoder, vae, upscaler); nil when it is not in the container
    func part(_ name: String) -> URL? {
        guard let rel = (manifest["parts"] as? JSON)?[name] as? String, let u = safeChild(root, rel),
              FileManager.default.fileExists(atPath: u.path) else { return nil }
        return u
    }
}

extension Environment {
    /// Containers below the SDMLX folders: relative path -> family
    func containers() -> [String: String] {
        var out: [String: String] = [:]
        for root in sdmlxRoots {
            guard let e = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) else { continue }
            let base = root.standardizedFileURL.path + "/"
            for case let url as URL in e where url.pathExtension == "sdmlx" {
                e.skipDescendants()
                let rel = String(url.standardizedFileURL.path.dropFirst(base.count))
                if out[rel] == nil, let c = ModelContainer(url) { out[rel] = c.family }
            }
        }
        return out
    }

    func container(_ rel: String) throws -> ModelContainer {
        guard let u = sdmlxPackageURL(rel), let c = ModelContainer(u) else { throw NodeError("Container not found: \(rel)") }
        guard (asInt(c.manifest["version"]) ?? 1) <= 1 else { throw NodeError("Container \(rel) requires a newer version of ComfyUI-S.") }
        guard c.part("model") != nil else { throw NodeError("Model missing from container \(rel).") }
        return c
    }

    /// The loader's three outputs for a container
    func loadContainer(_ rel: String) throws -> [Value?] {
        let c = try container(rel)
        switch c.family {
        case "ltx2":
            let m = try loadLTX("container:" + rel)
            return [Value?](repeating: .ltxModel(m, loras: [], face: nil), count: 3)
        default:
            let m = try loadFlow("container:" + rel)
            return [.flow(FlowRef(model: m)), .flowClip(m), .flow(FlowRef(model: m))]
        }
    }

    /// Writes a container below the SDMLX folder. Everything is copied unchanged (on the same APFS disk that costs no space),
    /// links are followed, so the container never points outside of itself.
    func saveContainer(name raw: String, model: Value, includeParts: Bool) throws -> (rel: String, bytes: Int) {
        let name = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let rel = name.hasSuffix(".sdmlx") ? name : name + ".sdmlx"
        guard !name.isEmpty, !name.hasSuffix("/"), let target = safeChild(sdmlxModels, rel) else { throw NodeError("Enter a container name.") }
        let fm = FileManager.default
        guard !fm.fileExists(atPath: target.path) else { throw NodeError("Container \(rel) already exists. Choose another name.") }

        var family = "", parts: [(key: String, source: URL)] = []
        switch model {
        case .flow(let ref):
            family = ["moss-image": "moss"][ref.model.family] ?? ref.model.family
            parts = [("model", ref.model.transformerURL)]
            if includeParts {
                if let u = ref.model.textEncoderURL { parts.append(("text_encoder", u)) }
                if let u = ref.model.vaeURL { parts.append(("vae", u)) }
            }
        case .ltxModel(let m, _, _):
            family = "ltx2"
            parts = [("model", m.package)]
            if includeParts, let u = m.separateUpscaler { parts.append(("upscaler", u)) }
        case .model: throw NodeError("SDXL checkpoints already include the text encoder and VAE. No container is needed.")
        default: throw NodeError("This model cannot be saved in a container.")
        }
        // everything is collected next to the target and only renamed when it is complete
        let staging = target.deletingLastPathComponent().appending(path: "." + target.lastPathComponent + ".teil-\(UUID().uuidString.prefix(6))")
        var done = false
        defer { if !done { try? fm.removeItem(at: staging) } }

        func files(_ source: URL) -> [(URL, String)] {
            let src = source.resolvingSymlinksInPath()
            var isDir: ObjCBool = false
            fm.fileExists(atPath: src.path, isDirectory: &isDir)
            guard isDir.boolValue else {
                var out = [(src, source.lastPathComponent)]
                // MLX-quantized weights keep their bit width in a config file next to them
                if (safetensorsHeaderString(src) ?? "").contains(".scales\"") {
                    for n in ["quantize_config.json", "config.json"] {
                        let u = src.deletingLastPathComponent().appending(path: n)
                        if fm.fileExists(atPath: u.path) { out.append((u, n)) }
                    }
                }
                return out
            }
            return (fm.subpaths(atPath: src.path) ?? []).sorted().compactMap { p in
                let u = src.appending(path: p).resolvingSymlinksInPath()
                var d: ObjCBool = false
                guard !(p as NSString).lastPathComponent.hasPrefix("."), !(p as NSString).lastPathComponent.hasPrefix("Icon"),
                      fm.fileExists(atPath: u.path, isDirectory: &d), !d.boolValue else { return nil }
                return (u, p)
            }
        }
        func isFolder(_ u: URL) -> Bool { var d: ObjCBool = false; return fm.fileExists(atPath: u.resolvingSymlinksInPath().path, isDirectory: &d) && d.boolValue }
        var copies: [(URL, String)] = [], partPaths: JSON = [:]
        for p in parts {
            let list = files(p.source)
            guard !list.isEmpty else { throw NodeError("File not found: \(p.source.path)") }
            copies += list.map { ($0.0, p.key + "/" + $0.1) }
            partPaths[p.key] = isFolder(p.source) ? p.key : p.key + "/" + p.source.lastPathComponent
        }
        // room for what cannot be cloned (other disk)
        try fm.createDirectory(at: staging, withIntermediateDirectories: true)
        let volume = try? staging.resourceValues(forKeys: [.volumeIdentifierKey, .volumeSupportsFileCloningKey, .volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey])
        func size(_ u: URL) -> Int { (try? u.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0 }
        func clones(_ u: URL) -> Bool {
            guard volume?.volumeSupportsFileCloning == true, let a = volume?.volumeIdentifier,
                  let b = (try? u.resourceValues(forKeys: [.volumeIdentifierKey]))?.volumeIdentifier else { return false }
            return a.isEqual(b)
        }
        let needed = copies.filter { !clones($0.0) }.reduce(0) { $0 + size($1.0) }
        // the "important usage" value is 0 on external disks
        let free = max(Int(volume?.volumeAvailableCapacityForImportantUsage ?? 0), volume?.volumeAvailableCapacity ?? 0)
        guard needed + 2_000_000_000 < free || needed == 0 else {
            throw NodeError("Insufficient disk space. The container needs \(needed / 1_000_000_000) GB and only \(free / 1_000_000_000) GB is available.")
        }

        for (src, dst) in copies {
            let to = staging.appending(path: dst)
            try fm.createDirectory(at: to.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.copyItem(at: src, to: to)  // clones on the same APFS volume
        }
        let manifest: JSON = ["format": ModelContainer.format, "version": 1, "family": family, "parts": partPaths]
        try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
            .write(to: staging.appending(path: "manifest.json"))
        try fm.moveItem(at: staging, to: target)
        done = true
        log("Container saved: \(target.path) (\(copies.count) files, \(String(format: "%.1f", Double(needed) / 1e9)) GB of additional space)")
        return (rel, needed)
    }
}

func containerNodes(env: Environment) -> [NodeDef] {
    [NodeDef(
        name: "SDMLX_SaveContainer", displayName: "🍏 SDMLX Save Container", category: "SDMLX/Loaders",
        pythonModule: "custom_nodes.sdmlx",
        description: "Save the connected model, text encoder and VAE as one entry in the SDMLX Loader. LoRAs stay in the workflow.",
        required: [
            ("sdmlx_model", ["sdmlx_model"]),
            ("name", ["STRING", ["default": "My Model"]]),
            ("text_encoder_vae", ["BOOLEAN", ["default": true, "label_on": "include", "label_off": "omit",
                                              "tooltip": "Copies on the same APFS volume use no extra space. The loader looks for missing components in text_encoders and vae."]]),
        ],
        outputs: ["STRING"], outputNames: ["info"], outputNode: true,
        run: { inputs, _ in
            guard let m = inputs["sdmlx_model"] as? Value else { throw NodeError("Missing sdmlx_model") }
            let (rel, bytes) = try env.saveContainer(name: inputs["name"] as? String ?? "", model: m,
                                                     includeParts: asBool(inputs["text_encoder_vae"]) != false)
            let text = "Saved: \(rel) (\(String(format: "%.1f", Double(bytes) / 1e9)) GB of additional space)"
            return NodeResult(outputs: [.string(text)], ui: ["text": [text]])
        })]
}
