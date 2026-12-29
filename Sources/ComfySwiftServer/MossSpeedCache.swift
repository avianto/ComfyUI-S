import Foundation
import MLX
import ModelConversion
import SDXLEngine

/// The sampler owns the only live merged transformer through MossModel.
/// Switching models or freeing the model drops it without a cache directory.
enum MossSpeedCache {
    static let latest = "MOSS_Image_SFT_8_steps_dmd_Latest.safetensors"
    static let enabled = ProcessInfo.processInfo.environment["COMFYSWIFT_MOSS_SPEED_CACHE"] == "1"
    static func isDMD(_ file: String) -> Bool {
        let name = (file as NSString).lastPathComponent.lowercased()
        return [latest.lowercased(), "moss_image_sft_8_steps_dmd_v0.1.safetensors",
                "lodestones-8-steps-dmd2-lora.safetensors"].contains(name)
    }

    static func merged(_ url: URL) -> String? {
        (try? BlockStream(url: url))?.metadata["comfys_merged_lora"]
    }

    private static func includes(_ baked: String, _ path: String) -> Bool {
        let name = (path as NSString).lastPathComponent
        return name == baked || (isDMD(name) && isDMD(baked))
    }

    // Check before resolving paths. A baked Fast checkpoint works without the LoRA file.
    static func alreadyMerged(_ inputs: [String: Any], name: String?) -> Bool {
        guard let name, !name.isEmpty, let model = flowInput(inputs, "sdmlx_model")?.model as? MossModel,
              let baked = merged(model.transformerURL), includes(baked, name) else { return false }
        log("  MOSS: skipping LoRA already merged in checkpoint (\(baked)).")
        return true
    }

    private static func stamp(_ url: URL) throws -> String {
        let a = try FileManager.default.attributesOfItem(atPath: url.resolvingSymlinksInPath().path)
        let modified = (a[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        return "\(url.path):\(a[.systemFileNumber] ?? 0):\(a[.size] ?? 0):\(modified)"
    }

    static func prepare(_ model: MossModel, specs: [LoRASpec],
                        progress: (Int, Int) -> Bool) throws -> [LoRASpec] {
        let source = model.transformerURL
        let baked = specs.isEmpty ? nil : merged(source)
        var filtered = specs
        if let baked {
            filtered.removeAll { includes(baked, $0.path) }
            if filtered.count < specs.count { log("  MOSS: omitted already merged patch \(baked).") }
        }
        // The Fast template and the sampler can both select DMD. Apply it only
        // once, keeping the strength chosen on the explicit LoRA loader.
        var seenDMD = false
        filtered.removeAll { spec in
            guard spec.region == nil, isDMD(spec.path) else { return false }
            // A scheduled loader takes precedence over the sampler's appended
            // fixed DMD. It must remain a runtime adapter, never a cached merge.
            if spec.schedule != nil { seenDMD = true; return false }
            if seenDMD { log("  MOSS: skipping duplicate DMD speed patch."); return true }
            seenDMD = true
            return false
        }
        let patches = filtered.indices.filter { i in
            let s = filtered[i], name = (s.path as NSString).lastPathComponent
            return s.region == nil && s.schedule == nil && !s.insideIPAdapter && s.strength != 0
                && Environment.mossSpeedPatches.contains { $0.file == name }
        }
        guard enabled, baked == nil, patches.count == 1, let index = patches.first else {
            try model.restoreBase()
            return filtered
        }
        let patch = filtered[index], file = URL(fileURLWithPath: patch.path)
        do {
            let format: CheckpointConversion.Format = Int8GPU.enabled ? .full : .bf16
            let key = try stamp(source) + "|" + stamp(file) + "|\(patch.strength.bitPattern)|\(format.rawValue)"
            if model.cachedPatchKey == key {
                log("  MOSS speed patch cache hit: \(file.lastPathComponent) × \(patch.strength)")
            } else {
                let plan = try CheckpointConversion(source: source, lora: file, strength: patch.strength, format: format)
                guard plan.family == .moss else { throw NodeError("Expected MOSS weights.") }
                if plan.mossRequantizationRisk {
                    log("  MOSS speed patch: weights already match INT8 ConvRot. Keeping the LoRA separate to avoid rounding it away.")
                    try model.restoreBase()
                    return filtered
                }
                // ANE splits belong to the previous weights and may occupy several GB.
                // Release them before checking headroom for the replacement model.
                AneLinearCache.clear()
                Memory.clearCache()
                if systemAvailableMemory() < plan.outputBytes + (6 << 30) { model.releaseTextEncoder() }
                guard systemAvailableMemory() > plan.outputBytes + (2 << 30) else {
                    throw NodeError("Insufficient free memory for the temporary merge.")
                }
                log("  MOSS speed patch: preparing FP32 merge to \(format.rawValue) in memory for \(file.lastPathComponent) × \(patch.strength)")
                let start = Date()
                var weights = [String: StoredWeight]()
                var last = -1
                try plan.streamMoss(progress: { fraction in
                    let percent = Int(fraction * 100)
                    if percent != last {
                        guard progress(percent, 100) else { throw SDXLError.interrupted }
                        last = percent
                    }
                }, receive: { name, shape, dtype, data, scales in
                    let weight: StoredWeight
                    if let scales {
                        let values = MLXArray(data, shape, dtype: .int8)
                        let row = MLXArray(scales, [shape[0], 1], dtype: .float32)
                        weight = .comfyInt8(values, scale: row, descriptor: #"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#)
                    } else {
                        weight = .dense(MLXArray(data, shape, dtype: dtype == "BF16" ? .bfloat16 : .float32))
                    }
                    weight.evaluate()
                    weights[name] = weight
                })
                guard progress(100, 100) else { throw SDXLError.interrupted }
                try model.useSpeedPatch(key, weights: weights)
                log(String(format: "  MOSS speed patch ready in %.2f s", Date().timeIntervalSince(start)))
            }
            filtered.remove(at: index)
            return filtered
        } catch SDXLError.interrupted { throw SDXLError.interrupted }
          catch is CancellationError { throw SDXLError.interrupted }
          catch {
            log("  MOSS speed patch: using separate LoRA. \(error.localizedDescription)")
            try model.restoreBase()
            return filtered
        }
    }
}
