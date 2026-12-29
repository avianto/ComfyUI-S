// LTX-2.3 checkpoints in ComfyUI's single-file format (transformer, connector, VAEs and vocoder in one safetensors file,
// also FP8): read directly, with the names and tensor layouts of the SDMLX packages (Suite: ltx2_conversion/mapping.py).

import Foundation
import MLX

public enum LTX2Checkpoint {
    /// An all-in-one LTX-2.3 file (reads only the header)
    public static func isCheckpoint(_ url: URL) -> Bool {
        guard url.pathExtension == "safetensors", let h = safetensorsHeader(url) else { return false }
        return ["\"model.diffusion_model.audio_patchify_proj.weight\"", "\"model.diffusion_model.prompt_adaln_single.",
                "\"text_embedding_projection.video_aggregate_embed.weight\"", "\"vae.decoder.", "\"vae.encoder.", "\"audio_vae.decoder.",
                "\"vocoder.bwe_generator."].allSatisfy { h.contains($0) }
    }

    /// Honour explicit mixed profiles and recognize unmarked LTX 2.3 HQ by its tensor layout.
    /// A filename, an FP8 checkpoint with BF16 edges or a plain BF16 file must not opt in.
    static func keepBF16(_ url: URL) -> Bool {
        guard let h = safetensorsHeader(url), h.contains("_quantization_metadata"),
              let root = try? JSONSerialization.jsonObject(with: Data(h.utf8)) as? [String: Any],
              let meta = root["__metadata__"] as? [String: String],
              let text = meta["_quantization_metadata"] else { return false }
        if let preserve = meta["comfys_ltx_preserve_bf16"] { return preserve == "1" }
        guard text.contains("convrot"),
              let descriptors = try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any],
              let layers = descriptors["layers"] as? [String: [String: Any]] else { return false }
        let prefix = "model.diffusion_model.transformer_blocks."
        var counts = Array(repeating: 0, count: 48)
        for (name, entry) in root where name.hasPrefix(prefix) && name.hasSuffix(".weight") {
            guard let tensor = entry as? [String: Any], let shape = tensor["shape"] as? [Int],
                  shape.count == 2, shape[0] >= 1024, shape[1] >= 1024, shape[1] % 256 == 0 else { continue }
            guard let block = Int(name.dropFirst(prefix.count).prefix(while: { $0 != "." })),
                  counts.indices.contains(block), let dtype = tensor["dtype"] as? String else { return false }
            if block < 2 || block >= 46 {
                guard dtype == "BF16" else { return false }
            } else {
                guard dtype == "I8", let desc = layers[String(name.dropLast(7))],
                      desc["format"] as? String == "int8_tensorwise", desc["convrot"] as? Bool == true,
                      desc["convrot_groupsize"] as? Int == 256 else { return false }
            }
            counts[block] += 1
        }
        return counts.allSatisfy { $0 == 28 }
    }

    /// Tensors of one part of the file (`component` as in the packages: vae_decoder, vae_encoder, audio_vae, vocoder); for
    /// a package's own file everything in it, unchanged.
    static func arrays(_ url: URL, component: String) throws -> [String: MLXArray] {
        let all = try loadArrays(url: url)
        guard all["model.diffusion_model.patchify_proj.weight"] != nil else { return all }
        let prefix = ["vae_decoder": "vae.decoder.", "vae_encoder": "vae.encoder.", "audio_vae": "audio_vae.", "vocoder": "vocoder."][component]!
        var out: [String: MLXArray] = [:]
        for (k, v) in all where k.hasPrefix(prefix) {
            try RunCancellation.check()
            let key = String(k.dropFirst(prefix.count)).replacingOccurrences(of: "per_channel_statistics.mean-of-means", with: "per_channel_statistics._mean_of_means")
                .replacingOccurrences(of: "per_channel_statistics.std-of-means", with: "per_channel_statistics._std_of_means")
            out[key] = channelsLast(v, key: key, vocoder: component == "vocoder")
        }
        if component.hasPrefix("vae_") {
            let names = component == "vae_decoder" ? ("mean", "std") : ("_mean_of_means", "_std_of_means")
            out["per_channel_statistics." + names.0] = all["vae.per_channel_statistics.mean-of-means"]
            out["per_channel_statistics." + names.1] = all["vae.per_channel_statistics.std-of-means"]
        }
        return out
    }

    /// PyTorch convolution layout -> MLX
    private static func channelsLast(_ v: MLXArray, key: String, vocoder: Bool) -> MLXArray {
        let buffer = key.hasSuffix("filter") || key.hasSuffix("_basis") || key.hasSuffix("kernel")
        let ups = vocoder && key.contains("ups")
        guard v.ndim > 2, buffer || (key.hasSuffix(".weight") && (key.lowercased().contains("conv") || ups)) else { return v }
        switch v.ndim {
        case 5: return v.transposed(0, 2, 3, 4, 1)
        case 4: return v.transposed(0, 2, 3, 1)
        default: return ups ? v.transposed(1, 2, 0) : v.transposed(0, 2, 1)
        }
    }

    private static let otherParts = ["vae.", "audio_vae.", "vocoder."]

    /// Transformer with the packages' names; the blocks become 8-bit like in a converted package (about 21 GB).
    static func transformer(_ url: URL, keepBF16: Bool) throws -> [String: StoredWeight] {
        let skip = otherParts + ["text_embedding_projection.", "model.diffusion_model.video_embeddings_connector.",
                                 "model.diffusion_model.audio_embeddings_connector."]
        let prefixes = ["model.diffusion_model."]
        let direct = try BlockStream.directWeights(url, prefixes: prefixes) { name in
            !skip.contains { name.hasPrefix($0) }
        }
        let raw = try direct ?? loadStoredWeights(url, stripPrefixes: prefixes, skipPrefixes: skip, quantizeFP8: true)
        var out: [String: StoredWeight] = [:]
        for (k, v) in raw {
            try RunCancellation.check()
            var key = k
            for (a, b) in [(".to_out.0.", ".to_out."), ("ff.net.0.proj.", "ff.proj_in."), ("ff.net.2.", "ff.proj_out."),
                           (".linear_1.", ".linear1."), (".linear_2.", ".linear2.")] { key = key.replacingOccurrences(of: a, with: b) }
            if case .dense(let d) = v, key.hasPrefix("transformer_blocks."), key.hasSuffix(".weight"), d.ndim == 2, d.dim(1) % 64 == 0, !keepBF16, !Int8GPU.convertsDense {
                let q = MLX.quantized(d.asType(.bfloat16), groupSize: 64, bits: 8)
                let s = StoredWeight.quantized(packed: q.wq, scales: q.scales, biases: q.biases!, groupSize: 64, bits: 8, shape: d.shape)
                s.evaluate()
                out[key] = s
            } else { out[key] = v }
        }
        Memory.clearCache()
        return out
    }

    /// Connector and text projection
    static func connector(_ url: URL) throws -> [String: StoredWeight] {
        let prefixes = ["model.diffusion_model."]
        if let direct = try BlockStream.directWeights(url, prefixes: prefixes, denseOnly: true, include: {
            $0.hasPrefix("text_embedding_projection.") || $0.hasPrefix("model.diffusion_model.text_embedding_projection.")
                || $0.contains("_embeddings_connector.")
        }) { return direct }
        return try loadStoredWeights(url, stripPrefixes: prefixes, skipPrefixes: otherParts + ["model.diffusion_model.transformer_blocks."])
            .filter { $0.key.contains("_embeddings_connector.") || $0.key.hasPrefix("text_embedding_projection.") }
    }
}
