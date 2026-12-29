// Development checks for MiniMax H3 reference editing against tensors saved from ComfyUI's Python.

import Foundation
import MLX

extension MiniMaxH3Debug {
    /// ref: safetensors with vision_input_image, vision_merged, vision_deepstack_N, text_states and token_tags, and the
    /// prompt in its metadata. Each check also runs once with a deliberate fault, which must come out clearly worse.
    public static func runText(weights: URL, tokenizerDir: URL, ref: URL) throws -> String {
        let (r, metadata) = try loadArraysAndMetadata(url: ref)
        guard let prompt = metadata["prompt"] else { throw SDXLError.unsupported("The reference file has no prompt in its metadata.") }
        let picture = r["vision_input_image"]![0]
        var report: [String] = []

        Memory.peakMemory = 0
        let before = Memory.activeMemory, t0 = Date()
        let vision = try Qwen3VLVision(url: weights)
        report.append(String(format: "Vision tower: loaded in %.1f s, +%.2f GB active, DeepStack layers %@", Date().timeIntervalSince(t0),
                             Double(Memory.activeMemory - before) / 1e9, "\(vision.deepstackIndexes)"))
        let visual = vision.encode(picture)
        report.append("  merged: " + MossDebug.stats(visual.0, r["vision_merged"]!))
        for (i, features) in visual.1.enumerated() {
            report.append("  DeepStack \(i): " + MossDebug.stats(features, r["vision_deepstack_\(i)"]!))
        }

        let encoder = try MiniMaxH3TextEncoder(weights: weights, tokenizerDir: tokenizerDir)
        let layout = try encoder.pictureLayout(prompt, grids: [visual.2])
        let refTags = r["token_tags"]!.asArray(Int32.self)
        report.append("Layout: \(layout.ids.count) tokens (reference \(refTags.count)), tags \(layout.tags == refTags ? "identical" : "DIFFERENT")")
        report.append("  fault, all tags 1: \([Int32](repeating: 1, count: refTags.count) == refTags ? "identical (check is blind)" : "DIFFERENT (check works)")")

        let t1 = Date()
        let states = try encoder.encode(ids: layout.ids, spans: layout.spans, visual: [visual])
        let want = r["text_states"]!
        report.append(String(format: "Text states (%.1f s): ", Date().timeIntervalSince(t1)) + MossDebug.stats(states, want))
        let span = layout.spans[0], blockStart = span.start - 1, blockEnd = span.start + span.count + 1
        for (name, rows) in [("label", 0 ..< blockStart), ("picture block", blockStart ..< blockEnd), ("prompt", blockEnd ..< want.dim(1))] {
            report.append("  \(name) (\(rows.count) tokens): " + MossDebug.stats(states[0..., rows], want[0..., rows]))
        }
        // precision baseline: the same prompt without a picture (text_only.safetensors next to ref)
        if let baseline = try? loadArrays(url: ref.deletingLastPathComponent().appending(path: "text_only.safetensors"))["text_only_states"] {
            report.append("Text only, baseline precision: " + MossDebug.stats(try encoder.encode(prompt), baseline))
        }
        let withoutDeepStack = try encoder.encode(ids: layout.ids, spans: layout.spans, visual: [(visual.0, [], visual.2)])
        report.append("  fault, DeepStack off: " + MossDebug.stats(withoutDeepStack, r["text_states"]!))
        report.append(String(format: "Peak MLX memory %.1f GB", Double(Memory.peakMemory) / 1e9))
        return report.joined(separator: "\n")
    }

    /// ref: safetensors with vae_input_image, vae_latent_mean (normalized) and vae_logvar from ComfyUI's tiled encode.
    public static func runVAE(vae: URL, ref: URL) throws -> String {
        let r = try loadArrays(url: ref)
        let picture = r["vae_input_image"]![0]
        let wantMean = r["vae_latent_mean"]!.squeezed(axis: 2), wantLogvar = r["vae_logvar"]!.squeezed(axis: 2)
        let v = try MiniMaxH3VAE(url: vae)
        Memory.peakMemory = 0
        let t0 = Date()
        let (mean, logvar) = try v.encodeMoments(picture)
        let normalized = (mean - MLXArray(MiniMaxH3VAE.mean).reshaped(1, 24, 1, 1)) / MLXArray(MiniMaxH3VAE.std).reshaped(1, 24, 1, 1)
        var report = [String(format: "Encoded %d×%d in %.1f s, latent %@", picture.dim(1), picture.dim(0), Date().timeIntervalSince(t0), "\(mean.shape)")]
        report.append("  mean (normalized): " + MossDebug.stats(normalized, wantMean))
        report.append("  log variance: " + MossDebug.stats(logvar, wantLogvar))
        let sample = try v.encode(picture)
        report.append("  own sample vs mean: " + MossDebug.stats(sample, normalized))
        let darker = try v.encodeMoments(picture * 0.8).mean
        report.append("  fault, picture 20% darker: " + MossDebug.stats((darker - MLXArray(MiniMaxH3VAE.mean).reshaped(1, 24, 1, 1)) / MLXArray(MiniMaxH3VAE.std).reshaped(1, 24, 1, 1), wantMean))
        report.append(String(format: "Peak MLX memory %.1f GB", Double(Memory.peakMemory) / 1e9))
        return report.joined(separator: "\n")
    }

    /// ref: text_states, token_tags, vae_latent_mean, dit_input, dit_timestep and dit_output_swift_settings: ComfyUI's
    /// denoised output of the first step with the posterior mean as reference and no condition noise.
    public static func runDiT(transformer: URL, ref: URL) throws -> String {
        let r = try loadArrays(url: ref)
        let x = r["dit_input"]!.squeezed(axis: 2), sigma = r["dit_timestep"]!.item(Float.self)
        let reference = r["vae_latent_mean"]!.squeezed(axis: 2), want = r["dit_output_swift_settings"]!.squeezed(axis: 2)
        let tags = r["token_tags"]!.asArray(Int32.self)
        let schedule = try MiniMaxH3Model(transformer: transformer, textEncoder: nil, vae: nil, tokenizerDir: transformer.deletingLastPathComponent())
            .sigmas("simple", steps: 6, shift: nil)
        let t = try MiniMaxH3Transformer(url: transformer)
        defer { t.stream.finish() }
        let prepared = try t.prepare(r["text_states"]!)
        var report = [String(format: "First step, sigma %.3f -> %.3f, latent %@, reference %@", sigma, schedule[1], "\(x.shape)", "\(reference.shape)")]
        func step(_ name: String, references: [MLXArray], tags: [Int32]?, against: MLXArray? = nil) throws {
            Memory.peakMemory = 0
            let t0 = Date()
            let v = try t(x, sigma: sigma, next: schedule[1], prepared: prepared, references: references, tags: tags, conditionNoise: 0)
            report.append(String(format: "  %@ (%.1f s, peak %.1f GB): ", name, Date().timeIntervalSince(t0), Double(Memory.peakMemory) / 1e9)
                + MossDebug.stats(x - sigma * v, against ?? want))
        }
        // precision baseline: the unchanged text-only path against ComfyUI's step without reference or tags
        // (dit_baseline.safetensors next to ref)
        if let baseline = try? loadArrays(url: ref.deletingLastPathComponent().appending(path: "dit_baseline.safetensors"))["dit_output_no_reference"] {
            try step("baseline, no reference or tags vs ComfyUI's", references: [], tags: nil, against: baseline.squeezed(axis: 2))
        }
        try step("reference and tags", references: [reference], tags: tags)
        try step("fault, no reference", references: [], tags: tags)
        try step("fault, all tags 1", references: [reference], tags: nil)
        return report.joined(separator: "\n")
    }
}
