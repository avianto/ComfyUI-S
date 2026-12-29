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
}
