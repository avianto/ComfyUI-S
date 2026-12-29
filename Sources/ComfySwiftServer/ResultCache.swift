// Execution cache like ComfyUI's: a node whose inputs (and everything upstream) did not change is not run again, so the
// same workflow with the same seed queued twice does no work. Only results are kept (images, latents, encoded text),
// never models, and at most `limit` bytes; the oldest unused ones go first. Used on the executor thread only.

import Foundation
import MLX
import SDXLEngine

final class ResultCache {
    struct Entry {
        var result: NodeResult
        /// texts the encoders at and above this node received (for the saved image's metadata)
        var texts: [String: String]
        var bytes: Int
        var lastUse: Int
    }

    private var entries: [String: Entry] = [:]
    private var clock = 0
    private var embedPNGMetadata = true

    /// A cached PNG would otherwise bypass the new preference on a repeated prompt.
    /// Keep the expensive intermediate results so only the images need writing again.
    func prepareForPNGMetadata(_ enabled: Bool) {
        guard enabled != embedPNGMetadata else { return }
        embedPNGMetadata = enabled
        entries = entries.filter { _, entry in
            for case let files as [JSON] in (entry.result.ui ?? [:]).values {
                if files.contains(where: { ($0["filename"] as? String)?.lowercased().hasSuffix(".png") == true }) {
                    return false
                }
            }
            return true
        }
    }

    var bytes: Int { entries.values.reduce(0) { $0 + $1.bytes } }

    /// `used`: output slots other nodes need; a sampler that did not decode its image has none to offer.
    func find(_ key: String, used: Set<Int>, env: Environment) -> Entry? {
        guard var e = entries[key] else { return nil }
        guard used.allSatisfy({ $0 < e.result.outputs.count && e.result.outputs[$0] != nil }), filesExist(e.result.ui, env) else { return nil }
        clock += 1
        e.lastUse = clock
        entries[key] = e
        return e
    }

    func store(_ key: String, _ result: NodeResult, texts: [String: String], force: Bool, limit: Int) {
        entries[key] = nil
        var arrays: [MLXArray] = []
        for v in result.outputs {
            guard let v else { continue }
            guard let a = Self.arrays(v) else { if force { continue } else { return } }
            arrays += a
        }
        eval(arrays)  // an unevaluated array would keep the model it comes from
        let size = arrays.reduce(0) { $0 + $1.nbytes }
        guard size <= limit else { return }
        clock += 1
        entries[key] = Entry(result: result, texts: texts, bytes: size, lastUse: clock)
        trim(to: limit)
    }

    func trim(to limit: Int) {
        var total = bytes
        // entries without arrays (saved files, texts) cost next to nothing: limited by number
        for (k, e) in entries.sorted(by: { $0.value.lastUse < $1.value.lastUse }) {
            if total <= limit && entries.count <= 500 { break }
            if total > limit && e.bytes == 0 && entries.count <= 500 { continue }
            total -= e.bytes
            entries[k] = nil
        }
    }

    func removeAll() { entries.removeAll() }

    /// Arrays of a result that is plain data; nil for anything that refers to a model.
    static func arrays(_ v: Value) -> [MLXArray]? {
        switch v {
        case .images(let i): return [i.pixels] + (i.alpha.map { [$0] } ?? [])
        case .mask(let m): return [m]
        case .latent(let l):
            var a = [l.samples]
            if let m = l.noiseMask { a.append(m) }
            if let c = l.composite { a += [c.source.pixels, c.mask] }
            return a
        case .flowLatent(let x, _, let m): return [x] + (m.map { [$0] } ?? [])
        case .conditioning(let c): return c.controls.isEmpty ? [c.context, c.pooled] : nil
        case .flowConditioning(let c, _, let refs, _): return [c] + refs
        case .audio(let a, _): return [a]
        case .video(let v): return [v.frames] + (v.audio.map { [$0] } ?? [])
        case .stitcher(let s): return s.flatMap { [$0.canvas, $0.blendMask] }
        case .int, .float, .string, .data, .sigmas: return []
        default: return nil
        }
    }

    /// Saved or preview files a node reported must still be there (deleted in the image browser: save again).
    private func filesExist(_ ui: JSON?, _ env: Environment) -> Bool {
        for case let list as [JSON] in (ui ?? [:]).values {
            for f in list {
                guard let name = f["filename"] as? String else { continue }
                let type = f["type"] as? String
                let root = type == "temp" ? env.tempDir : type == "input" ? env.inputDir : env.outputDir
                let sub = f["subfolder"] as? String ?? ""
                guard let u = safeChild(root, sub.isEmpty ? name : sub + "/" + name), FileManager.default.fileExists(atPath: u.path) else { return false }
            }
        }
        return true
    }
}

nonisolated(unsafe) let resultCache = ResultCache()
