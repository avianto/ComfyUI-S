// Live previews while sampling. A sampler sends them to itself (its preview switch, or always for ComfyUI's core
// KSampler) and to every 🍏 SDMLX Save Image downstream whose preview switch is on (the queue finds those in the graph,
// also through VAE Decode, upscalers or a detailer). Save nodes choose the kind: latent2rgb (instant, latent size)
// or TAESD (models/vae_approx, close to the final picture, full size).

import Foundation
import MLX
import SDXLEngine

/// Where a detailer's work area sits in the whole picture, so a save node can show the full image while only the crop is sampled.
struct PreviewPlacement {
    let crop: DetailerCrop
    let base: SDXLImages
    /// padded work area that is sampled, and the render area inside it (pixels)
    let workWidth: Int, workHeight: Int
    let renderX: Int, renderY: Int, renderWidth: Int, renderHeight: Int

    /// Preview RGB of the work area -> only the area that is really generated (without the padding).
    func render(_ rgb: MLXArray) -> MLXArray {
        let sx = Double(rgb.dim(1)) / Double(workWidth), sy = Double(rgb.dim(0)) / Double(workHeight)
        let x0 = min(rgb.dim(1) - 1, Int((Double(renderX) * sx).rounded())), y0 = min(rgb.dim(0) - 1, Int((Double(renderY) * sy).rounded()))
        let w = max(1, min(rgb.dim(1) - x0, Int((Double(renderWidth) * sx).rounded())))
        let h = max(1, min(rgb.dim(0) - y0, Int((Double(renderHeight) * sy).rounded())))
        return rgb[y0 ..< y0 + h, x0 ..< x0 + w, 0...]
    }

    /// Preview RGB of the work area (uint8 [h, w, 3], any scale) -> the whole picture with that area blended in.
    func place(_ rgb: MLXArray) -> MLXArray {
        let sx = Double(rgb.dim(1)) / Double(workWidth), sy = Double(rgb.dim(0)) / Double(workHeight)
        let x0 = min(rgb.dim(1) - 1, Int((Double(renderX) * sx).rounded())), y0 = min(rgb.dim(0) - 1, Int((Double(renderY) * sy).rounded()))
        let w = max(1, min(rgb.dim(1) - x0, Int((Double(renderWidth) * sx).rounded())))
        let h = max(1, min(rgb.dim(0) - y0, Int((Double(renderHeight) * sy).rounded())))
        let part = SDXLImages(pixels: rgb[y0 ..< y0 + h, x0 ..< x0 + w, 0...].expandedDimensions(axis: 0))
        return crop.composite(part, into: base).pixels[0]
    }
}

final class PreviewPlacementBox: @unchecked Sendable {
    var value: PreviewPlacement?
}

enum LatentPreview {
    static let methods = ["auto", "taesd", "latent2rgb"]
    /// Save node "preview": off, or on with the whole picture (detailers: with the generated area in place) or only that area
    static let modes = ["off", "full_image", "crop"]
    /// previews larger than this (longest side) are scaled down before JPEG encoding
    static let maxSide = 1024

    /// ComfyUI's taesd_decoder_name per latent space (Krea 2: Wan 2.1 latent, ComfyUI lighttaew2_1; madebyollin's taew2_1 is the same model family)
    static func taesdNames(_ space: String) -> [String] {
        switch space {
        case "sdxl": return ["taesdxl_decoder"]
        case "zimage": return ["taef1_decoder"]
        case "flux2", "moss-image": return ["taef2_decoder"]
        case "qwen21": return ["taeqi2_1_decoder"]
        case "krea2": return ["lighttaew2_1", "taew2_1"]
        case "ltx2": return ["taeltx2_3"]
        default: return []
        }
    }

    private static let lock = NSLock()
    private static var decoders: [String: PreviewDecoder] = [:]
    /// spaces without a decoder, with the time of the last search (searched again after a minute, so a file put in later is used without a restart)
    private static var missing: [String: Date] = [:]

    /// models/vae_approx/<name>* in all model folders (like folder_paths "vae_approx"), then the decoders shipped with the app
    static func taesd(_ space: String, env: Environment) -> PreviewDecoder? {
        let names = taesdNames(space)
        guard !names.isEmpty else { return nil }
        lock.lock(); defer { lock.unlock() }
        if let d = decoders[space] { return d }
        if let t = missing[space], Date().timeIntervalSince(t) < 60 { return nil }
        let fm = FileManager.default
        // the user's model folders first, then Resources/vae_approx (MIT, madebyollin/taesd and taehv)
        let bundled = env.configDir.deletingLastPathComponent().appending(path: "vae_approx")
        for dir in ([env.modelsRoot] + env.extraModelRoots).map({ $0.appending(path: "vae_approx") }) + [bundled] {
            guard let files = try? fm.contentsOfDirectory(atPath: dir.path) else { continue }
            for name in names {
                for f in files.sorted() where f.hasPrefix(name) && [".pth", ".safetensors", ".pt"].contains(where: { f.lowercased().hasSuffix($0) }) {
                    do {
                        let url = dir.appending(path: f)
                        let d: PreviewDecoder
                        switch space {
                        case "ltx2": d = try TAEHVDecoder(url: url, ltx: true)
                        case "krea2": d = try TAEHVDecoder(url: url)
                        default: d = try TAESDDecoder(url: url)
                        }
                        decoders[space] = d
                        log("  Preview: TAESD \(f)")
                        return d
                    } catch {
                        log("  Preview: could not load \(f) (\(error.localizedDescription))")
                    }
                }
            }
        }
        if missing[space] == nil { log("  Preview: \(names.joined(separator: " / ")) missing from models/vae_approx. Using latent2rgb.") }
        missing[space] = Date()
        return nil
    }

    /// x0: SDXL latent NHWC [B, h, w, 4] ("sdxl") or a flow latent [1, C, h, w] (space = model family). uint8 [H, W, 3].
    static func rgb(_ x0: MLXArray, space: String, method: String, env: Environment) -> MLXArray? {
        if method != "latent2rgb", let d = taesd(space, env: env) {
            let nhwc = space == "sdxl" ? x0[0 ..< 1] : x0[0 ..< 1].transposed(0, 2, 3, 1)
            if nhwc.dim(3) == d.inputChannels { return d.decode(nhwc) }
        }
        return space == "sdxl" ? SDXLModel.previewRGB(x0) : FlowPreview.rgb(x0, family: space)
    }
}

/// The preview callback for a sampling node, or nil when nobody wants previews.
/// `own`: the node shows previews itself (default: its preview switch). `space`: "sdxl" or the flow family.
/// The node's own previews use the frontend setting "Live preview method" (extra_data preview_method, like ComfyUI;
/// "default" or missing: latent2rgb, "none": no own previews); save nodes downstream use their own preview_method.
func livePreview(_ inputs: [String: Any], _ ctx: NodeContext, space: String, own: Bool? = nil) -> ((MLXArray) -> Void)? {
    let setting = ctx.extraData["preview_method"] as? String ?? "default"
    let ownMethod = LatentPreview.methods.contains(setting) ? setting : "latent2rgb"
    let own = (own ?? (asBool(inputs["preview"]) == true)) && setting != "none"
    let routed = !ctx.previewTargets.isEmpty
    guard own || routed else { return nil }
    var senders: [(MLXArray) -> Void] = []
    if routed && own && ctx.previewMethod == ownMethod {
        senders.append(previewSender(ctx, space: space, method: ownMethod, place: true) { ctx.preview($0); ctx.routedPreview($0) })
    } else {
        if own { senders.append(previewSender(ctx, space: space, method: ownMethod, place: false, send: ctx.preview)) }
        if routed { senders.append(previewSender(ctx, space: space, method: ctx.previewMethod, place: true, send: ctx.routedPreview)) }
    }
    return { x0 in for s in senders { s(x0) } }
}

/// Decodes x0 with one method and sends the JPEG. `place`: show a detailer's area in the whole picture (save nodes).
private func previewSender(_ ctx: NodeContext, space: String, method: String, place: Bool, send: @escaping (Data) -> Void) -> (MLXArray) -> Void {
    // auto: TAESD costs about 45 ms per 1024² picture, so it skips steps to stay near 10 % of the sampling time
    var lastSent: Date?, lastCost = 0.0
    return { x0 in
        let t0 = Date()
        if method == "auto", let last = lastSent, t0.timeIntervalSince(last) < lastCost * 9 { return }
        guard var rgb = LatentPreview.rgb(x0, space: space, method: method, env: ctx.env) else { return }
        eval(rgb)
        lastCost = min(0.2, Date().timeIntervalSince(t0))  // the first one also loads the decoder
        lastSent = t0
        if place, let p = ctx.previewPlacement.value { rgb = ctx.previewArea == "crop" ? p.render(rgb) : p.place(rgb) }
        let (h, w) = (rgb.dim(0), rgb.dim(1))
        if max(h, w) > LatentPreview.maxSide {
            let s = Double(LatentPreview.maxSide) / Double(max(h, w))
            rgb = SDXLImages(pixels: rgb.expandedDimensions(axis: 0)).resized(width: max(1, Int(Double(w) * s)), height: max(1, Int(Double(h) * s))).pixels[0]
        }
        guard let jpeg = PNGWriter.jpeg(rgb) else { return }
        send(jpeg)
    }
}

/// Each refresh is self-contained, so replacing a loop or cancelling a job leaves no playback task behind.
func ltxLivePreview(_ inputs: [String: Any], _ ctx: NodeContext, fps: Double) -> LTX2Model.Preview? {
    let method = ctx.extraData["preview_method"] as? String ?? "auto"
    guard asBool(inputs["preview"]) == true, method != "none" else { return nil }
    let decoder = method == "latent2rgb" ? nil : LatentPreview.taesd("ltx2", env: ctx.env) as? TAEHVDecoder
    var nextRefresh = Date.distantPast
    return { video, step, total in
        let start = Date()
        if step != total && start < nextRefresh { return }
        let (f, h, w) = (video.dim(0), video.dim(1), video.dim(2))
        // Bound memory independently of clip duration. Include both ends, even for long sequences.
        let count = min(f, min(8, max(2, 4096 / (h * w))))
        let indices = (0..<count).map { Int32($0 * (f - 1) / max(1, count - 1)) }
        var frames = video.take(MLXArray(indices), axis: 0)
        if let decoder {
            // Very large videos: cap the spatial grid before temporal upsampling.
            if max(h, w) > 48 {
                for axis in [1, 2] {
                    let size = frames.dim(axis), n = max(1, size * 48 / max(h, w))
                    frames = frames.take(MLXArray((0..<n).map { Int32(($0 * size + size / 2) / n) }), axis: axis)
                }
            }
            frames = decoder.decodeFrames(frames)
        } else {
            frames = FlowPreview.ltxRGB(frames)
        }
        eval(frames)
        let longest = max(frames.dim(1), frames.dim(2))
        if longest > 384 {
            frames = SDXLImages(pixels: frames).resized(width: max(1, frames.dim(2) * 384 / longest),
                                                         height: max(1, frames.dim(1) * 384 / longest)).pixels
        }
        // Keep even long clips to about one second per loop so the end is visible between updates.
        let rate = min(8, max(Double(count), fps * Double(count - 1) / Double(max(1, 8 * (f - 1)))))
        if count > 1, let gif = VideoWriter.previewGIF(frames, fps: rate) {
            ctx.preview(gif)
        } else if let jpeg = PNGWriter.jpeg(frames[0]) {
            ctx.preview(jpeg)
        }
        let cost = Date().timeIntervalSince(start)
        // Allow the last frame to appear. Cap the automatic delay so the one-time Metal compilation
        // on the first frame of a new resolution doesn't suppress previews for the entire stage.
        let playback = max(0.25, (Double(count) - 0.5) / rate)
        let delay = method == "auto" ? min(1.5, cost * 9) : 0
        nextRefresh = Date().addingTimeInterval(max(playback, delay))
        if ProcessInfo.processInfo.environment["LTX_TIMING"] != nil {
            log(String(format: "  LTX preview %d/%d: %d frames, %.1f ms", step, total, count, cost * 1000))
        }
    }
}

/// Save nodes with live preview on, per node upstream of them: (save node ids, preview method and area of the first).
func previewRoutes(_ prompt: JSON) -> [String: (targets: [String], method: String, area: String)] {
    var routes: [String: (targets: [String], method: String, area: String)] = [:]
    for (sid, raw) in prompt.sorted(by: { (Int($0.key) ?? 0) < (Int($1.key) ?? 0) }) {
        guard let node = raw as? JSON, (node["class_type"] as? String) == sdmlxSaveImageClass,
              let inputs = node["inputs"] as? JSON else { continue }
        // "off" / "full_image" / "crop"; true/false from the first version of the node
        let mode = inputs["preview"] as? String ?? (asBool(inputs["preview"]) == false ? "off" : "full_image")
        if mode == "off" { continue }
        let method = inputs["preview_method"] as? String ?? "auto"
        let area = mode == "crop" ? "crop" : "full_image"
        var seen = Set<String>(), todo = [sid]
        while let id = todo.popLast() {
            guard let n = prompt[id] as? JSON, let ins = n["inputs"] as? JSON else { continue }
            for v in ins.values {
                guard let link = v as? [Any], link.count == 2, let src = link[0] as? String ?? (link[0] as? NSNumber)?.stringValue,
                      !seen.contains(src) else { continue }
                seen.insert(src)
                todo.append(src)
            }
        }
        for a in seen {
            var r = routes[a] ?? ([], method, area)
            r.targets.append(sid)
            routes[a] = r
        }
    }
    return routes
}

let sdmlxSaveImageClass = "SDMLX_SaveImage"
/// Save nodes whose images carry the prompt the sampler really used (sdmlx_positive_prompt)
let saveImageClasses: Set<String> = ["SaveImage", sdmlxSaveImageClass]
