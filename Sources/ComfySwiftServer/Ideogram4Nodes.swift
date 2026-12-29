// Ideogram 4.6 nodes as in ComfyUI 0.48 (comfy_extras/nodes_ideogram4.py, nodes_edit_model.py): Ideogram 4 Scheduler,
// Ideogram 4.6 Magic Prompt, Ideogram 4.6 Snapback and Set Reference Multi Latent. Their object_info entries are the ComfyUI definitions in
// Resources/comfy-core-nodes.json; loading (UNETLoader / CLIPLoader type ideogram4 / VAELoader flux2-vae), CLIPTextEncode,
// ReferenceLatent and SamplerCustomAdvanced are the shared core nodes.

import Foundation
import MLX
import SDXLEngine

func ideogram4Nodes(env: Environment, add: AddNode) {
    add("Ideogram4Scheduler", ["steps", "width", "height", "mu", "std"], false) { inputs, _ in
        let s = Ideogram4Schedule.sigmas(steps: max(1, asInt(inputs["steps"]) ?? 12), width: asInt(inputs["width"]) ?? 1024,
                                         height: asInt(inputs["height"]) ?? 1024, mu: asDouble(inputs["mu"]) ?? 1.25,
                                         std: asDouble(inputs["std"]) ?? 2.25, alpha: asDouble(inputs["alpha"]) ?? 0.5)
        return NodeResult(outputs: [.sigmas(s)])
    }

    // ComfyUI Ideogram46MagicPrompt: the CLIP comes from a LoraLoader with the magic-prompt LoRA (strength_clip);
    // its caption goes to CLIPTextEncode with the CLIP without the LoRA.
    add("Ideogram46MagicPrompt", ["clip", "prompt", "seed"], false) { inputs, ctx in
        var loras: [LoRASpec] = []
        var base: FlowTextEncoding?
        switch inputs["clip"] as? Value {
        case .flowClip(let c)?:
            if let l = c as? FlowClipLoRA { base = l.base; loras = l.loras } else { base = c }
        default: break
        }
        guard let te = base as? StandaloneTextEncoder, let magic = te.magicPrompt else {
            throw NodeError("Ideogram 4.6 Magic Prompt requires the Qwen3-VL-8B text encoder (CLIP Loader type ideogram4) "
                + "and the Magic Prompt LoRA via a LoRA Loader (strength_clip).")
        }
        if loras.isEmpty { log("  Magic Prompt is running without its LoRA. Connect CLIP through a LoRA Loader for better results.") }
        var images: [MLXArray] = [], sizes: [(Int, Int)] = []
        let keys = inputs.keys.filter { $0.hasPrefix("images.") }
            .sorted { (Int($0.drop { !$0.isNumber }) ?? 0) < (Int($1.drop { !$0.isNumber }) ?? 0) }
        var hasher = Hasher()
        for k in keys {
            guard case .images(let imgs)? = inputs[k] as? Value else { continue }
            hasher.combine(imgs.pixels.shape); hasher.combine(imgs.pixels.asArray(UInt8.self))
            for b in 0 ..< imgs.count {
                var img = imgs.pixels[b ..< b + 1].asType(.float32) / 255
                let h = img.dim(1), w = img.dim(2)
                sizes.append((w, h))
                // training shrank larger references to 1024 px on the long side (PIL thumbnail)
                let m = Ideogram4MagicPrompt.referenceMaxSide
                if max(w, h) > m {
                    let s = Double(m) / Double(max(w, h))
                    img = resizeImage(img, width: max(1, Int((Double(w) * s).rounded())), height: max(1, Int((Double(h) * s).rounded())), method: "lanczos")
                }
                images.append(img[0])
            }
        }
        let width = asInt(inputs["width"]), height = asInt(inputs["height"])
        let ratio = images.isEmpty
            ? (width != nil && height != nil ? Ideogram4MagicPrompt.aspectRatio(width: width!, height: height!) : "auto")
            : ""
        var s = TextSampling()
        s.temperature = Float(asDouble(inputs["temperature"]) ?? 0.7)
        s.doSample = s.temperature > 0
        s.topK = asInt(inputs["top_k"]) ?? 20
        s.topP = Float(asDouble(inputs["top_p"]) ?? 0.8)
        s.minP = 0; s.repetitionPenalty = 1; s.presencePenalty = 0
        s.seed = asUInt64(inputs["seed"]) ?? 0
        let maxTokens = max(1, min(32768, asInt(inputs["max_length"]) ?? 2048))
        let prompt = stringInput(inputs, "prompt") ?? ""
        let cacheKey = ["ideogram46-magic", te.cacheKey, loras.map { "\($0.path)|\($0.strength)" }.joined(separator: ";"), prompt, ratio,
                        "\(maxTokens)", "\(s.temperature)", "\(s.topK)", "\(s.topP)", "\(s.seed)", "\(hasher.finalize())"].joined(separator: "\u{1F}")
        if !te.cacheKey.isEmpty, let hit = generatedTextCache.first(where: { $0.key == cacheKey }) {
            log("  Magic Prompt unchanged. Reusing the previous result.")
            return hit.result
        }
        let t0 = Date()
        var count = 0
        let caption = try magic(prompt, ratio, images, sizes, loras, maxTokens, s) { i, total in
            count += 1
            return ctx.progress(i, total)
        }
        log(String(format: "  Magic Prompt: %d Tokens in %.1f s", count, Date().timeIntervalSince(t0)))
        let result = NodeResult(outputs: [.string(caption)])
        generatedTextCache.removeAll { $0.key == cacheKey }
        generatedTextCache.append((cacheKey, result))
        return result
    }

    add("Ideogram46Snapback", ["image", "reference", "change_threshold", "blur", "feather", "shade_match"], false) { inputs, _ in
        let image = try imageInput(inputs, "image"), reference = try imageInput(inputs, "reference")
        let out = Ideogram46Snapback.run(image: image, reference: reference, mask: maskInput(inputs, "mask"),
                                         threshold: Float(asDouble(inputs["change_threshold"]) ?? 15), blur: asDouble(inputs["blur"]) ?? 8,
                                         feather: Float(asDouble(inputs["feather"]) ?? 60), shadeMatch: asBool(inputs["shade_match"]) ?? true)
        return NodeResult(outputs: [.images(out)])
    }

    // ComfyUI ReferenceMultiLatent ("Set Reference Multi Latent"): encodes the images with the VAE and appends them as
    // reference latents to positive (and negative); empty_latent = the first reference latent × 0.
    add("ReferenceMultiLatent", ["positive", "resolution"], false) { inputs, _ in
        guard case .flowConditioning(let pc, let pf, let pRefs, let pInfo)? = inputs["positive"] as? Value else {
            throw NodeError("Set Reference Multi Latent supports flow models (Ideogram 4.6, FLUX.2 [klein], FLUX 3, Krea 2).")
        }
        let keys = inputs.keys.filter { $0.hasPrefix("images.") }
            .sorted { (Int($0.drop { !$0.isNumber }) ?? 0) < (Int($1.drop { !$0.isNumber }) ?? 0) }
        let mode = stringInput(inputs, "resolution") ?? "keep resolution"
        let megapixels = asDouble(inputs["resolution.megapixels"]) ?? asDouble(inputs["megapixels"]) ?? 1
        var latents: [MLXArray] = []
        var family = pf
        if inputs["vae"] != nil {
            for k in keys {
                guard case .images(var img)? = inputs[k] as? Value else { continue }
                if mode == "resize" {
                    let scale = (megapixels * 1024 * 1024 / Double(img.width * img.height)).squareRoot()
                    img = img.resized(width: max(1, Int((Double(img.width) * scale).rounded(.toNearestOrEven))),
                                      height: max(1, Int((Double(img.height) * scale).rounded(.toNearestOrEven))))
                }
                guard let (z, f) = try flowEncode(img, vae: inputs["vae"]) else { throw NodeError("Connect the model’s VAE to vae.") }
                guard flowLatentSpace(f) == flowLatentSpace(pf) else { throw NodeError("Incompatible VAE (received \(f), expected \(pf)).") }
                family = f
                latents.append(z)
            }
        }
        let positive = Value.flowConditioning(pc, family: pf, refs: pRefs + latents, info: pInfo)
        var negative = positive
        if case .flowConditioning(let nc, let nf, let nRefs, let nInfo)? = inputs["negative"] as? Value {
            negative = .flowConditioning(nc, family: nf, refs: nRefs + latents, info: nInfo)
        }
        let empty: Value
        if let first = latents.first {
            if pf == "flux3" {
                empty = .latent(.empty(width: first.dim(3) * 16, height: first.dim(2) * 16, batch: first.dim(0)))
            } else {
                empty = .flowLatent(MLXArray.zeros(first.shape, dtype: .float32), family: family)
            }
        } else {
            let size = mode == "resize" ? Int((megapixels * 1024 * 1024).squareRoot().rounded(.toNearestOrEven)) : 1024
            empty = .latent(.empty(width: max(64, size / 16 * 16), height: max(64, size / 16 * 16), batch: 1))
        }
        return NodeResult(outputs: [positive, negative, empty])
    }
}

// MARK: - Snapback

/// Ideogram's diff snapback as in ComfyUI's Ideogram46Snapback: pixels the edit did not change are restored from the
/// reference (blurred mean RGB difference ≥ threshold = changed, feathered by the Euclidean distance, optional LAB shade match).
enum Ideogram46Snapback {
    static func run(image: SDXLImages, reference: SDXLImages, mask: MLXArray?, threshold: Float, blur: Double, feather: Float,
                    shadeMatch: Bool) -> SDXLImages {
        let h = reference.height, w = reference.width
        var img = imageFloat(image)
        // generated on the 32 px reference grid: back to the reference size first, as Ideogram does
        if image.height == h / 32 * 32, image.width == w / 32 * 32, image.height != h || image.width != w {
            img = clip(torchBicubicResize(img, height: h, width: w), min: 0, max: 1)
        }
        guard img.dim(1) == h, img.dim(2) == w else { return image }
        let ref = imageFloat(SDXLImages(pixels: reference.pixels[0 ..< 1]))[0]
        var m: MLXArray?
        if let mask {
            var mm = maskBatch(mask)
            if mm.dim(1) != h || mm.dim(2) != w { mm = resizeImage(mm.expandedDimensions(axis: -1), width: w, height: h, method: "nearest-exact")[.ellipsis, 0] }
            m = mm
        }
        var outs: [MLXArray] = []
        for b in 0 ..< img.dim(0) {
            let mb = m.map { $0[min(b, $0.dim(0) - 1)] }
            outs.append(one(img[b], ref, mb, threshold: threshold, blur: blur, feather: feather, shadeMatch: shadeMatch))
        }
        return imagesFrom(stacked(outs, axis: 0))
    }

    /// image, reference [H, W, 3] in 0…1; mask [H, W] (> 0.5 always keeps the edit)
    static func one(_ image: MLXArray, _ reference: MLXArray, _ mask: MLXArray?, threshold: Float, blur: Double, feather: Float,
                    shadeMatch: Bool) -> MLXArray {
        let h = image.dim(0), w = image.dim(1)
        var diff = abs(image - reference).mean(axis: -1) * 255
        if blur > 0 { diff = gaussianBlurReflect(diff, sigma: blur) }
        var core = diff .>= MLXArray(threshold)
        if let mask { core = core .|| (mask .> 0.5) }
        let coreFlags = core.asType(.uint8).asArray(UInt8.self)
        if !coreFlags.contains(1) { return reference }
        let dist = MLXArray(MaskOps.euclideanDistance(toNonzero: coreFlags, height: h, width: w), [h, w])
        let a: MLXArray
        if feather > 0 {
            let t = clip(1 - dist / feather, min: 0, max: 1)
            a = t * t * (3 - 2 * t)
        } else {
            a = core.asType(.float32)
        }
        var img = image
        if shadeMatch {
            let ring = (dist .> 0) .&& (dist .<= MLXArray(Float(max(Int(feather.rounded()), 1))))
            let count = ring.asType(.float32).sum().item(Float.self)
            if count > 50 {
                let lab = rgbToLab(image), labRef = rgbToLab(reference)
                let r = ring.asType(.float32).expandedDimensions(axis: -1)
                let shift = ((labRef - lab) * r).sum(axes: [0, 1]) / count
                img = labToRGB(lab + shift.reshaped(1, 1, 3))
            }
        }
        return reference + (img - reference) * a.expandedDimensions(axis: -1)
    }

    /// kornia gaussian_blur2d with sigma (kernel int(round(8σ + 1)) | 1, border "reflect") on [H, W]
    static func gaussianBlurReflect(_ x: MLXArray, sigma: Double) -> MLXArray {
        let k = Int((sigma * 8 + 1).rounded()) | 1, r = k / 2
        var g = (0 ..< k).map { exp(-pow(Double($0 - r), 2) / (2 * sigma * sigma)) }
        let s = g.reduce(0, +); g = g.map { $0 / s }
        func reflect(_ i: Int, _ n: Int) -> Int32 {
            guard n > 1 else { return 0 }
            var j = i
            while j < 0 || j >= n { j = j < 0 ? -j : 2 * (n - 1) - j }
            return Int32(j)
        }
        func along(_ a: MLXArray, axis: Int) -> MLXArray {
            let n = a.dim(axis)
            let p = a.take(MLXArray((-r ..< n + r).map { reflect($0, n) }), axis: axis)
            var acc = MLXArray.zeros(a.shape, dtype: .float32)
            for j in 0 ..< k {
                let slice = axis == 0 ? p[j ..< j + n] : p[0..., j ..< j + n]
                acc = acc + Float(g[j]) * slice
            }
            return acc
        }
        return along(along(x.asType(.float32), axis: 0), axis: 1)
    }

    // kornia rgb_to_lab / lab_to_rgb (sRGB, D65)
    static let white: [Float] = [0.95047, 1.0, 1.08883]

    static func rgbToLab(_ rgb: MLXArray) -> MLXArray {
        let lin = MLX.where(rgb .> 0.04045, pow((rgb + 0.055) / 1.055, 2.4), rgb / 12.92)
        let m = MLXArray([0.412453, 0.357580, 0.180423, 0.212671, 0.715160, 0.072169, 0.019334, 0.119193, 0.950227] as [Float], [3, 3])
        let xyz = matmul(lin, m.T) / MLXArray(white)
        let th: Float = 0.008856
        let f = MLX.where(xyz .> th, pow(maximum(xyz, th), 1.0 / 3.0), 7.787 * xyz + 4.0 / 29.0)
        let fx = f[.ellipsis, 0], fy = f[.ellipsis, 1], fz = f[.ellipsis, 2]
        return stacked([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], axis: -1)
    }

    static func labToRGB(_ lab: MLXArray) -> MLXArray {
        let fy = (lab[.ellipsis, 0] + 16) / 116
        let fx = lab[.ellipsis, 1] / 500 + fy
        let fz = maximum(fy - lab[.ellipsis, 2] / 200, 0)
        let f = stacked([fx, fy, fz], axis: -1)
        let xyz = MLX.where(f .> 0.2068966, f * f * f, (f - 4.0 / 29.0) / 7.787) * MLXArray(white)
        let m = MLXArray([3.2404813432005266, -1.5371515162713185, -0.4985363261688878,
                          -0.9692549499965682, 1.8759900014898907, 0.0415559265582928,
                          0.0556466391351772, -0.2040413383665112, 1.0573110696453443] as [Float], [3, 3])
        let lin = matmul(xyz, m.T)
        let srgb = MLX.where(lin .> 0.0031308, 1.055 * pow(maximum(lin, 0.0031308), 1 / 2.4) - 0.055, 12.92 * lin)
        return clip(srgb, min: 0, max: 1)
    }
}

/// A Flow text encoder with LoRA files attached by a LoRA Loader (strength_clip). Only the Ideogram 4.6 magic prompt
/// reads the LoRA; encoding uses the encoder as it is (ComfyUI's magic-prompt workflows encode without the LoRA).
final class FlowClipLoRA: FlowTextEncoding {
    let base: FlowTextEncoding
    let loras: [LoRASpec]
    init(base: FlowTextEncoding, loras: [LoRASpec]) { self.base = base; self.loras = loras }
    var family: String { base.family }
    func encodeText(_ text: String) throws -> MLXArray { try base.encodeText(text) }
    func releaseTextEncoder() { base.releaseTextEncoder() }
}
