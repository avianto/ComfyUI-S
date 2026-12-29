// Qwen Image 2.1 reference editing and the Inpaint Detailer for the flow models (MOSS, Qwen 2.1), like the SDMLX Suite.

import Foundation
import MLX
import SDXLEngine

/// What the prompt of a conditioning was, so that the Qwen Inpaint Detailer can encode it again with its crop.
struct FlowPromptInfo {
    var prompt: String?
    weak var encoder: FlowTextEncoding?
    /// Qwen 2.1: text positions of the reference latents
    var slots: [Int] = []
    /// MOSS edit and control nodes
    var moss: MossConditioning?
    /// MiniMax H3: adaLN tags of the text tokens when the prompt holds pictures (picture blocks 0, text 1)
    var minimaxTags: [Int32]?
}

/// SDMLX Qwen 2.1 Inpaint -> Inpaint Detailer (qwen_setup)
struct Qwen21InpaintSetup {
    var realign = true
    var references: [(image: SDXLImages, mask: MLXArray?)] = []
}

// MARK: - Conditioning with reference images

/// Reference images of a "Text Encode Qwen Image 2.1" node; nil when none are connected.
func qwen21EditConditioning(_ te: FlowTextEncoding, _ inputs: [String: Any], _ ctx: NodeContext) throws -> NodeResult? {
    let keys = inputs.keys.filter { $0.hasPrefix("images.") }
        .sorted { (Int($0.split(separator: "_").last ?? "") ?? 0) < (Int($1.split(separator: "_").last ?? "") ?? 0) }
    let images = try keys.filter { inputs[$0] is Value }.map { try imageInput(inputs, $0) }
    guard !images.isEmpty else { return nil }
    var prompts = [stringInput(inputs, "prompt") ?? ""]
    if ctx.usedOutputs.contains(1) { prompts.append(stringInput(inputs, "negative_prompt") ?? "") }
    let (conds, w, h) = try qwen21Condition(te, prompts: prompts, images: images, vae: inputs["vae"], resolution: asInt(inputs["resolution"]) ?? 1024)
    return NodeResult(outputs: [conds[0], conds.last, .latent(.empty(width: w, height: h, batch: 1))])
}

/// Prompts + ordered reference images -> conditionings and the canvas size (first image). `resolution` 0 keeps each size.
func qwen21Condition(_ te: FlowTextEncoding, prompts: [String], images: [SDXLImages], vae: Any?, resolution: Int) throws -> ([Value], Int, Int) {
    guard let encoder = te as? Qwen21ReferenceEncoding else { throw NodeError("Reference images require the Qwen Image 2.1 text encoder.") }
    func snap(_ v: Double) -> Int { max(32, Int((v / 32).rounded(.toNearestOrEven)) * 32) }
    let sized = images.map { img -> SDXLImages in
        let first = SDXLImages(pixels: img.pixels[0 ..< 1])
        let ratio = Double(img.width) / Double(img.height), area = Double(resolution * resolution)
        return resolution > 0 ? first.resized(width: snap((area * ratio).squareRoot()), height: snap((area / ratio).squareRoot()))
            : first.resized(width: snap(Double(img.width)), height: snap(Double(img.height)))
    }
    var refs: [MLXArray] = []
    if vae != nil {
        for img in sized {
            guard let (z, family) = try flowEncode(img, vae: vae), family == "qwen21" else { throw NodeError("Connect the Qwen Image 2.1 VAE to vae.") }
            refs.append(z)
        }
        eval(refs)
        Memory.clearCache()
    }
    let t0 = Date()
    let out: [(context: MLXArray, slots: [Int])]
    do { out = try encoder.encodeReferences(prompts, images: sized.map { imageFloat($0)[0] }, latents: !refs.isEmpty) } catch let e as SDXLError { throw NodeError(e.localizedDescription) }
    log(String(format: "  Text with %d image(s) (qwen21): %d tokens, %.2f s", sized.count, out[0].context.dim(1), Date().timeIntervalSince(t0)))
    return (out.map { .flowConditioning($0.context, family: "qwen21", refs: refs, info: FlowPromptInfo(slots: $0.slots)) },
            sized[0].width, sized[0].height)
}

// MARK: - SDMLX Qwen 2.1 Inpaint

func qwen21InpaintNode() -> NodeDef {
    NodeDef(
        name: "SDMLXQwen21Inpaint", displayName: "🍏 SDMLX Qwen 2.1 Inpaint", category: "SDMLX/Inpaint", pythonModule: "custom_nodes.sdmlx",
        required: [("image", ["IMAGE"]), ("mask", ["MASK"]), ("realign", ["BOOLEAN", ["default": true]])],
        optional: [("reference_image_1", ["IMAGE"]), ("reference_image_2", ["IMAGE"]),
                   ("reference_mask_1", ["MASK"]), ("reference_mask_2", ["MASK"])],
        hidden: [("unique_id", "UNIQUE_ID"), ("prompt", "PROMPT")],
        outputs: ["IMAGE", "MASK", "sdmlx_qwen21_inpaint"], outputNames: ["image", "mask", "qwen_setup"],
        run: { inputs, _ in
            guard let mask = inputs["mask"] as? Value else { throw NodeError("Missing mask") }
            var setup = Qwen21InpaintSetup()
            setup.realign = asBool(inputs["realign"]) ?? true
            for i in 1 ... 2 {
                let refMask = maskInput(inputs, "reference_mask_\(i)")
                guard inputs["reference_image_\(i)"] is Value else {
                    if refMask != nil { throw NodeError("Qwen 2.1 Inpaint: reference_mask_\(i) also requires reference_image_\(i).") }
                    continue
                }
                setup.references.append((try imageInput(inputs, "reference_image_\(i)"), refMask))
            }
            return NodeResult(outputs: [.images(try imageInput(inputs, "image")), mask, .qwen21Inpaint(setup)])
        })
}

/// Reference image for the Detailer: cut to its mask (10 % margin, white background), longest side at most 1024.
func qwen21DetailerReference(_ image: SDXLImages, _ mask: MLXArray?) throws -> SDXLImages {
    guard image.count == 1 else { throw NodeError("Qwen 2.1 Inpaint: connect one image per reference input.") }
    var img = image
    if let m0 = mask.map({ clip($0, min: 0, max: 1) }), m0.max().item(Float.self) > 1.0 / 255 {
        guard m0.shape == [1, img.height, img.width] else { throw NodeError("Qwen 2.1 Inpaint: the reference mask must match the image dimensions.") }
        let active = m0[0] .> Float(1.0 / 255)
        let rows = active.any(axis: 1).asArray(Bool.self), cols = active.any(axis: 0).asArray(Bool.self)
        var y0 = rows.firstIndex(of: true)!, y1 = rows.lastIndex(of: true)! + 1, x0 = cols.firstIndex(of: true)!, x1 = cols.lastIndex(of: true)! + 1
        let px = (x1 - x0 + 9) / 10, py = (y1 - y0 + 9) / 10
        x0 = max(0, x0 - px); y0 = max(0, y0 - py); x1 = min(img.width, x1 + px); y1 = min(img.height, y1 + py)
        let alpha = m0[0..., y0 ..< y1, x0 ..< x1].expandedDimensions(axis: -1)
        img = imagesFrom(imageFloat(img)[0..., y0 ..< y1, x0 ..< x1, 0...] * alpha + (1 - alpha))
    }
    let longest = max(img.width, img.height)
    guard longest > 1024 else { return img }
    let s = 1024 / Double(longest)
    return img.resized(width: max(1, Int((Double(img.width) * s).rounded(.toNearestOrEven))),
                       height: max(1, Int((Double(img.height) * s).rounded(.toNearestOrEven))))
}

// MARK: - Inpaint Detailer

/// model_inpaint_patch of the Inpaint Detailer (MOSS)
struct MossInpaintSetup {
    var growMask = 8, maskBlur = 16, megapixels = 1.5, sharpen = 0.0
}

func mossInpaintNode() -> NodeDef {
    NodeDef(
        name: "SDMLXMossInpaint", displayName: "🍏 SDMLX MOSS Inpaint", category: "SDMLX/Inpaint", pythonModule: "custom_nodes.sdmlx",
        required: [
            ("grow_mask", ["INT", ["default": 8, "min": 0, "max": 128, "step": 1, "tooltip": "Expand the mask by this many pixels."]]),
            ("mask_blur", ["INT", ["default": 16, "min": 0, "max": 64, "step": 1, "tooltip": "Soften the mask edge to blend the new area into the image."]]),
            ("megapixels", ["FLOAT", ["default": 1.5, "min": 0.5, "max": 4.0, "step": 0.1,
                "tooltip": "Enlarge smaller crops to this size and leave larger crops unchanged. This overrides guide_size and max_size in the detailer."]]),
            ("sharpen_source", ["FLOAT", ["default": 0.0, "min": 0.0, "max": 3.0, "step": 0.1,
                "tooltip": "Sharpen the crop before processing. Use only for soft images at low step counts. Set to 0 to disable."]]),
        ],
        optional: [], hidden: [],
        outputs: ["sdmlx_moss_inpaint"], outputNames: ["model_inpaint_patch"],
        run: { inputs, _ in
            var s = MossInpaintSetup()
            s.growMask = asInt(inputs["grow_mask"]) ?? s.growMask
            s.maskBlur = asInt(inputs["mask_blur"]) ?? s.maskBlur
            s.megapixels = asDouble(inputs["megapixels"]) ?? s.megapixels
            s.sharpen = asDouble(inputs["sharpen_source"]) ?? s.sharpen
            return NodeResult(outputs: [.mossInpaint(s)])
        })
}

func flowInpaintDetail(_ ref: FlowRef, _ inputs: [String: Any], _ d: DetailerSettings, _ ctx: NodeContext) throws -> NodeResult {
    let image = try imageInput(inputs, "image")
    guard let mask = maskInput(inputs, "mask") else { throw NodeError("Missing mask") }
    guard image.count == 1 else { throw NodeError("Inpaint Detailer with \(ref.model.displayName) requires exactly one image.") }
    if (inputs["spectrum_acceleration"] as? String ?? "off") != "off" {
        throw NodeError("Inpaint Detailer with \(ref.model.displayName): set Spectrum to off.")
    }
    var setup: Qwen21InpaintSetup?
    if case .qwen21Inpaint(let s)? = inputs["qwen_setup"] as? Value { setup = s }
    var moss: MossInpaintSetup?
    if case .mossInpaint(let s)? = inputs["qwen_setup"] as? Value { moss = s }
    if moss != nil, ref.model.family != "moss-image" { throw NodeError("SDMLX MOSS Inpaint requires a MOSS model.") }
    do {
        switch ref.model.family {
        case "moss-image":
            if setup != nil { throw NodeError("SDMLX Qwen 2.1 Inpaint requires Qwen Image 2.1.") }
            return NodeResult(outputs: [.images(try mossInpaintDetail(ref, inputs, d, ctx, image, mask, moss))])
        case "krea2":
            // Krea 2: the same masked sampling of the enlarged crop as MOSS (noise mask, optional Differential Diffusion)
            if setup != nil { throw NodeError("SDMLX Qwen 2.1 Inpaint requires Qwen Image 2.1.") }
            return NodeResult(outputs: [.images(try mossInpaintDetail(ref, inputs, d, ctx, image, mask, nil))])
        case "qwen21":
            return NodeResult(outputs: [.images(try qwen21InpaintDetail(ref, inputs, d, ctx, image, mask, setup ?? Qwen21InpaintSetup()))])
        default:
            throw NodeError("Inpaint Detailer supports SDXL, MOSS, Krea 2 and Qwen Image 2.1. Unsupported model: \(ref.model.displayName).")
        }
    } catch let e as SDXLError {
        if case .interrupted = e { throw e }
        throw NodeError(e.localizedDescription)
    }
}

private func sampledImage(_ ref: FlowRef, _ inputs: [String: Any], _ ctx: NodeContext,
                          qwenDetailMask: MLXArray? = nil) throws -> SDXLImages {
    let r = try flowSample(ref, inputs, ctx, qwenDetailMask: qwenDetailMask)
    if case .images(let i)? = r.outputs[0] { return i }
    return try flowDecode(r.outputs[1], vae: inputs["mlx_vae"])
}

/// Masked sampling of the enlarged crop.
private func mossInpaintDetail(_ ref: FlowRef, _ inputs: [String: Any], _ d: DetailerSettings, _ ctx: NodeContext,
                               _ image: SDXLImages, _ mask: MLXArray, _ setup: MossInpaintSetup?) throws -> SDXLImages {
    var d = d
    if let setup {
        // the MOSS node's mask_blur replaces soft_mask (both would blur the same mask twice)
        d.growMask = setup.growMask; d.blurMask = setup.maskBlur; d.softMask = 0
        // the detailer's own megapixels value wins when it is set
        if d.megapixels <= 0 { d.megapixels = setup.megapixels }
    }
    guard asDouble(inputs["denoise"]) != 0,
          let c = DetailerCrop(width: image.width, height: image.height, mask: mask, settings: d, renderMultiple: 8) else { return image }
    let rw = c.renderWidth, rh = c.renderHeight
    let ww = (rw + 15) / 16 * 16, wh = (rh + 15) / 16 * 16
    try checkDetailerSize(ww, wh, d)
    log("  Inpaint Detailer: crop \(c.width)×\(c.height) → \(ww)×\(wh)")
    let source = c.cutSharpened(image, strength: setup?.sharpen ?? 0)
    let (padded, crop) = source.resized(width: rw, height: rh).paddedEdge(width: ww, height: wh)
    let soft = MaskOps.bilinear(c.mask, height: rh, width: rw)
    let workMask = padEdge(soft.expandedDimensions(axis: -1), top: crop.y, bottom: wh - rh - crop.y, left: crop.x, right: ww - rw - crop.x)[.ellipsis, 0]
    guard let (z, family) = try flowEncode(padded, vae: inputs["mlx_vae"]) else { throw NodeError("Inpaint Detailer with \(ref.model.displayName) requires the matching VAE.") }
    var ref = ref
    if d.softMask > 0 || d.blurMask > 0 { ref.guidance.differential = max(0, min(1, asDouble(inputs["soft_mask_strength"]) ?? 1)) }
    var sampling = inputs
    sampling["latent_image"] = Value.flowLatent(z, family: family, mask: workMask)
    ctx.previewPlacement.value = PreviewPlacement(crop: c, base: image, workWidth: ww, workHeight: wh, renderX: crop.x, renderY: crop.y,
                                                  renderWidth: rw, renderHeight: rh)
    let out = try sampledImage(ref, sampling, ctx)
    return c.composite(SDXLImages(pixels: out.pixels[0 ..< 1, crop.y ..< crop.y + rh, crop.x ..< crop.x + rw, 0...]), into: image)
}

/// Reference edit of the enlarged crop (image 1 = crop, image 2 = mask, 3 and 4 = own references), pasted at full opacity across the edit.
private func qwen21InpaintDetail(_ ref: FlowRef, _ inputs: [String: Any], _ d: DetailerSettings, _ ctx: NodeContext,
                                 _ image: SDXLImages, _ mask: MLXArray, _ setup: Qwen21InpaintSetup) throws -> SDXLImages {
    guard (asDouble(inputs["denoise"]) ?? 1) == 1 else { throw NodeError("Inpaint Detailer with Qwen 2.1: set denoise to 1.0.") }
    func text(_ key: String) throws -> (String, FlowTextEncoding) {
        guard case .flowConditioning(_, "qwen21", let refs, let info)? = inputs[key] as? Value, refs.isEmpty, let prompt = info?.prompt,
              case let te = info?.encoder ?? ref.model else {
            throw NodeError("Inpaint Detailer with Qwen 2.1: connect \(key) directly to SDMLX CLIP Text Encode.")
        }
        return (prompt, te)
    }
    guard let c = DetailerCrop(width: image.width, height: image.height, mask: mask, settings: d, renderMultiple: 32) else { return image }
    let rw = c.renderWidth, rh = c.renderHeight
    try checkDetailerSize(rw, rh, d)
    log("  Inpaint Detailer: crop \(c.width)×\(c.height) → \(rw)×\(rh)")
    let source = c.cut(image).resized(width: rw, height: rh)
    let workMask = MaskOps.bilinear(c.mask, height: rh, width: rw)
    let maskImage = imagesFrom(workMask.expandedDimensions(axis: -1))
    let references = try setup.references.map { try qwen21DetailerReference($0.image, $0.mask) }
    let (positive, te) = try text("positive")
    var prompts = [positive]
    // without CFG the negative prompt is not needed
    if asBool(inputs["force_no_cfg"]) != true, (asDouble(inputs["cfg"]) ?? 1) != 1 { prompts.append(try text("negative").0) }
    let (conds, _, _) = try qwen21Condition(te, prompts: prompts, images: [source, maskImage] + references, vae: inputs["mlx_vae"], resolution: 0)
    var sampling = inputs
    sampling["positive"] = conds[0]
    sampling["negative"] = conds.count > 1 ? conds[1] : nil
    sampling["latent_image"] = Value.latent(.empty(width: rw, height: rh, batch: 1))
    ctx.previewPlacement.value = PreviewPlacement(crop: c, base: image, workWidth: rw, workHeight: rh, renderX: 0, renderY: 0,
                                                  renderWidth: rw, renderHeight: rh)
    // Keep the original reference-only edit when soft_mask is off. For soft
    // edges the sampler also needs the unquantized mask, in crop coordinates.
    var out = try sampledImage(ref, sampling, ctx, qwenDetailMask: d.softMask > 0 ? workMask : nil)
    if setup.realign {
        let (aligned, report) = Realign.align(out, to: source)
        log("  Alignment: \(report)")
        out = aligned
    }
    return c.composite(out, into: image)
}
