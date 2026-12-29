// Krea 2 reference editing: ComfyUI TextEncodeQwenImageEditPlus (+ reference-latent method) and the SDMLX Suite's
// Ostris / Identity Edit nodes (krea2_reference_nodes.py).

import Foundation
import MLX
import SDXLEngine

let krea2Prefix = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n"
let krea2Suffix = "<|im_end|>\n<|im_start|>assistant\n"
let visionBlock = "<|vision_start|><|image_pad|><|vision_end|>"

/// RGB [H, W, 3] in [0, 1] of the first image of a batch
func rgbFloat(_ img: SDXLImages) -> MLXArray { img.pixels[0].asType(.float32) / 255 }

/// Scales to at most `pixels` (keeping the aspect), sides rounded to `snap` (SDMLX fit_area / ComfyUI edit-plus sizing).
func fitArea(_ img: SDXLImages, pixels: Double, snap: Int = 1, upscale: Bool = false) -> SDXLImages {
    var s = (pixels / Double(img.width * img.height)).squareRoot()
    if !upscale { s = min(1, s) }
    let w = max(snap, Int((Double(img.width) * s / Double(snap)).rounded()) * snap)
    let h = max(snap, Int((Double(img.height) * s / Double(snap)).rounded()) * snap)
    return resized(img, width: w, height: h, method: "area")
}

func meanRel(_ a: MLXArray, _ b: MLXArray) -> String {
    guard a.shape == b.shape else { return "Form \(a.shape) vs \(b.shape)" }
    let d = (abs(a.asType(.float32) - b.asType(.float32)).mean() / abs(b.asType(.float32)).mean()).item(Float.self)
    return String(format: "%.4f", d)
}

/// torch "area" interpolation (adaptive average pooling) of the first image, kept in float [h, w, 3] in [0, 1]:
/// the Qwen3-VL features react strongly to resampling filters and to 8-bit rounding.
func areaFloat(_ img: SDXLImages, width: Int, height: Int) -> MLXArray {
    let src = img.pixels[0].asType(.float32) / 255
    if width == img.width && height == img.height { return src }
    let chans = (0 ..< 3).map { MaskOps.area(src[0..., 0..., $0].expandedDimensions(axis: 0), height: height, width: width)[0] }
    return stacked(chans, axis: -1)
}

/// Size for at most `pixels` (SDMLX fit_area / ComfyUI edit-plus sizing), sides rounded to `snap`.
func fitAreaSize(_ img: SDXLImages, pixels: Double, snap: Int = 1, upscale: Bool = false) -> (Int, Int) {
    var s = (pixels / Double(img.width * img.height)).squareRoot()
    if !upscale { s = min(1, s) }
    return (max(snap, Int((Double(img.width) * s / Double(snap)).rounded()) * snap), max(snap, Int((Double(img.height) * s / Double(snap)).rounded()) * snap))
}

func fitAreaFloat(_ img: SDXLImages, pixels: Double, upscale: Bool = false) -> MLXArray {
    let (w, h) = fitAreaSize(img, pixels: pixels, upscale: upscale)
    return areaFloat(img, width: w, height: h)
}

func groundedEncode(_ clip: Value?, text: String, images: [MLXArray]) throws -> Value {
    let g: (String, [MLXArray]) throws -> MLXArray
    let te: FlowTextEncoding?
    switch clip {
    case .flowClip(let c)?: te = c
    case .flow(let ref)?: te = ref.model
    default: te = nil
    }
    if let krea = te as? Krea2Model {  // Universal Loader: its CLIP is the model itself
        g = { try krea.encodeGrounded($0, images: $1) }
    } else if let s = te as? StandaloneTextEncoder, s.family == "krea2", let f = s.grounded {
        g = f
    } else {
        throw NodeError("Image prompts currently require the Krea 2 text encoder (CLIPLoader type krea2, Qwen3-VL-4B with vision encoder).")
    }
    let t0 = Date()
    let c = try g(text, images)
    log(String(format: "  Text with %d image(s) (krea2): %d tokens, %.2f s", images.count, c.dim(1), Date().timeIntervalSince(t0)))
    return .flowConditioning(c, family: "krea2")
}

let krea2RefPositions = ["aligned (trained)", "beside (right of target)", "bag of features"]

func krea2Placement(_ inputs: [String: Any], _ key: String) throws -> Krea2References.Placement {
    let s = stringInput(inputs, key) ?? krea2RefPositions[0]
    guard let word = s.split(separator: " ").first, let p = Krea2References.Placement(rawValue: String(word)) else {
        throw NodeError("\(key): unknown position \"\(s)\" (allowed: \(krea2RefPositions.joined(separator: ", "))).")
    }
    return p
}

func krea2Nodes(env: Environment, loras: [String]) -> [NodeDef] {
    var defs: [NodeDef] = []
    let module = "custom_nodes.sdmlx"

    // MARK: ComfyUI
    defs.append(NodeDef(
        name: "TextEncodeQwenImageEditPlus", displayName: "Text Encode Qwen Image Edit Plus", category: "model/conditioning/qwen image",
        pythonModule: "comfy_extras.nodes_qwen",
        required: [("clip", ["CLIP"]), ("prompt", ["STRING", ["multiline": true, "dynamicPrompts": true]])],
        optional: [("vae", ["VAE"]), ("image1", ["IMAGE"]), ("image2", ["IMAGE"]), ("image3", ["IMAGE"])],
        outputs: ["CONDITIONING"], outputNames: ["CONDITIONING"],
        run: { inputs, _ in
            let tpl = "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
            var imagePrompt = "", vl: [MLXArray] = [], refs: [MLXArray] = []
            for (i, key) in ["image1", "image2", "image3"].enumerated() {
                guard case .images(let img)? = inputs[key] as? Value else { continue }
                vl.append(fitAreaFloat(img, pixels: 384 * 384, upscale: true))
                if inputs["vae"] != nil {
                    let r = fitArea(img, pixels: 1024 * 1024, snap: 8, upscale: true)
                    if let (z, _) = try flowEncode(r, vae: inputs["vae"]) { refs.append(z[0 ..< 1]) }
                }
                imagePrompt += "Picture \(i + 1): " + visionBlock
            }
            let text = tpl.replacingOccurrences(of: "{}", with: imagePrompt + (stringInput(inputs, "prompt") ?? ""))
            guard case .flowConditioning(var c, let f, _, _) = try groundedEncode(inputs["clip"] as? Value, text: text, images: vl) else { throw NodeError("Text encoding failed.") }
            // debug: swap in ComfyUI's conditioning / reference latent (EDITPLUS_OVERRIDE=file, EDITPLUS_SWAP=ctx|ref|both)
            if let path = ProcessInfo.processInfo.environment["EDITPLUS_OVERRIDE"], let o = try? loadArrays(url: URL(fileURLWithPath: path)) {
                let swap = ProcessInfo.processInfo.environment["EDITPLUS_SWAP"] ?? "both"
                if let d = ProcessInfo.processInfo.environment["EDITPLUS_DUMP"] { try? save(arrays: ["ctx": c.asType(.float32), "vl": vl[0]], url: URL(fileURLWithPath: d)) }
                if swap != "ref", let oc = o["ctx"] { log("  Debug: ComfyUI conditioning, difference \(meanRel(c, oc))"); c = oc }
                if swap != "ctx", let orf = o["ref"], !refs.isEmpty { log("  Debug: ComfyUI reference, difference \(meanRel(refs[0], orf))"); refs = [orf] }
            }
            return NodeResult(outputs: [.flowConditioning(c, family: f, refs: refs)])
        }))
    defs.append(NodeDef(
        name: "FluxKontextMultiReferenceLatentMethod", displayName: "Edit Model Reference Method", category: "advanced/conditioning/flux",
        pythonModule: "comfy_extras.nodes_flux",
        required: [("conditioning", ["CONDITIONING"]),
                   ("reference_latents_method", [["offset", "index", "uxo/uno", "index_timestep_zero", "index_timestep_zero_isolated", "index_timestep_zero_text_start"], ["default": "index", "advanced": true]])],
        outputs: ["CONDITIONING"], outputNames: ["CONDITIONING"],
        run: { inputs, _ in
            // FLUX.2 uses "index", Krea 2 "index_timestep_zero" internally; other methods are not offered yet
            NodeResult(outputs: [inputs["conditioning"] as? Value])
        }))

    // MARK: SDMLX Ostris Edit
    var ostrisTE = NodeDef(
        name: "SDMLXTextEncodeKrea2OstrisEdit", displayName: "🍏 SDMLX Krea 2 Ostris Edit — Text Encode", category: "SDMLX/Conditioning", pythonModule: module,
        description: "Ostris reference encoding. ReID: one prepared portrait, 384² pixel budget, K/V cache enabled on the model patch.",
        required: [("clip", ["mlx_clip"]), ("prompt", ["STRING", ["multiline": true, "dynamicPrompts": true]])],
        outputs: ["mlx_conditioning"], outputNames: ["mlx_conditioning"],
        run: { inputs, _ in
            let prompt = stringInput(inputs, "prompt") ?? ""
            let images = ["image1", "image2", "image3"].compactMap { k -> SDXLImages? in
                if case .images(let i)? = inputs[k] as? Value { return i } else { return nil }
            }
            if images.isEmpty {
                guard let te = flowClipInput(inputs, "clip") else { throw NodeError("Missing clip") }
                return NodeResult(outputs: [try flowEncode(te, prompt)])
            }
            let blocks = images.indices.map { "Picture \($0 + 1): " + visionBlock }.joined()
            let text = (blocks + prompt).hasPrefix("<|im_start|>") ? blocks + prompt : krea2Prefix + blocks + prompt + krea2Suffix
            guard case .flowConditioning(let c, let f, _, _) = try groundedEncode(inputs["clip"] as? Value, text: text,
                                                                                  images: images.map { fitAreaFloat($0, pixels: 384 * 384) })
            else { throw NodeError("Text encoding failed.") }
            var refs: [MLXArray] = []
            if inputs["vae"] != nil {
                for img in images { if let (z, _) = try flowEncode(fitArea(img, pixels: 1024 * 1024, snap: 16), vae: inputs["vae"]) { refs.append(z[0 ..< 1]) } }
            }
            return NodeResult(outputs: [.flowConditioning(c, family: f, refs: refs)])
        })
    ostrisTE.optional = [("vae", ["mlx_vae"]), ("image1", ["IMAGE"]), ("image2", ["IMAGE"]), ("image3", ["IMAGE"])]
    defs.append(ostrisTE)
    // ostris/ComfyUI-Krea2-Ostris-Edit names (Krea 2 Inpaint Edit workflows): same nodes with ComfyUI types
    var ostrisTEAlias = ostrisTE
    ostrisTEAlias.name = "TextEncodeKrea2OstrisEdit"; ostrisTEAlias.displayName = "Text Encode Krea2 Ostris Edit"
    ostrisTEAlias.category = "conditioning/krea2"; ostrisTEAlias.pythonModule = "custom_nodes.ComfyUI-Krea2-Ostris-Edit"
    defs.append(ostrisTEAlias)

    defs.append(NodeDef(
        name: "SDMLXKrea2OstrisEditModelPatch", displayName: "🍏 SDMLX Krea 2 Ostris Edit — Model Patch", category: "SDMLX/Conditioning", pythonModule: module,
        description: "Ostris clean-reference path. ReID requires kv_cache ON (isolated references at t=0). Load the adapter with SDMLX LoRA Loader.",
        required: [("model", ["sdmlx_model"]), ("kv_cache", ["BOOLEAN", ["default": false]])],
        outputs: ["sdmlx_model"], outputNames: ["sdmlx_model"],
        run: { inputs, _ in
            guard var ref = flowInput(inputs, "model"), ref.model.family == "krea2" else { throw NodeError("Krea reference patches require a Krea 2 model") }
            ref.krea2Plan = Krea2Plan(mode: asBool(inputs["kv_cache"]) == true ? .ostrisCached : .ostrisJoint)
            return NodeResult(outputs: [.flow(ref)])
        }))

    var ostrisPatchAlias = defs.last!
    ostrisPatchAlias.name = "Krea2OstrisEditModelPatch"; ostrisPatchAlias.displayName = "Krea2 Ostris Edit Model Patch"
    ostrisPatchAlias.category = "model_patches/krea2"; ostrisPatchAlias.pythonModule = "custom_nodes.ComfyUI-Krea2-Ostris-Edit"
    defs.append(ostrisPatchAlias)

    defs += krea2AnyPaintNodes()

    // MARK: SDMLX Identity Edit
    var grounded = NodeDef(
        name: "SDMLXKrea2EditGroundedEncode", displayName: "🍏 SDMLX Krea 2 Identity Edit — Grounded Encode", category: "SDMLX/Conditioning", pythonModule: module,
        description: "Identity Edit image-grounded instruction; pair with the Identity Edit source patch, not Ostris/ReID.",
        required: [("clip", ["mlx_clip"]), ("prompt", ["STRING", ["multiline": true, "default": ""]])],
        outputs: ["mlx_conditioning"], outputNames: ["mlx_conditioning"],
        run: { inputs, _ in
            let prompt = stringInput(inputs, "prompt") ?? ""
            let px = asInt(inputs["grounding_px"]) ?? 768
            let images = ["image", "image_b"].compactMap { k -> MLXArray? in
                guard case .images(let i)? = inputs[k] as? Value else { return nil }
                let m = max(i.width, i.height)
                if px > 0, m > px { let s = Double(px) / Double(m); return areaFloat(i, width: Int((Double(i.width) * s).rounded()), height: Int((Double(i.height) * s).rounded())) }
                return rgbFloat(i)
            }
            if images.isEmpty {
                guard let te = flowClipInput(inputs, "clip") else { throw NodeError("Missing clip") }
                return NodeResult(outputs: [try flowEncode(te, prompt)])
            }
            let system = (stringInput(inputs, "system_prompt") ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let prefix = system.isEmpty ? krea2Prefix : "<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n"
            let body = prompt.hasPrefix("<|im_start|>") ? prompt : String(repeating: visionBlock, count: images.count) + prompt
            let text = body.hasPrefix("<|im_start|>") ? body : prefix + body + krea2Suffix
            return NodeResult(outputs: [try groundedEncode(inputs["clip"] as? Value, text: text, images: images)])
        })
    grounded.optional = [("image", ["IMAGE"]), ("image_b", ["IMAGE"]),
                         ("grounding_px", ["INT", ["default": 768, "min": 0, "max": 4096, "step": 64]]),
                         ("system_prompt", ["STRING", ["multiline": true, "default": ""]])]
    defs.append(grounded)
    // lbouaraba/comfyui-krea2edit names: same encoder with ComfyUI types
    var groundedOriginal = grounded
    groundedOriginal.name = "Krea2EditGroundedEncode"; groundedOriginal.displayName = "Krea2 Edit (grounded encode)"
    groundedOriginal.category = "krea2edit"; groundedOriginal.pythonModule = krea2EditModule
    groundedOriginal.description = "Encodes the edit instruction grounded on the source image (training-matched semantic path)."
    defs.append(groundedOriginal)
    defs.append(krea2EditPatchNode())

    let selectLoRA = "Select Identity Edit LoRA", externalLoRA = "External loader (existing workflows)"
    let identityDefault = loras.first { ($0 as NSString).lastPathComponent == "krea2_identity_edit_v2.safetensors" } ?? selectLoRA
    let strength: [Any] = ["FLOAT", ["default": 1.0, "min": 0.0, "max": 1000.0, "step": 0.01, "round": 0.001]]
    var identity = NodeDef(
        name: "SDMLXKrea2EditModelPatch", displayName: "🍏 SDMLX Krea 2 Identity Edit — Source Patch", category: "SDMLX/Conditioning", pythonModule: module,
        description: "Select Identity Edit V2 or General Edit V2 here. Connect the same images to Grounded Encode for instruction context. Image 1 with a VAE overrides both latent references. Pass target_latent to the sampler.",
        required: [("model", ["sdmlx_model"])],
        outputs: ["sdmlx_model", "LATENT"], outputNames: ["sdmlx_model", "target_latent"],
        run: { inputs, _ in
            guard var ref = flowInput(inputs, "model"), ref.model.family == "krea2" else { throw NodeError("Krea reference patches require a Krea 2 SDMLX model") }
            var boost = asDouble(inputs["ref_boost"]) ?? 1
            let boostA = asDouble(inputs["ref_boost_a"]) ?? 1
            guard boost >= 0, boostA >= 0, boost.isFinite, boostA.isFinite else { throw NodeError("Reference boosts must be finite and non-negative") }
            let lora = stringInput(inputs, "lora_name") ?? identityDefault
            if lora == selectLoRA { throw NodeError("Select an Identity Edit LoRA in the Source Patch node.") }
            if lora != externalLoRA, !lora.isEmpty, let spec = try loraSpec(env, lora, asDouble(inputs["lora_strength"]) ?? 1),
               !ref.loras.contains(where: { $0.path == spec.path }) { ref.loras.append(spec) }
            var plan = Krea2Plan(mode: .identity)
            plan.fit = (stringInput(inputs, "fit_mode") ?? "fit") == "fit"
            let native = inputs["vae"] != nil && inputs["source_image"] != nil
            if native {
                plan.vae = inputs["vae"] as? Value
                for k in ["source_image", "source_image_b"] { if case .images(let i)? = inputs[k] as? Value { plan.images.append(i) } }
            } else {
                if inputs["source_image"] != nil || inputs["source_image_b"] != nil {
                    throw NodeError("Image references require Image 1 and a connected VAE. Otherwise use Latent Image 1/2 only.")
                }
                for k in ["source_latent", "source_latent_b"] {
                    if case .flowLatent(let l, _, _)? = inputs[k] as? Value { plan.latents.append(l) }
                }
                if plan.latents.isEmpty { throw NodeError("Identity Edit requires Image 1 + VAE or Latent Image 1.") }
            }
            let count = native ? plan.images.count : plan.latents.count
            if (asBool(inputs["boost_by_image"]) ?? false), count == 1 { boost = boostA }
            plan.boost = boost; plan.boostA = boostA
            plan.placement = try krea2Placement(inputs, "ref_position"); plan.placementA = try krea2Placement(inputs, "ref_position_a")
            if (asBool(inputs["boost_by_image"]) ?? false), count == 1 { plan.placement = plan.placementA }
            if case .mask(let m)? = inputs["ref_boost_mask"] as? Value { plan.mask = m }
            ref.krea2Plan = plan
            return NodeResult(outputs: [.flow(ref), inputs["target_latent"] as? Value])
        })
    identity.optional = [
        ("vae", ["mlx_vae"]),
        ("source_image", ["IMAGE", ["tooltip": "Recommended with VAE. Use a portrait here, or the scene when using two images. This path overrides both latent image inputs."]]),
        ("source_image_b", ["IMAGE", ["tooltip": "Optional second reference, typically the person. Connect Image 1 and VAE as well."]]),
        ("target_latent", ["LATENT", ["tooltip": "Output canvas or starting latent. Passed unchanged to target_latent output for the sampler; not a reference image."]]),
        ("source_latent", ["LATENT", ["tooltip": "Alternative for an already encoded reference. Disconnect both image inputs to use latents. A different aspect ratio is center-cropped."]]),
        ("source_latent_b", ["LATENT", ["tooltip": "Optional second encoded reference. Ignored when using Image 1 with VAE."]]),
        ("ref_boost_a", strength), ("ref_boost", strength),
        ("ref_boost_mask", ["MASK", ["tooltip": "Spatial boost mask for Image 2 with two references; with only one reference, masks Image 1 (author behavior)."]]),
        ("fit_mode", [["fit", "crop (legacy)"], ["default": "fit"]]),
        ("lora_name", [[selectLoRA, externalLoRA] + loras, ["default": identityDefault]]),
        ("boost_by_image", ["BOOLEAN", ["default": true]]),
        ("lora_strength", ["FLOAT", ["default": 1.0, "min": -4.0, "max": 4.0, "step": 0.05]]),
        // appended last: saved workflows keep their widget values
        ("ref_position_a", [krea2RefPositions, ["default": krea2RefPositions[0], "display_name": "img_1_position",
                                               "tooltip": "Identity / General Edit V2: where image 1 sits. aligned = on the output layout (as trained), beside = next to the canvas: the person can be restaged more freely."]]),
        ("ref_position", [krea2RefPositions, ["default": krea2RefPositions[0], "display_name": "img_2_position",
                                             "tooltip": "The same for image 2 (no effect with one image). Person into a scene: image 1 (scene) aligned, image 2 (person) beside."]]),
    ]
    identity.looseCombos = ["lora_name"]
    defs.append(identity)
    return defs
}

// MARK: - comfyui-krea2edit 2.0 (lbouaraba, Apache-2.0)

let krea2EditModule = "custom_nodes.comfyui-krea2edit"

/// Krea2EditModelPatch with the original's inputs, order and defaults; the LoRA comes from a LoRA loader in front of it.
func krea2EditPatchNode() -> NodeDef {
    let boost: [String: Any] = ["default": 1.0, "min": 0.0, "max": 1000.0, "step": 0.01, "round": 0.001]
    func dial(_ tip: String) -> [Any] { ["FLOAT", boost.merging(["tooltip": tip]) { $1 }] }
    var d = NodeDef(
        name: "Krea2EditModelPatch", displayName: "Krea2 Edit (source patch)", category: "krea2edit", pythonModule: krea2EditModule,
        description: "Krea 2 Identity Edit / General Edit: the source image runs along as clean reference tokens. Load the LoRA before this node.",
        required: [("model", ["MODEL"]), ("source_latent", ["LATENT"])],
        outputs: ["MODEL"], outputNames: ["MODEL"],
        run: { inputs, _ in
            guard var ref = flowInput(inputs, "model"), ref.model.family == "krea2" else { throw NodeError("Krea2 Edit requires a Krea 2 model.") }
            var plan = Krea2Plan(mode: .identity)
            plan.fit = (stringInput(inputs, "fit_mode") ?? "fit") == "fit"
            plan.boost = asDouble(inputs["ref_boost"]) ?? 1; plan.boostA = asDouble(inputs["ref_boost_a"]) ?? 1
            plan.placement = try krea2Placement(inputs, "ref_position"); plan.placementA = try krea2Placement(inputs, "ref_position_a")
            if case .mask(let m)? = inputs["ref_boost_mask"] as? Value { plan.mask = m }
            if inputs["vae"] != nil, case .images(let a)? = inputs["source_image"] as? Value {
                // pixel path; like the original, the latents are ignored then
                plan.vae = inputs["vae"] as? Value
                plan.images = [a]
                if case .images(let b)? = inputs["source_image_b"] as? Value { plan.images.append(b) }
            } else {
                for k in ["source_latent", "source_latent_b"] {
                    guard let v = inputs[k] as? Value else { continue }
                    guard case .flowLatent(let l, let family, _) = v, flowLatentSpace(family) == flowLatentSpace("krea2") else {
                        throw NodeError("\(k): incompatible Krea 2 latent. Use VAE Encode with the Qwen Image VAE.")
                    }
                    plan.latents.append(l)
                }
                if plan.fit { log("  Krea2 Edit: fit_mode \"fit\" requires vae and source_image. Center cropping latents.") }
            }
            ref.krea2Plan = plan
            return NodeResult(outputs: [.flow(ref)])
        })
    d.optional = [
        ("source_latent_b", ["LATENT", ["tooltip": "2nd reference: scene first, person second"]]),
        ("ref_boost", dial("How hard the model looks at the LAST reference (the person in two-image workflows, or the only image). 1 = off, >1 = closer to the reference, <1 = looser.")),
        ("ref_boost_a", dial("The same for the FIRST reference (the scene in two-image workflows); no effect with one image.")),
        ("fit_mode", [["fit", "crop (legacy)"], ["default": "fit", "tooltip": "Source and output with different aspect ratios (needs vae + source_image): fit = as trained since v1.2; crop = only for v1 / v1.1 LoRAs."]]),
        ("ref_boost_mask", ["MASK", ["tooltip": "Region of the last reference to boost, e.g. the face; empty = all of it"]]),
        ("vae", ["VAE", ["tooltip": "Recommended together with source_image: the source is fitted in pixels, not in latents."]]),
        ("source_image", ["IMAGE", ["tooltip": "Source as image (with vae); replaces source_latent"]]),
        ("source_image_b", ["IMAGE", ["tooltip": "2nd reference as image (with vae)"]]),
        ("target_latent", ["LATENT", ["tooltip": "Only for compatibility with ComfyUI workflows: here the source is always encoded before the first step."]]),
        ("ref_position", [krea2RefPositions, ["default": krea2RefPositions[0], "tooltip": "Where the LAST reference (the person, or the only image) sits. aligned = on the output layout (as trained), beside = next to the canvas: the person can be restaged more freely, bag of features = experimental."]]),
        ("ref_position_a", [krea2RefPositions, ["default": krea2RefPositions[0], "tooltip": "The same for the FIRST reference (the scene); no effect with one image. Person into a scene: scene aligned, person beside."]]),
    ]
    return d
}

// MARK: - Krea 2 AnyPaint (alexw5702-afk/krea2-anypaint, LoRA yijunwang2/krea2-anypaint)

/// Krea 2 AnyPaint: mask inpainting / outpainting with a clean 384-px reference of the whole canvas (VLM + reference
/// latent registered over the target), the known image as start latent and a token-aligned noise mask.
func krea2AnyPaintNodes() -> [NodeDef] {
    let module = "custom_nodes.krea2-anypaint"
    func padding(_ name: String) -> (String, [Any]) { (name, ["INT", ["default": 0, "min": 0, "max": 8192, "step": 16]]) }
    var prepare = NodeDef(
        name: "Krea2AnyPaintPrepare", displayName: "🍏 Krea 2 AnyPaint Prepare", category: "Krea2/AnyPaint", pythonModule: module,
        description: "Source IMAGE and a MASK (Mask Editor, SAM …): white is painted, black is kept. Padding only for outpainting.",
        required: [("source", ["IMAGE"]), padding("left"), padding("top"), padding("right"), padding("bottom"),
                   ("reference_max_edge", ["INT", ["default": 384, "min": 128, "max": 768, "step": 16]]),
                   ("boundary_redraw_px", ["INT", ["default": 32, "min": 0, "max": 256, "step": 1]])],
        outputs: ["IMAGE", "IMAGE", "MASK", "MASK", "INT", "INT"],
        outputNames: ["semantic_reference", "known_image", "generated_mask", "keep_mask", "canvas_width", "canvas_height"],
        run: { inputs, _ in
            // canvas, known image, generated area and reference like MOSS; the redraw band grows around everything generated
            let c = try anyPaintCanvas(
                try imageInput(inputs, "source"), mask: maskInput(inputs, "generated_mask"),
                left: asInt(inputs["left"]) ?? 0, top: asInt(inputs["top"]) ?? 0, right: asInt(inputs["right"]) ?? 0,
                bottom: asInt(inputs["bottom"]) ?? 0, referenceEdge: asInt(inputs["reference_max_edge"]) ?? 384, seam: 0)
            let keep = 1 - dilateMask(c.generated, radius: max(0, asInt(inputs["boundary_redraw_px"]) ?? 32))
            return NodeResult(outputs: [.images(c.reference), .images(c.known), .mask(c.generated), .mask(keep),
                                        .int(c.known.width), .int(c.known.height)])
        })
    prepare.optional = [("generated_mask", ["MASK"])]
    return [
        prepare,
        NodeDef(
            name: "Krea2AnyPaintEncode", displayName: "🍏 Krea 2 AnyPaint Encode", category: "Krea2/AnyPaint", pythonModule: module,
            description: "Describe the whole finished picture, not only the change.",
            required: [("clip", ["mlx_clip"]), ("prompt", ["STRING", ["multiline": true, "dynamicPrompts": true]]), ("vae", ["mlx_vae"]),
                       ("semantic_reference", ["IMAGE"]), ("known_image", ["IMAGE"]), ("keep_mask", ["MASK"]),
                       ("vlm_reference", ["BOOLEAN", ["default": true]])],
            outputs: ["mlx_conditioning", "LATENT"], outputNames: ["positive", "latent"],
            run: { inputs, _ in
                guard let te = flowClipInput(inputs, "clip"), te.family == "krea2" else { throw NodeError("AnyPaint requires the Krea 2 text encoder (CLIPLoader type krea2).") }
                guard let keep = maskInput(inputs, "keep_mask") else { throw NodeError("Missing keep_mask") }
                var reference = try imageInput(inputs, "semantic_reference")
                let rw = max(16, (reference.width + 15) / 16 * 16), rh = max(16, (reference.height + 15) / 16 * 16)
                if (rw, rh) != (reference.width, reference.height) { reference = reference.resized(width: rw, height: rh) }
                func encode(_ image: SDXLImages) throws -> MLXArray {
                    guard let (z, family) = try flowEncode(image, vae: inputs["vae"]), flowLatentSpace(family) == flowLatentSpace("krea2") else {
                        throw NodeError("AnyPaint requires the Krea 2 VAE (Qwen Image VAE).")
                    }
                    return z
                }
                let refLatent = try encode(SDXLImages(pixels: reference.pixels[0 ..< 1])), known = try encode(try imageInput(inputs, "known_image"))
                eval(refLatent, known)
                let prompt = stringInput(inputs, "prompt") ?? ""
                var cond: MLXArray, family: String
                if asBool(inputs["vlm_reference"]) ?? true {
                    let text = krea2Prefix + "Picture 1: " + visionBlock + prompt + krea2Suffix
                    guard case .flowConditioning(let c, let f, _, _) = try groundedEncode(inputs["clip"] as? Value, text: text,
                                                                                          images: [fitAreaFloat(reference, pixels: 384 * 384)])
                    else { throw NodeError("Text encoding failed.") }
                    cond = c; family = f
                } else {
                    guard case .flowConditioning(let c, let f, _, _) = try flowEncode(te, prompt) else { throw NodeError("Text encoding failed.") }
                    cond = c; family = f
                }
                // 1 = paint; a 2×2 latent token stays only when all of it is kept
                let lh = known.dim(2), lw = known.dim(3)
                let tokens = anyPaintNoiseMask(keep, height: lh / 2, width: lw / 2)
                let b = tokens.dim(0)
                let noiseMask = broadcast(tokens.reshaped(b, lh / 2, 1, lw / 2, 1), to: [b, lh / 2, 2, lw / 2, 2]).reshaped(b, lh, lw)
                return NodeResult(outputs: [.flowConditioning(cond, family: family, refs: [refLatent]),
                                            .flowLatent(known, family: "krea2", mask: noiseMask)])
            }),
        NodeDef(
            name: "Krea2AnyPaintModelPatch", displayName: "🍏 Krea 2 AnyPaint Model Patch", category: "Krea2/AnyPaint", pythonModule: module,
            description: "After the AnyPaint LoRA, before the KSampler. kv_cache: the reference runs once at t = 0.",
            required: [("model", ["sdmlx_model"]), ("kv_cache", ["BOOLEAN", ["default": true]])],
            outputs: ["sdmlx_model"], outputNames: ["MODEL"],
            run: { inputs, _ in
                guard var ref = flowInput(inputs, "model"), ref.model.family == "krea2" else { throw NodeError("AnyPaint requires a Krea 2 model.") }
                ref.krea2Plan = Krea2Plan(mode: (asBool(inputs["kv_cache"]) ?? true) ? .anyPaintCached : .anyPaintJoint)
                return NodeResult(outputs: [.flow(ref)])
            }),
    ]
}

/// Square max filter (torch max_pool2d, kernel 2r+1, zero padding) of masks [B, H, W].
func dilateMask(_ m: MLXArray, radius r: Int) -> MLXArray {
    if r == 0 { return m }
    func along(_ a: MLXArray, axis: Int) -> MLXArray {
        let n = a.dim(axis)
        var widths = [IntOrPair](repeating: 0, count: 3); widths[axis] = .init((r, r))
        let p = padded(a, widths: widths)
        var out = a
        for d in 0 ... 2 * r { out = maximum(out, p[axis == 1 ? [0..., d ..< d + n] : [0..., 0..., d ..< d + n]]) }
        return out
    }
    return along(along(m.asType(.float32), axis: 1), axis: 2)
}
