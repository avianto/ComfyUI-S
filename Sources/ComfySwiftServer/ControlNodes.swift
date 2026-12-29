// ControlNet beyond SDXL: Fun ControlNets for Z-Image and Qwen Image 2.1 (models/model_patches), Krea 2 control LoRAs,
// MOSS edit LoRAs and the MOSS color/depth control adapter.

import Foundation
import MLX
import SDXLEngine

extension Environment {
    var modelPatchesDir: URL { modelsRoot.appending(path: "model_patches") }
    func modelPatchFiles() -> [String] { files(below: modelPatchesDir, extensions: ["safetensors"]) }

    func loadModelPatch(_ name: String) throws -> FlowControlNet {
        guard let url = modelURL(modelPatchesDir, name), FileManager.default.fileExists(atPath: url.path) else {
            throw NodeError("Model patch not found: \(name) (models/model_patches)")
        }
        if let i = modelPatches.firstIndex(where: { $0.url == url }) {
            modelPatches.append(modelPatches.remove(at: i))
            return modelPatches.last!
        }
        modelPatches = modelPatches.suffix(1)
        let t0 = Date()
        do {
            let n = try FlowControlFile.load(url)
            modelPatches.append(n)
            log(String(format: "  Loaded ControlNet: %@ (%@), %.2f s", url.lastPathComponent, n.family, Date().timeIntervalSince(t0)))
            return n
        } catch let e as SDXLError { throw NodeError(e.localizedDescription) }
    }
}

/// [-1, 1] NHWC -> latents with the connected VAE, which must belong to `family`
private func pixelEncoder(_ vae: Any?, family: String) throws -> (MLXArray) throws -> MLXArray {
    switch vae as? Value {
    case .flowVAE(let v)? where flowLatentSpace(v.family) == flowLatentSpace(family): return { try v.encodePixels($0) }
    case .flow(let ref)? where flowLatentSpace(ref.model.family) == flowLatentSpace(family): return { try ref.model.encodePixels($0) }
    case nil: throw NodeError("Connect the vae input.")
    default: throw NodeError("The VAE is incompatible with this ControlNet.")
    }
}

/// comfy.utils.resize_to_batch_size: which picture of `count` belongs to picture `i` of `batch`
private func spread(_ x: MLXArray, to batch: Int) -> MLXArray {
    let n = x.dim(0)
    if n == batch { return x }
    if batch <= 1 { return x[0 ..< 1] }
    let idx = (0 ..< batch).map { i -> Int32 in
        batch < n ? Int32(min(Int((Double(i) * Double(n - 1) / Double(batch - 1)).rounded(.toNearestOrEven)), n - 1))
            : Int32(min(Int((Double(i) + 0.5) * Double(n) / Double(batch)), n - 1))
    }
    return x.take(MLXArray(idx), axis: 0)
}

/// "Apply Fun ControlNet"
func applyFunControl(_ inputs: [String: Any]) throws -> NodeResult {
    guard var ref = flowInput(inputs, "model") else { throw NodeError("Apply Fun ControlNet requires a Z-Image or Qwen Image 2.1 model.") }
    guard case .modelPatch(let net)? = inputs["model_patch"] as? Value else { throw NodeError("Connect the model_patch input.") }
    guard ref.model.family == net.family else {
        throw NodeError("\(net.url.lastPathComponent) is incompatible with \(ref.model.displayName).")
    }
    func image(_ k: String) throws -> SDXLImages? { inputs[k] is Value ? try imageInput(inputs, k) : nil }
    let strength = asDouble(inputs["strength"]) ?? 1
    let control = try image("image"), inpaint = try image("inpaint_image"), mask = maskInput(inputs, "mask")
    if strength == 0 || (control == nil && inpaint == nil && mask == nil) { return NodeResult(outputs: [.flow(ref)]) }
    ref.guidance.controls.append(FlowControl(
        net: net, image: control, inpaint: inpaint, mask: mask, strength: strength, start: asDouble(inputs["start_percent"]) ?? 0,
        end: asDouble(inputs["end_percent"]) ?? 1, encoder: try pixelEncoder(inputs["vae"], family: net.family)))
    return NodeResult(outputs: [.flow(ref)])
}

// MARK: - MOSS

private func mossConditioning(_ inputs: [String: Any], _ key: String) throws -> (MLXArray, [MLXArray], FlowPromptInfo) {
    guard case .flowConditioning(let c, let f, let refs, let info)? = inputs[key] as? Value, f == "moss-image" else {
        throw NodeError("\(key) requires text encoded with the MOSS text encoder.")
    }
    return (c, refs, info ?? FlowPromptInfo())
}

/// "MOSS-Image Color/Depth Control"
func mossImageControl(_ inputs: [String: Any]) throws -> NodeResult {
    let positive = try mossConditioning(inputs, "positive"), negative = try mossConditioning(inputs, "negative")
    func latent(_ key: String) throws -> MLXArray? {
        guard inputs[key] is Value else { return nil }
        guard let (z, family) = try flowEncode(try imageInput(inputs, key), vae: inputs["vae"]), flowLatentSpace(family) == "flux2" else {
            throw NodeError("MOSS Control requires the MOSS VAE.")
        }
        return z.asType(.float32)
    }
    let maps = [try latent("color_map"), try latent("depth_map")], given = maps.compactMap { $0 }
    let start = asDouble(inputs["start_percent"]) ?? 0, end = asDouble(inputs["end_percent"]) ?? 1
    guard let first = given.first, start < end else { return NodeResult(outputs: [inputs["positive"] as? Value, inputs["negative"] as? Value]) }
    let batch = given.map { $0.dim(0) }.max()!
    let parts = maps.map { m -> MLXArray in
        guard var z = m else { return MLXArray.zeros([batch] + first.shape.dropFirst(), dtype: .float32) }
        if z.dim(2) != first.dim(2) || z.dim(3) != first.dim(3) {
            z = TorchResize.resize(z.transposed(0, 2, 3, 1), width: first.dim(3), height: first.dim(2), .bilinear, center: true).transposed(0, 3, 1, 2)
        }
        return spread(z, to: batch)
    }
    let latents = concatenated(parts, axis: 1) * Float(asDouble(inputs["strength"]) ?? 1)
    eval(latents)
    let outs = [positive, negative].map { c, refs, info -> Value? in
        var info = info
        var m = info.moss ?? MossConditioning()
        m.controls.append(.init(latents: latents, start: start, end: end))
        info.moss = m
        return .flowConditioning(c, family: "moss-image", refs: refs, info: info)
    }
    return NodeResult(outputs: outs)
}

/// "Text Encode MOSS-Image Edit"
func mossImageEdit(_ inputs: [String: Any]) throws -> NodeResult {
    guard let te = flowClipInput(inputs, "clip"), te.family == "moss-image" else { throw NodeError("Connect the MOSS text encoder to clip.") }
    let layouts: [String: (MossConditioning.References, Bool)] = ["ai-toolkit": (.isolated, true), "ai-toolkit (kv_cache off)": (.joint, true),
                                                                  "Moss-Image-Edit": (.isolatedAtTextStart, false)]
    let format = stringInput(inputs, "edit_format") ?? "ai-toolkit"
    guard let (method, vision) = layouts[format] else { throw NodeError("Unknown edit_format: \(format)") }
    let images = try inputs.keys.filter { $0.hasPrefix("images.") && inputs[$0] is Value }
        .sorted { (Int($0.split(separator: "_").last ?? "") ?? 0) < (Int($1.split(separator: "_").last ?? "") ?? 0) }
        .map { try imageInput(inputs, $0) }
    let hasVAE = inputs["vae"] is Value, strength = asDouble(inputs["image_strength"]) ?? 1
    var prompt = stringInput(inputs, "prompt") ?? ""
    var moss = MossConditioning()
    let context: MLXArray
    if vision || !hasVAE, strength > 0, !images.isEmpty {
        // the text encoder sees every reference with at most 384 × 384 pixels
        let seen = images.map { img -> MLXArray in
            let s = min(1, (384.0 * 384 / Double(img.width * img.height)).squareRoot())
            return areaFloat(img, width: Int((Double(img.width) * s).rounded(.toNearestOrEven)), height: Int((Double(img.height) * s).rounded(.toNearestOrEven)))
        }
        prompt = images.indices.map { "Picture \($0 + 1): " + visionBlock }.joined() + prompt
        let t0 = Date(), text: MossGroundedText
        do {
            if let m = te as? MossModel { text = try m.encodeGrounded(prompt, images: seen) }
            else if let s = te as? StandaloneTextEncoder, let f = s.mossGrounded { text = try f(prompt, seen) }
            else { throw NodeError("This text encoder cannot process images.") }
        } catch let e as SDXLError { throw NodeError(e.localizedDescription) }
        context = text.hidden
        log(String(format: "  Text with %d image(s) (moss-image): %d tokens, %.2f s", images.count, context.dim(1), Date().timeIntervalSince(t0)))
        if strength != 1 {
            var bias = [Float](repeating: 0, count: context.dim(1))
            for r in text.images { for i in r { bias[i] = Float(log(strength)) } }
            moss.textBias = bias
        }
    } else {
        guard case .flowConditioning(let c, _, _, _) = try flowEncode(te, prompt) else { throw NodeError("Text encoding failed.") }
        context = c
    }
    var refs: [MLXArray] = []
    if hasVAE {
        moss.references = method
        for img in images {
            guard let (z, family) = try flowEncode(img, vae: inputs["vae"]), flowLatentSpace(family) == "flux2" else { throw NodeError("Connect the MOSS VAE to vae.") }
            refs.append(z)
        }
        eval(refs)
    }
    return NodeResult(outputs: [.flowConditioning(context, family: "moss-image", refs: refs, info: FlowPromptInfo(moss: moss))])
}

// MARK: - Krea 2 control LoRAs

struct Krea2ControlSetup {
    var lora: URL
    var latents: MLXArray?
}

func krea2ControlNodes(env: Environment, loras: [String]) -> [NodeDef] {
    let module = "custom_nodes.ComfyUI-Krea2-Control", category = "Krea2/control"
    var encode = NodeDef(
        name: "Krea2ControlImageEncode", displayName: "Krea2 Control Image Encode", category: category, pythonModule: module,
        description: "Control image (depth map, silhouette …) -> latent for Krea2 Control Apply.",
        required: [("control_image", ["IMAGE"]), ("vae", ["VAE"]),
                   ("resize", [["match_latent_size", "keep_control_image_size"], ["default": "match_latent_size"]]),
                   ("upscale_method", [["lanczos", "bicubic", "bilinear", "area", "nearest-exact"], ["default": "lanczos"]]),
                   ("crop", [["center", "disabled"], ["default": "center"]]),
                   ("channel_mode", [["rgb", "grayscale"], ["default": "rgb"]]),
                   ("normalize", [["none", "per_image_minmax"], ["default": "none"]]),
                   ("invert", ["BOOLEAN", ["default": false]]),
                   ("batch_mode", [["independent_images", "video_frames"], ["default": "independent_images"]])],
        outputs: ["LATENT", "IMAGE"], outputNames: ["control_latent", "encoded_control_image"],
        run: { inputs, _ in
            let image = try imageInput(inputs, "control_image")
            var x = imageFloat(image)[.ellipsis, ..<3]
            if stringInput(inputs, "resize") ?? "match_latent_size" == "match_latent_size", let latent = inputs["latent"] as? Value {
                let size: (w: Int, h: Int)
                switch latent {
                case .latent(let l): size = (l.width, l.height)
                case .flowLatent(let l, let family, _):
                    let f = flowLatentSpace(family) == "flux2" ? 16 : 8
                    size = (l.dim(3) * f, l.dim(2) * f)
                default: throw NodeError("Unsupported latent type.")
                }
                guard let method = TorchResize.Method(rawValue: stringInput(inputs, "upscale_method") ?? "lanczos") else { throw NodeError("Unknown upscale_method.") }
                x = clip(TorchResize.resize(x, width: size.w, height: size.h, method, center: stringInput(inputs, "crop") != "disabled"), min: 0, max: 1)
            }
            if stringInput(inputs, "channel_mode") == "grayscale" {
                x = repeated((x * MLXArray([0.299, 0.587, 0.114] as [Float])).sum(axis: -1, keepDims: true), count: 3, axis: -1)
            }
            if stringInput(inputs, "normalize") == "per_image_minmax" {
                let lo = x.min(axes: [1, 2, 3], keepDims: true), hi = x.max(axes: [1, 2, 3], keepDims: true)
                x = (x - lo) / maximum(hi - lo, Float(1e-6))
            }
            if asBool(inputs["invert"]) == true { x = 1 - x }
            x = clip(x, min: 0, max: 1)
            let encoder: (MLXArray) throws -> MLXArray
            do { encoder = try pixelEncoder(inputs["vae"], family: "krea2") } catch { throw NodeError("Krea 2 Control requires the Qwen Image VAE, just like Krea 2.") }
            // centre-cropped to the VAE grid like ComfyUI
            let w = x.dim(2) / 16 * 16, h = x.dim(1) / 16 * 16
            guard w > 0, h > 0 else { throw NodeError("The control image is too small.") }
            let x0 = (x.dim(2) - w) / 2, y0 = (x.dim(1) - h) / 2
            let px = x[0..., y0 ..< y0 + h, x0 ..< x0 + w] * 2 - 1
            var out: [MLXArray] = []
            for b in 0 ..< px.dim(0) {
                let z = try encoder(px[b ..< b + 1])
                eval(z)
                out.append(z)
            }
            return NodeResult(outputs: [.flowLatent(concatenated(out, axis: 0), family: "krea2"), .images(imagesFrom(x))])
        })
    encode.optional = [("latent", ["LATENT", ["tooltip": "The latent of the KSampler: the control image takes its size."]])]
    return [
        NodeDef(
            name: "Krea2ControlLoRALoader", displayName: "Krea2 Control LoRA Loader", category: category, pythonModule: module,
            description: "Loads a Krea 2 control LoRA (depth, silhouette …). Needs Krea2 Control Apply behind it.",
            required: [("model", ["MODEL"]), ("lora_name", [loras]),
                       ("strength", ["FLOAT", ["default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01]])],
            outputs: ["MODEL"], outputNames: ["MODEL"], looseCombos: ["lora_name"],
            run: { inputs, ctx in
                guard var ref = flowInput(inputs, "model"), ref.model is Krea2Model else { throw NodeError("Krea2 Control LoRA Loader requires a Krea 2 model.") }
                if let spec = try loraSpec(ctx.env, stringInput(inputs, "lora_name") ?? "", asDouble(inputs["strength"]) ?? 1) {
                    let url = URL(fileURLWithPath: spec.path)
                    guard Krea2ControlInput.isControlLoRA(url) else {
                        throw NodeError("Use the regular LoRA loader for \(url.lastPathComponent). Krea 2 Control LoRAs have a different format.")
                    }
                    ref.loras.append(spec)
                    ref.krea2Control = Krea2ControlSetup(lora: url, latents: nil)
                }
                return NodeResult(outputs: [.flow(ref)])
            }),
        NodeDef(
            name: "Krea2ControlApply", displayName: "Krea2 Control Apply", category: category, pythonModule: module,
            required: [("model", ["MODEL"]), ("control_latent", ["LATENT"])],
            outputs: ["MODEL"], outputNames: ["MODEL"],
            run: { inputs, _ in
                guard var ref = flowInput(inputs, "model"), ref.model is Krea2Model else { throw NodeError("Krea2 Control Apply requires a Krea 2 model.") }
                guard case .flowLatent(let z, let family, _)? = inputs["control_latent"] as? Value, flowLatentSpace(family) == flowLatentSpace("krea2") else {
                    throw NodeError("Connect Krea2 Control Image Encode to control_latent.")
                }
                // loader with strength 0: nothing to control
                ref.krea2Control?.latents = z
                return NodeResult(outputs: [.flow(ref)])
            }),
        encode,
    ]
}
