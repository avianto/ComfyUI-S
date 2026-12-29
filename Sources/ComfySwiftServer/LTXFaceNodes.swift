// SDMLX LTX-2.3 FaceID: the compact model node (SDMLXLTX2FaceID) and the conditioning node with optional ArcFace
// (SDMLXLTX2FaceIDConditioning), same inputs and rules as the SDMLX Suite. The sampler reads `LTXFace` from the model
// or the latent plan.

import Foundation
import MLX
import SDXLEngine

/// One identity portrait (plus an optional second view of the same person) and the optional ArcFace projector
struct LTXFace {
    var references: [MLXArray]  // uint8 [H, W, 3]
    var projector: URL?
    var idStrength: Float = 1
    var autoAdjust = true
}

/// Best_FaceID_v1.0_LoRA (portrait): recognised by its exact size, like the Suite's header screening
let faceIDLoRASize: UInt64 = 2_466_643_384

func isFaceIDLoRA(_ path: String) -> Bool {
    ((try? FileManager.default.attributesOfItem(atPath: path)[.size] as? NSNumber)?.uint64Value) == faceIDLoRASize
}

extension Environment {
    func faceIDLoRAs(_ loras: [String]) -> [String] {
        loras.filter { n in modelURL(lorasDir, n).map { isFaceIDLoRA($0.path) } ?? false }
    }
}

func ltxFaceNodes(env: Environment, loras: [String]) -> [NodeDef] {
    let module = "custom_nodes.sdmlx"
    var defs: [NodeDef] = []
    func image(_ inputs: [String: Any], _ k: String) throws -> MLXArray? {
        guard case .images(let i)? = inputs[k] as? Value else { return nil }
        guard i.count == 1 else { throw NodeError("FaceID requires a single RGB portrait. Received a batch (\(k)).") }
        return i.pixels[0]
    }

    let faceLoRAs = env.faceIDLoRAs(loras)
    defs.append(NodeDef(
        name: "SDMLXLTX2FaceID", displayName: "🍏 SDMLX LTX FaceID", category: "SDMLX/Conditioning", pythonModule: module,
        description: "Portrait FaceID: loads its LoRA and attaches one identity reference to MODEL. Optional reference_image_2 adds a second view of the same person, not another identity. reference_out passes the original first input image through unchanged, including when disabled. No ArcFace. Do not load FaceID again in a LoRA Loader or Reference node. Uses the LTX2.3 Dev + Distill shared sampler, native or baked Distilled, with optional I2V through LTX-2 Conditioning.image. Strength 0/disabled is passthrough.",
        required: [
            ("sdmlx_model", ["sdmlx_model"]),
            ("reference_image", ["IMAGE", ["tooltip": "Identity portrait, not the optional I2V start frame. Connect a start image to LTX-2 Conditioning.image."]]),
            ("faceid_lora", [faceLoRAs.isEmpty ? ["Install Best_FaceID_v1.0_LoRA.safetensors"] : faceLoRAs]),
            ("strength", ["FLOAT", ["default": 1.0, "min": -4.0, "max": 4.0, "step": 0.05]]),
            ("enabled", ["BOOLEAN", ["default": true]]),
        ],
        optional: [("reference_image_2", ["IMAGE", ["tooltip": "Optional second view of the SAME person. Use a similarly framed portrait. Experimental; no automatic face alignment."]])],
        outputs: ["sdmlx_model", "IMAGE"], outputNames: ["sdmlx_model", "reference_out"],
        looseCombos: ["faceid_lora"],
        run: { inputs, _ in
            let ref = inputs["reference_image"] as? Value
            let strength = asDouble(inputs["strength"]) ?? 1
            guard asBool(inputs["enabled"]) ?? true, strength != 0 else { return NodeResult(outputs: [inputs["sdmlx_model"] as? Value, ref]) }
            guard case .ltxModel(let m, let l, let face)? = inputs["sdmlx_model"] as? Value, !m.is25 else {
                throw NodeError("Compact FaceID requires LTX-2.3 (Dev + Distill or Distilled).")
            }
            guard face == nil, !l.contains(where: { isFaceIDLoRA($0.path) }) else {
                throw NodeError("FaceID is already attached. Use either the compact FaceID node or LoRA Loader with FaceID Conditioning.")
            }
            guard let r1 = try image(inputs, "reference_image") else { throw NodeError("Missing reference_image.") }
            let name = stringInput(inputs, "faceid_lora") ?? ""
            guard let spec = try loraSpec(env, name, strength), isFaceIDLoRA(spec.path) else {
                throw NodeError("Select the installed Best_FaceID_v1.0_LoRA.safetensors file.")
            }
            let refs = [r1] + ((try image(inputs, "reference_image_2")).map { [$0] } ?? [])
            return NodeResult(outputs: [.ltxModel(m, loras: l + [spec], face: LTXFace(references: refs)), ref])
        }))

    defs.append(NodeDef(
        name: "SDMLXLTX2FaceIDConditioning", displayName: "🍏 SDMLX LTX FaceID Conditioning", category: "SDMLX/Conditioning", pythonModule: module,
        description: "LTX2.3 Portrait FaceID conditioning, with optional I2V and ArcFace. Load Best_FaceID_v1.0_LoRA with the SDMLX LoRA Loader; Dev also needs an explicit compatible Distill LoRA. Native/baked Distilled needs no additional DMD. Sampler owns resolution, steps and curves. Optional start image comes through LTX-2 Conditioning.image; identity reference stays separate. Use either this node or the compact LTX FaceID model node, not both.",
        required: [
            ("sdmlx_model", ["sdmlx_model"]),
            ("positive", ["mlx_conditioning"]),
            ("negative", ["mlx_conditioning"]),
            ("latent", ["mlx_latent"]),
            ("mlx_vae", ["mlx_vae"]),
            ("reference_image", ["IMAGE", ["tooltip": "Identity portrait. An optional, independent I2V start image belongs to LTX-2 Conditioning.image."]]),
        ],
        optional: [
            ("reference_image_2", ["IMAGE", ["tooltip": "Optional second view of the SAME person. Not a second identity or start frame. Experimental, no automatic alignment."]]),
            ("identity_projector", [["None"] + loras, ["default": "None", "tooltip": "Optional ArcFace Projector, not the FaceID LoRA. Uses the first portrait; None keeps ordinary FaceID."]]),
            ("id_strength", ["FLOAT", ["default": 1.0, "min": 0.0, "max": 50.0, "step": 0.5]]),
            ("arcface_mode", [["auto_adjust", "as_is", "disable"], ["default": "auto_adjust"]]),
        ],
        outputs: ["sdmlx_model", "mlx_conditioning", "mlx_conditioning", "mlx_latent", "IMAGE"],
        outputNames: ["sdmlx_model", "positive", "negative", "latent", "ref_preview"],
        looseCombos: ["identity_projector"],
        run: { inputs, _ in
            guard case .ltxModel(_, _, let face)? = inputs["sdmlx_model"] as? Value else { throw NodeError("Connect an LTX-2.3 package to sdmlx_model.") }
            guard face == nil else { throw NodeError("Use either LTX FaceID Conditioning with LoRA Loader or the compact LTX FaceID node.") }
            guard case .ltxPlan(var plan)? = inputs["latent"] as? Value else { throw NodeError("Connect SDMLX LTX-2 Conditioning to latent.") }
            guard plan.face == nil else { throw NodeError("This latent already has a FaceID reference.") }
            guard let r1 = try image(inputs, "reference_image") else { throw NodeError("Missing reference_image.") }
            var f = LTXFace(references: [r1] + ((try image(inputs, "reference_image_2")).map { [$0] } ?? []))
            let proj = stringInput(inputs, "identity_projector") ?? "None", mode = stringInput(inputs, "arcface_mode") ?? "auto_adjust"
            if proj != "None", !proj.isEmpty, mode != "disable" {
                guard let url = env.modelURL(env.lorasDir, proj) else { throw NodeError("ArcFace projector not found: \(proj)") }
                guard !isFaceIDLoRA(url.path) else { throw NodeError("Connect the ArcFace Projector to identity_projector. The FaceID LoRA belongs in the LoRA loader.") }
                let s = Float(asDouble(inputs["id_strength"]) ?? 1)
                guard s.isFinite, s >= 0, s <= 50 else { throw NodeError("id_strength must be between 0 and 50.") }
                f.projector = url; f.idStrength = s; f.autoAdjust = mode == "auto_adjust"
            }
            plan.face = f
            let preview = clip(((LTX2Model.portraitPixels(r1, width: plan.width, height: plan.height) + 1) * 127.5).round(), min: 0, max: 255)
                .asType(.uint8).expandedDimensions(axis: 0)
            return NodeResult(outputs: [inputs["sdmlx_model"] as? Value, inputs["positive"] as? Value, inputs["negative"] as? Value,
                                        .ltxPlan(plan), .images(SDXLImages(pixels: preview))])
        }))
    return defs
}

extension Environment {
    /// FaceID of a sampler run -> engine input (ArcFace tokens computed here; no face found = ordinary FaceID, as in the Suite)
    func ltxFaceID(_ face: LTXFace) throws -> LTX2FaceID {
        var r = LTX2FaceID(references: face.references)
        guard let proj = face.projector else { return r }
        guard let buffalo = ArcFace.buffaloFolder(modelRoots: [modelsRoot] + extraModelRoots) else {
            throw NodeError("ArcFace requires InsightFace buffalo_l in models/insightface/models/buffalo_l (det_10g.onnx, w600k_r50.onnx).")
        }
        let t0 = Date()
        let af = try ArcFace(buffalo: buffalo)
        guard let e = try af.faceEmbedding(face.references[0], autoAdjust: face.autoAdjust) else {
            log("  ArcFace found no face. Using the standard FaceID reference alone.")
            return r
        }
        let tokens = try ArcFace.project(projector: proj, embedding: e) * face.idStrength
        eval(tokens)
        guard !isNaN(tokens).any().item(Bool.self), !isInf(tokens).any().item(Bool.self) else { throw NodeError("ArcFace projector returned invalid values.") }
        log(String(format: "  ArcFace: %d Tokens, id_strength %.1f, %.1f s", tokens.dim(1), face.idStrength, Date().timeIntervalSince(t0)))
        r.arcface = tokens
        Memory.clearCache()
        return r
    }
}
