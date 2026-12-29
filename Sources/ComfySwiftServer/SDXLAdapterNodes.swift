// SDXL: SDMLX scheduler, ControlNet Union, IP-Adapter and FaceID nodes.

import Foundation
import CoreImage.CIFilterBuiltins
import MLX
import SDXLEngine

func scheduleInput(_ inputs: [String: Any], _ key: String) -> StrengthSchedule? {
    if case .schedule(let s)? = inputs[key] as? Value { return s }
    return nil
}

func addControl(_ control: SDXLControl, _ conditioning: Any?) throws -> Value {
    switch conditioning as? Value {
    case .conditioning(var c)?:
        c.controls.append(control)
        return .conditioning(c)
    case .flowConditioning?:
        throw NodeError("This ControlNet is for SDXL. Choose a ControlNet compatible with the connected model.")
    default: throw NodeError("Apply ControlNet: connect positive and negative.")
    }
}

extension Environment {
    var controlNetDir: URL { modelsRoot.appending(path: "controlnet") }
    var ipAdapterDir: URL { modelsRoot.appending(path: "ipadapter") }
    var clipVisionDir: URL { modelsRoot.appending(path: "clip_vision") }
    private static let weightFiles: Set<String> = ["safetensors", "bin", "pt", "pth"]

    private func isIPAdapterName(_ f: String) -> Bool {
        let n = (f as NSString).lastPathComponent.lowercased()
        return n.hasPrefix("ip-adapter") || n.hasPrefix("ip_adapter") || n.hasPrefix("ip_plus") || n.hasPrefix("ip_pony")
    }
    /// ControlNet files (no IP-Adapters, T2I-Adapters or preprocessor models, which often sit in the same folder)
    func controlNetFiles() -> [String] {
        files(below: controlNetDir, extensions: ["safetensors"]).filter { f in
            let l = f.lowercased()
            return !isIPAdapterName(f) && !l.contains("t2i-adapter") && !l.contains("t2i_adapter") && !l.hasPrefix("ckpts/")
        }
    }
    /// ipadapter folder, then IP-Adapters that lie in the ControlNet folder
    func ipAdapterFiles() -> [String] {
        let own = files(below: ipAdapterDir, extensions: Self.weightFiles)
        let names = Set(own.map { ($0 as NSString).lastPathComponent })
        return own + files(below: controlNetDir, extensions: Self.weightFiles).filter { isIPAdapterName($0) && !names.contains(($0 as NSString).lastPathComponent) }
    }
    func clipVisionFiles() -> [String] { files(below: clipVisionDir, extensions: Self.weightFiles) }

    // Inspect only tensor metadata. A renamed file can back a template without
    // loading several GB or retaining a second model in the editor.
    func isUnionProMax(_ url: URL) -> Bool {
        guard let h = try? BlockStream(url: url) else { return false }
        return h.shape("task_embedding") == [8, 320]
            && h.shape("control_add_embedding.linear_1.weight") == [1280, 2048]
            && h.shape("down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight")?.last == 2048
            && h.has("controlnet_mid_block.weight") && h.has("controlnet_cond_embedding.conv_in.weight")
    }

    func isViTH(_ url: URL) -> Bool {
        guard url.pathExtension.lowercased() == "safetensors", let h = try? BlockStream(url: url) else { return false }
        return h.shape("vision_model.embeddings.patch_embedding.weight") == [1280, 3, 14, 14]
            && h.shape("vision_model.encoder.layers.31.self_attn.k_proj.weight") == [1280, 1280]
            && h.shape("visual_projection.weight") == [1024, 1280]
    }

    func isFaceIDPlusV2(_ url: URL) -> Bool {
        if url.pathExtension.lowercased() == "safetensors" {
            guard let h = try? BlockStream(url: url) else { return false }
            return h.shape("ip_adapter.139.to_k_ip.weight")?.last == 2048
                && h.has("ip_adapter.0.to_q_lora.down.weight") && h.has("image_proj.proj.0.weight")
                && h.has("image_proj.perceiver_resampler.proj_in.weight")
        }
        // h94's PyTorch archive starts with an uncompressed tensor index.
        // Match the SDXL layer range and both FaceID and Plus projections.
        guard let file = try? FileHandle(forReadingFrom: url) else { return false }
        defer { try? file.close() }
        guard let index = try? file.read(upToCount: 256 * 1024), index.starts(with: [80, 75, 3, 4]) else { return false }
        return ["data.pkl", "perceiver_resampler.proj_in.weight", "proj.0.weight",
                "0.to_q_lora.down.weight", "139.to_k_ip.weight"].allSatisfy { index.range(of: Data($0.utf8)) != nil }
    }

    /// The Suite's "Auto download …" entries: the app takes the local file.
    private static let autoNames: [String: String] = [
        "Auto download IP-Adapter Plus SDXL ViT-H": "ip-adapter-plus_sdxl_vit-h.safetensors",
        "Auto download IP-Adapter SDXL ViT-H": "ip-adapter_sdxl_vit-h.safetensors",
        "Auto download IP-Adapter Plus Face SDXL ViT-H": "ip-adapter-plus-face_sdxl_vit-h.safetensors",
        "Auto download FaceID SDXL": "ip-adapter-faceid_sdxl.bin",
        "Auto download FaceID PlusV2 SDXL": "ip-adapter-faceid-plusv2_sdxl.bin",
    ]
    private func localName(_ name: String, in list: [String]) -> String {
        let want = Self.autoNames[name] ?? name
        if case .found(let match) = ModelPath.match(want, in: list) { return match }
        return want
    }

    func loadControlNet(_ name: String) throws -> SDXLControlNet {
        var name = name
        if name.hasPrefix("Auto download") { name = controlNetFiles().first { $0.lowercased().contains("promax") } ?? name }
        guard let url = modelURL(controlNetDir, localName(name, in: controlNetFiles())) ?? modelURL(controlNetDir, name) else {
            throw NodeError("ControlNet not found: \(name)")
        }
        if let i = controlNets.firstIndex(where: { $0.url == url }) {
            controlNets.append(controlNets.remove(at: i))
            return controlNets.last!
        }
        controlNets = controlNets.suffix(1)
        let t0 = Date()
        do {
            let n = try SDXLControlNet(url: url)
            controlNets.append(n)
            log(String(format: "  Loaded ControlNet: %@ (%@), %.2f s", url.lastPathComponent, n.isUnion ? "Union, \(n.typeCount) types" : "standard", Date().timeIntervalSince(t0)))
            return n
        } catch let e as SDXLError { throw NodeError(e.localizedDescription) }
    }

    func loadIPAdapter(_ name: String) throws -> IPAdapter {
        let n = localName(name, in: ipAdapterFiles())
        guard let url = modelURL(ipAdapterDir, n) ?? modelURL(controlNetDir, n) else { throw NodeError("IP-Adapter not found: \(n)") }
        do { return try IPAdapter.cached(url) } catch let e as SDXLError { throw NodeError(e.localizedDescription) }
    }

    /// "auto" and the Suite's download entry: the local ViT-H
    func loadCLIPVision(_ name: String, dType: DType = .float16) throws -> CLIPVision {
        let list = clipVisionFiles()
        var n = localName(name, in: list)
        if name == "auto" || name.isEmpty || name.hasPrefix("Auto download") {
            let tokens = ["vit-h", "vit_h", "h-14", "laion2b-s32b-b79k"]
            guard let f = list.first(where: { f in tokens.contains { f.lowercased().contains($0) } && !f.lowercased().contains("bigg") }) else {
                throw NodeError("CLIP-ViT-H-14 not found in models/clip_vision.")
            }
            n = f
        }
        guard let url = modelURL(clipVisionDir, n) else { throw NodeError("CLIP Vision not found: \(n)") }
        if let c = clipVisions.first(where: { $0.url == url && $0.dType == dType }) { return c }
        do {
            let c = try CLIPVision(url: url, dType: dType)
            clipVisions = [c]
            return c
        } catch let e as SDXLError { throw NodeError(e.localizedDescription) }
    }

    func loadInsightFace() throws -> ArcFace {
        guard let b = ArcFace.buffaloFolder(modelRoots: [modelsRoot] + extraModelRoots) else {
            throw NodeError("FaceID requires InsightFace buffalo_l in models/insightface/models/buffalo_l (det_10g.onnx, w600k_r50.onnx).")
        }
        return try ArcFace(buffalo: b)
    }
}

/// Embedding [B, 512] and aligned crops for every picture; every picture must show a face.
private func faceData(_ face: ArcFace, _ images: SDXLImages, normed: Bool, size: Int) throws -> (MLXArray, SDXLImages) {
    var e: [Float] = [], crops: [MLXArray] = []
    for i in 0 ..< images.count {
        guard let r = try face.faceIDData(images.pixels[i], normed: normed, cropSize: size) else {
            throw NodeError("InsightFace could not detect a face in image \(i + 1). Use a larger, front-facing portrait.")
        }
        e += r.embedding
        crops.append(r.crop)
    }
    return (MLXArray(e, [images.count, 512]), SDXLImages(pixels: stacked(crops).asType(.uint8)))
}

func sdxlAdapterNodes(env: Environment) -> [NodeDef] {
    let module = "custom_nodes.sdmlx"
    var defs: [NodeDef] = []
    func fl(_ d: Double, _ lo: Double, _ hi: Double, _ step: Double) -> [Any] { ["FLOAT", ["default": d, "min": lo, "max": hi, "step": step]] }
    func images(_ inputs: [String: Any], _ k: String) throws -> SDXLImages {
        guard case .images(let i)? = inputs[k] as? Value else { throw NodeError("Connect input \(k).") }
        return i
    }
    func engine<R>(_ body: () throws -> R) throws -> R {
        do { return try body() } catch let e as SDXLError { throw NodeError(e.localizedDescription) }
    }
    func list(_ l: [String], _ empty: String) -> [String] { l.isEmpty ? [empty] : l }

    // MARK: Scheduler
    defs.append(NodeDef(
        name: "SDMLX_LoraSchedule", displayName: "🍏 SDMLX Scheduler", category: "SDMLX/Advanced", pythonModule: module,
        description: "Controls model LoRA strength over the sampling steps of each image. Also supports SDXL ControlNet and IP-Adapter. Replaces the fixed strength. LTX uses its own stage controls.",
        required: [
            ("mode", [StrengthSchedule.modes, ["default": "blend in"]]),
            ("minimum_strength", fl(0, -4, 4, 0.05)), ("maximum_strength", fl(1, -4, 4, 0.05)),
            ("curve", [StrengthSchedule.curves, ["default": "linear"]]),
            ("advanced", ["BOOLEAN", ["default": false]]),
            ("start_percent", fl(0, 0, 1, 0.001)), ("end_percent", fl(1, 0, 1, 0.001)),
        ],
        outputs: ["sdmlx_schedule"], outputNames: ["scheduler"],
        run: { inputs, _ in
            let advanced = asBool(inputs["advanced"]) ?? false
            let s = advanced ? asDouble(inputs["start_percent"]) ?? 0 : 0, e = advanced ? asDouble(inputs["end_percent"]) ?? 1 : 1
            guard e > s else { throw NodeError("Scheduler: end_percent must be greater than start_percent.") }
            return NodeResult(outputs: [.schedule(StrengthSchedule(
                mode: stringInput(inputs, "mode") ?? "blend in", curve: stringInput(inputs, "curve") ?? "linear",
                minimum: asDouble(inputs["minimum_strength"]) ?? 0, maximum: asDouble(inputs["maximum_strength"]) ?? 1, start: s, end: e))])
        }))

    // MARK: ControlNet
    defs.append(NodeDef(
        name: "SDMLX_Canny", displayName: "🍏 SDMLX Canny", category: "SDMLX/ControlNet", pythonModule: module,
        description: "Extract white edges on black from a photo for ControlNet (line to canny). Lower both thresholds for finer detail.",
        required: [("image", ["IMAGE"]), ("low_threshold", fl(0.10, 0, 1, 0.01)), ("high_threshold", fl(0.25, 0, 1, 0.01))],
        outputs: ["IMAGE"], outputNames: ["edges"],
        run: { inputs, _ in
            let source = try images(inputs, "image")
            let low = Float(asDouble(inputs["low_threshold"]) ?? 0.10)
            let high = Float(asDouble(inputs["high_threshold"]) ?? 0.25)
            guard low <= high else { throw NodeError("Canny: low_threshold must not exceed high_threshold.") }
            let w = source.width, h = source.height
            let context = CIContext(options: [.cacheIntermediates: false])
            let alpha = MLXArray.full([h, w, 1], values: MLXArray(UInt8(255)))
            var frames: [MLXArray] = []
            for i in 0 ..< source.count {
                let rgba = concatenated([source.pixels[i], alpha], axis: -1).asArray(UInt8.self)
                let input = CIImage(bitmapData: Data(rgba), bytesPerRow: w * 4, size: CGSize(width: w, height: h),
                                    format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB())
                let filter = CIFilter.cannyEdgeDetector()
                filter.inputImage = input
                filter.thresholdLow = low
                filter.thresholdHigh = high
                guard let edges = filter.outputImage else { throw NodeError("Canny edge extraction failed.") }
                var bytes = [UInt8](repeating: 0, count: h * w)
                context.render(edges, toBitmap: &bytes, rowBytes: w, bounds: input.extent,
                               format: .L8, colorSpace: CGColorSpaceCreateDeviceGray())
                let mono = MLXArray(bytes, [h, w, 1])
                frames.append(concatenated([mono, mono, mono], axis: -1))
            }
            return NodeResult(outputs: [.images(SDXLImages(pixels: stacked(frames)))])
        }))

    let promax = env.controlNetFiles().filter { name in
        name.lowercased().contains("promax") || env.modelURL(env.controlNetDir, name).map(env.isUnionProMax) == true
    }
    defs.append(NodeDef(
        name: "SDMLX_ControlNetUnionLoader", displayName: "🍏 SDMLX ControlNet Union ProMax Loader", category: "SDMLX/ControlNet", pythonModule: module,
        required: [("control_net_name", [list(promax, "Union ProMax not found in models/controlnet")])],
        outputs: ["mlx_controlnet"], outputNames: ["mlx_controlnet"], looseCombos: ["control_net_name"],
        run: { inputs, _ in NodeResult(outputs: [.controlNet(try env.loadControlNet(stringInput(inputs, "control_net_name") ?? ""), types: [])]) }))

    defs.append(NodeDef(
        name: "SDMLX_ApplyControlNet", displayName: "🍏 SDMLX Apply ControlNet", category: "SDMLX/ControlNet", pythonModule: module,
        required: [
            ("positive", ["mlx_conditioning"]), ("negative", ["mlx_conditioning"]), ("mlx_controlnet", ["mlx_controlnet"]), ("control_image", ["IMAGE"]),
            ("control_type", [SDXLControlNet.unionTypes, ["default": "line to canny"]]),
            ("strength", fl(1, 0, 5, 0.01)), ("start_percent", fl(0, 0, 1, 0.001)), ("end_percent", fl(1, 0, 1, 0.001)),
            ("resize_mode", [SDXLControl.Fit.allCases.map(\.rawValue), ["default": "crop center"]]),
        ],
        optional: [("controlnet_scheduler", ["sdmlx_schedule"])],
        outputs: ["mlx_conditioning", "mlx_conditioning"], outputNames: ["positive", "negative"],
        run: { inputs, _ in
            guard case .controlNet(let net, _)? = inputs["mlx_controlnet"] as? Value else { throw NodeError("Connect mlx_controlnet.") }
            let name = stringInput(inputs, "control_type") ?? "line to canny"
            guard let type = SDXLControlNet.unionTypes.firstIndex(of: name) else { throw NodeError("Unknown control_type: \(name)") }
            if net.isUnion && type >= net.typeCount { throw NodeError("\(net.url.lastPathComponent) does not support type \(name). Use Union ProMax.") }
            let control = SDXLControl(
                net: net, image: try images(inputs, "control_image"), types: net.isUnion ? [type] : [],
                timing: .init(strength: asDouble(inputs["strength"]) ?? 1, start: asDouble(inputs["start_percent"]) ?? 0,
                              end: asDouble(inputs["end_percent"]) ?? 1, schedule: scheduleInput(inputs, "controlnet_scheduler")),
                fit: SDXLControl.Fit(rawValue: stringInput(inputs, "resize_mode") ?? "") ?? .cropCenter)
            return NodeResult(outputs: [try addControl(control, inputs["positive"]), try addControl(control, inputs["negative"])])
        }))

    // MARK: IP-Adapter
    let adapters = env.ipAdapterFiles(), visions = env.clipVisionFiles()
    let faceAdapters = adapters.filter { f in
        let n = (f as NSString).lastPathComponent.lowercased()
        if ["faceid", "face-id", "face_id", "portrait"].contains(where: { n.contains($0) }) { return true }
        return (env.modelURL(env.ipAdapterDir, f) ?? env.modelURL(env.controlNetDir, f)).map(env.isFaceIDPlusV2) == true
    }
    defs.append(NodeDef(
        name: "SDMLX_IPAdapterLoader", displayName: "🍏 SDMLX IP-Adapter Loader", category: "SDMLX/IPAdapter", pythonModule: module,
        required: [("ipadapter_name", [list(adapters, "IP-Adapter not found in models/ipadapter")])],
        outputs: ["sdmlx_ipadapter"], outputNames: ["ipadapter"], looseCombos: ["ipadapter_name"],
        run: { inputs, _ in NodeResult(outputs: [.ipAdapter(try env.loadIPAdapter(stringInput(inputs, "ipadapter_name") ?? ""))]) }))

    defs.append(NodeDef(
        name: "SDMLX_CLIPVisionLoader", displayName: "🍏 SDMLX CLIP Vision Loader", category: "SDMLX/IPAdapter", pythonModule: module,
        required: [("clip_vision_name", [list(visions, "No model in models/clip_vision")]),
                   ("compute_dtype", [["float16", "float32"], ["default": "float16"]])],
        outputs: ["sdmlx_clip_vision"], outputNames: ["sdmlx_clip_vision"], looseCombos: ["clip_vision_name"],
        run: { inputs, _ in
            NodeResult(outputs: [.clipVision(try env.loadCLIPVision(stringInput(inputs, "clip_vision_name") ?? "",
                                                                    dType: stringInput(inputs, "compute_dtype") == "float32" ? .float32 : .float16))])
        }))

    defs.append(NodeDef(
        name: "SDMLX_IPAdapterMLXCLIPVisionEncode", displayName: "🍏 SDMLX CLIP Vision Encode", category: "SDMLX/IPAdapter", pythonModule: module,
        required: [("sdmlx_clip_vision", ["sdmlx_clip_vision"]), ("image", ["IMAGE"]),
                   ("resize_mode", [CLIPVision.Fit.allCases.map(\.rawValue), ["default": "crop center"]])],
        outputs: ["CLIP_VISION_OUTPUT", "IMAGE"], outputNames: ["clip_vision_output", "image"],
        run: { inputs, _ in
            guard case .clipVision(let v)? = inputs["sdmlx_clip_vision"] as? Value else { throw NodeError("Connect sdmlx_clip_vision.") }
            let image = try images(inputs, "image")
            return NodeResult(outputs: [.clipVisionOutput(v.encode(image, fit: CLIPVision.Fit(rawValue: stringInput(inputs, "resize_mode") ?? "") ?? .cropCenter)), .images(image)])
        }))

    let weightSpec: [Any] = [IPAdapterPatch.weightTypes, ["default": "linear"]]
    let scalingSpec: [Any] = [IPAdapterPatch.Scaling.allCases.map(\.rawValue), ["default": "V only"]]
    func timing(_ inputs: [String: Any]) throws -> AdapterTiming {
        if let s = scheduleInput(inputs, "ipadapter_scheduler") { return .init(strength: 1, schedule: s) }
        let a = asDouble(inputs["start_at"]) ?? 0, b = asDouble(inputs["end_at"]) ?? 1
        guard b > a else { throw NodeError("IP-Adapter: end_at must be greater than start_at.") }
        return .init(strength: 1, start: a, end: b)
    }
    func scaling(_ inputs: [String: Any]) -> IPAdapterPatch.Scaling { .init(rawValue: stringInput(inputs, "embeds_scaling") ?? "") ?? .vOnly }

    defs.append(NodeDef(
        name: "SDMLX_ApplyIPAdapter", displayName: "🍏 SDMLX Apply IP-Adapter", category: "SDMLX/IPAdapter", pythonModule: module,
        required: [
            ("mlx_model", ["sdmlx_model"]), ("ipadapter", ["sdmlx_ipadapter"]), ("clip_vision_output", ["CLIP_VISION_OUTPUT"]),
            ("weight", fl(1, -1, 3, 0.05)), ("start_at", fl(0, 0, 1, 0.01)), ("end_at", fl(1, 0, 1, 0.01)),
            ("weight_type", weightSpec), ("embeds_scaling", scalingSpec), ("enabled", ["BOOLEAN", ["default": true]]),
        ],
        optional: [("negative_clip_vision_output", ["CLIP_VISION_OUTPUT"]), ("ipadapter_scheduler", ["sdmlx_schedule"])],
        outputs: ["sdmlx_model"], outputNames: ["sdmlx_model"],
        run: { inputs, _ in
            var m = try modelInput(inputs, "mlx_model")
            let weight = asDouble(inputs["weight"]) ?? 1
            if asBool(inputs["enabled"]) == false || weight == 0 { return NodeResult(outputs: [.model(m)]) }
            guard case .ipAdapter(let a)? = inputs["ipadapter"] as? Value, case .clipVisionOutput(let v)? = inputs["clip_vision_output"] as? Value else {
                throw NodeError("Apply IP-Adapter: connect ipadapter and clip_vision_output.")
            }
            var negative: CLIPVisionOutput?
            if case .clipVisionOutput(let n)? = inputs["negative_clip_vision_output"] as? Value { negative = n }
            m.ipAdapters.append(try engine {
                try IPAdapterPatch(a, vision: v, negative: negative, weight: weight, weightType: stringInput(inputs, "weight_type") ?? "linear",
                                   scaling: scaling(inputs), timing: try timing(inputs))
            })
            return NodeResult(outputs: [.model(m)])
        }))

    // MARK: FaceID
    defs.append(NodeDef(
        name: "SDMLX_InsightFaceLoader", displayName: "🍏 SDMLX InsightFace Loader", category: "SDMLX/IPAdapter", pythonModule: module,
        required: [("provider", [["CPU", "CoreML"], ["default": "CPU", "tooltip": "Only for compatibility: the app has its own face recognition."]])],
        outputs: ["sdmlx_insightface"], outputNames: ["insightface"],
        run: { _, _ in NodeResult(outputs: [.insightFace(try env.loadInsightFace())]) }))

    defs.append(NodeDef(
        name: "SDMLX_InsightFaceAlignCrop", displayName: "🍏 SDMLX InsightFace Align Crop", category: "SDMLX/IPAdapter", pythonModule: module,
        required: [("insightface", ["sdmlx_insightface"]), ("image", ["IMAGE"]), ("size", ["INT", ["default": 256, "min": 128, "max": 512, "step": 16]])],
        outputs: ["IMAGE"], outputNames: ["face_image"],
        run: { inputs, _ in
            guard case .insightFace(let f)? = inputs["insightface"] as? Value else { throw NodeError("Connect insightface.") }
            return NodeResult(outputs: [.images(try faceData(f, try images(inputs, "image"), normed: true, size: asInt(inputs["size"]) ?? 256).1)])
        }))

    func applyFaceID(_ inputs: [String: Any], adapter a: IPAdapter, face: @autoclosure () throws -> ArcFace, vision: () throws -> CLIPVision?) throws -> NodeResult {
        var m = try modelInput(inputs, "mlx_model")
        let image = try images(inputs, "image")
        guard a.isFaceID else { throw NodeError("\(a.name) is incompatible. Select a FaceID or Portrait model.") }
        // Portrait adapters are style models without a LoRA and start weaker, like the Suite
        let weight = (a.isPortrait || a.isPortraitUnnorm ? 0.65 : 1) + (asDouble(inputs["identity_bias"]) ?? 0)
        if abs(weight) <= 1e-6 { return NodeResult(outputs: [.model(m), .images(image)]) }
        let t = try timing(inputs)
        let (embedding, crops) = try faceData(try face(), image, normed: !a.isPortraitUnnorm, size: 256)
        let clip = a.isFaceIDPlusV2 ? try vision()?.encode(crops) : nil
        m.ipAdapters.append(try engine {
            try IPAdapterPatch(a, face: embedding, vision: clip, detail: asDouble(inputs["img_details_v2_only"]) ?? 1, weight: weight,
                               weightType: stringInput(inputs, "weight_type") ?? "linear", scaling: scaling(inputs), timing: t)
        })
        if asBool(inputs["auto_lora"]) != false, a.hasLoRA {
            let schedule = scheduleInput(inputs, "lora_scheduler"), strength = asDouble(inputs["lora_strength"]) ?? 0.6
            let present = m.unetLoRAs.contains { $0.insideIPAdapter && $0.path == a.url.path }
            if !present, schedule != nil || strength != 0 {
                m.unetLoRAs.append(LoRASpec(path: a.url.path, strength: Float(strength), schedule: schedule, insideIPAdapter: true))
            }
        }
        return NodeResult(outputs: [.model(m), .images(crops)])
    }
    let faceWidgets: [(String, [Any])] = [
        ("identity_bias", fl(0, -2, 2, 0.05)), ("img_details_v2_only", fl(1, -1, 5, 0.05)),
        ("start_at", fl(0, 0, 1, 0.01)), ("end_at", fl(1, 0, 1, 0.01)), ("weight_type", weightSpec), ("embeds_scaling", scalingSpec),
        ("auto_lora", ["BOOLEAN", ["default": true]]), ("lora_strength", fl(0.6, 0, 1.5, 0.05)), ("enabled", ["BOOLEAN", ["default": true]]),
    ]
    let schedulers: [(String, [Any])] = [("ipadapter_scheduler", ["sdmlx_schedule"]), ("lora_scheduler", ["sdmlx_schedule"])]

    defs.append(NodeDef(
        name: "SDMLX_ApplyIPAdapterFaceID", displayName: "🍏 SDMLX Apply IP-Adapter FaceID", category: "SDMLX/IPAdapter", pythonModule: module,
        required: [("mlx_model", ["sdmlx_model"]), ("ipadapter", ["sdmlx_ipadapter"]), ("insightface", ["sdmlx_insightface"]), ("image", ["IMAGE"])] + faceWidgets,
        optional: [("sdmlx_clip_vision", ["sdmlx_clip_vision"])] + schedulers,
        outputs: ["sdmlx_model", "IMAGE"], outputNames: ["sdmlx_model", "face_image"],
        run: { inputs, _ in
            if asBool(inputs["enabled"]) == false { return NodeResult(outputs: [inputs["mlx_model"] as? Value, inputs["image"] as? Value]) }
            guard case .ipAdapter(let a)? = inputs["ipadapter"] as? Value, case .insightFace(let f)? = inputs["insightface"] as? Value else {
                throw NodeError("Apply IP-Adapter FaceID: connect ipadapter and insightface.")
            }
            return try applyFaceID(inputs, adapter: a, face: f) {
                if case .clipVision(let v)? = inputs["sdmlx_clip_vision"] as? Value { return v }
                return nil
            }
        }))

    defs.append(NodeDef(
        name: "SDMLX_ApplyIPAdapterFaceIDAIO", displayName: "🍏 SDMLX FaceID AIO", category: "SDMLX/IPAdapter", pythonModule: module,
        required: [("mlx_model", ["sdmlx_model"]), ("image", ["IMAGE"]),
                   ("ipadapter_name", [list(faceAdapters, "No FaceID model in models/ipadapter")]),
                   ("clip_vision_name", [["auto"] + visions, ["default": "auto"]]),
                   ("insightface_provider", [["CPU", "CoreML"], ["default": "CPU"]])] + faceWidgets,
        optional: schedulers,
        outputs: ["sdmlx_model", "IMAGE"], outputNames: ["sdmlx_model", "face_image"], looseCombos: ["ipadapter_name", "clip_vision_name"],
        run: { inputs, _ in
            if asBool(inputs["enabled"]) == false { return NodeResult(outputs: [inputs["mlx_model"] as? Value, inputs["image"] as? Value]) }
            return try applyFaceID(inputs, adapter: try env.loadIPAdapter(stringInput(inputs, "ipadapter_name") ?? ""), face: try env.loadInsightFace()) {
                try env.loadCLIPVision(stringInput(inputs, "clip_vision_name") ?? "auto")
            }
        }))
    return defs
}
