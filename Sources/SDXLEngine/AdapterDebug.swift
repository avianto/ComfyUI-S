// Development: ControlNet, IP-Adapter, FaceID and scheduled LoRAs against the Suite's Python results, on the CPU only.

import Foundation
import MLX
import MLXNN

/// Runs `body` with MLX on the CPU, or stops before anything is calculated. (Device.setDefault does nothing once MLX is in
/// use, which is already the case when the server's start code runs.)
public func onCPU<R>(_ body: () throws -> R) throws -> R {
    try Device.withDefaultDevice(Device(.cpu)) {
        guard Device.defaultDevice().deviceType == .cpu, StreamOrDevice.default.description.contains("cpu") else {
            throw SDXLError.unsupported("MLX is not running on the CPU (\(StreamOrDevice.default)). Stopping.")
        }
        return try body()
    }
}

public enum AdapterDebug {
    /// `ref`: file of Tools/sdxl-adapter-tests/reference.py; `models`: folder with ControlNet, ipadapter, clip_vision, insightface
    public static func run(ref: URL, package: URL, configs: URL, models: URL) throws -> String {
        try onCPU { try compare(ref: ref, package: package, configs: configs, models: models) }
    }

    private static func compare(ref: URL, package: URL, configs: URL, models: URL) throws -> String {
        let r = try loadArrays(url: ref)
        var lines: [String] = []
        func check(_ name: String, _ a: MLXArray, _ key: String) {
            guard let b = r[key] else { lines.append("  \(name): MISSING from reference"); return }
            let x = a.asType(.float32), y = b.asType(.float32).reshaped(x.shape)
            let rel = (sqrt(((x - y) * (x - y)).mean()) / sqrt((y * y).mean())).item(Float.self)
            lines.append(String(format: "  %@: relative error %.2e, maximum difference %.2e", name, rel, abs(x - y).max().item(Float.self)))
            print(lines.last!)
        }
        let (x, ctx, pooled, ids, t) = (r["x"]!, r["ctx"]!, r["pooled"]!, r["ids"]!, r["t"]!)
        let (image, _) = try SDXLImages.load(url: ref.deletingLastPathComponent().appending(path: "t1.png"))

        let extra = ref.deletingLastPathComponent().appending(path: "clip.safetensors")
        if FileManager.default.fileExists(atPath: extra.path) {
            // CLIP in full precision, with the pixel steps in between
            let c = try loadArrays(url: extra)
            func rel(_ n: String, _ a: MLXArray, _ b: MLXArray) {
                let x = a.asType(.float32), y = b.asType(.float32).reshaped(a.shape)
                print(String(format: "  fp32 %@: rel. %.2e, max %.2e", n, (sqrt(((x - y) * (x - y)).mean()) / sqrt((y * y).mean())).item(Float.self), abs(x - y).max().item(Float.self)))
            }
            let v = try CLIPVision(url: models.appending(path: "clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"), dType: .float32)
            rel("Image", image.pixels[0], c["img"]!)
            rel("Pixel", v.preprocess(image, fit: .cropCenter), c["px"]!)
            rel("Pixel pad", v.preprocess(image, fit: .pad), c["pxpad"]!)
            let o = v.encode(image)
            rel("penultimate layer", o.penultimate, c["pen"]!); rel("Vector", o.embeds, c["emb"]!)
        }
        var table: [Float] = []
        for m in StrengthSchedule.modes { for c in StrengthSchedule.curves {
            let s = StrengthSchedule(mode: m, curve: c, minimum: -0.5, maximum: 1.2, start: 0.1, end: 0.8)
            for p in 0 ... 20 { table.append(Float(s.strength(at: Double(p) / 20))) }
        } }
        check("Schedule", MLXArray(table, [24, 21]), "sched")

        for f in SDXLControl.Fit.allCases {
            check("Control image \(f.rawValue)", fitControlImage(image, width: 320, height: 256, fit: f, nearest: false).pixels[0], "fit " + f.rawValue)
        }
        let cn = try SDXLControlNet(url: models.appending(path: "ControlNet/diverse/xinsir-controlnet-union-sdxl-1.0-promax.safetensors"))
        let cond = cn.embed(r["fit crop center"]!.expandedDimensions(axis: 0).asType(.float32) / 255)
        let res = cn.residuals(latent: x, timestep: t, context: ctx, pooled: pooled, timeIds: ids, condition: cond, types: [3], strength: 0.8)
        for (i, a) in res.enumerated() { check("ControlNet output \(i)", a, "cn\(i)") }

        let h = try CLIPVision(url: models.appending(path: "clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"))
        let g = try CLIPVision(url: models.appending(path: "clip_vision/CLIP-ViT-bigG-14-laion2B-39B-b160k.safetensors"))
        for (tag, c, fit) in [("H", h, CLIPVision.Fit.cropCenter), ("H", h, .pad), ("b", g, .cropCenter)] {
            let v = c.encode(image, fit: fit)
            check("CLIP \(tag) \(fit.rawValue)", v.penultimate, "clip \(tag) \(fit.rawValue) penultimate_hidden_states")
            check("CLIP \(tag) \(fit.rawValue) vector", v.embeds, "clip \(tag) \(fit.rawValue) image_embeds")
        }
        func adapter(_ n: String) throws -> IPAdapter { try IPAdapter(url: models.appending(path: "ipadapter/" + n)) }
        func tokens(_ n: String, _ p: (MLXArray, MLXArray)) { check("Tokens \(n)", p.0, "tok \(n) c"); check("  without image", p.1, "tok \(n) u") }
        for (n, c) in [("ip-adapter_sdxl_vit-h.safetensors", h), ("ip-adapter-plus_sdxl_vit-h.safetensors", h),
                       ("ip-adapter-plus-face_sdxl_vit-h.safetensors", h), ("ip-adapter_sdxl.safetensors", g)] {
            tokens(n, try adapter(n).tokens(c.encode(image), negative: nil))
        }
        let af = try ArcFace(buffalo: models.appending(path: "insightface/models/buffalo_l"))
        for n in ["ip-adapter-faceid_sdxl.bin", "ip-adapter-faceid-plusv2_sdxl.bin", "ip-adapter-faceid-portrait_sdxl.bin", "ip-adapter-faceid-portrait_sdxl_unnorm.bin"] {
            let a = try adapter(n)
            guard let f = try af.faceIDData(image.pixels[0], normed: !a.isPortraitUnnorm, cropSize: 256) else { lines.append("no face"); continue }
            let e = MLXArray(f.embedding, [1, 512])
            check("Face \(n)", e, "face \(n)")
            if a.isFaceIDPlusV2 { check("Face crop", f.crop, "crop") }
            // projection from the reference vector, so that detector differences stay out of it
            let crop = SDXLImages(pixels: r["crop"]!.expandedDimensions(axis: 0))
            tokens(n, try a.tokens(face: r["face \(n)"]!, vision: a.isFaceIDPlusV2 ? h.encode(crop) : nil, detail: 1))
        }

        let model = try SDXLModel(packageURL: package, configDir: configs)
        func unet(_ control: [MLXArray]? = nil, adapters: [UNetAdapters.Attention] = [], lora: MLXArray? = nil) -> MLXArray {
            let y = UNetAdapters.with(attentions: adapters, loraScales: lora) {
                model.unet(x, timestep: t, encoderX: ctx, textTime: (pooled, ids), control: control.map { (Array($0[0 ..< 9]), $0[9]) })
            }
            eval(y)
            return y
        }
        func attention(_ n: String, _ s: IPAdapterPatch.Scaling, _ w: Double) throws -> UNetAdapters.Attention {
            let a = try adapter(n)
            let p = IPAdapterPatch(a, r["tok \(n) c"]!, r["tok \(n) u"]!, w, "linear", s, .init(strength: 1)).prepared(index: 0)
            return .init(scaling: s, kv: Dictionary(uniqueKeysWithValues: zip(p.modules, p.kv.map { (k: $0.0, v: $0.1) })), weights: MLXArray(p.weights))
        }
        check("UNet", unet(), "u base")
        check("UNet + ControlNet", unet((0 ..< 10).map { r["cn\($0)"]! }), "u cn")
        for s in IPAdapterPatch.Scaling.allCases {
            check("UNet + IP-Adapter Plus \(s.rawValue)", unet(adapters: [try attention("ip-adapter-plus_sdxl_vit-h.safetensors", s, 0.7)]), "u ip \(s.rawValue)")
        }
        let face = "ip-adapter-faceid-plusv2_sdxl.bin"
        let schedule = StrengthSchedule(mode: "blend in", curve: "s-curve", minimum: 0.2, maximum: 0.9)
        let path = models.appending(path: "ipadapter/" + face).path
        try model.applyLoRAs(unet: [LoRASpec(path: path, strength: 1, schedule: schedule, insideIPAdapter: true)], clip: nil)
        let scale = Float(schedule.strength(at: 0.3))
        check("UNet + FaceID + scheduled LoRA", unet(adapters: [try attention(face, .vOnly, 1)], lora: MLXArray([scale])), "u faceid lora")
        check("UNet + scheduled LoRA", unet(lora: MLXArray([scale])), "u lora")
        try model.applyLoRAs(unet: [LoRASpec(path: path, strength: scale, insideIPAdapter: true)], clip: nil)
        check("UNet + same LoRA merged", unet(), "u lora")
        try model.applyLoRAs(unet: [], clip: nil)
        check("UNet restored to baseline", unet(), "u base")
        return "done"
    }
}
