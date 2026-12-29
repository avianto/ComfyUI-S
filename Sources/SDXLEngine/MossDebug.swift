// Development checks for the MOSS port against reference tensors from SDMLX.

import Foundation
import MLX
import MLXNN

public enum MossDebug {
    static func stats(_ a: MLXArray, _ b: MLXArray) -> String {
        let d = abs(a.asType(.float32) - b.asType(.float32))
        let rel = d.mean().item(Float.self) / max(1e-9, abs(b.asType(.float32)).mean().item(Float.self))
        return String(format: "max %.4f, relative mean %.5f", d.max().item(Float.self), rel)
    }

    /// ref: safetensors with pos, neg, noise, curve, forward_t1000, latent (see scratch ref scripts)
    public static func run(transformer: URL, ref: URL) throws -> String {
        var report: [String] = []
        let r = try loadArrays(url: ref)
        let t0 = Date()
        let model = try MossTransformer.load(transformer)
        report.append(String(format: "Loaded in %.1f s", Date().timeIntervalSince(t0)))
        let pos = r["pos"]!.asType(.bfloat16), neg = r["neg"]!.asType(.bfloat16)
        let noise = r["noise"]!
        if let obs = try? loadArrays(url: ref.deletingLastPathComponent().appending(path: "obs.safetensors")) {
            _ = model(noise, timestep: 1000, context: pos) { name, v in
                if let refV = obs[name] { report.append("  \(name): " + stats(v, refV)) }
            }
        }
        let f = model(noise, timestep: 1000, context: pos)
        report.append("Forward t=1000: " + stats(f, r["forward_t1000"]!))

        // Euler flow sampling with CFG (velocity space), as the HF reference
        let curve = r["curve"]!.asArray(Float.self)
        var x = noise.asType(.float32)
        let t1 = Date()
        for i in 0 ..< curve.count - 1 {
            let s = curve[i], next = curve[i + 1]
            let c = model(x, timestep: s * 1000, context: pos)
            let u = model(x, timestep: s * 1000, context: neg)
            let pred = u + 3.0 * (c - u)
            x = x + (next - s) * pred
            eval(x)
        }
        report.append(String(format: "Sampling %d steps %.1f s: ", curve.count - 1, Date().timeIntervalSince(t1)) + stats(x, r["latent"]!))
        if let vaeURL = ProcessInfo.processInfo.environment["MOSS_VAE"] {
            let vae = try Flux2SmallVAE(url: URL(fileURLWithPath: vaeURL))
            let refImg = (r["image"]! * 255).round()
            let mine = vae.decode(r["latent"]!)  // decoder check on the reference latent
            report.append("VAE on reference latent: " + stats(mine.pixels[0].asType(.float32), refImg))
            let ownImg = vae.decode(x)
            let data = try PNGWriter.png(ownImg, index: 0, text: [:])
            try data.write(to: ref.deletingLastPathComponent().appending(path: "swift.png"))
            report.append("Saved Swift sampling result to swift.png")
        }
        return report.joined(separator: "\n")
    }

    /// Text encoder check against textref (p./n. ids, embed, layer.N, final).
    public static func runText(weights: URL, tokenizer: URL, ref: URL, prompt: String) throws -> String {
        var report: [String] = []
        let r = try loadArrays(url: ref)
        let enc = try MossTextEncoder(weights: weights, tokenizerJSON: tokenizer)
        for (tag, text) in [("p", prompt), ("n", "")] {
            let ids = enc.tokens(text)
            let refIds = r[tag + ".ids"]!.asArray(Int32.self)
            report.append("\(tag): ids \(ids == refIds ? "identical" : "DIFFERENT \(ids) vs \(refIds)")")
            let t0 = Date()
            _ = enc.encode(ids: refIds) { name, a in
                if let b = r[tag + "." + name] { report.append("  \(name): " + stats(a, b)) }
            }
            report.append(String(format: "  Time %.2f s", Date().timeIntervalSince(t0)))
        }
        return report.joined(separator: "\n")
    }

    /// Qwen 2.1 reference editing against SDMLX (CPU, no model needed): prompt layout, one transformer block, realign.
    public static func runQwen21Edit(tokenizerDir: URL, ref: URL) throws -> String {
        try onCPU { try runQwen21EditCPU(tokenizerDir: tokenizerDir, ref: ref) }
    }
    private static func runQwen21EditCPU(tokenizerDir: URL, ref: URL) throws -> String {
        let r = try loadArrays(url: ref)
        var report: [String] = []
        let tokenizer = try QwenTokenizer(directory: tokenizerDir)
        for latents in [true, false] {
            let l = Qwen21PromptLayout("Put the bear from <image3> into the white area.", grids: [(32, 48), (32, 48), (20, 64)], latents: latents, tokenizer: tokenizer)
            let t = latents ? "latents" : "vision"
            func same(_ a: [Int32], _ k: String) -> String { a == r["\(t).\(k)"]!.asType(.int32).asArray(Int32.self) ? "identical" : "DIFFERENT" }
            report.append("Layout \(t): ids \(same(l.ids, "ids")), positions \(same(l.positions.flatMap { $0.map { Int32($0) } }, "positions")), "
                + "keep \(same(l.keep, "keep")), slots \(same(l.slots.map(Int32.init), "slots"))")
        }
        let dit = try Qwen21Transformer(url: ref.deletingLastPathComponent().appending(path: "block.safetensors"))
        let context = r["context"]!.asType(.bfloat16)
        let cache = Qwen21PrefixCache(context: context, skip: Set(1 ..< 32))
        for (i, s) in [Float(1), 0.5].enumerated() {  // the second call uses the cached prefix
            let v = dit.edit(r["latent"]!, sigma: s, context: context, references: [r["ref0"]!, r["ref1"]!], slots: [3, 7], cache: cache)
            report.append("Transformer \(i + 1): " + stats(v, r["v\(i)"]!))
        }
        for i in 0 ..< 3 {
            let m = Realign.measure(source: r["source"]!, edit: r["edit\(i)"]!)
            let e = r["matrix\(i)"]!.asArray(Float.self)
            report.append(String(format: "Realign %d: x %.5f %.3f (%.5f %.3f), y %.5f %.3f (%.5f %.3f), %d/%d, %@", i, m.map.x.scale, m.map.x.shift, e[0], e[1],
                                 m.map.y.scale, m.map.y.shift, e[2], e[3], m.inliers, m.blocks, m.problem ?? "ok"))
            if m.problem == nil { report.append("  Warp: " + stats(Realign.warp(r["edit\(i)"]!, m.map, source: r["source"]!), r["aligned\(i)"]!)) }
        }
        return report.joined(separator: "\n")
    }

    /// Qwen Image 2.1 check against SDMLX reference tensors (text, dit, vae safetensors in refDir).
    public static func runQwen21(models: URL, tokenizerDir: URL, refDir: URL) throws -> String {
        var report: [String] = []
        let text = try loadArrays(url: refDir.appending(path: "text.safetensors"))
        do {
            let te = try Qwen21TextEncoder(weights: models.appending(path: "text_encoders/qwen3vl_8b_bf16.safetensors"), tokenizerDir: tokenizerDir)
            for (tag, prompt) in [("p", "A blue ceramic teapot on a wooden table beside a handwritten note reading \"QWEN\"."), ("n", " ")] {
                let ids = te.tokens(prompt)
                let refIds = text[tag + ".ids"]!.asArray(Int32.self)
                report.append("\(tag): ids \(ids == refIds ? "identical" : "DIFFERENT \(ids.count) vs \(refIds.count)")")
                let t0 = Date()
                let h = te.encode(ids: refIds)
                report.append(String(format: "  hidden: %@ (%.2f s)", stats(h, text[tag + ".hidden"]!), Date().timeIntervalSince(t0)))
            }
        }
        Memory.clearCache()
        let dit = try loadArrays(url: refDir.appending(path: "dit.safetensors"))
        do {
            let t0 = Date()
            let model = try Qwen21Transformer(url: models.appending(path: "SDMLX/Qwen21/qwen_image_2.1_bf16.sdmlx/transformer/model.safetensors"))
            report.append(String(format: "DiT loaded in %.1f s", Date().timeIntervalSince(t0)))
            for s in [Float(1.0), 0.5] {
                let t1 = Date()
                let v = model(dit["noise"]!, sigma: s, context: text["p.hidden"]!.asType(.bfloat16))
                eval(v)
                report.append(String(format: "  v(%.1f): %@ (%.2f s)", s, stats(v, dit["v\(s)"]!), Date().timeIntervalSince(t1)))
            }
        }
        Memory.clearCache()
        let vref = try loadArrays(url: refDir.appending(path: "vae.safetensors"))
        let vae = try Qwen21VAE(url: models.appending(path: "vae/qwen_image_2.1_vae_bf16.safetensors"))
        let t2 = Date()
        let img = vae.decodeRaw(vref["latent"]!)
        report.append(String(format: "VAE: %@ (%.2f s)", stats(img.transposed(0, 3, 1, 2), vref["image"]!), Date().timeIntervalSince(t2)))
        return report.joined(separator: "\n")
    }

    /// Z-Image transformer check against a ComfyUI reference (x, ctx, v1.0, v0.4).
    public static func runZImage(transformer: URL, ref: URL) throws -> String {
        var report: [String] = []
        let r = try loadArrays(url: ref)
        let t0 = Date()
        let model = try ZImageTransformer(url: transformer)
        report.append(String(format: "%@: loaded in %.1f s, %d blocks", transformer.lastPathComponent, Date().timeIntervalSince(t0), model.layers))
        for s in [Float(1.0), 0.4] {
            let t1 = Date()
            let v = model(r["x"]!, sigma: s, context: r["ctx"]!)
            eval(v)
            report.append(String(format: "  v(%.1f): %@ (%.2f s)", s, stats(v, r["v\(s)"]!), Date().timeIntervalSince(t1)))
        }
        return report.joined(separator: "\n")
    }

    public static func runFlux2(transformer: URL, ref: URL) throws -> String {
        var report: [String] = []
        let r = try loadArrays(url: ref)
        let model = try Flux2Transformer(url: transformer)
        for s in [Float(1.0), 0.5] {
            let t1 = Date()
            let v = model(r["x"]!, sigma: s, context: r["ctx"]!)
            eval(v)
            report.append(String(format: "  v(%.1f): BF16-Ref %@, FP32-Ref %@ (%.2f s)", s, stats(v, r["v\(s)"]!),
                                 r["f32_\(s)"].map { stats(v, $0) } ?? "-", Date().timeIntervalSince(t1)))
        }
        return report.joined(separator: "\n")
    }

    public static func runKrea2(transformer: URL, ref: URL) throws -> String {
        var report: [String] = []
        let r = try loadArrays(url: ref)
        let model = try Krea2Transformer(url: transformer)
        if let rr = try? loadArrays(url: ref.deletingLastPathComponent().appending(path: "ref_refs.safetensors")) {
            let v = model(rr["x"]!, sigma: 0.7, context: rr["ctx"]!, references: Krea2References(latents: [rr["refimg"]!], mode: .timestepZero))
            report.append("  with reference (index_timestep_zero): " + stats(v, rr["vref"]!))
        }
        for s in [Float(1.0), 0.5] {
            let t1 = Date()
            let v = model(r["x"]!, sigma: s, context: r["ctx"]!)
            eval(v)
            report.append(String(format: "  v(%.1f): F32-Ref %@, BF16-Ref %@ (%.2f s)", s, stats(v, r["f32_\(s)"]!),
                                 stats(v, r["bf16_\(s)"]!), Date().timeIntervalSince(t1)))
        }
        return report.joined(separator: "\n")
    }

    /// Text encoder against a reference file with "ctx" (ComfyUI conditioning) for the prompt in "prompt.txt" next to it.
    public static func runKrea2Text(textEncoder: URL, tokenizerDir: URL, ref: URL, prompt: String) throws -> String {
        let r = try loadArrays(url: ref)
        let te = try ZImageTextEncoder(weights: textEncoder, tokenizerDir: tokenizerDir)
        let t1 = Date()
        let full = r["ctx"]!.dim(-1) == 3 * te.hiddenSize ? te.flux2Context(prompt) : te.krea2Context(prompt)
        eval(full)
        var c2 = full, ref = r["ctx"]!
        if let n = ProcessInfo.processInfo.environment["TE_VALID"].flatMap(Int.init) { c2 = full[0..., ..<n]; ref = ref[0..., ..<n] }
        let c = c2
        guard c.shape == ref.shape else { return "Form: Swift \(c.shape) vs Ref \(ref.shape)" }
        var lines = [String(format: "  total: %@ (%.2f s)", stats(c, ref), Date().timeIntervalSince(t1))]
        let taps = ref.dim(-1) / te.hiddenSize
        for i in 0 ..< taps {
            let a = c[.ellipsis, (i * te.hiddenSize) ..< ((i + 1) * te.hiddenSize)], b = ref[.ellipsis, (i * te.hiddenSize) ..< ((i + 1) * te.hiddenSize)]
            lines.append("  tap \(i): " + stats(a, b))
        }
        return lines.joined(separator: "\n")
    }

    /// ref: img uint8 [H, W, 3], raw latent [1, 16, h, w] (ComfyUI encode), dec [H, W, 3] in [0, 1] (ComfyUI decode of raw)
    public static func runWanVAE(vae: URL, ref: URL) throws -> String {
        let r = try loadArrays(url: ref)
        let v = try WanImageVAE(url: vae)
        let mean = MLXArray(WanImageVAE.mean).reshaped(1, 16, 1, 1), std = MLXArray(WanImageVAE.std).reshaped(1, 16, 1, 1)
        let px = r["img"]!.asType(.float32).expandedDimensions(axis: 0) / 127.5 - 1
        var t1 = Date()
        let z = try v.encode(px)
        eval(z)
        let te = Date().timeIntervalSince(t1)
        let refNorm = (r["raw"]! - mean) / std
        t1 = Date()
        let img = v.decode(refNorm)
        let td = Date().timeIntervalSince(t1)
        let dec = img.pixels[0].asType(.float32) / 255
        return String(format: "  encode: %@ (%.2f s)\n  decode: %@ (%.2f s)", stats(z, refNorm), te, stats(dec, r["dec"]!), td)
    }

    /// Grounded Krea 2 conditioning (image in the prompt) against a ComfyUI reference with "ctx" and "image" [H, W, 3].
    public static func runKrea2Grounded(textEncoder: URL, tokenizerDir: URL, ref: URL, prompt: String) throws -> String {
        let r = try loadArrays(url: ref)
        let te = try ZImageTextEncoder(weights: textEncoder, tokenizerDir: tokenizerDir)
        let vision = try Qwen3VLVision(url: textEncoder)
        let tpl = "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
        let text = tpl.replacingOccurrences(of: "{}", with: "Picture 1: <|vision_start|><|image_pad|><|vision_end|>" + prompt)
        let t1 = Date()
        let c = te.krea2GroundedContext(text, images: [r["image"]!], vision: vision)
        eval(c)
        let refC = r["ctx"]!
        if let dump = ProcessInfo.processInfo.environment["DUMP_CTX"] { try save(arrays: ["ctx": c.asType(.float32)], url: URL(fileURLWithPath: dump)) }
        guard c.shape == refC.shape else { return "Form: Swift \(c.shape) vs Ref \(refC.shape)" }
        let hd = te.hiddenSize
        var lines = [String(format: "  total: %@ (%.2f s)", stats(c, refC), Date().timeIntervalSince(t1))]
        for i in [0, 5, 11] { lines.append("  tap \(i): " + stats(c[.ellipsis, (i * hd) ..< ((i + 1) * hd)], refC[.ellipsis, (i * hd) ..< ((i + 1) * hd)])) }
        return lines.joined(separator: "\n")
    }

    public static func runLTXAudio(package: URL, ref: URL) throws -> String {
        let r = try loadArrays(url: ref)
        let dec = try LTX2AudioDecoder(url: package.appending(path: "audio_vae.safetensors"))
        let voc = try LTX2Vocoder(url: package.appending(path: "vocoder.safetensors"))
        let mel = dec.decode(r["lat"]!)
        let wav = voc(r["mel"]!)
        let wavFull = voc(mel)
        return "  mel: " + stats(mel, r["mel"]!) + "\n  vocoder (Ref-Mel): " + stats(wav, r["wav"]![0]) + "\n  full pipeline: " + stats(wavFull, r["wav"]![0])
    }

    public static func runLTXText(gemma: URL, package: URL, ref: URL, prompt: String) throws -> String {
        let r = try loadArrays(url: ref)
        let te = Gemma4Text.isPackage(package) ? try LTX2TextEncoder(ltx25Package: package)
            : try LTX2TextEncoder(gemmaDir: gemma, connector: package.appending(path: "connector.safetensors"))
        let (ids, valid) = te.input(prompt)
        let refIds = r["ids"]!.reshaped(-1).asArray(Int32.self).suffix(valid)
        let actual = ids.suffix(valid)
        var lines = ["  Tokens: Swift \(valid) in \(ids.count) positions, identical: \(actual.elementsEqual(refIds))"]
        if !actual.elementsEqual(refIds) { lines.append("  Swift \(actual.prefix(12)) Ref \(Array(refIds.prefix(12)))") }
        let states = try te.states(ids, ids.indices.map { $0 >= ids.count - valid })
        for (i, k) in [(0, "h0"), (24, "h24"), (48, "h48")] {
            lines.append("  hidden \(i) (actual tokens): " + stats(states[i][0..., (ids.count - valid)...], r[k]![0..., (te.maxLength - valid)...]))
        }
        let (v, a) = te.connector(states, valid: valid)
        lines.append("  video text: " + stats(v, r["v"]!))
        lines.append("  audio text: " + stats(a, r["a"]!))
        return lines.joined(separator: "\n")
    }

    public static func runLTXStep(package: URL, ref: URL) throws -> String {
        let r = try loadArrays(url: ref)
        let names = try FileManager.default.contentsOfDirectory(atPath: package.path)
        let t = try LTX2Transformer(url: package.appending(path: names.first { $0.hasPrefix("transformer") && $0.hasSuffix(".safetensors") }!))
        let vp = r["vp"]![0].asArray(Float.self), ap = r["ap"]![0].asArray(Float.self)
        let nv = r["vp"]!.dim(1)
        let inputs = LTX2Transformer.Inputs(video: r["v"]!, audio: r["a"]!, videoPositions: (0 ..< nv).map { Array(vp[($0 * 3) ..< ($0 * 3 + 3)]) },
                                            audioPositions: ap.map { [$0] }, videoText: r["ve"]!, audioText: r["ae"]!)
        let rope = t.rope(inputs)
        var lines: [String] = []
        if let pr = try? loadArrays(url: ref.deletingLastPathComponent().appending(path: "ref_parts.safetensors")) {
            t.debugCapture = { name, a in if let b = pr[name] { lines.append("  \(name): " + stats(a, b)) } }
            let (vv, _) = try t(inputs, sigma: 0.725, rope: rope)
            lines.append("  vout: " + stats(vv, pr["vout"]!))
            t.debugCapture = nil
        }
        for s in [Float(1.0), 0.725] {
            let (vv, av) = try t(inputs, sigma: s, rope: rope)
            let vx0 = r["v"]! - s * vv, ax0 = r["a"]! - s * av
            lines.append(String(format: "  sigma %.3f: video %@ | audio %@", s, stats(vx0, r["vx0_\(s == 1 ? "1.0" : "0.725")"]!), stats(ax0, r["ax0_\(s == 1 ? "1.0" : "0.725")"]!)))
        }
        return lines.joined(separator: "\n")
    }

    /// Decodes ref "video" latent with the Swift decoder; compares with ref "px" [1, 3, F, H, W] in [-1, 1]; writes frames 0/mid/last as PNG strip.
    public static func runLTXDecode(package: URL, latent: URL, ref: URL?, strip: URL) throws -> String {
        let l = try loadArrays(url: latent)["video"]!
        let vdName = FileManager.default.fileExists(atPath: package.appending(path: "vae_decoder.safetensors").path) ? "vae_decoder.safetensors" : "vae_decoder_conv.safetensors"
        let px = try LTX2VideoDecoder(url: package.appending(path: vdName)).decode(l)  // [F, H, W, 3] uint8
        var out = "  Frames \(px.shape)"
        if let ref, let r = try loadArrays(url: ref)["px"] {
            let rp = ((clip(r[0].transposed(1, 2, 3, 0), min: -1, max: 1) + 1) / 2 * 255)
            out += "\n  vs Suite-Decoder: " + stats(px.asType(.float32), rp)
        }
        let f = px.dim(0)
        let picks = [0, f / 2, f - 1].map { px[$0] }
        let strip0 = concatenated(picks, axis: 1)
        try PNGWriter.png(SDXLImages(pixels: strip0.expandedDimensions(axis: 0)), index: 0, text: [:]).write(to: strip)
        return out
    }

    /// AnyPaint reference and regional LoRAs on a tiny random model against SDMLX (CPU).
    public static func runMossReference(ref: URL) throws -> String {
        try onCPU { try runMossReferenceCPU(ref: ref) }
    }
    private static func runMossReferenceCPU(ref: URL) throws -> String {
        let r = try loadArrays(url: ref), dir = ref.deletingLastPathComponent()
        var c = MossConfig()
        c.dim = 256; c.ffnDim = 96; c.numHeads = 2; c.numLayers = 2; c.textDim = 32
        let m = MossTransformer(c)
        try m.update(parameters: ModuleParameters.unflattened(r.filter { $0.key.hasPrefix("w.") }.map { (String($0.key.dropFirst(2)), $0.value) }), verify: .all)
        let x = r["x"]!, ctx = r["ctx"]!, h = x.dim(2), w = x.dim(3)
        var lines: [String] = []
        func check(_ name: String, _ a: MLXArray, _ b: MLXArray) { lines.append("  \(name): " + stats(a, b)) }
        check("Reference rotary", mossReferenceRotary(rows: 3, cols: 4, height: h, width: w, textLength: ctx.dim(1), headDim: 128, base: 10000), r["refrope"]!)
        let kv = m.referenceKeysValues(r["lat"]!, height: h, width: w, textLength: ctx.dim(1))
        check("K Block 0", kv[0].k, r["k0"]!); check("V Block 1", kv[1].v, r["v1"]!)
        check("without reference", m(x, timestep: 700, context: ctx), r["plain"]!)
        check("with reference", m(x, timestep: 700, context: ctx, skipLayers: [], reference: kv), r["any"]!)
        func read(_ f: String, _ s: Float) throws -> [String: [LoRAPair]] { try FlowLoRA.read(LoRASpec(path: dir.appending(path: f).path, strength: s)) }
        let b1 = try LoRARegion(number: 1, bbox: [0, 0, 1000, 600], feather: 0, skirt: 0)
        let b2 = try LoRARegion(number: 2, bbox: [100, 400, 900, 1000], feather: 0, skirt: 0)
        let n = m.setLoRAs([:], regional: [(b1, try read("a.safetensors", 0.5)), (b2, try read("b.safetensors", 0.25))])
        lines.append("  Regional-Module: \(n.regional)")
        check("with regional LoRAs", m(x, timestep: 700, context: ctx), r["regional"]!)
        check("  (without for comparison)", r["plain"]!, r["regional"]!)
        check("reference unchanged", m.referenceKeysValues(r["lat"]!, height: h, width: w, textLength: ctx.dim(1))[1].v, r["v1"]!)
        let masks = MossRegions.masks([try LoRARegion(number: 1, bbox: b1.bbox, feather: 0.2, skirt: 0.1),
                                       try LoRARegion(number: 2, bbox: b2.bbox, feather: 0.3, skirt: 0.05)], height: h * 4, width: w * 4)
        for i in 1 ... 2 { check("Mask \(i)", MLXArray(masks[i]!, r["m\(i)"]!.shape), r["m\(i)"]!) }
        return lines.joined(separator: "\n")
    }
}

extension MossDebug {
    /// Prompt generator model (Qwen 3.5 / 3.8 / 4): loss on a text (token by token, for Qwen 4 also with wrong n-gram rows),
    /// and whether one pass over the whole text ends in the same logits as the single steps.
    public static func runPromptModelLoss(directory: URL, text: String) throws -> String {
        let t0 = Date()
        let lm = try Qwen35LM.load(directory: directory)
        var out = String(format: "loaded in %.1f s, %.1f GB\n", Date().timeIntervalSince(t0), Double(Memory.activeMemory) / 1e9)
        let ids = lm.tokenizer.encode(text)
        func steps(_ shift: Int64) -> (loss: Float, last: MLXArray) {
            Qwen4LM.debugHashShift = shift
            defer { Qwen4LM.debugHashShift = 0 }
            var states = [Qwen35LM.LayerState](repeating: .init(), count: lm.layers)
            var sum: Float = 0, logits = MLXArray(Float(0))
            for (i, id) in ids.enumerated() {
                let p = [Float(i)]
                logits = lm.forward(lm.embed([id]), positions: [p, p, p], states: &states, tokens: [id])
                if i + 1 < ids.count { sum -= (logits[Int(ids[i + 1])] - logSumExp(logits)).item(Float.self) }
            }
            return (sum / Float(ids.count - 1), logits)
        }
        let t1 = Date()
        let a = steps(0)
        out += String(format: "%d Tokens, loss %.3f (%.1f Tokens/s)\n", ids.count, a.loss, Double(ids.count) / Date().timeIntervalSince(t1))
        if lm is Qwen4LM { out += String(format: "with incorrect n-gram rows: %.3f\n", steps(12345).loss) }
        var states = [Qwen35LM.LayerState](repeating: .init(), count: lm.layers)
        let pos = (0 ..< ids.count).map(Float.init)
        let whole = lm.forward(lm.embed(ids), positions: [pos, pos, pos], states: &states, tokens: ids)
        let pa = softmax(a.last, axis: -1), pb = softmax(whole, axis: -1)
        out += String(format: "single pass vs. individual steps: maximum probability difference %.4f, same top word: %@\n",
                      abs(pa - pb).max().item(Float.self), argMax(a.last).item(Int.self) == argMax(whole).item(Int.self) ? "yes" : "no")
        return out
    }
}
