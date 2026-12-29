// Development check of FlowControl.swift and the MOSS edit/control inputs against ComfyUI's own classes, on small random
// models written by Tools/flow-control-tests/reference.py. CPU only.

import Foundation
import MLX

public enum FlowControlDebug {
    public static func run(folder: URL) throws { try onCPU { try compare(folder) } }

    private static func compare(_ dir: URL) throws {
        func file(_ n: String) -> URL { dir.appending(path: n + ".safetensors") }
        func has(_ n: String) -> Bool { FileManager.default.fileExists(atPath: file(n).path) }
        func check(_ name: String, _ a: MLXArray, _ b: MLXArray?) {
            guard let b else { print("  \(name): MISSING from reference"); return }
            guard a.shape == b.shape else { print("  \(name): SHAPE \(a.shape), expected \(b.shape)"); return }
            let x = a.asType(.float32), y = b.asType(.float32)
            let rel = (sqrt(((x - y) * (x - y)).mean()) / sqrt((y * y).mean())).item(Float.self)
            print(String(format: "  %@: relative error %.2e, maximum difference %.2e", name, rel, abs(x - y).max().item(Float.self)))
        }
        func control(_ net: FlowControlNet, _ r: [String: MLXArray], _ kind: String, one: Bool, factor f: Int, channels c: Int) -> FlowControl {
            // stands in for the VAE: block means, scaled per channel (as in reference.py)
            let encoder: (MLXArray) throws -> MLXArray = { px in
                let h = px.dim(1) / f, w = px.dim(2) / f
                let m = px[0..., ..<(h * f), ..<(w * f)].reshaped(px.dim(0), h, f, w, f, 3).mean(axes: [2, 4])
                return stacked((0 ..< c).map { m[.ellipsis, $0 % 3] * (Float($0 + 1) / 8) }, axis: 1)
            }
            let image = SDXLImages(pixels: one ? r["pixels"]![..<1] : r["pixels"]!), paint = SDXLImages(pixels: r["paint"]!)
            return FlowControl(net: net, image: kind == "inpaint" ? nil : image, inpaint: kind == "image" ? nil : paint,
                               mask: kind == "image" ? nil : r["mask"]!, strength: 0.8, start: 0, end: 1, encoder: encoder)
        }

        if has("resize") {
            print("Image sizes")
            let r = try loadArrays(url: file("resize")), image = SDXLImages(pixels: r["pixels"]!).unitFloat
            for k in r.keys.sorted() {
                let p = k.split(separator: " ").map(String.init)
                guard p.count == 4, let m = TorchResize.Method(rawValue: p[0]) else { continue }
                check(k, TorchResize.resize(image, width: Int(p[2])!, height: Int(p[3])!, m, center: p[1] == "center"), r[k])
            }
        }
        if has("moss_ref") {
            print("MOSS")
            var c = MossConfig()
            c.dim = 256; c.ffnDim = 96; c.numHeads = 2; c.numLayers = 3; c.textDim = 32
            let r = try loadArrays(url: file("moss_ref")), m = try MossTransformer.load(file("moss"), config: c)
            let x = r["x"]!, ctx = r["ctx"]!, refs = [r["r0"]!, r["r1"]!], t = ctx.dim(1), bias = r["weights"]!.reshaped(-1).asArray(Float.self)
            func go(_ refs: [MLXArray] = [], _ method: String = "", bias: [Float]? = nil, control: MLXArray? = nil) -> MLXArray {
                var e = MossTransformer.Extras()
                e.textBias = bias
                e.control = control.flatMap { m.controlTokens($0) }
                var kv: [MossKV]?
                switch method {
                case "index", "index_timestep_zero": e.offset = -t; e.joint = refs; e.jointAtZero = method != "index"
                case "index_timestep_zero_isolated": e.offset = -t; kv = m.referenceKeysValues(refs)
                case "index_timestep_zero_text_start": kv = m.referenceKeysValues(refs)
                default: break
                }
                return m(x, timestep: 700, context: ctx, skipLayers: [], reference: kv, extras: e)
            }
            for wide in ["", "wide "] {
                if !wide.isEmpty { m.controlEmbedder = try MossModel.controlEmbedder(file("moss_control")) }
                check(wide + "plain", go(), r[wide + "plain"])
                check(wide + "bias", go(bias: bias), r[wide + "bias"])
                for n in ["index", "index_timestep_zero", "index_timestep_zero_isolated", "index_timestep_zero_text_start"] {
                    check(wide + n, go(refs, n), r[wide + n])
                    check(wide + n + " bias", go(refs, n, bias: bias), r[wide + n + " bias"])
                }
            }
            check("wide control", go(control: r["control"]! * 0.7), r["wide control"])
            check("wide control ref", go([refs[0]], "index_timestep_zero", control: r["control"]!), r["wide control ref"])
        }
        if has("krea2_ref") {
            print("Krea 2")
            let r = try loadArrays(url: file("krea2_ref")), a = try Krea2ControlInput(lora: file("krea2_control"), latents: r["z"]!)
            check("Image 0", a.tokens(index: 0, height: 18, width: 12), r["tokens 0"])
            check("Image 1", a.tokens(index: 1, height: 18, width: 12), r["tokens 1"])
            check("different size", try Krea2ControlInput(lora: file("krea2_control"), latents: r["z2"]!).tokens(index: 0, height: 18, width: 12), r["tokens resized"])
        }
        if has("zimage_ref") {
            print("Z-Image")
            let r = try loadArrays(url: file("zimage_ref")), m = try ZImageTransformer(url: file("zimage"))
            check("without", m(r["x"]!, sigma: 0.6, context: r["ctx"]!), r["plain"])
            for k in ["v1", "lite", "union20", "union21"] where has("zimage_" + k) {
                let net = try FlowControlFile.load(file("zimage_" + k))
                for kind in k == "v1" ? ["image"] : ["image", "all", "inpaint"] {
                    let run = try control(net, r, kind, one: true, factor: 8, channels: 16).run(width: 96, height: 144) { Float(1 - $0) }
                    check("\(k) \(kind) input", run.condition, r["\(k) \(kind) condition"])
                    check("\(k) \(kind)", m(r["x"]!, sigma: 0.6, context: r["ctx"]!, controls: [(net as! ZImageControlNet, run.one(0), run.strength)]), r["\(k) \(kind)"])
                }
                Memory.clearCache()
            }
        }
        if has("qwen21_ref") {
            print("Qwen Image 2.1")
            let r = try loadArrays(url: file("qwen21_ref")), m = try Qwen21Transformer(url: file("qwen21")), skip = Set(5 ..< 32)
            let net = try FlowControlFile.load(file("qwen21_control"))
            let x = r["x"]!, ctx = r["ctx"]!
            func go(_ refs: Bool, _ c: [(net: Qwen21ControlNet, condition: MLXArray, strength: Float)]) -> MLXArray {
                refs ? m.edit(x, sigma: 0.5, context: ctx, references: [r["r0"]!, r["r1"]!], slots: [3, 7],
                              cache: Qwen21PrefixCache(context: ctx, skip: skip, keeps: false), controls: c)
                    : m(x, sigma: 0.5, context: ctx, skipLayers: skip, controls: c)
            }
            for refs in [false, true] {
                let tag = refs ? "ref " : ""
                check(tag + "without", go(refs, []), r[tag + "plain"])
                for kind in ["image", "all"] {
                    let run = try control(net, r, kind, one: false, factor: 16, channels: 64).run(width: 112, height: 160) { Float(1 - $0) }
                    if !refs { check("\(kind) input", run.condition, r[kind + " condition"]) }
                    check(tag + kind, go(refs, [(net as! Qwen21ControlNet, run.one(0), run.strength)]), r[tag + kind])
                }
            }
        }
    }
}
