// Upscale models for ComfyUI's UpscaleModelLoader / ImageUpscaleWithModel: ESRGAN / Real-ESRGAN (RRDBNet, old
// "model.N" and new "conv_first/body" key names, pixel-unshuffle variants), Real-ESRGAN Compact (SRVGGNetCompact) and SPAN,
// following spandrel. Tiled like comfy.utils.tiled_scale (512 tiles, 32 overlap, feathered blend).

import Foundation
import MLX

public final class UpscaleModel {
    enum Arch { case rrdb, compact, span(SPANUpscaler) }
    let arch: Arch
    var w: [String: MLXArray] = [:]
    public let scale: Int
    var unshuffle = 1          // pixel-unshuffle factor at the input (Real-ESRGAN x2 / x1)
    var upsamples = 2          // nearest ×2 stages in RRDB
    var blocks = 0
    var compactConvs = 0
    var compactUpscale = 4

    public init(url: URL) throws {
        var sd: [String: MLXArray]
        if url.pathExtension.lowercased() == "safetensors" { sd = try loadArrays(url: url) } else { sd = try PthReader.load(url) }
        for k in Array(sd.keys) where k.hasPrefix("module.") { sd[String(k.dropFirst(7))] = sd.removeValue(forKey: k) }
        // to MLX layout: conv weights [O, I, kh, kw] -> [O, kh, kw, I]
        func conv(_ a: MLXArray) -> MLXArray { a.ndim == 4 ? a.transposed(0, 2, 3, 1).asType(.float32) : a.asType(.float32) }
        if sd["conv_first.weight"] != nil || sd["model.0.weight"] != nil && sd["model.1.sub.0.RDB1.conv1.0.weight"] != nil {
            arch = .rrdb
            if sd["conv_first.weight"] != nil {
                // Real-ESRGAN (body.N.rdbK, conv_body, conv_upN, conv_hr) and original ESRGAN (RRDB_trunk, trunk_conv, upconvN, HRconv)
                for (k, v) in sd {
                    var n = k.replacingOccurrences(of: ".rdb", with: ".RDB").replacingOccurrences(of: "RRDB_trunk.", with: "body.")
                    for (a, b) in [("trunk_conv.", "conv_body."), ("upconv1.", "conv_up1."), ("upconv2.", "conv_up2."), ("upconv3.", "conv_up3."), ("HRconv.", "conv_hr.")] where n.hasPrefix(a) {
                        n = b + n.dropFirst(a.count)
                    }
                    w[n] = conv(v)
                }
                for k in Array(sd.keys) where k.hasPrefix("RRDB_trunk.") { sd[k.replacingOccurrences(of: "RRDB_trunk.", with: "body.").replacingOccurrences(of: ".RDB", with: ".rdb")] = sd[k] }
                var n = 0
                while sd["body.\(n).rdb1.conv1.weight"] != nil { n += 1 }
                blocks = n
                upsamples = sd["conv_up3.weight"] != nil ? 3 : 2
            } else {
                // old ESRGAN: model.0 conv_first, model.1.sub.N RRDBs + sub.<last> trunk conv, then upconvs, HR conv, last conv
                var n = 0
                while sd["model.1.sub.\(n).RDB1.conv1.0.weight"] != nil { n += 1 }
                blocks = n
                w["conv_first.weight"] = conv(sd["model.0.weight"]!); w["conv_first.bias"] = conv(sd["model.0.bias"]!)
                w["conv_body.weight"] = conv(sd["model.1.sub.\(n).weight"]!); w["conv_body.bias"] = conv(sd["model.1.sub.\(n).bias"]!)
                for b in 0 ..< n { for r in 1 ... 3 { for c in 1 ... 5 {
                    let src = "model.1.sub.\(b).RDB\(r).conv\(c).0", dst = "body.\(b).RDB\(r).conv\(c)"
                    w[dst + ".weight"] = conv(sd[src + ".weight"]!); w[dst + ".bias"] = conv(sd[src + ".bias"]!)
                } } }
                let idx = sd.keys.compactMap { k -> Int? in
                    let p = k.split(separator: ".")
                    guard p.count == 3, p[0] == "model", p[2] == "weight", let i = Int(p[1]), i > 1 else { return nil }
                    return i
                }.sorted()
                guard idx.count >= 2 else { throw SDXLError.unsupported("Unknown ESRGAN format: \(url.lastPathComponent)") }
                let ups = Array(idx.dropLast(2))
                upsamples = ups.count
                for (j, i) in ups.enumerated() { w["conv_up\(j + 1).weight"] = conv(sd["model.\(i).weight"]!); w["conv_up\(j + 1).bias"] = conv(sd["model.\(i).bias"]!) }
                w["conv_hr.weight"] = conv(sd["model.\(idx[idx.count - 2]).weight"]!); w["conv_hr.bias"] = conv(sd["model.\(idx[idx.count - 2]).bias"]!)
                w["conv_last.weight"] = conv(sd["model.\(idx.last!).weight"]!); w["conv_last.bias"] = conv(sd["model.\(idx.last!).bias"]!)
            }
            for k in ["conv_first", "conv_body", "conv_hr", "conv_last"] + (0 ..< upsamples).map({ "conv_up\($0 + 1)" }) where w[k + ".weight"] == nil {
                throw SDXLError.unsupported("Unknown ESRGAN variant (missing \(k)): \(url.lastPathComponent)")
            }
            let inCh = w["conv_first.weight"]!.dim(3)
            unshuffle = inCh == 12 ? 2 : inCh == 48 ? 4 : 1
            scale = (1 << upsamples) / unshuffle
        } else if sd["body.0.weight"] != nil, sd["body.1.weight"]?.ndim == 1 || sd["body.1.weight"] != nil {
            // SRVGGNetCompact: body.0 conv, (body.2k+1 PReLU, body.2k+2 conv)…, last conv -> pixel shuffle
            arch = .compact
            for (k, v) in sd { w[k] = conv(v) }
            var n = 0
            while sd["body.\(n).weight"] != nil { n += 1 }
            compactConvs = n
            let outCh = sd["body.\(n - 1).weight"]!.dim(0)
            compactUpscale = Int(Double(outCh / 3).squareRoot().rounded())
            scale = compactUpscale
        } else if sd["conv_1.sk.weight"] != nil, sd["block_1.c1_r.sk.weight"] != nil {
            let model = try SPANUpscaler(sd)
            arch = .span(model)
            scale = model.scale
        } else {
            throw SDXLError.unsupported("Unsupported upscaler. Expected ESRGAN, Real-ESRGAN, Compact or SPAN: \(url.lastPathComponent)")
        }
        for v in w.values { eval(v) }
    }

    func c(_ x: MLXArray, _ name: String) -> MLXArray {
        conv2d(x, w[name + ".weight"]!, padding: 1) + w[name + ".bias"]!
    }
    func lrelu(_ x: MLXArray) -> MLXArray { maximum(x, 0.2 * x) }
    func up2(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0), h = x.dim(1), ww = x.dim(2), ch = x.dim(3)
        return broadcast(x.reshaped(b, h, 1, ww, 1, ch), to: [b, h, 2, ww, 2, ch]).reshaped(b, h * 2, ww * 2, ch)
    }
    /// NHWC pixel unshuffle (channel order c·r² + i·r + j like torch)
    func pixelUnshuffle(_ x: MLXArray, _ r: Int) -> MLXArray {
        let b = x.dim(0), h = x.dim(1), ww = x.dim(2), ch = x.dim(3)
        return x.reshaped(b, h / r, r, ww / r, r, ch).transposed(0, 1, 3, 5, 2, 4).reshaped(b, h / r, ww / r, ch * r * r)
    }
    func pixelShuffle(_ x: MLXArray, _ r: Int) -> MLXArray {
        let b = x.dim(0), h = x.dim(1), ww = x.dim(2), ch = x.dim(3) / (r * r)
        return x.reshaped(b, h, ww, ch, r, r).transposed(0, 1, 4, 2, 5, 3).reshaped(b, h * r, ww * r, ch)
    }

    /// [B, H, W, 3] float 0…1 -> [B, H·s, W·s, 3]
    func forward(_ x0: MLXArray) -> MLXArray {
        switch arch {
        case .span(let model):
            return pixelShuffle(model.forward(x0), scale)
        case .rrdb:
            var x = x0
            if unshuffle > 1 {
                let h = x.dim(1), ww = x.dim(2)
                let ph = (unshuffle - h % unshuffle) % unshuffle, pw = (unshuffle - ww % unshuffle) % unshuffle
                if ph > 0 || pw > 0 { x = padded(x, widths: [0, [0, ph], [0, pw], 0], mode: .edge) }
                x = pixelUnshuffle(x, unshuffle)
            }
            let feat = c(x, "conv_first")
            var body = feat
            for b in 0 ..< blocks {
                let inp = body
                var y = body
                for r in 1 ... 3 {
                    let p = "body.\(b).RDB\(r)."
                    let x1 = lrelu(c(y, p + "conv1"))
                    let x2 = lrelu(c(concatenated([y, x1], axis: -1), p + "conv2"))
                    let x3 = lrelu(c(concatenated([y, x1, x2], axis: -1), p + "conv3"))
                    let x4 = lrelu(c(concatenated([y, x1, x2, x3], axis: -1), p + "conv4"))
                    let x5 = c(concatenated([y, x1, x2, x3, x4], axis: -1), p + "conv5")
                    y = x5 * 0.2 + y
                }
                body = y * 0.2 + inp
                if b % 4 == 3 { eval(body) }
            }
            var f = feat + c(body, "conv_body")
            for u in stride(from: 1, through: upsamples, by: 1) { f = lrelu(c(up2(f), "conv_up\(u)")) }
            var out = c(lrelu(c(f, "conv_hr")), "conv_last")
            out = out[0..., ..<(x0.dim(1) * scale), ..<(x0.dim(2) * scale)]
            return out
        case .compact:
            var y = c(x0, "body.0")
            var k = 1
            while k < compactConvs {
                if let a = w["body.\(k).weight"], a.ndim == 1 {  // PReLU
                    y = maximum(y, 0) + a * minimum(y, 0)
                    k += 1
                } else {
                    y = c(y, "body.\(k)"); k += 1
                }
            }
            let out = pixelShuffle(y, compactUpscale)
            let base = broadcast(x0.reshaped(x0.dim(0), x0.dim(1), 1, x0.dim(2), 1, 3),
                                 to: [x0.dim(0), x0.dim(1), compactUpscale, x0.dim(2), compactUpscale, 3])
                .reshaped(x0.dim(0), x0.dim(1) * compactUpscale, x0.dim(2) * compactUpscale, 3)
            return out + base
        }
    }

    /// comfy.utils.tiled_scale: tiles of `tile` px with `overlap`, feathered blend; [B, H, W, 3] float 0…1
    public func upscale(_ img: MLXArray, tile: Int = 512, overlap: Int = 32, progress: ((Int, Int) -> Bool)? = nil) throws -> MLXArray {
        let b = img.dim(0), h = img.dim(1), ww = img.dim(2), s = scale
        if h <= tile && ww <= tile {
            let o = clip(forward(img), min: 0, max: 1)
            eval(o)
            if let progress, !progress(1, 1) { throw SDXLError.interrupted }
            return o
        }
        func starts(_ n: Int) -> [Int] { stride(from: 0, to: n, by: tile - overlap).map { max(0, min(n - overlap, $0)) } }
        let ys = starts(h), xs = starts(ww)
        var outs: [MLXArray] = []
        let total = ys.count * xs.count * b
        var done = 0
        for bi in 0 ..< b {
            var acc = MLXArray.zeros([h * s, ww * s, 3]), div = MLXArray.zeros([h * s, ww * s, 1])
            for y in ys { for x in xs {
                let th = min(tile, h - y), tw = min(tile, ww - x)
                let t = forward(img[bi ..< bi + 1, y ..< y + th, x ..< x + tw])[0]
                let feather = overlap * s
                var my = [Float](repeating: 1, count: th * s), mx = [Float](repeating: 1, count: tw * s)
                for k in 0 ..< min(feather, th * s) { let a = Float(k + 1) / Float(feather); my[k] *= a; my[th * s - 1 - k] *= a }
                for k in 0 ..< min(feather, tw * s) { let a = Float(k + 1) / Float(feather); mx[k] *= a; mx[tw * s - 1 - k] *= a }
                let m = MLXArray(my).reshaped(th * s, 1, 1) * MLXArray(mx).reshaped(1, tw * s, 1)
                acc[(y * s) ..< ((y + th) * s), (x * s) ..< ((x + tw) * s)] = acc[(y * s) ..< ((y + th) * s), (x * s) ..< ((x + tw) * s)] + t * m
                div[(y * s) ..< ((y + th) * s), (x * s) ..< ((x + tw) * s)] = div[(y * s) ..< ((y + th) * s), (x * s) ..< ((x + tw) * s)] + m
                eval(acc, div)
                Memory.clearCache()
                done += 1
                if let progress, !progress(done, total) { throw SDXLError.interrupted }
            } }
            outs.append(clip(acc / div, min: 0, max: 1).expandedDimensions(axis: 0))
        }
        return concatenated(outs, axis: 0)
    }
}
