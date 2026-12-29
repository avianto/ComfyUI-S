// ComfyUI-Inpaint-CropAndStitch (lquesada): InpaintCropImproved / InpaintStitchImproved. Follows the pack's
// GPU processor logic (max-pool expand, separable gaussian blur, iterative hole filling, crop_magic / stitch_magic);
// PIL resampling is approximated by our resizers.

import Foundation
import MLX
import SDXLEngine

struct InpaintStitch {
    var down: String, up: String
    var canvas: MLXArray          // [1, H, W, 3] float
    var cto: (x: Int, y: Int, w: Int, h: Int)
    var ctc: (x: Int, y: Int, w: Int, h: Int)
    var blendMask: MLXArray       // [1, h, w]
}

enum CropStitch {
    static func method(_ a: String) -> String {
        switch a { case "nearest": return "nearest-exact"; case "box": return "area"; case "hamming": return "bilinear"; default: return a }
    }
    static func rescaleI(_ x: MLXArray, _ w: Int, _ h: Int, _ a: String) -> MLXArray { resizeImage(x, width: max(1, w), height: max(1, h), method: method(a)) }
    static func rescaleM(_ m: MLXArray, _ w: Int, _ h: Int, _ a: String) -> MLXArray { clip(resizeMask(m, width: max(1, w), height: max(1, h), method: method(a)), min: 0, max: 1) }

    /// reflect padding along axis 1 and 2 of [1, H, W]
    static func padReflect(_ m: MLXArray, _ p: Int, axis: Int) -> MLXArray {
        let n = m.dim(axis)
        guard p > 0 else { return m }
        if p >= n {  // replicate
            let first = m.take(MLXArray([Int32(0)]), axis: axis), last = m.take(MLXArray([Int32(n - 1)]), axis: axis)
            return concatenated([repeated(first, count: p, axis: axis), m, repeated(last, count: p, axis: axis)], axis: axis)
        }
        let before = m.take(MLXArray((1 ... p).reversed().map { Int32($0) }), axis: axis)
        let after = m.take(MLXArray((1 ... p).map { Int32(n - 1 - $0) }), axis: axis)
        return concatenated([before, m, after], axis: axis)
    }
    static func expand(_ m: MLXArray, _ pixels: Int) -> MLXArray {
        guard pixels > 0 else { return m }
        let sigma = Double(pixels) / 4
        var k = Int((sigma * 1.5 + 1).rounded(.up))
        if k % 2 == 0 { k += 1 }
        let p = k / 2
        let h = m.dim(1), w = m.dim(2)
        let x = padReflect(padReflect(m, p, axis: 1), p, axis: 2)
        var rows = x[0..., 0 ..< h, 0...]
        for d in 1 ..< k { rows = maximum(rows, x[0..., d ..< d + h, 0...]) }
        var out = rows[0..., 0..., 0 ..< w]
        for d in 1 ..< k { out = maximum(out, rows[0..., 0..., d ..< d + w]) }
        return out
    }
    static func blur(_ m: MLXArray, _ pixels: Double) -> MLXArray {
        guard pixels > 0 else { return m }
        let sigma = pixels / 4
        let k = 2 * Int(4 * sigma + 0.5) + 1
        let r = k / 2
        var wts = (0 ..< k).map { exp(-0.5 * pow((Double($0) - Double(k - 1) / 2) / sigma, 2)) }
        let sum = wts.reduce(0, +)
        wts = wts.map { $0 / sum }
        func pass(_ a: MLXArray, _ axis: Int) -> MLXArray {
            let n = a.dim(axis)
            let p = padReflect(a, r, axis: axis)
            var out = MLXArray.zeros(a.shape)
            for (i, wt) in wts.enumerated() {
                out = out + (axis == 1 ? p[0..., i ..< i + n, 0...] : p[0..., 0..., i ..< i + n]) * Float(wt)
            }
            return out
        }
        return clip(pass(pass(m, 2), 1), min: 0, max: 1)
    }

    /// scipy binary_closing (3×3, border 1) + binary_fill_holes, iterated over thresholds; mask [1, H, W]
    static func fillHoles(_ m: MLXArray) -> MLXArray {
        let h = m.dim(1), w = m.dim(2)
        var a = m.asType(.float32).asArray(Float.self)
        func dilate(_ b: [Bool], border: Bool) -> [Bool] {
            var o = [Bool](repeating: false, count: h * w)
            for y in 0 ..< h { for x in 0 ..< w {
                var v = false
                for dy in -1 ... 1 { for dx in -1 ... 1 {
                    let yy = y + dy, xx = x + dx
                    if yy < 0 || yy >= h || xx < 0 || xx >= w { if border { v = true } } else if b[yy * w + xx] { v = true }
                } }
                o[y * w + x] = v
            } }
            return o
        }
        func erode(_ b: [Bool], border: Bool) -> [Bool] {
            var o = [Bool](repeating: false, count: h * w)
            for y in 0 ..< h { for x in 0 ..< w {
                var v = true
                for dy in -1 ... 1 { for dx in -1 ... 1 {
                    let yy = y + dy, xx = x + dx
                    if yy < 0 || yy >= h || xx < 0 || xx >= w { if !border { v = false } } else if !b[yy * w + xx] { v = false }
                } }
                o[y * w + x] = v
            } }
            return o
        }
        func fill(_ b: [Bool]) -> [Bool] {
            // background reachable from the border (4-connectivity) stays background
            var outside = [Bool](repeating: false, count: h * w)
            var stack: [Int] = []
            for x in 0 ..< w { stack.append(x); stack.append((h - 1) * w + x) }
            for y in 0 ..< h { stack.append(y * w); stack.append(y * w + w - 1) }
            while let i = stack.popLast() {
                if outside[i] || b[i] { continue }
                outside[i] = true
                let y = i / w, x = i % w
                if y > 0 { stack.append(i - w) }; if y < h - 1 { stack.append(i + w) }
                if x > 0 { stack.append(i - 1) }; if x < w - 1 { stack.append(i + 1) }
            }
            return outside.map { !$0 }
        }
        for t: Float in [1, 0.99, 0.97, 0.95, 0.93, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1] {
            let th = a.map { $0 >= t }
            let filled = fill(erode(dilate(th, border: true), border: true))
            for i in 0 ..< a.count where filled[i] { a[i] = max(a[i], t) }
        }
        return MLXArray(a, [1, h, w])
    }

    static func box(_ m: MLXArray) -> (Int, Int, Int, Int)? {
        let any = m[0] .> 0
        let rows = any.any(axis: 1).asArray(Bool.self), cols = any.any(axis: 0).asArray(Bool.self)
        guard let y0 = rows.firstIndex(of: true), let y1 = rows.lastIndex(of: true), let x0 = cols.firstIndex(of: true), let x1 = cols.lastIndex(of: true) else { return nil }
        return (x0, y0, x1 - x0 + 1, y1 - y0 + 1)
    }

    static func crop(image: MLXArray, mask: MLXArray, ctx: (Int, Int, Int, Int), target tw0: Int, _ th0: Int, padding: Int, down: String, up: String, resize: Bool)
        -> (canvas: MLXArray, cto: (Int, Int, Int, Int), cropped: MLXArray, croppedMask: MLXArray, ctc: (Int, Int, Int, Int)) {
        let (x, y, w, h) = ctx
        let imageH = image.dim(1), imageW = image.dim(2)
        var tw = tw0, th = th0
        if tw <= 0 || th <= 0 || w <= 0 || h <= 0 {
            var ci = image, cm = mask
            if resize && tw > 0 && th > 0 { ci = rescaleI(ci, tw, th, down); cm = rescaleM(cm, tw, th, down) }
            return (image, (0, 0, imageW, imageH), ci, cm, (0, 0, imageW, imageH))
        }
        if padding != 0 { tw = Int((Double(tw) / Double(padding)).rounded(.up)) * padding; th = Int((Double(th) / Double(padding)).rounded(.up)) * padding }
        let target = Double(tw) / Double(th)
        var nx: Int, ny: Int, nw: Int, nh: Int
        func fit(_ pos: inout Int, _ size: Int, _ limit: Int) {
            if pos < 0 {
                if pos + size - pos <= limit { pos = 0 } else { pos = -((size - limit) / 2) }
            } else if pos + size > limit {
                let over = pos + size - limit
                if pos - over >= 0 { pos -= over } else { pos = -((size - limit) / 2) }
            }
        }
        if Double(w) / Double(h) < target {
            nw = Int(Double(h) * target); nh = h; nx = x - (nw - w) / 2; ny = y
            fit(&nx, nw, imageW)
        } else {
            nw = w; nh = Int(Double(w) / target); nx = x; ny = y - (nh - h) / 2
            fit(&ny, nh, imageH)
        }
        if !resize {
            if nw < tw { nx -= (tw - nw) / 2; nw = tw; fit(&nx, nw, imageW) }
            if nh < th { ny -= (th - nh) / 2; nh = th; fit(&ny, nh, imageH) }
        }
        let left = nx < 0 ? -nx : 0, right = nx + nw > imageW ? nx + nw - imageW : 0
        let upP = ny < 0 ? -ny : 0, downP = ny + nh > imageH ? ny + nh - imageH : 0
        let canvas = padEdge(image, top: upP, bottom: downP, left: left, right: right)
        let canvasMask = padded(mask, widths: [0, [upP, downP], [left, right]], value: MLXArray(Float(1)))
        let ctc = (nx + left, ny + upP, nw, nh)
        var ci = canvas[0..., ctc.1 ..< ctc.1 + nh, ctc.0 ..< ctc.0 + nw]
        var cm = canvasMask[0..., ctc.1 ..< ctc.1 + nh, ctc.0 ..< ctc.0 + nw]
        if resize {
            let a = tw > nw || th > nh ? up : down
            ci = rescaleI(ci, tw, th, a); cm = rescaleM(cm, tw, th, a)
        }
        return (canvas, (left, upP, imageW, imageH), ci, cm, ctc)
    }

    static func stitch(_ s: InpaintStitch, _ inpainted: MLXArray) -> MLXArray {
        var canvas = s.canvas
        let ctcW = max(1, s.ctc.w), ctcH = max(1, s.ctc.h)
        let a = ctcW > inpainted.dim(2) || ctcH > inpainted.dim(1) ? s.up : s.down
        var ri = rescaleI(inpainted, ctcW, ctcH, a)
        var rm = rescaleM(s.blendMask, ctcW, ctcH, a)
        let ch = canvas.dim(1), cw = canvas.dim(2)
        let y1 = max(0, min(ch, s.ctc.y)), y2 = max(0, min(ch, s.ctc.y + ctcH)), x1 = max(0, min(cw, s.ctc.x)), x2 = max(0, min(cw, s.ctc.x + ctcW))
        if y2 > y1 && x2 > x1 {
            let oy = y1 - s.ctc.y, ox = x1 - s.ctc.x
            ri = ri[0..., oy ..< oy + (y2 - y1), ox ..< ox + (x2 - x1)]
            rm = rm[0..., oy ..< oy + (y2 - y1), ox ..< ox + (x2 - x1)]
            let m = rm.expandedDimensions(axis: -1)
            canvas[0..., y1 ..< y2, x1 ..< x2] = m * ri + (1 - m) * canvas[0..., y1 ..< y2, x1 ..< x2]
        }
        let oy1 = max(0, min(ch, s.cto.y)), oy2 = max(0, min(ch, s.cto.y + s.cto.h)), ox1 = max(0, min(cw, s.cto.x)), ox2 = max(0, min(cw, s.cto.x + s.cto.w))
        return canvas[0..., oy1 ..< oy2, ox1 ..< ox2]
    }
}

func inpaintCropStitchNodes() -> [NodeDef] {
    let module = "custom_nodes.comfyui-inpaint-cropandstitch"
    let algos: [String] = ["nearest", "bilinear", "bicubic", "lanczos", "box", "hamming"]
    let maxRes = 16384
    let crop = NodeDef(
        name: "InpaintCropImproved", displayName: "✂️ Inpaint Crop (Improved)", category: "inpaint", pythonModule: module,
        description: "Crops an image around a mask for inpainting, the optional context mask defines an extra area to keep for the context.",
        required: [
            ("image", ["IMAGE"]),
            ("downscale_algorithm", [algos, ["default": "bilinear"]]),
            ("upscale_algorithm", [algos, ["default": "bicubic"]]),
            ("preresize", ["BOOLEAN", ["default": false, "tooltip": "Resize the original image before processing."]]),
            ("preresize_mode", [["ensure minimum resolution", "ensure maximum resolution", "ensure minimum and maximum resolution"], ["default": "ensure minimum resolution"]]),
            ("preresize_min_width", ["INT", ["default": 1024, "min": 0, "max": maxRes, "step": 1]]),
            ("preresize_min_height", ["INT", ["default": 1024, "min": 0, "max": maxRes, "step": 1]]),
            ("preresize_max_width", ["INT", ["default": maxRes, "min": 0, "max": maxRes, "step": 1]]),
            ("preresize_max_height", ["INT", ["default": maxRes, "min": 0, "max": maxRes, "step": 1]]),
            ("mask_fill_holes", ["BOOLEAN", ["default": true, "tooltip": "Mark as masked any areas fully enclosed by mask."]]),
            ("mask_expand_pixels", ["INT", ["default": 0, "min": 0, "max": maxRes, "step": 1, "tooltip": "Expand the mask by a certain amount of pixels before processing."]]),
            ("mask_invert", ["BOOLEAN", ["default": false, "tooltip": "Invert mask so that anything masked will be kept."]]),
            ("mask_blend_pixels", ["INT", ["default": 32, "min": 0, "max": 256, "step": 1, "tooltip": "How many pixels to blend into the original image."]]),
            ("mask_hipass_filter", ["FLOAT", ["default": 0.1, "min": 0, "max": 1, "step": 0.01, "tooltip": "Ignore mask values lower than this value."]]),
            ("extend_for_outpainting", ["BOOLEAN", ["default": false, "tooltip": "Extend the image for outpainting."]]),
            ("extend_up_factor", ["FLOAT", ["default": 1.0, "min": 0.01, "max": 100.0, "step": 0.01]]),
            ("extend_down_factor", ["FLOAT", ["default": 1.0, "min": 0.01, "max": 100.0, "step": 0.01]]),
            ("extend_left_factor", ["FLOAT", ["default": 1.0, "min": 0.01, "max": 100.0, "step": 0.01]]),
            ("extend_right_factor", ["FLOAT", ["default": 1.0, "min": 0.01, "max": 100.0, "step": 0.01]]),
            ("context_from_mask_extend_factor", ["FLOAT", ["default": 1.2, "min": 1.0, "max": 100.0, "step": 0.01, "tooltip": "Grow the context area from the mask by a certain factor in every direction. For example, 1.5 grabs extra 50% up, down, left, and right as context."]]),
            ("output_resize_to_target_size", ["BOOLEAN", ["default": true, "tooltip": "Force a specific resolution for sampling."]]),
            ("output_target_width", ["INT", ["default": 512, "min": 64, "max": maxRes, "step": 1]]),
            ("output_target_height", ["INT", ["default": 512, "min": 64, "max": maxRes, "step": 1]]),
            ("output_padding", [["0", "8", "16", "32", "64", "128", "256", "512"], ["default": "32"]]),
            ("device_mode", [["cpu (compatible)", "gpu (much faster)"], ["default": "cpu (compatible)"]]),
        ],
        optional: [("mask", ["MASK"]), ("optional_context_mask", ["MASK"])],
        outputs: ["STITCHER", "IMAGE", "MASK"], outputNames: ["stitcher", "cropped_image", "cropped_mask"],
        run: { inputs, _ in
            let img = imageFloat(try imageInput(inputs, "image"))
            func b(_ k: String, _ d: Bool) -> Bool { asBool(inputs[k]) ?? d }
            func i(_ k: String, _ d: Int) -> Int { asInt(inputs[k]) ?? d }
            func f(_ k: String, _ d: Double) -> Double { asDouble(inputs[k]) ?? d }
            let down = stringInput(inputs, "downscale_algorithm") ?? "bilinear", up = stringInput(inputs, "upscale_algorithm") ?? "bicubic"
            var resize = b("output_resize_to_target_size", true)
            var tw = max(1, i("output_target_width", 512)), th = max(1, i("output_target_height", 512))
            let padding = Int(stringInput(inputs, "output_padding") ?? "32") ?? 32
            let blendPx = max(0, i("mask_blend_pixels", 32))
            let H = img.dim(1), W = img.dim(2), B = img.dim(0)
            if B > 1 && !resize { resize = true; if tw <= 1 { tw = W }; if th <= 1 { th = H } }
            func prepMask(_ k: String) -> MLXArray {
                guard var m = maskInput(inputs, k) else { return MLXArray.zeros([1, H, W]) }
                if m.dim(1) != H || m.dim(2) != W { m = m.max().item(Float.self) == 0 ? MLXArray.zeros([m.dim(0), H, W]) : CropStitch.rescaleM(m, W, H, "bilinear") }
                return m
            }
            let mask = prepMask("mask"), ctxMask = prepMask("optional_context_mask")
            var stitches: [InpaintStitch] = []
            var images: [MLXArray] = [], masks: [MLXArray] = []
            for bi in 0 ..< max(B, mask.dim(0)) {
                var im = img[(bi % B) ..< (bi % B) + 1], m = mask[(bi % mask.dim(0)) ..< (bi % mask.dim(0)) + 1]
                var om = ctxMask[(bi % ctxMask.dim(0)) ..< (bi % ctxMask.dim(0)) + 1]
                if b("preresize", false) {
                    let mode = stringInput(inputs, "preresize_mode") ?? "ensure minimum resolution"
                    let cw = Double(im.dim(2)), ch = Double(im.dim(1))
                    let minW = Double(i("preresize_min_width", 1024)), minH = Double(i("preresize_min_height", 1024))
                    let maxW = Double(i("preresize_max_width", maxRes)), maxH = Double(i("preresize_max_height", maxRes))
                    var nw = 0, nh = 0, algo = up, maskAlgo = "nearest"
                    if mode == "ensure minimum resolution", !(cw >= minW && ch >= minH) {
                        let sf = max(minW / cw, minH / ch); nw = Int((cw * sf).rounded(.up)); nh = Int((ch * sf).rounded(.up)); maskAlgo = "bilinear"
                    } else if mode == "ensure maximum resolution", !(cw <= maxW && ch <= maxH) {
                        let sf = min(maxW / cw, maxH / ch); nw = Int(cw * sf); nh = Int(ch * sf); algo = down
                    } else if mode == "ensure minimum and maximum resolution", !(minW <= cw && cw <= maxW && minH <= ch && ch <= maxH) {
                        let smin = max(minW / cw, minH / ch), smax = min(maxW / cw, maxH / ch)
                        let sf = smin > 1 ? smin : smax
                        algo = smin > 1 ? up : down
                        if sf >= 1 { nw = Int((cw * sf).rounded(.up)); nh = Int((ch * sf).rounded(.up)) } else { nw = Int(cw * sf); nh = Int(ch * sf) }
                    }
                    if nw > 0 {
                        im = CropStitch.rescaleI(im, nw, nh, algo); m = CropStitch.rescaleM(m, nw, nh, maskAlgo); om = CropStitch.rescaleM(om, nw, nh, maskAlgo)
                    }
                }
                let hp = Float(f("mask_hipass_filter", 0.1))
                if hp >= 0.01 { m = MLX.where(m .< hp, MLXArray(Float(0)), m); om = MLX.where(om .< hp, MLXArray(Float(0)), om) }
                if b("mask_fill_holes", true) { m = CropStitch.fillHoles(m) }
                m = CropStitch.expand(m, max(0, i("mask_expand_pixels", 0)))
                if b("mask_invert", false) { m = 1 - m }
                if blendPx > 0 { m = CropStitch.blur(CropStitch.expand(m, blendPx), Double(blendPx) * 0.5) }
                if b("extend_for_outpainting", false) {
                    let h0 = im.dim(1), w0 = im.dim(2)
                    let fu = f("extend_up_factor", 1), fd = f("extend_down_factor", 1), fl = f("extend_left_factor", 1), fr = f("extend_right_factor", 1)
                    let nh = Int(Double(h0) * (fu + fd - 1)), nw = Int(Double(w0) * (fl + fr - 1))
                    let upP = Int(Double(h0) * (fu - 1)), leftP = Int(Double(w0) * (fl - 1))
                    let downP = nh - h0 - upP, rightP = nw - w0 - leftP
                    im = padEdge(im, top: max(0, upP), bottom: max(0, downP), left: max(0, leftP), right: max(0, rightP))
                    m = padded(m, widths: [0, [max(0, upP), max(0, downP)], [max(0, leftP), max(0, rightP)]], value: MLXArray(Float(1)))
                    om = padded(om, widths: [0, [max(0, upP), max(0, downP)], [max(0, leftP), max(0, rightP)]], value: MLXArray(Float(0)))
                }
                let ih = im.dim(1), iw = im.dim(2)
                var ctx = CropStitch.box(m) ?? (0, 0, iw, ih)
                let ef = max(1, f("context_from_mask_extend_factor", 1.2))
                if ef >= 1.01 {
                    let gx = Int((Double(ctx.2) * (ef - 1) / 2).rounded(.toNearestOrEven)), gy = Int((Double(ctx.3) * (ef - 1) / 2).rounded(.toNearestOrEven))
                    let nx = max(0, ctx.0 - gx), ny = max(0, ctx.1 - gy)
                    ctx = (nx, ny, min(iw, ctx.0 + ctx.2 + gx) - nx, min(ih, ctx.1 + ctx.3 + gy) - ny)
                }
                if let o = CropStitch.box(om) {
                    let nx = min(ctx.0, o.0), ny = min(ctx.1, o.1)
                    ctx = (nx, ny, max(ctx.0 + ctx.2, o.0 + o.2) - nx, max(ctx.1 + ctx.3, o.1 + o.3) - ny)
                }
                let r = CropStitch.crop(image: im, mask: m, ctx: ctx, target: resize ? tw : ctx.2, resize ? th : ctx.3, padding: padding, down: down, up: up, resize: resize)
                let blendMask = blendPx > 0 ? CropStitch.blur(r.croppedMask, Double(blendPx) * 0.5) : r.croppedMask
                eval(r.canvas, r.cropped, r.croppedMask, blendMask)
                stitches.append(InpaintStitch(down: down, up: up, canvas: r.canvas, cto: (r.cto.0, r.cto.1, r.cto.2, r.cto.3), ctc: (r.ctc.0, r.ctc.1, r.ctc.2, r.ctc.3), blendMask: blendMask))
                images.append(r.cropped); masks.append(r.croppedMask)
            }
            return NodeResult(outputs: [.stitcher(stitches), .images(imagesFrom(concatenated(images, axis: 0))), .mask(concatenated(masks, axis: 0))])
        })
    let stitch = NodeDef(
        name: "InpaintStitchImproved", displayName: "✂️ Inpaint Stitch (Improved)", category: "inpaint", pythonModule: module,
        description: "Stitches an image cropped with Inpaint Crop back into the original image",
        required: [("stitcher", ["STITCHER"]), ("inpainted_image", ["IMAGE"])],
        outputs: ["IMAGE"], outputNames: ["image"],
        run: { inputs, _ in
            guard case .stitcher(let st)? = inputs["stitcher"] as? Value, !st.isEmpty else { throw NodeError("Connect Inpaint Crop (Improved) to stitcher.") }
            let img = imageFloat(try imageInput(inputs, "inpainted_image"))
            var outs: [MLXArray] = []
            for bi in 0 ..< img.dim(0) { outs.append(CropStitch.stitch(st[st.count == 1 ? 0 : bi % st.count], img[bi ..< bi + 1])) }
            return NodeResult(outputs: [.images(imagesFrom(concatenated(outs, axis: 0)))])
        })
    return [crop, stitch]
}
