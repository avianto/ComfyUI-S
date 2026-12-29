// Utility nodes: ComfyUI core image / mask / latent helpers and the most used helpers of the popular custom node packs
// (rgthree, KJNodes, Essentials, Easy-Use). Their object_info entries are the original definitions
// (Resources/comfy-core-nodes.json); the behaviour follows the Python sources.

import Foundation
import MLX
import SDXLEngine

typealias AddNode = (_ name: String, _ required: [String], _ outputNode: Bool,
                     _ run: @escaping (_ inputs: [String: Any], _ ctx: NodeContext) throws -> NodeResult) -> Void

// MARK: - Image / mask helpers

/// uint8 images -> float [B, H, W, 3] in 0…1
func imageFloat(_ i: SDXLImages) -> MLXArray { i.pixels.asType(.float32) / 255 }
/// float [B, H, W, C] 0…1 -> uint8 images (RGB)
func imagesFrom(_ f: MLXArray) -> SDXLImages {
    var x = f
    if x.ndim == 3 { x = x.expandedDimensions(axis: 0) }
    if x.dim(-1) == 1 { x = repeated(x, count: 3, axis: -1) }
    if x.dim(-1) > 3 { x = x[.ellipsis, ..<3] }
    return SDXLImages(pixels: (clip(x, min: 0, max: 1) * 255).round().asType(.uint8))
}
/// any mask -> [B, H, W] float
func maskBatch(_ m: MLXArray) -> MLXArray {
    var x = m.asType(.float32)
    while x.ndim < 3 { x = x.expandedDimensions(axis: 0) }
    if x.ndim > 3 { x = x.reshaped(-1, x.dim(-2), x.dim(-1)) }
    return x
}
func imageInput(_ inputs: [String: Any], _ key: String) throws -> SDXLImages {
    guard case .images(let i)? = inputs[key] as? Value else { throw NodeError("Missing \(key)") }
    return i
}
func maskInput(_ inputs: [String: Any], _ key: String) -> MLXArray? {
    if case .mask(let m)? = inputs[key] as? Value { return maskBatch(m) }
    return nil
}

/// comfy.utils.common_upscale for float [B, H, W, C]: nearest-exact / bilinear / area / bicubic / lanczos; crop "center"
func resizeImage(_ x: MLXArray, width: Int, height: Int, method: String, crop: String = "disabled") -> MLXArray {
    var a = x
    if crop == "center" {
        let ow = a.dim(2), oh = a.dim(1)
        let oldAspect = Double(ow) / Double(oh), newAspect = Double(width) / Double(height)
        var cx = 0, cy = 0
        if oldAspect > newAspect { cx = Int((Double(ow) - Double(ow) * (newAspect / oldAspect)) / 2) }
        else if oldAspect < newAspect { cy = Int((Double(oh) - Double(oh) * (oldAspect / newAspect)) / 2) }
        a = a[0..., cy ..< oh - cy, cx ..< ow - cx]
    }
    let h = a.dim(1), w = a.dim(2)
    if h == height && w == width { return a }
    switch method {
    case "nearest-exact", "nearest":
        let ys = MLXArray((0 ..< height).map { Int32(min(h - 1, Int((Double($0) + 0.5) * Double(h) / Double(height)))) })
        let xs = MLXArray((0 ..< width).map { Int32(min(w - 1, Int((Double($0) + 0.5) * Double(w) / Double(width)))) })
        return a.take(ys, axis: 1).take(xs, axis: 2)
    case "bilinear":
        // channels as batch for the mask helper
        let c = a.dim(3), b = a.dim(0)
        let planes = a.transposed(0, 3, 1, 2).reshaped(b * c, h, w)
        return MaskOps.bilinear(planes, height: height, width: width).reshaped(b, c, height, width).transposed(0, 2, 3, 1)
    case "area":
        let c = a.dim(3), b = a.dim(0)
        let planes = a.transposed(0, 3, 1, 2).reshaped(b * c, h, w)
        let out = (0 ..< b * c).map { MaskOps.area(planes[$0 ..< $0 + 1], height: height, width: width) }
        return concatenated(out, axis: 0).reshaped(b, c, height, width).transposed(0, 2, 3, 1)
    default:  // as torch / Pillow: other filters ring differently at hard edges (Krea 2 Inpaint Edit then keeps part of the black mask)
        return TorchResize.resize(a, width: width, height: height, method == "bicubic" ? .bicubic : .lanczos, center: false)
    }
}
/// The same for 8-bit images
func resized(_ img: SDXLImages, width: Int, height: Int, method: String) -> SDXLImages {
    (width, height) == (img.width, img.height) ? img : imagesFrom(resizeImage(imageFloat(img), width: width, height: height, method: method))
}
func resizeMask(_ m: MLXArray, width: Int, height: Int, method: String = "bilinear") -> MLXArray {
    resizeImage(maskBatch(m).expandedDimensions(axis: -1), width: width, height: height, method: method == "lanczos" || method == "bicubic" ? "bilinear" : method)[.ellipsis, 0]
}

/// torchvision gaussian_blur on [B, H, W] (kernel size k, sigma default 0.3·((k−1)·0.5−1)+0.8, reflect padding)
func gaussianBlur(_ m: MLXArray, kernel k0: Int, sigma: Double? = nil) -> MLXArray {
    var k = k0
    if k % 2 == 0 { k += 1 }
    guard k >= 3 else { return m }
    let s = sigma ?? (0.3 * ((Double(k) - 1) * 0.5 - 1) + 0.8)
    let r = k / 2
    var wts = (0 ..< k).map { exp(-pow(Double($0 - r), 2) / (2 * s * s)) }
    let sum = wts.reduce(0, +)
    wts = wts.map { $0 / sum }
    func blur(_ a: MLXArray, axis: Int) -> MLXArray {
        let n = a.dim(axis)
        guard n > r else { return a }
        let before = (1 ... r).reversed().map { a.take(MLXArray([Int32($0)]), axis: axis) }
        let after = (1 ... r).map { a.take(MLXArray([Int32(n - 1 - $0)]), axis: axis) }
        let p = concatenated(before + [a] + after, axis: axis)
        var out = MLXArray.zeros(a.shape)
        for (i, wt) in wts.enumerated() {
            let sl = axis == 1 ? p[0..., i ..< i + n, 0...] : p[0..., 0..., i ..< i + n]
            out = out + sl * Float(wt)
        }
        return out
    }
    return blur(blur(maskBatch(m), axis: 1), axis: 2)
}

/// grey dilation / erosion with a 3×3 cross (tapered) or square footprint, `n` times; [B, H, W]
func morph(_ m: MLXArray, steps n: Int, tapered: Bool) -> MLXArray {
    var x = maskBatch(m)
    let erode = n < 0
    for _ in 0 ..< abs(n) {
        let h = x.dim(1), w = x.dim(2)
        let fill = MLXArray(Float(erode ? 1e9 : -1e9))
        let p = padded(x, widths: [[0, 0], [1, 1], [1, 1]], value: fill)
        var acc = x
        for dy in 0 ... 2 { for dx in 0 ... 2 where !(dy == 1 && dx == 1) {
            if tapered && dy != 1 && dx != 1 { continue }
            let s = p[0..., dy ..< dy + h, dx ..< dx + w]
            acc = erode ? minimum(acc, s) : maximum(acc, s)
        } }
        x = acc
    }
    return x
}

/// scipy grey dilation/erosion with a size×size square (MaskFix+)
func squareMorph(_ m: MLXArray, size: Int, erode: Bool) -> MLXArray {
    guard size > 1 else { return m }
    var x = maskBatch(m)
    let before = size / 2, after = size - 1 - before
    func pass(_ a: MLXArray, axis: Int) -> MLXArray {
        let n = a.dim(axis)
        let fill = MLXArray(Float(erode ? 1e9 : -1e9))
        var widths: [IntOrPair] = [0, 0, 0]
        widths[axis] = [before, after]
        let p = padded(a, widths: widths, value: fill)
        var acc = axis == 1 ? p[0..., 0 ..< n, 0...] : p[0..., 0..., 0 ..< n]
        for d in 1 ..< size {
            let s = axis == 1 ? p[0..., d ..< d + n, 0...] : p[0..., 0..., d ..< d + n]
            acc = erode ? minimum(acc, s) : maximum(acc, s)
        }
        return acc
    }
    x = pass(pass(x, axis: 1), axis: 2)
    return x
}

/// latent of any family resized (LatentUpscaleBy)
func scaleLatent(_ v: Value?, by f: Double, method: String) throws -> Value {
    switch v {
    case .latent(var l)?:
        let h = Int((Double(l.samples.dim(1)) * f).rounded()), w = Int((Double(l.samples.dim(2)) * f).rounded())
        l.samples = resizeImage(l.samples, width: w, height: h, method: method == "bislerp" ? "bilinear" : method == "bicubic" ? "bilinear" : method)
        l.noiseMask = nil
        return .latent(l)
    case .flowLatent(let z, let family, _)?:
        let h = Int((Double(z.dim(2)) * f).rounded()), w = Int((Double(z.dim(3)) * f).rounded())
        let nhwc = z.transposed(0, 2, 3, 1)
        let r = resizeImage(nhwc, width: w, height: h, method: method == "bislerp" || method == "bicubic" ? "bilinear" : method)
        return .flowLatent(r.transposed(0, 3, 1, 2), family: family)
    default: throw NodeError("Missing samples")
    }
}

func displayText(_ v: Any?) -> String {
    switch v {
    case let x as Value:
        switch x {
        case .string(let s): return s
        case .int(let i): return String(i)
        case .float(let d): return String(d)
        case .images(let i): return "IMAGE \(i.pixels.shape)"
        case .mask(let m): return "MASK \(m.shape)"
        default: return "\(x)"
        }
    case let s as String: return s
    case let n as NSNumber: return n.stringValue
    case nil: return "None"
    case let o?: return "\(o)"
    }
}

// MARK: - Nodes

func utilityNodes(env: Environment, add: AddNode) {
    // ComfyUI core: images
    add("ImageScaleBy", ["image", "upscale_method", "scale_by"], false) { inputs, _ in
        let img = imageFloat(try imageInput(inputs, "image"))
        let f = asDouble(inputs["scale_by"]) ?? 1
        let w = Int((Double(img.dim(2)) * f).rounded()), h = Int((Double(img.dim(1)) * f).rounded())
        return NodeResult(outputs: [.images(imagesFrom(resizeImage(img, width: w, height: h, method: stringInput(inputs, "upscale_method") ?? "bilinear")))])
    }
    add("ImageScale", ["image", "upscale_method", "width", "height", "crop"], false) { inputs, _ in
        let img = imageFloat(try imageInput(inputs, "image"))
        var w = asInt(inputs["width"]) ?? 512, h = asInt(inputs["height"]) ?? 512
        if w == 0 && h == 0 { return NodeResult(outputs: [inputs["image"] as? Value]) }
        if w == 0 { w = max(1, Int((Double(img.dim(2)) * Double(h) / Double(img.dim(1))).rounded())) }
        else if h == 0 { h = max(1, Int((Double(img.dim(1)) * Double(w) / Double(img.dim(2))).rounded())) }
        let r = resizeImage(img, width: w, height: h, method: stringInput(inputs, "upscale_method") ?? "bilinear", crop: stringInput(inputs, "crop") ?? "disabled")
        return NodeResult(outputs: [.images(imagesFrom(r))])
    }
    add("ImageScaleToMaxDimension", ["image", "upscale_method", "largest_size"], false) { inputs, _ in
        let img = imageFloat(try imageInput(inputs, "image"))
        let s = asInt(inputs["largest_size"]) ?? 512
        var h = img.dim(1), w = img.dim(2)
        if h > w { w = Int((Double(w) / Double(h) * Double(s)).rounded()); h = s }
        else if w > h { h = Int((Double(h) / Double(w) * Double(s)).rounded()); w = s }
        else { w = s; h = s }
        return NodeResult(outputs: [.images(imagesFrom(resizeImage(img, width: w, height: h, method: stringInput(inputs, "upscale_method") ?? "area")))])
    }
    add("ImageInvert", ["image"], false) { inputs, _ in
        let i = try imageInput(inputs, "image")
        return NodeResult(outputs: [.images(SDXLImages(pixels: 255 - i.pixels))])
    }
    add("ImageBatch", ["image1", "image2"], false) { inputs, _ in
        let a = try imageInput(inputs, "image1")
        var b = try imageInput(inputs, "image2")
        if b.width != a.width || b.height != a.height { b = imagesFrom(resizeImage(imageFloat(b), width: a.width, height: a.height, method: "bilinear", crop: "center")) }
        return NodeResult(outputs: [.images(SDXLImages(pixels: concatenated([a.pixels, b.pixels], axis: 0)))])
    }
    add("EmptyImage", ["width", "height", "batch_size", "color"], false) { inputs, _ in
        let w = asInt(inputs["width"]) ?? 512, h = asInt(inputs["height"]) ?? 512, b = asInt(inputs["batch_size"]) ?? 1, c = asInt(inputs["color"]) ?? 0
        let rgb = MLXArray([UInt8((c >> 16) & 0xFF), UInt8((c >> 8) & 0xFF), UInt8(c & 0xFF)]).reshaped(1, 1, 1, 3)
        return NodeResult(outputs: [.images(SDXLImages(pixels: broadcast(rgb, to: [b, h, w, 3])))])
    }
    add("ImagePadForOutpaint", ["image", "left", "top", "right", "bottom", "feathering"], false) { inputs, _ in
        let img = imageFloat(try imageInput(inputs, "image"))
        let l = asInt(inputs["left"]) ?? 0, t = asInt(inputs["top"]) ?? 0, r = asInt(inputs["right"]) ?? 0, bt = asInt(inputs["bottom"]) ?? 0
        let feather = asInt(inputs["feathering"]) ?? 40
        let b = img.dim(0), h = img.dim(1), w = img.dim(2)
        let out = padded(img, widths: [0, [t, bt], [l, r], 0], value: MLXArray(Float(0.5)))
        var inner = [Float](repeating: 0, count: h * w)
        if feather > 0 && feather * 2 < h && feather * 2 < w {
            for i in 0 ..< h { for j in 0 ..< w {
                let d = min(t != 0 ? i : h, bt != 0 ? h - i : h, l != 0 ? j : w, r != 0 ? w - j : w)
                if d >= feather { continue }
                let v = Float(feather - d) / Float(feather)
                inner[i * w + j] = v * v
            } }
        }
        let mask = padded(MLXArray(inner, [1, h, w]), widths: [0, [t, bt], [l, r]], value: MLXArray(Float(1)))
        _ = b
        return NodeResult(outputs: [.images(imagesFrom(out)), .mask(mask)])
    }
    add("ImageCompositeMasked", ["destination", "source", "x", "y", "resize_source"], false) { inputs, _ in
        let dst = imageFloat(try imageInput(inputs, "destination"))
        var src = imageFloat(try imageInput(inputs, "source"))
        let dh = dst.dim(1), dw = dst.dim(2)
        if asBool(inputs["resize_source"]) == true { src = resizeImage(src, width: dw, height: dh, method: "bilinear") }
        if src.dim(0) < dst.dim(0) { src = repeated(src[0 ..< 1], count: dst.dim(0), axis: 0) }
        let x = max(-src.dim(2), min(asInt(inputs["x"]) ?? 0, dw)), y = max(-src.dim(1), min(asInt(inputs["y"]) ?? 0, dh))
        var m = maskInput(inputs, "mask").map { resizeMask($0, width: src.dim(2), height: src.dim(1)) } ?? MLXArray.ones([1, src.dim(1), src.dim(2)])
        if m.dim(0) < src.dim(0) { m = repeated(m[0 ..< 1], count: src.dim(0), axis: 0) }
        // visible region
        let x0 = max(0, x), y0 = max(0, y), x1 = min(dw, x + src.dim(2)), y1 = min(dh, y + src.dim(1))
        guard x1 > x0, y1 > y0 else { return NodeResult(outputs: [inputs["destination"] as? Value]) }
        let sx = x0 - x, sy = y0 - y
        let sp = src[0..., sy ..< sy + (y1 - y0), sx ..< sx + (x1 - x0)]
        let mp = m[0..., sy ..< sy + (y1 - y0), sx ..< sx + (x1 - x0)].expandedDimensions(axis: -1)
        let region = sp * mp + dst[0..., y0 ..< y1, x0 ..< x1] * (1 - mp)
        var out = dst
        out[0..., y0 ..< y1, x0 ..< x1] = region
        return NodeResult(outputs: [.images(imagesFrom(out))])
    }
    add("ImageFlip", ["image", "flip_method"], false) { inputs, _ in
        let i = try imageInput(inputs, "image")
        let axis = (stringInput(inputs, "flip_method") ?? "x").hasPrefix("x") ? 1 : 2
        let n = i.pixels.dim(axis)
        return NodeResult(outputs: [.images(SDXLImages(pixels: i.pixels.take(MLXArray((0 ..< n).reversed().map { Int32($0) }), axis: axis)))])
    }
    add("ImageFromBatch", ["image", "batch_index", "length"], false) { inputs, _ in
        let i = try imageInput(inputs, "image")
        var idx = asInt(inputs["batch_index"]) ?? 0
        if idx < 0 { idx += i.count }
        idx = max(0, min(i.count - 1, idx))
        let len = min(i.count - idx, asInt(inputs["length"]) ?? 1)
        return NodeResult(outputs: [.images(SDXLImages(pixels: i.pixels[idx ..< idx + len]))])
    }
    add("ImageCrop", ["image", "width", "height", "x", "y"], false) { inputs, _ in
        let i = try imageInput(inputs, "image")
        let x = min(asInt(inputs["x"]) ?? 0, i.width - 1), y = min(asInt(inputs["y"]) ?? 0, i.height - 1)
        let w = asInt(inputs["width"]) ?? 512, h = asInt(inputs["height"]) ?? 512
        return NodeResult(outputs: [.images(SDXLImages(pixels: i.pixels[0..., y ..< min(i.height, y + h), x ..< min(i.width, x + w)]))])
    }
    add("ImageBlend", ["image1", "image2", "blend_factor", "blend_mode"], false) { inputs, _ in
        let a = imageFloat(try imageInput(inputs, "image1"))
        var b = imageFloat(try imageInput(inputs, "image2"))
        if b.shape != a.shape { b = resizeImage(b, width: a.dim(2), height: a.dim(1), method: "bicubic", crop: "center") }
        let f = Float(asDouble(inputs["blend_factor"]) ?? 0.5)
        var m: MLXArray
        switch stringInput(inputs, "blend_mode") ?? "normal" {
        case "multiply": m = a * b
        case "screen": m = 1 - (1 - a) * (1 - b)
        case "overlay": m = MLX.where(a .<= 0.5, 2 * a * b, 1 - 2 * (1 - a) * (1 - b))
        case "soft_light":
            let g = MLX.where(a .<= 0.25, ((16 * a - 12) * a + 4) * a, sqrt(a))
            m = MLX.where(b .<= 0.5, a - (1 - 2 * b) * a * (1 - a), a + (2 * b - 1) * (g - a))
        case "difference": m = a - b
        default: m = b
        }
        return NodeResult(outputs: [.images(imagesFrom(clip(a * (1 - f) + m * f, min: 0, max: 1)))])
    }

    // ComfyUI core: masks
    add("MaskToImage", ["mask"], false) { inputs, _ in
        guard let m = maskInput(inputs, "mask") else { throw NodeError("Missing mask") }
        return NodeResult(outputs: [.images(imagesFrom(m.expandedDimensions(axis: -1)))])
    }
    add("ImageToMask", ["image", "channel"], false) { inputs, _ in
        let i = try imageInput(inputs, "image")
        let ch = ["red", "green", "blue", "alpha"].firstIndex(of: stringInput(inputs, "channel") ?? "red") ?? 0
        // our images carry no alpha: an alpha mask is fully opaque
        let m = ch == 3 ? MLXArray.ones([i.count, i.height, i.width]) : i.pixels[.ellipsis, ch].asType(.float32) / 255
        return NodeResult(outputs: [.mask(m)])
    }
    add("SolidMask", ["value", "width", "height"], false) { inputs, _ in
        NodeResult(outputs: [.mask(MLXArray.full([1, asInt(inputs["height"]) ?? 512, asInt(inputs["width"]) ?? 512], values: MLXArray(Float(asDouble(inputs["value"]) ?? 1))))])
    }
    add("InvertMask", ["mask"], false) { inputs, _ in
        guard let m = maskInput(inputs, "mask") else { throw NodeError("Missing mask") }
        return NodeResult(outputs: [.mask(1 - m)])
    }
    add("ThresholdMask", ["mask", "value"], false) { inputs, _ in
        guard let m = maskInput(inputs, "mask") else { throw NodeError("Missing mask") }
        return NodeResult(outputs: [.mask((m .> Float(asDouble(inputs["value"]) ?? 0.5)).asType(.float32))])
    }
    add("GrowMask", ["mask", "expand", "tapered_corners"], false) { inputs, _ in
        guard let m = maskInput(inputs, "mask") else { throw NodeError("Missing mask") }
        return NodeResult(outputs: [.mask(morph(m, steps: asInt(inputs["expand"]) ?? 0, tapered: asBool(inputs["tapered_corners"]) ?? true))])
    }
    add("FeatherMask", ["mask", "left", "top", "right", "bottom"], false) { inputs, _ in
        guard let m = maskInput(inputs, "mask") else { throw NodeError("Missing mask") }
        let h = m.dim(1), w = m.dim(2)
        let l = min(asInt(inputs["left"]) ?? 0, w), r = min(asInt(inputs["right"]) ?? 0, w)
        let t = min(asInt(inputs["top"]) ?? 0, h), b = min(asInt(inputs["bottom"]) ?? 0, h)
        var col = [Float](repeating: 1, count: w), row = [Float](repeating: 1, count: h)
        for x in 0 ..< l { col[x] *= Float(x + 1) / Float(l) }
        for x in 0 ..< r { col[w - 1 - x] *= Float(x + 1) / Float(r) }
        for y in 0 ..< t { row[y] *= Float(y + 1) / Float(t) }
        for y in 0 ..< b { row[h - 1 - y] *= Float(y + 1) / Float(b) }
        return NodeResult(outputs: [.mask(m * MLXArray(row).reshaped(1, h, 1) * MLXArray(col).reshaped(1, 1, w))])
    }
    add("MaskComposite", ["destination", "source", "x", "y", "operation"], false) { inputs, _ in
        guard var d = maskInput(inputs, "destination"), let s = maskInput(inputs, "source") else { throw NodeError("Missing masks") }
        let x = asInt(inputs["x"]) ?? 0, y = asInt(inputs["y"]) ?? 0
        let r = min(x + s.dim(2), d.dim(2)), b = min(y + s.dim(1), d.dim(1))
        guard r > x, b > y else { return NodeResult(outputs: [.mask(d)]) }
        let sp = s[0..., 0 ..< (b - y), 0 ..< (r - x)], dp = d[0..., y ..< b, x ..< r]
        let out: MLXArray
        switch stringInput(inputs, "operation") ?? "multiply" {
        case "add": out = dp + sp
        case "subtract": out = dp - sp
        case "and": out = ((dp.round() .> 0) .&& (sp.round() .> 0)).asType(.float32)
        case "or": out = ((dp.round() .> 0) .|| (sp.round() .> 0)).asType(.float32)
        case "xor": out = ((dp.round() .> 0) .!= (sp.round() .> 0)).asType(.float32)
        default: out = dp * sp
        }
        d[0..., y ..< b, x ..< r] = out
        return NodeResult(outputs: [.mask(clip(d, min: 0, max: 1))])
    }
    add("MaskPreview", ["mask"], true) { inputs, ctx in
        guard let m = maskInput(inputs, "mask") else { throw NodeError("Missing mask") }
        let saved = try env.save(imagesFrom(m.expandedDimensions(axis: -1)), prefix: "ComfyUI_temp_" + UUID().uuidString.prefix(5).lowercased(), kind: "temp", ctx: ctx)
        return NodeResult(outputs: [], ui: ["images": saved])
    }

    add("InpaintModelConditioning", ["positive", "negative", "vae", "pixels", "mask", "noise_mask"], false) { inputs, _ in
        // the latent of the original pixels plus the mask as noise mask (the concat image only matters for inpaint models)
        var img = try imageInput(inputs, "pixels")
        guard var m = maskInput(inputs, "mask") else { throw NodeError("Missing mask") }
        m = resizeMask(m, width: img.width, height: img.height)
        let x = img.height / 8 * 8, y = img.width / 8 * 8
        if x != img.height || y != img.width {
            let xo = (img.height % 8) / 2, yo = (img.width % 8) / 2
            img = SDXLImages(pixels: img.pixels[0..., xo ..< xo + x, yo ..< yo + y])
            m = m[0..., xo ..< xo + x, yo ..< yo + y]
        }
        let noise = asBool(inputs["noise_mask"]) ?? true
        let latent: Value
        if let (z, family) = try flowEncode(img, vae: inputs["vae"]) {
            latent = .flowLatent(z, family: family, mask: noise ? m : nil)
        } else {
            var l = try modelInput(inputs, "vae").model.encodeImages(img)
            if noise { l.noiseMask = MaskOps.bilinear(MaskOps.fit(m, width: l.width, height: l.height), height: l.height / 8, width: l.width / 8).expandedDimensions(axis: -1) }
            latent = .latent(l)
        }
        return NodeResult(outputs: [inputs["positive"] as? Value, inputs["negative"] as? Value, latent])
    }

    add("CLIPSetLastLayer", ["clip", "stop_at_clip_layer"], false) { inputs, _ in
        // SDXL: hidden layer of both CLIPs; flow text encoders have no CLIP layers to choose
        if case .model(var c)? = inputs["clip"] as? Value {
            c.clipLayer = asInt(inputs["stop_at_clip_layer"]) ?? -1
            return NodeResult(outputs: [.model(c)])
        }
        return NodeResult(outputs: [inputs["clip"] as? Value])
    }

    add("CFGNorm", ["model", "strength"], false) { inputs, _ in
        guard var ref = flowInput(inputs, "model") else { throw NodeError("CFGNorm supports flow models in Swift (Qwen, Z-Image, Krea, FLUX.2, MOSS).") }
        ref.guidance.cfgNorm = (asDouble(inputs["strength"]) ?? 1, asBool(inputs["pre_cfg"]) ?? false)
        return NodeResult(outputs: [.flow(ref)])
    }

    add("ResizeImageMaskNode", ["input", "resize_type", "scale_method"], false) { inputs, _ in
        // works on IMAGE and MASK (as a 1-channel image)
        var isImage = true
        var x: MLXArray
        switch inputs["input"] as? Value {
        case .images(let i)?: x = imageFloat(i)
        case .mask(let m)?: x = maskBatch(m).expandedDimensions(axis: -1); isImage = false
        default: throw NodeError("Missing input")
        }
        func sub(_ k: String) -> Any? { inputs["resize_type." + k] ?? inputs[k] }
        let method = stringInput(inputs, "scale_method") ?? "area"
        let h = x.dim(1), w = x.dim(2)
        func rs(_ nw: Int, _ nh: Int, _ crop: String = "disabled") -> MLXArray { resizeImage(x, width: nw, height: nh, method: isImage ? method : (method == "lanczos" || method == "bicubic" ? "bilinear" : method), crop: crop) }
        var out = x
        switch stringInput(inputs, "resize_type") ?? "scale dimensions" {
        case "scale by multiplier":
            let f = asDouble(sub("multiplier")) ?? 1
            out = rs(Int((Double(w) * f).rounded()), Int((Double(h) * f).rounded()))
        case "scale dimensions", "scale width", "scale height":
            let t = stringInput(inputs, "resize_type") ?? ""
            var nw = t == "scale height" ? 0 : asInt(sub("width")) ?? 512, nh = t == "scale width" ? 0 : asInt(sub("height")) ?? 512
            if nw == 0 && nh == 0 { break }
            if nw == 0 { nw = max(1, Int((Double(w) * Double(nh) / Double(h)).rounded())) } else if nh == 0 { nh = max(1, Int((Double(h) * Double(nw) / Double(w)).rounded())) }
            out = rs(nw, nh, t == "scale dimensions" ? (stringInput(inputs, "resize_type.crop") ?? "center") : "disabled")
        case "scale longer dimension", "scale shorter dimension":
            let longer = (stringInput(inputs, "resize_type") ?? "").contains("longer")
            let size = asInt(sub(longer ? "longer_size" : "shorter_size")) ?? 512
            var nw = size, nh = size
            if longer ? h > w : h < w { nw = Int((Double(w) / Double(h) * Double(size)).rounded()) }
            else if longer ? w > h : w < h { nh = Int((Double(h) / Double(w) * Double(size)).rounded()) }
            out = rs(nw, nh)
        case "scale total pixels":
            let total = Double(Int((asDouble(sub("megapixels")) ?? 1) * 1024 * 1024))
            let f = (total / Double(w * h)).squareRoot()
            out = rs(Int((Double(w) * f).rounded()), Int((Double(h) * f).rounded()))
        case "match size":
            var mw = w, mh = h
            switch sub("match") { case .images(let i)? as Value?: mw = i.width; mh = i.height; case .mask(let m)? as Value?: mw = m.dim(-1); mh = m.dim(-2); default: break }
            out = rs(mw, mh, stringInput(inputs, "resize_type.crop") ?? "center")
        case "scale to multiple":
            let m = asInt(sub("multiple")) ?? 8
            let tw = w / m * m, th = h / m * m
            if m <= 1 || tw == 0 || th == 0 || (tw == w && th == h) { break }
            let sw = Double(tw) / Double(w), sh = Double(th) / Double(h)
            var cw = tw, ch = th
            if sw >= sh { ch = max(th, Int((Double(h) * sw).rounded(.up))) } else { cw = max(tw, Int((Double(w) * sh).rounded(.up))) }
            let r = rs(cw, ch)
            let x0 = (cw - tw) / 2, y0 = (ch - th) / 2
            out = r[0..., y0 ..< y0 + th, x0 ..< x0 + tw]
        default: break
        }
        return NodeResult(outputs: [isImage ? .images(imagesFrom(out)) : .mask(out[.ellipsis, 0])])
    }
    add("SaveText", ["text", "filename_prefix"], true) { inputs, _ in
        let text = stringInput(inputs, "text") ?? ""
        let (url, sub, name) = try env.nextOutputFile(prefix: stringInput(inputs, "filename_prefix") ?? "ComfyUI", ext: stringInput(inputs, "format") ?? "txt")
        try text.write(to: url, atomically: true, encoding: .utf8)
        return NodeResult(outputs: [.string(text)], ui: ["text": [text], "files": [["filename": name, "subfolder": sub, "type": "output"]]])
    }

    // ComfyUI core: latents
    add("LatentUpscaleBy", ["samples", "upscale_method", "scale_by"], false) { inputs, _ in
        NodeResult(outputs: [try scaleLatent(inputs["samples"] as? Value, by: asDouble(inputs["scale_by"]) ?? 1.5, method: stringInput(inputs, "upscale_method") ?? "nearest-exact")])
    }
    add("RepeatLatentBatch", ["samples", "amount"], false) { inputs, _ in
        let n = max(1, asInt(inputs["amount"]) ?? 1)
        switch inputs["samples"] as? Value {
        case .latent(var l)?: l.samples = repeated(l.samples, count: n, axis: 0); return NodeResult(outputs: [.latent(l)])
        case .flowLatent(let z, let f, let m)?: return NodeResult(outputs: [.flowLatent(repeated(z, count: n, axis: 0), family: f, mask: m)])
        default: throw NodeError("Missing samples")
        }
    }

    // ComfyUI core: Compare Images (comfy_extras/nodes_image_compare.py). The editor's built-in slider widget
    // (input type IMAGECOMPARE, also under Nodes 2.0) reads the ui keys a_images / b_images.
    add("ImageCompare", [], true) { inputs, ctx in
        var ui: JSON = ["a_images": [JSON](), "b_images": [JSON]()]
        let temp = "_temp_" + UUID().uuidString.prefix(5).lowercased()  // PreviewImage.prefix_append
        for (key, slot, prefix) in [("image_a", "a_images", "comfy.compare.a"), ("image_b", "b_images", "comfy.compare.b")] {
            if case .images(let i)? = inputs[key] as? Value, i.pixels.dim(0) > 0 {
                ui[slot] = try env.save(i, prefix: prefix + temp, kind: "temp", ctx: ctx)
            }
        }
        return NodeResult(outputs: [], ui: ui)
    }

    // MARK: rgthree
    add("Seed (rgthree)", ["seed"], false) { inputs, _ in
        var s = asInt(inputs["seed"]) ?? 0
        if [-1, -2, -3].contains(s) { s = Int.random(in: 0 ... 1_125_899_906_842_624) }
        return NodeResult(outputs: [.int(s)])
    }
    add("Display Any (rgthree)", ["source"], true) { inputs, _ in
        NodeResult(outputs: [], ui: ["text": [displayText(inputs["source"])]])
    }
    add("Image Comparer (rgthree)", [], true) { inputs, ctx in
        var ui: JSON = ["a_images": [JSON](), "b_images": [JSON]()]
        for (key, slot) in [("image_a", "a_images"), ("image_b", "b_images")] {
            if case .images(let i)? = inputs[key] as? Value {
                ui[slot] = try env.save(i, prefix: "rgthree.compare._temp_" + UUID().uuidString.prefix(5).lowercased(), kind: "temp", ctx: ctx)
            }
        }
        return NodeResult(outputs: [], ui: ui)
    }
    add("Power Lora Loader (rgthree)", [], false) { inputs, _ in
        // rows "lora_N": {on, lora, strength, strengthTwo}
        var modelSpecs: [LoRASpec] = [], clipSpecs: [LoRASpec] = []
        let hasClip = inputs["clip"] != nil
        for key in inputs.keys.sorted() where key.uppercased().hasPrefix("LORA_") {
            guard let row = inputs[key] as? JSON, (row["on"] as? Bool) == true, let name = row["lora"] as? String else { continue }
            let sm = asDouble(row["strength"]) ?? 1
            let sc = hasClip ? (asDouble(row["strengthTwo"]) ?? sm) : 0
            if let s = try loraSpec(env, name, sm) { modelSpecs.append(s) }
            if let s = try loraSpec(env, name, sc) { clipSpecs.append(s) }
        }
        if case .ltxModel(let m, let l, let face)? = inputs["model"] as? Value {
            return NodeResult(outputs: [.ltxModel(m, loras: l + modelSpecs, face: face), inputs["clip"] as? Value])
        }
        if let r = flowLoRAResult(inputs, modelSpecs, clipKey: "clip") { return r }
        guard inputs["model"] != nil else { return NodeResult(outputs: [nil, inputs["clip"] as? Value]) }
        var m = try modelInput(inputs, "model")
        m.unetLoRAs += modelSpecs
        var outs: [Value?] = [.model(m)]
        if hasClip, var c = try? modelInput(inputs, "clip") { c.clipLoRAs += clipSpecs; outs.append(.model(c)) } else { outs.append(inputs["clip"] as? Value) }
        return NodeResult(outputs: outs)
    }

    // MARK: Essentials
    add("MaskPreview+", ["mask"], true) { inputs, ctx in
        guard let m = maskInput(inputs, "mask") else { throw NodeError("Missing mask") }
        let saved = try env.save(imagesFrom(m.expandedDimensions(axis: -1)), prefix: "ComfyUI_temp_" + UUID().uuidString.prefix(5).lowercased(), kind: "temp", ctx: ctx)
        return NodeResult(outputs: [], ui: ["images": saved])
    }
    add("MaskBlur+", ["mask", "amount", "device"], false) { inputs, _ in
        guard let m = maskInput(inputs, "mask") else { throw NodeError("Missing mask") }
        let a = asInt(inputs["amount"]) ?? 6
        return NodeResult(outputs: [.mask(a == 0 ? m : gaussianBlur(m, kernel: a))])
    }
    add("MaskBoundingBox+", ["mask", "padding", "blur"], false) { inputs, _ in
        guard var m = maskInput(inputs, "mask") else { throw NodeError("Missing mask") }
        let h = m.dim(1), w = m.dim(2)
        var img = inputs["image_optional"] == nil ? imagesFrom(m.expandedDimensions(axis: -1)) : try imageInput(inputs, "image_optional")
        if img.width != w || img.height != h { img = imagesFrom(resizeImage(imageFloat(img), width: w, height: h, method: "bicubic", crop: "center")) }
        // match the batch size of the mask (the last image is repeated)
        let index = MLXArray((0 ..< m.dim(0)).map { Int32(min($0, img.count - 1)) })
        let blur = asInt(inputs["blur"]) ?? 0, pad = asInt(inputs["padding"]) ?? 0
        if blur > 0 { m = gaussianBlur(m, kernel: blur) }
        let any = m.max(axis: 0)
        let rows = (any.max(axis: 1) .> 0).asArray(Bool.self), cols = (any.max(axis: 0) .> 0).asArray(Bool.self)
        guard let top = rows.firstIndex(of: true), let bottom = rows.lastIndex(of: true),
              let left = cols.firstIndex(of: true), let right = cols.lastIndex(of: true)
        else { throw NodeError("Mask Bounding Box: the mask is empty. Paint a mask on the image.") }
        let x1 = max(0, left - pad), x2 = min(w, right + 1 + pad), y1 = max(0, top - pad), y2 = min(h, bottom + 1 + pad)
        return NodeResult(outputs: [.mask(m[0..., y1 ..< y2, x1 ..< x2]),
                                    .images(SDXLImages(pixels: img.pixels.take(index, axis: 0)[0..., y1 ..< y2, x1 ..< x2, 0...])),
                                    .int(x1), .int(y1), .int(x2 - x1), .int(y2 - y1)])
    }
    add("MaskFix+", ["mask", "erode_dilate", "fill_holes", "remove_isolated_pixels", "smooth", "blur"], false) { inputs, _ in
        guard var m = maskInput(inputs, "mask") else { throw NodeError("Missing mask") }
        let ed = asInt(inputs["erode_dilate"]) ?? 0, fill = asInt(inputs["fill_holes"]) ?? 0, iso = asInt(inputs["remove_isolated_pixels"]) ?? 0
        let smooth = asInt(inputs["smooth"]) ?? 0, blur = asInt(inputs["blur"]) ?? 0
        if ed != 0 { m = squareMorph(m, size: abs(ed), erode: ed < 0) }
        if fill > 0 { m = squareMorph(squareMorph(m, size: fill, erode: false), size: fill, erode: true) }  // closing
        if iso > 0 { m = squareMorph(squareMorph(m, size: iso, erode: true), size: iso, erode: false) }  // opening
        if smooth > 0 { m = gaussianBlur((m .> 0.5).asType(.float32), kernel: smooth) }
        if blur > 0 { m = gaussianBlur(m, kernel: blur) }
        return NodeResult(outputs: [.mask(m)])
    }
    add("SimpleMath+", ["value"], false) { inputs, _ in
        func num(_ k: String) -> Double {
            switch inputs[k] {
            case .images(let i)? as Value?: return Double(i.count)
            default: return asDouble(inputs[k]) ?? 0
            }
        }
        let r = try evalMath(stringInput(inputs, "value") ?? "", vars: ["a": num("a"), "b": num("b"), "c": num("c"), "d": num("d")])
        let v = r.isNaN ? 0 : r
        return NodeResult(outputs: [.int(Int(v.rounded(.toNearestOrEven))), .float(v)])
    }
    add("SDXLEmptyLatentSizePicker+", ["resolution", "batch_size", "width_override", "height_override"], false) { inputs, _ in
        let res = (stringInput(inputs, "resolution") ?? "1024x1024").split(separator: " ")[0].split(separator: "x").compactMap { Int($0) }
        var w = res.first ?? 1024, h = res.last ?? 1024
        if let o = asInt(inputs["width_override"]), o > 0 { w = o }
        if let o = asInt(inputs["height_override"]), o > 0 { h = o }
        return NodeResult(outputs: [.latent(.empty(width: w, height: h, batch: max(1, asInt(inputs["batch_size"]) ?? 1))), .int(w), .int(h)])
    }

    // MARK: KJNodes
    add("ImageResizeKJv2", ["image", "width", "height", "upscale_method", "keep_proportion", "pad_color", "crop_position", "divisible_by"], false) { inputs, _ in
        let img = imageFloat(try imageInput(inputs, "image"))
        let H = img.dim(1), W = img.dim(2)
        var width = asInt(inputs["width"]) ?? 512, height = asInt(inputs["height"]) ?? 512
        let keep = stringInput(inputs, "keep_proportion") ?? "stretch"
        let method = stringInput(inputs, "upscale_method") ?? "lanczos"
        let pos = stringInput(inputs, "crop_position") ?? "center"
        let div = asInt(inputs["divisible_by"]) ?? 2
        var mask = maskInput(inputs, "mask")
        if let m = mask, m.dim(1) == 64 && m.dim(2) == 64 && (H != 64 || W != 64) { mask = nil }
        if let m = mask, m.dim(1) != H || m.dim(2) != W { mask = resizeMask(m, width: W, height: H) }
        var padL = 0, padR = 0, padT = 0, padB = 0
        let padding = keep.hasPrefix("pad") || keep == "pillarbox_blur"
        if keep == "resize" || keep == "total_pixels" || padding {
            var nw: Int, nh: Int
            if keep == "total_pixels" {
                let total = Double(width * height), ar = Double(W) / Double(H)
                nh = Int((total / ar).squareRoot()); nw = Int((total * ar).squareRoot())
            } else if width == 0 && height == 0 { nw = W; nh = H }
            else if width == 0 { nw = Int((Double(W) * Double(height) / Double(H)).rounded()); nh = height }
            else if height == 0 { nw = width; nh = Int((Double(H) * Double(width) / Double(W)).rounded()) }
            else {
                let r = min(Double(width) / Double(W), Double(height) / Double(H))
                nw = Int((Double(W) * r).rounded()); nh = Int((Double(H) * r).rounded())
            }
            if padding {
                switch pos {
                case "top": padL = (width - nw) / 2; padR = width - nw - padL; padB = height - nh
                case "bottom": padL = (width - nw) / 2; padR = width - nw - padL; padT = height - nh
                case "left": padR = width - nw; padT = (height - nh) / 2; padB = height - nh - padT
                case "right": padL = width - nw; padT = (height - nh) / 2; padB = height - nh - padT
                default: padL = (width - nw) / 2; padR = width - nw - padL; padT = (height - nh) / 2; padB = height - nh - padT
                }
            }
            width = nw; height = nh
        } else {
            if width == 0 { width = W }
            if height == 0 { height = H }
        }
        if div > 1 { width -= width % div; height -= height % div }
        var out = img
        if keep == "crop" {
            let oldAspect = Double(W) / Double(H), newAspect = Double(width) / Double(height)
            let cw = oldAspect > newAspect ? Int((Double(H) * newAspect).rounded()) : W
            let ch = oldAspect > newAspect ? H : Int((Double(W) / newAspect).rounded())
            var x = (W - cw) / 2, y = (H - ch) / 2
            switch pos { case "top": y = 0; case "bottom": y = H - ch; case "left": x = 0; case "right": x = W - cw; default: break }
            out = out[0..., y ..< y + ch, x ..< x + cw]
            mask = mask?[0..., y ..< y + ch, x ..< x + cw]
        }
        out = resizeImage(out, width: width, height: height, method: method)
        mask = mask.map { resizeMask($0, width: width, height: height, method: method) }
        if padding && (padL > 0 || padR > 0 || padT > 0 || padB > 0) {
            let pw = width + padL + padR, ph = height + padT + padB
            if div > 1 {
                if pw % div > 0 { padR += div - pw % div }
                if ph % div > 0 { padB += div - ph % div }
            }
            if keep == "pad_edge" || keep == "pad_edge_pixel" || keep == "pillarbox_blur" {
                out = padEdge(out, top: padT, bottom: padB, left: padL, right: padR)
            } else {
                let c = (stringInput(inputs, "pad_color") ?? "0, 0, 0").split(separator: ",").compactMap { Float($0.trimmingCharacters(in: .whitespaces)) }
                let col = (c.count >= 3 ? c : [0, 0, 0]).map { $0 > 1 ? $0 / 255 : $0 }
                var canvas = broadcast(MLXArray(Array(col.prefix(3))).reshaped(1, 1, 1, 3), to: [out.dim(0), height + padT + padB, width + padL + padR, 3])
                canvas[0..., padT ..< padT + height, padL ..< padL + width] = out
                out = canvas
            }
            mask = mask.map { padded($0, widths: [0, [padT, padB], [padL, padR]], value: MLXArray(Float(1))) }
                ?? padded(MLXArray.zeros([out.dim(0), height, width]), widths: [0, [padT, padB], [padL, padR]], value: MLXArray(Float(1)))
        }
        return NodeResult(outputs: [.images(imagesFrom(out)), .int(out.dim(2)), .int(out.dim(1)), .mask(mask ?? MLXArray.zeros([1, 64, 64]))])
    }
    add("GrowMaskWithBlur", ["mask", "expand", "incremental_expandrate", "tapered_corners", "flip_input", "blur_radius", "lerp_alpha", "decay_factor"], false) { inputs, _ in
        guard var m = maskInput(inputs, "mask") else { throw NodeError("Missing mask") }
        if asBool(inputs["flip_input"]) == true { m = 1 - m }
        let expand = Double(asInt(inputs["expand"]) ?? 0), rate = abs(asDouble(inputs["incremental_expandrate"]) ?? 0)
        let tapered = asBool(inputs["tapered_corners"]) ?? true
        let alpha = Float(asDouble(inputs["lerp_alpha"]) ?? 1), decay = Float(asDouble(inputs["decay_factor"]) ?? 1)
        var outs: [MLXArray] = []
        var prev: MLXArray?
        var cur = expand
        for i in 0 ..< m.dim(0) {
            var o = m[i ..< i + 1]
            let steps = Int(cur.rounded())
            if steps != 0 && o.max().item(Float.self) > 0 { o = morph(o, steps: steps, tapered: tapered) }
            cur += cur < 0 ? -rate : rate
            if asBool(inputs["fill_holes"]) == true { o = squareMorph(squareMorph(o, size: 3, erode: false), size: 3, erode: true) }
            if alpha < 1, let p = prev { o = alpha * o + (1 - alpha) * p }
            if decay < 1, let p = prev { o = o + decay * p; o = o / o.max() }
            prev = o
            outs.append(o)
        }
        var out = concatenated(outs, axis: 0)
        let r = asDouble(inputs["blur_radius"]) ?? 0
        if r > 0 {
            // PIL GaussianBlur(radius): sigma = radius, kernel ≈ 2·ceil(3σ)+1
            out = gaussianBlur(out, kernel: 2 * Int((3 * r).rounded(.up)) + 1, sigma: r)
        }
        return NodeResult(outputs: [.mask(out), .mask(1 - out)])
    }
    add("StringConstant", ["string"], false) { inputs, _ in NodeResult(outputs: [.string(stringInput(inputs, "string") ?? "")]) }
    add("StringConstantMultiline", ["string", "strip_newlines"], false) { inputs, _ in
        var s = stringInput(inputs, "string") ?? ""
        if asBool(inputs["strip_newlines"]) == true { s = s.replacingOccurrences(of: "\n", with: "").trimmingCharacters(in: .whitespaces) }
        return NodeResult(outputs: [.string(s)])
    }
    add("INTConstant", ["value"], false) { inputs, _ in NodeResult(outputs: [.int(asInt(inputs["value"]) ?? 0)]) }
    add("FloatConstant", ["value"], false) { inputs, _ in NodeResult(outputs: [.float(asDouble(inputs["value"]) ?? 0)]) }
    add("GetImageSizeAndCount", ["image"], false) { inputs, _ in
        let i = try imageInput(inputs, "image")
        return NodeResult(outputs: [.images(i), .int(i.width), .int(i.height), .int(i.count)])
    }

    // MARK: Easy-Use
    add("easy seed", ["seed"], false) { inputs, _ in NodeResult(outputs: [.int(asInt(inputs["seed"]) ?? 0)]) }
    add("easy showAnything", [], true) { inputs, _ in
        let t = displayText(inputs["anything"])
        return NodeResult(outputs: [inputs["anything"] as? Value ?? .string(t)], ui: ["text": [t]])
    }
    add("easy cleanGpuUsed", ["anything"], true) { inputs, _ in
        Memory.clearCache()
        return NodeResult(outputs: [inputs["anything"] as? Value])
    }
    add("easy promptConcat", [], false) { inputs, _ in
        NodeResult(outputs: [.string((stringInput(inputs, "prompt1") ?? "") + (stringInput(inputs, "separator") ?? "") + (stringInput(inputs, "prompt2") ?? ""))])
    }
    add("easy promptReplace", ["prompt"], false) { inputs, _ in
        var p = stringInput(inputs, "prompt") ?? ""
        for i in 1 ... 3 {
            let f = stringInput(inputs, "find\(i)") ?? ""
            if !f.isEmpty { p = p.replacingOccurrences(of: f, with: stringInput(inputs, "replace\(i)") ?? "") }
        }
        return NodeResult(outputs: [.string(p)])
    }
    func scaleDown(_ img: SDXLImages, _ w: Int, _ h: Int, center: Bool) -> SDXLImages {
        imagesFrom(resizeImage(imageFloat(img), width: w, height: h, method: "lanczos", crop: center ? "center" : "disabled"))
    }
    add("easy imageScaleDown", ["images", "width", "height", "crop"], false) { inputs, _ in
        let i = try imageInput(inputs, "images")
        return NodeResult(outputs: [.images(scaleDown(i, asInt(inputs["width"]) ?? 512, asInt(inputs["height"]) ?? 512, center: stringInput(inputs, "crop") == "center"))])
    }
    add("easy imageScaleDownBy", ["images", "scale_by"], false) { inputs, _ in
        let i = try imageInput(inputs, "images")
        let f = asDouble(inputs["scale_by"]) ?? 0.5
        return NodeResult(outputs: [.images(scaleDown(i, Int(Double(i.width) * f), Int(Double(i.height) * f), center: true))])
    }
    add("easy imageScaleDownToSize", ["images", "size", "mode"], false) { inputs, _ in
        let i = try imageInput(inputs, "images")
        let size = Double(asInt(inputs["size"]) ?? 512)
        let f = min(1, (asBool(inputs["mode"]) ?? true) ? size / Double(max(i.width, i.height)) : size / Double(min(i.width, i.height)))
        return NodeResult(outputs: [.images(scaleDown(i, Int(Double(i.width) * f), Int(Double(i.height) * f), center: true))])
    }
}

// MARK: - Small expression evaluator (Essentials SimpleMath+)

func evalMath(_ text: String, vars: [String: Double]) throws -> Double {
    var tokens: [String] = []
    var i = text.startIndex
    while i < text.endIndex {
        let c = text[i]
        if c.isWhitespace { i = text.index(after: i); continue }
        if c.isNumber || c == "." {
            var j = i
            while j < text.endIndex, text[j].isNumber || text[j] == "." { j = text.index(after: j) }
            tokens.append(String(text[i ..< j])); i = j; continue
        }
        if c.isLetter || c == "_" {
            var j = i
            while j < text.endIndex, text[j].isLetter || text[j].isNumber || text[j] == "_" { j = text.index(after: j) }
            tokens.append(String(text[i ..< j])); i = j; continue
        }
        let two = text[i...].prefix(2)
        if ["//", "**", "==", "!=", "<=", ">="].contains(String(two)) { tokens.append(String(two)); i = text.index(i, offsetBy: 2); continue }
        tokens.append(String(c)); i = text.index(after: i)
    }
    var p = 0
    func peek() -> String? { p < tokens.count ? tokens[p] : nil }
    func next() -> String? { defer { p += 1 }; return peek() }
    func bool(_ b: Bool) -> Double { b ? 1 : 0 }
    func orExpr() throws -> Double {
        var v = try andExpr()
        while peek() == "or" { _ = next(); let r = try andExpr(); v = v != 0 ? v : r }
        return v
    }
    func andExpr() throws -> Double {
        var v = try notExpr()
        while peek() == "and" { _ = next(); let r = try notExpr(); v = v == 0 ? v : r }
        return v
    }
    func notExpr() throws -> Double {
        if peek() == "not" { _ = next(); return bool(try notExpr() == 0) }
        return try compare()
    }
    func compare() throws -> Double {
        let left = try sum()
        var result = 1.0, l = left
        var any = false
        while let op = peek(), ["==", "!=", "<", "<=", ">", ">="].contains(op) {
            _ = next(); any = true
            let r = try sum()
            let ok: Bool
            switch op { case "==": ok = l == r; case "!=": ok = l != r; case "<": ok = l < r; case "<=": ok = l <= r; case ">": ok = l > r; default: ok = l >= r }
            if !ok { result = 0 }
            l = r
        }
        return any ? result : left
    }
    func sum() throws -> Double {
        var v = try term()
        while let op = peek(), op == "+" || op == "-" { _ = next(); let r = try term(); v = op == "+" ? v + r : v - r }
        return v
    }
    func term() throws -> Double {
        var v = try unary()
        while let op = peek(), ["*", "/", "//", "%"].contains(op) {
            _ = next(); let r = try unary()
            switch op { case "*": v *= r; case "/": v /= r; case "//": v = (v / r).rounded(.down); default: v = v - r * (v / r).rounded(.down) }
        }
        return v
    }
    func unary() throws -> Double {
        if peek() == "-" { _ = next(); return -(try unary()) }
        if peek() == "+" { _ = next(); return try unary() }
        return try power()
    }
    func power() throws -> Double {
        let b = try atom()
        if peek() == "**" { _ = next(); return pow(b, try unary()) }
        return b
    }
    func atom() throws -> Double {
        guard let t = next() else { throw NodeError("Incomplete expression: \(text)") }
        if t == "(" { let v = try orExpr(); _ = next(); return v }
        if let d = Double(t) { return d }
        if ["min", "max", "round"].contains(t), peek() == "(" {
            _ = next()
            var args: [Double] = []
            while peek() != ")" && peek() != nil { args.append(try orExpr()); if peek() == "," { _ = next() } }
            _ = next()
            switch t {
            case "min": return args.min() ?? 0
            case "max": return args.max() ?? 0
            default: return (args.first ?? 0).rounded(.toNearestOrEven)
            }
        }
        return vars[t] ?? 0
    }
    return try orExpr()
}

// MARK: - ComfyUI-GGUF loader names (city96): our UNETLoader / CLIPLoader read GGUF directly

func ggufNodes(env: Environment) -> [NodeDef] {
    let module = "custom_nodes.ComfyUI-GGUF"
    let unets = env.unetFiles().filter { $0.lowercased().hasSuffix(".gguf") }
    let clips = env.files(below: env.textEncodersDir, extensions: ["safetensors", "gguf"]) + env.files(below: env.modelsRoot.appending(path: "clip"), extensions: ["safetensors", "gguf"])
    let types: [Any] = [["stable_diffusion", "stable_cascade", "sd3", "stable_audio", "mochi", "ltxv", "pixart", "cosmos", "lumina2", "wan", "hidream", "chroma", "ace", "omnigen2", "qwen_image", "hunyuan_image", "flux2", "ovis", "longcat_image", "cogvideox", "lens", "pixeldit", "ideogram4", "boogu", "krea2", "joyimage", "mage", "minimax", "yue2", "flux3", "moss_image", "fibo2", "pan2"]]
    var defs: [NodeDef] = []
    defs.append(NodeDef(name: "UnetLoaderGGUF", displayName: "Unet Loader (GGUF)", category: "bootleg", pythonModule: module,
                        required: [("unet_name", [unets])], outputs: ["MODEL"], outputNames: ["MODEL"], looseCombos: ["unet_name"],
                        run: { inputs, _ in
                            let m = try env.loadUNet(stringInput(inputs, "unet_name") ?? "")
                            return NodeResult(outputs: [.flow(FlowRef(model: m))])
                        }))
    defs.append(NodeDef(name: "UnetLoaderGGUFAdvanced", displayName: "Unet Loader (GGUF/Advanced)", category: "bootleg", pythonModule: module,
                        required: [("unet_name", [unets]), ("dequant_dtype", [["default", "target", "float32", "float16", "bfloat16"], ["default": "default"]]),
                                   ("patch_dtype", [["default", "target", "float32", "float16", "bfloat16"], ["default": "default"]]),
                                   ("patch_on_device", ["BOOLEAN", ["default": false]])],
                        outputs: ["MODEL"], outputNames: ["MODEL"], looseCombos: ["unet_name"],
                        run: { inputs, _ in
                            let m = try env.loadUNet(stringInput(inputs, "unet_name") ?? "")
                            return NodeResult(outputs: [.flow(FlowRef(model: m))])
                        }))
    defs.append(NodeDef(name: "CLIPLoaderGGUF", displayName: "CLIPLoader (GGUF)", category: "bootleg", pythonModule: module,
                        required: [("clip_name", [clips.sorted()]), ("type", types)], outputs: ["CLIP"], outputNames: ["CLIP"], looseCombos: ["clip_name", "type"],
                        run: { inputs, _ in
                            let te = try env.loadTextEncoder(stringInput(inputs, "clip_name") ?? "", type: stringInput(inputs, "type") ?? "")
                            return NodeResult(outputs: [.flowClip(te)])
                        }))
    return defs
}

// MARK: - Upscale models (ComfyUI UpscaleModelLoader / ImageUpscaleWithModel)

nonisolated(unsafe) var loadedUpscaler: (String, UpscaleModel)?

func upscaleNodes(env: Environment) -> [NodeDef] {
    let dir = env.modelsRoot.appending(path: "upscale_models")
    let files = env.files(below: dir, extensions: ["pth", "pt", "safetensors", "ckpt", "bin"]).sorted { $0.lowercased() < $1.lowercased() }
    return [
        NodeDef(name: "UpscaleModelLoader", displayName: "Load Upscale Model", category: "model/loaders", pythonModule: "comfy_extras.nodes_upscale_model",
                required: [("model_name", [files])], outputs: ["UPSCALE_MODEL"], outputNames: ["UPSCALE_MODEL"], looseCombos: ["model_name"],
                run: { inputs, _ in
                    let name = stringInput(inputs, "model_name") ?? ""
                    if let l = loadedUpscaler, l.0 == name { return NodeResult(outputs: [.string("upscaler:" + name)]) }
                    guard let url = env.modelURL(dir, name), FileManager.default.fileExists(atPath: url.path) else { throw NodeError("Upscale model not found: \(name)") }
                    loadedUpscaler = (name, try UpscaleModel(url: url))
                    return NodeResult(outputs: [.string("upscaler:" + name)])
                }),
        NodeDef(name: "ImageUpscaleWithModel", displayName: "Upscale Image (using Model)", category: "image/upscaling", pythonModule: "comfy_extras.nodes_upscale_model",
                required: [("upscale_model", ["UPSCALE_MODEL"]), ("image", ["IMAGE"])], outputs: ["IMAGE"], outputNames: ["IMAGE"],
                run: { inputs, ctx in
                    guard case .string(let tag)? = inputs["upscale_model"] as? Value, tag.hasPrefix("upscaler:"), let l = loadedUpscaler, "upscaler:" + l.0 == tag else {
                        throw NodeError("Connect Load Upscale Model to upscale_model")
                    }
                    let img = try imageInput(inputs, "image")
                    let t0 = Date()
                    let out = try l.1.upscale(imageFloat(img), progress: ctx.progress)
                    log(String(format: "  Upscale ×%d (%@): %d×%d → %d×%d in %.1f s", l.1.scale, l.0, img.width, img.height, out.dim(2), out.dim(1), Date().timeIntervalSince(t0)))
                    return NodeResult(outputs: [.images(imagesFrom(out))])
                }),
    ]
}

// MARK: - Color matching (KJNodes ColorMatch = color-matcher: mkl, reinhard, hm and combinations)

enum ColorMatch {
    typealias M3 = [[Double]]
    static func mul(_ a: M3, _ b: M3) -> M3 { (0 ..< 3).map { i in (0 ..< 3).map { j in (0 ..< 3).reduce(0) { $0 + a[i][$1] * b[$1][j] } } } }
    static func t(_ a: M3) -> M3 { (0 ..< 3).map { i in (0 ..< 3).map { a[$0][i] } } }
    static func diag(_ v: [Double]) -> M3 { (0 ..< 3).map { i in (0 ..< 3).map { i == $0 ? v[i] : 0 } } }
    /// symmetric 3×3 eigen decomposition (Jacobi): values, vectors as columns
    static func eig(_ m: M3) -> ([Double], M3) {
        var a = m, v: M3 = diag([1, 1, 1])
        for _ in 0 ..< 50 {
            var p = 0, q = 1
            var big = abs(a[0][1])
            if abs(a[0][2]) > big { big = abs(a[0][2]); p = 0; q = 2 }
            if abs(a[1][2]) > big { big = abs(a[1][2]); p = 1; q = 2 }
            if big < 1e-15 { break }
            let th = 0.5 * atan2(2 * a[p][q], a[q][q] - a[p][p])
            let c = cos(th), s = sin(th)
            var r: M3 = diag([1, 1, 1])
            r[p][p] = c; r[q][q] = c; r[p][q] = s; r[q][p] = -s
            a = mul(t(r), mul(a, r)); v = mul(v, r)
        }
        return ((0 ..< 3).map { a[$0][$0] }, v)
    }
    static func stats(_ x: [Float], _ n: Int) -> ([Double], M3) {
        var mu = [0.0, 0, 0]
        for i in 0 ..< n { for c in 0 ..< 3 { mu[c] += Double(x[i * 3 + c]) } }
        mu = mu.map { $0 / Double(n) }
        var cov: M3 = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        for i in 0 ..< n {
            let d = (0 ..< 3).map { Double(x[i * 3 + $0]) - mu[$0] }
            for a in 0 ..< 3 { for b in 0 ..< 3 { cov[a][b] += d[a] * d[b] } }
        }
        return (mu, cov.map { $0.map { $0 / Double(max(1, n - 1)) } })
    }
    static func mkl(_ src: [Float], _ ref: [Float]) -> [Float] {
        let n = src.count / 3, m = ref.count / 3
        let (mr, cr) = stats(src, n), (mz, cz) = stats(ref, m)
        let (er, vr) = eig(cr)
        let valR = diag(er.map { sqrt(max(0, $0)) })
        let invR = diag(er.map { 1 / (sqrt(max(0, $0)) + 2.220446049250313e-16) })
        let c = mul(mul(mul(valR, t(vr)), cz), mul(vr, valR))
        let (ec, vc) = eig(c)
        let valC = diag(ec.map { sqrt(max(0, $0)) })
        let tm = mul(mul(mul(vr, invR), mul(mul(vc, valC), t(vc))), mul(invR, t(vr)))
        var out = [Float](repeating: 0, count: src.count)
        for i in 0 ..< n {
            let d = (0 ..< 3).map { Double(src[i * 3 + $0]) - mr[$0] }
            for a in 0 ..< 3 { out[i * 3 + a] = Float(tm[a][0] * d[0] + tm[a][1] * d[1] + tm[a][2] * d[2] + mz[a]) }
        }
        return out
    }
    static func reinhard(_ srcIn: [Float], _ refIn: [Float]) -> [Float] {
        let lms: M3 = [[0.3811, 0.5783, 0.0402], [0.1967, 0.7244, 0.0782], [0.0241, 0.1288, 0.8444]]
        let inv: M3 = [[4.4679, -3.5873, 0.1193], [-1.2186, 2.3809, -0.1624], [0.0497, -0.2439, 1.2045]]
        let b = diag([1 / sqrt(3.0), 1 / sqrt(6.0), 1 / sqrt(2.0)])
        let c: M3 = [[1, 1, 1], [1, 1, -2], [1, -1, 0]]
        let bc = mul(b, c), cb = mul(t(c), b)
        func lab(_ x: [Float]) -> [[Double]] {
            (0 ..< x.count / 3).map { i in
                let p = (0 ..< 3).map { Double(x[i * 3 + $0] == 0 ? 1 / 255 : x[i * 3 + $0]) }
                let l = (0 ..< 3).map { log10(lms[$0][0] * p[0] + lms[$0][1] * p[1] + lms[$0][2] * p[2]) }
                return (0 ..< 3).map { bc[$0][0] * l[0] + bc[$0][1] * l[1] + bc[$0][2] * l[2] }
            }
        }
        let ls = lab(srcIn), lr = lab(refIn)
        func ms(_ a: [[Double]]) -> ([Double], [Double]) {
            let n = Double(a.count)
            let mean = (0 ..< 3).map { c in a.reduce(0) { $0 + $1[c] } / n }
            let std = (0 ..< 3).map { c in sqrt(a.reduce(0) { $0 + pow($1[c] - mean[c], 2) } / n) }
            return (mean, std)
        }
        let (m1, s1) = ms(ls), (m2, s2) = ms(lr)
        var out = [Float](repeating: 0, count: srcIn.count)
        for (i, p) in ls.enumerated() {
            let r = (0 ..< 3).map { (p[$0] - m1[$0]) * (s2[$0] / s1[$0]) + m2[$0] }
            let l = (0 ..< 3).map { pow(10, cb[$0][0] * r[0] + cb[$0][1] * r[1] + cb[$0][2] * r[2]) }
            for a in 0 ..< 3 { out[i * 3 + a] = Float(inv[a][0] * l[0] + inv[a][1] * l[1] + inv[a][2] * l[2]) }
        }
        return out
    }
    static func histMatch(_ src: [Float], _ ref: [Float]) -> [Float] {
        var out = src
        for ch in 0 ..< 3 {
            let s = stride(from: ch, to: src.count, by: 3).map { src[$0] }, r = stride(from: ch, to: ref.count, by: 3).map { ref[$0] }
            func uniq(_ v: [Float]) -> ([Float], [Double]) {
                let sorted = v.sorted()
                var vals: [Float] = [], cdf: [Double] = []
                var cnt = 0
                for (k, x) in sorted.enumerated() {
                    cnt += 1
                    if k == sorted.count - 1 || sorted[k + 1] != x { vals.append(x); cdf.append(Double(cnt) / Double(v.count)) }
                }
                return (vals, cdf)
            }
            let (sv, sc) = uniq(s), (rv, rc) = uniq(r)
            // np.interp(src_cdf, ref_cdf, ref_vals)
            var mapped = [Float](repeating: 0, count: sv.count)
            var j = 0
            for (k, q) in sc.enumerated() {
                while j < rc.count - 1 && rc[j + 1] < q { j += 1 }
                if q <= rc[0] { mapped[k] = rv[0] } else if j >= rc.count - 1 { mapped[k] = rv[rc.count - 1] } else {
                    let f = (q - rc[j]) / (rc[j + 1] - rc[j])
                    mapped[k] = rv[j] + Float(f) * (rv[j + 1] - rv[j])
                }
            }
            var lookup: [Float: Float] = [:]
            for (k, x) in sv.enumerated() { lookup[x] = mapped[k] }
            for (i, idx) in stride(from: ch, to: src.count, by: 3).enumerated() { out[idx] = lookup[s[i]] ?? s[i] }
        }
        return out
    }
    static func transfer(_ src: [Float], _ ref: [Float], method: String) throws -> [Float] {
        switch method {
        case "mkl", "default": return mkl(src, ref)
        case "reinhard": return reinhard(src, ref)
        case "hm": return histMatch(src, ref)
        case "hm-mkl-hm": return histMatch(mkl(histMatch(src, ref), ref), ref)
        default: throw NodeError("ColorMatch: unsupported method \(method). Choose mkl, reinhard, hm or hm-mkl-hm.")
        }
    }
}

func colorMatchNodes(add: AddNode) {
    add("ColorMatch", ["image_ref", "image_target", "method"], false) { inputs, _ in
        let ref = try imageInput(inputs, "image_ref"), tgt = try imageInput(inputs, "image_target")
        let strength = Float(asDouble(inputs["strength"]) ?? 1)
        if strength == 0 { return NodeResult(outputs: [.images(tgt)]) }
        let method = stringInput(inputs, "method") ?? "mkl"
        var outs: [MLXArray] = []
        for i in 0 ..< tgt.count {
            let s = imageFloat(SDXLImages(pixels: tgt.pixels[i ..< i + 1])).asArray(Float.self)
            let r = imageFloat(SDXLImages(pixels: ref.pixels[min(i, ref.count - 1) ..< min(i, ref.count - 1) + 1])).asArray(Float.self)
            var res = try ColorMatch.transfer(s, r, method: method)
            if strength != 1 { for k in res.indices { res[k] = s[k] + strength * (res[k] - s[k]) } }
            outs.append(MLXArray(res, [1, tgt.height, tgt.width, 3]))
        }
        return NodeResult(outputs: [.images(imagesFrom(concatenated(outs, axis: 0)))])
    }
}

// MARK: - Video Helper Suite (Kosinkadink): Video Combine, Select Every Nth

func vhsNodes(env: Environment) -> [NodeDef] {
    let module = "custom_nodes.ComfyUI-VideoHelperSuite"
    let mp4Widgets: [Any] = [["pix_fmt", ["yuv420p", "yuv420p10le"]], ["crf", "INT", ["default": 19, "min": 0, "max": 100, "step": 1]],
                             ["trim_to_audio", "BOOLEAN", ["default": false]]]
    let formats = ["image/gif", "video/h264-mp4", "video/h265-mp4"]
    var combine = NodeDef(
        name: "VHS_VideoCombine", displayName: "Video Combine 🎥🅥🅗🅢", category: "Video Helper Suite 🎥🅥🅗🅢", pythonModule: module,
        required: [
            ("images", ["IMAGE"]),
            ("frame_rate", ["FLOAT", ["default": 8, "min": 1, "step": 1]]),
            ("loop_count", ["INT", ["default": 0, "min": 0, "max": 100, "step": 1]]),
            ("filename_prefix", ["STRING", ["default": "AnimateDiff"]]),
            ("format", [formats, ["formats": ["video/h264-mp4": mp4Widgets, "video/h265-mp4": mp4Widgets]]]),
            ("pingpong", ["BOOLEAN", ["default": false]]),
            ("save_output", ["BOOLEAN", ["default": true]]),
        ],
        // The bundled editor does not create VHS's dynamic format widgets.
        optional: [("audio", ["AUDIO"]), ("meta_batch", ["VHS_BatchManager"]), ("vae", ["VAE"]),
                   ("save_metadata", ["BOOLEAN", ["default": true,
                       "tooltip": "Include prompt and workflow in MP4 files when enabled in Settings. Does not affect GIFs."]])],
        hidden: [("prompt", "PROMPT"), ("extra_pnginfo", "EXTRA_PNGINFO"), ("unique_id", "UNIQUE_ID")],
        outputs: ["VHS_FILENAMES"], outputNames: ["Filenames"], outputNode: true,
        looseCombos: ["format", "pix_fmt"],
        run: { inputs, ctx in
            guard case .images(let imgs)? = inputs["images"] as? Value else { throw NodeError("Missing images") }
            var frames = imgs.pixels
            if asBool(inputs["pingpong"]) == true, frames.dim(0) > 2 {
                let n = frames.dim(0)
                frames = concatenated([frames, frames.take(MLXArray((1 ..< n - 1).reversed().map { Int32($0) }), axis: 0)], axis: 0)
            }
            let fps = asDouble(inputs["frame_rate"]) ?? 8
            var format = stringInput(inputs, "format") ?? "video/h264-mp4"
            if !formats.contains(format) { log("  Video Combine: unsupported format \(format). Saving as H.264 MP4."); format = "video/h264-mp4" }
            let ext = format == "image/gif" ? "gif" : "mp4"
            let save = asBool(inputs["save_output"]) ?? true
            let (url, sub, name) = try env.nextOutputFile(prefix: stringInput(inputs, "filename_prefix") ?? "AnimateDiff",
                                                          ext: ext, temporary: !save)
            if format == "image/gif" {
                try VideoWriter.writeGIF(frames, fps: fps, loop: asInt(inputs["loop_count"]) ?? 0, to: url)
            } else {
                var audio: MLXArray?, rate = 48000
                if case .audio(let a, let r)? = inputs["audio"] as? Value { audio = a; rate = r }
                var v = LTX2Video(frames: frames, audio: audio, fps: fps)
                v.sampleRate = rate
                // crf 0…51 -> VideoToolbox quality (crf 19 ≈ 0.85)
                let crf = Double(asInt(inputs["crf"]) ?? 19)
                try VideoWriter.writeMP4(v, to: url, quality: max(0.1, min(1, 1 - crf / 128)), hevc: format == "video/h265-mp4",
                                         metadata: ctx.videoTags)
            }
            log("  Video Combine: \(sub.isEmpty ? name : sub + "/" + name) (\(frames.dim(0)) frames)")
            let entry: JSON = ["filename": name, "subfolder": sub, "type": save ? "output" : "temp", "format": format, "frame_rate": fps,
                               "workflow": "", "fullpath": url.path]
            return NodeResult(outputs: [.string(url.path)], ui: ["gifs": [entry], "images": [["filename": name, "subfolder": sub, "type": save ? "output" : "temp"]], "animated": [true]])
        })
    combine.description = "Combines images into a video (GIF, H.264 or H.265 MP4)"
    let nth = NodeDef(
        name: "VHS_SelectEveryNthImage", displayName: "Select Every Nth Image 🎥🅥🅗🅢", category: "Video Helper Suite 🎥🅥🅗🅢/image", pythonModule: module,
        required: [("images", ["IMAGE"]), ("select_every_nth", ["INT", ["default": 1, "min": 1, "max": 9_223_372_036_854_775_807, "step": 1]]),
                   ("skip_first_images", ["INT", ["default": 0, "min": 0, "max": 9_223_372_036_854_775_807, "step": 1]])],
        outputs: ["IMAGE", "INT"], outputNames: ["IMAGE", "count"],
        run: { inputs, _ in
            let i = try imageInput(inputs, "images")
            let n = max(1, asInt(inputs["select_every_nth"]) ?? 1), skip = max(0, asInt(inputs["skip_first_images"]) ?? 0)
            let idx = stride(from: skip, to: i.count, by: n).map { Int32($0) }
            guard !idx.isEmpty else { throw NodeError("Select Every Nth: no images left") }
            return NodeResult(outputs: [.images(SDXLImages(pixels: i.pixels.take(MLXArray(idx), axis: 0))), .int(idx.count)])
        })
    return [combine, nth]
}

// MARK: - SDMLX Create Video (Comfy Create Video + optional audio switch and spatial upscaling)

func sdmlxCreateVideoNode(env: Environment) -> NodeDef {
    let upDir = env.modelsRoot.appending(path: "upscale_models")
    let upFiles = env.files(below: upDir, extensions: ["pth", "pt", "safetensors", "ckpt", "bin"]).sorted { $0.lowercased() < $1.lowercased() }
    return NodeDef(
        name: "SDMLXCreateVideo", displayName: "🍏 SDMLX Create Video", category: "SDMLX/Image", pythonModule: "custom_nodes.sdmlx",
        description: "Comfy Create Video with optional audio and spatial upscaling. Select an installed upscale model under Advanced; None uses upscale_by. Connect VIDEO to Save Video.",
        required: [
            ("images", ["IMAGE"]),
            ("fps", ["FLOAT", ["default": 30.0, "min": 1.0, "max": 120.0, "step": 1.0]]),
            ("audio_enabled", ["BOOLEAN", ["default": true, "label_on": "on", "label_off": "off",
                                           "tooltip": "Include connected audio. Off omits the track; it does not disable audio generation inside a sampler."]]),
            ("upscale_enabled", ["BOOLEAN", ["default": false, "label_on": "on", "label_off": "off"]]),
            ("upscale_by", ["FLOAT", ["default": 2.0, "min": 0.01, "max": 8.0, "step": 0.01, "advanced": true,
                                      "tooltip": "Used only when Upscale is on and upscale model is None."]]),
            ("upscale_method", [["nearest-exact", "bilinear", "area", "bicubic", "lanczos"], ["default": "lanczos", "advanced": true,
                                                                                            "tooltip": "Used only without an upscale model."]]),
        ],
        optional: [
            ("audio", ["AUDIO", ["lazy": true]]),
            ("bit_depth", [["auto", 8, 10], ["default": "auto", "advanced": true]]),
            ("color_space", [["sRGB", "HDR", "HDR PQ"], ["default": "sRGB", "advanced": true]]),
            ("chroma_subsampling", [["auto", "4:2:0", "4:2:2", "4:4:4"], ["default": "auto", "advanced": true]]),
            ("codec", [["none", "h264", "h265", "prores", "av1"], ["default": "none", "advanced": true]]),
            ("upscale_model_name", [["None"] + upFiles, ["default": "None", "advanced": true,
                                                          "tooltip": "Installed upscale models. None uses upscale_by; a model uses its native scale. Not loaded when Upscale is off."]]),
        ],
        outputs: ["VIDEO"], outputNames: ["VIDEO"],
        looseCombos: ["bit_depth", "color_space", "chroma_subsampling", "codec", "upscale_model_name", "upscale_method"],
        run: { inputs, ctx in
            guard case .images(var imgs)? = inputs["images"] as? Value else { throw NodeError("Missing images") }
            if asBool(inputs["upscale_enabled"]) == true {
                let name = stringInput(inputs, "upscale_model_name") ?? "None"
                if name != "None" {
                    if loadedUpscaler?.0 != name {
                        guard let url = env.modelURL(upDir, name), FileManager.default.fileExists(atPath: url.path) else { throw NodeError("Upscale model not found: \(name)") }
                        loadedUpscaler = (name, try UpscaleModel(url: url))
                    }
                    // Keep only finished uint8 frames, even for clips that fit in a single tile.
                    let model = loadedUpscaler!.1, count = imgs.count
                    var frames: [MLXArray] = []
                    for i in 0..<count {
                        let frame = SDXLImages(pixels: imgs.pixels[i..<(i + 1)])
                        let pixels = imagesFrom(try model.upscale(imageFloat(frame)) { done, tiles in
                            ctx.progress(i * tiles + done, count * tiles)
                        }).pixels
                        eval(pixels)
                        frames.append(pixels)
                    }
                    imgs = SDXLImages(pixels: concatenated(frames, axis: 0))
                } else {
                    let f = asDouble(inputs["upscale_by"]) ?? 2
                    let x = imageFloat(imgs)
                    imgs = imagesFrom(resizeImage(x, width: Int((Double(x.dim(2)) * f).rounded()), height: Int((Double(x.dim(1)) * f).rounded()),
                                                  method: stringInput(inputs, "upscale_method") ?? "lanczos"))
                }
            }
            var audio: MLXArray?, rate = 48000
            if asBool(inputs["audio_enabled"]) != false, case .audio(let a, let r)? = inputs["audio"] as? Value { audio = a; rate = r }
            var v = LTX2Video(frames: imgs.pixels, audio: audio, fps: asDouble(inputs["fps"]) ?? 30)
            v.sampleRate = rate
            return NodeResult(outputs: [.video(v)])
        })
}

// MARK: - rgthree: Any Switch, Context nodes, Lora Loader Stack, small helpers

let rgthreeContextKeys = ["model", "clip", "vae", "positive", "negative", "latent", "images", "seed", "steps", "step_refiner", "cfg",
                          "ckpt_name", "sampler", "scheduler", "clip_width", "clip_height", "text_pos_g", "text_pos_l", "text_neg_g",
                          "text_neg_l", "mask", "control_net"]
let rgthreeOrigContextKeys = ["model", "clip", "vae", "positive", "negative", "latent", "images", "seed"]

func rgthreeNodes(env: Environment, add: AddNode) {
    func ctxEmpty(_ v: Any?) -> Bool {
        guard case .context(let c)? = v as? Value else { return true }
        return c.isEmpty
    }
    func ctxOut(_ c: [String: Value], _ keys: [String]) -> NodeResult {
        NodeResult(outputs: [.context(c)] + keys.map { c[$0] })
    }
    func newContext(_ inputs: [String: Any]) -> [String: Value] {
        var c: [String: Value] = [:]
        if case .context(let b)? = inputs["base_ctx"] as? Value { c = b }
        for k in rgthreeContextKeys {
            if let v = inputs[k] as? Value { c[k] = v }
            else if let s = inputs[k] as? String { c[k] = .string(s) }
            else if let n = inputs[k] as? NSNumber { c[k] = CFNumberIsFloatType(n) ? .float(n.doubleValue) : .int(n.intValue) }
        }
        return c
    }
    add("Any Switch (rgthree)", [], false) { inputs, _ in
        // first connected input (any_01, any_02, …) that carries a value
        for k in inputs.keys.filter({ $0.hasPrefix("any_") }).sorted() {
            if let v = inputs[k] as? Value {
                if case .context(let c) = v, c.isEmpty { continue }
                return NodeResult(outputs: [v])
            }
            if let s = inputs[k] as? String { return NodeResult(outputs: [.string(s)]) }
            if let n = inputs[k] as? NSNumber { return NodeResult(outputs: [CFNumberIsFloatType(n) ? .float(n.doubleValue) : .int(n.intValue)]) }
        }
        return NodeResult(outputs: [nil])
    }
    add("Context (rgthree)", [], false) { inputs, _ in ctxOut(newContext(inputs), rgthreeOrigContextKeys) }
    add("Context Big (rgthree)", [], false) { inputs, _ in ctxOut(newContext(inputs), rgthreeContextKeys) }
    for (name, keys) in [("Context Switch (rgthree)", rgthreeOrigContextKeys), ("Context Switch Big (rgthree)", rgthreeContextKeys)] {
        add(name, [], false) { inputs, _ in
            for k in inputs.keys.filter({ $0.hasPrefix("ctx_") }).sorted() where !ctxEmpty(inputs[k]) {
                if case .context(let c)? = inputs[k] as? Value { return ctxOut(c, keys) }
            }
            return NodeResult(outputs: [nil] + keys.map { _ in nil })
        }
    }
    for (name, keys) in [("Context Merge (rgthree)", rgthreeOrigContextKeys), ("Context Merge Big (rgthree)", rgthreeContextKeys)] {
        add(name, [], false) { inputs, _ in
            var merged: [String: Value] = [:]
            for k in inputs.keys.filter({ $0.hasPrefix("ctx_") }).sorted() {
                if case .context(let c)? = inputs[k] as? Value { for (kk, v) in c { merged[kk] = v } }
            }
            return ctxOut(merged, keys)
        }
    }
    add("Display Int (rgthree)", ["input"], true) { inputs, _ in NodeResult(outputs: [], ui: ["text": [asInt(inputs["input"]) ?? 0]]) }
    add("KSampler Config (rgthree)", ["steps_total", "refiner_step", "cfg", "sampler_name", "scheduler"], false) { inputs, _ in
        NodeResult(outputs: [.int(asInt(inputs["steps_total"]) ?? 30), .int(asInt(inputs["refiner_step"]) ?? 24), .float(asDouble(inputs["cfg"]) ?? 8),
                             .string(stringInput(inputs, "sampler_name") ?? "euler"), .string(stringInput(inputs, "scheduler") ?? "normal")])
    }
    add("SDXL Empty Latent Image (rgthree)", ["dimensions", "clip_scale", "batch_size"], false) { inputs, _ in
        let parts = (stringInput(inputs, "dimensions") ?? "1024 x 1024").split(separator: "x").map { $0.trimmingCharacters(in: .whitespaces) }
        let w = Int(parts.first ?? "1024") ?? 1024, h = Int(parts.count > 1 ? String(parts[1].split(separator: " ")[0]) : "1024") ?? 1024
        let cs = asDouble(inputs["clip_scale"]) ?? 2
        return NodeResult(outputs: [.latent(.empty(width: w, height: h, batch: max(1, asInt(inputs["batch_size"]) ?? 1))), .int(Int(Double(w) * cs)), .int(Int(Double(h) * cs))])
    }
    add("Image or Latent Size (rgthree)", [], false) { inputs, _ in
        switch inputs["input"] as? Value {
        case .latent(let l)?: return NodeResult(outputs: [.int(l.width), .int(l.height)])
        case .flowLatent(let z, let fam, _)?: let f = fam == "flux2" ? 16 : 8; return NodeResult(outputs: [.int(z.dim(3) * f), .int(z.dim(2) * f)])
        case .images(let i)?: return NodeResult(outputs: [.int(i.width), .int(i.height)])
        case .mask(let m)?: return NodeResult(outputs: [.int(m.dim(-1)), .int(m.dim(-2))])
        default: throw NodeError("input requires an image, latent or mask")
        }
    }
    add("Image Resize (rgthree)", ["image", "measurement", "width", "height", "fit", "method"], false) { inputs, _ in
        let img = imageFloat(try imageInput(inputs, "image"))
        let H = img.dim(1), W = img.dim(2)
        var width = asInt(inputs["width"]) ?? 0, height = asInt(inputs["height"]) ?? 0
        var fit = stringInput(inputs, "fit") ?? "crop"
        let method = stringInput(inputs, "method") ?? "nearest-exact"
        if stringInput(inputs, "measurement") == "percentage" {
            width = Int((Double(width) * Double(W) / 100).rounded()); height = Int((Double(height) * Double(H) / 100).rounded())
        }
        if (width == 0 && height == 0) || (width == W && height == H) { return NodeResult(outputs: [inputs["image"] as? Value, .int(W), .int(H)]) }
        if width == 0 || height == 0 {
            if width == 0 { width = Int((Double(height) / Double(H) * Double(W)).rounded()) }
            if height == 0 { height = Int((Double(width) / Double(W) * Double(H)).rounded()) }
            fit = "contain"
        }
        var rw = width, rh = height
        let byH = Double(height) / Double(H) * Double(W), byW = Double(width) / Double(W) * Double(H)
        if fit == "crop" { if byH > Double(width) { rw = Int(byH.rounded()) } else if byW > Double(height) { rh = Int(byW.rounded()) } }
        else { if byH > Double(width) { rh = Int(byW.rounded()) } else if byW > Double(height) { rw = Int(byH.rounded()) } }
        var out = resizeImage(img, width: rw, height: rh, method: method)
        if fit != "contain" {
            if out.dim(2) > width { let x = (out.dim(2) - width) / 2; out = out[0..., 0..., x ..< x + width] }
            if out.dim(1) > height { let y = (out.dim(1) - height) / 2; out = out[0..., y ..< y + height] }
            if out.dim(2) != width || out.dim(1) != height {
                let x = (width - out.dim(2)) / 2, y = (height - out.dim(1)) / 2
                out = padded(out, widths: [0, [y, height - out.dim(1) - y], [x, width - out.dim(2) - x], 0])
            }
        }
        return NodeResult(outputs: [.images(imagesFrom(out)), .int(out.dim(2)), .int(out.dim(1))])
    }
    add("Lora Loader Stack (rgthree)", ["model", "clip"], false) { inputs, _ in
        var specs: [LoRASpec] = []
        for i in 1 ... 4 {
            let name = stringInput(inputs, String(format: "lora_%02d", i)) ?? "None"
            if name != "None", let s = try loraSpec(env, name, asDouble(inputs[String(format: "strength_%02d", i)]) ?? 1) { specs.append(s) }
        }
        if case .ltxModel(let m, let l, let face)? = inputs["model"] as? Value { return NodeResult(outputs: [.ltxModel(m, loras: l + specs, face: face), inputs["clip"] as? Value]) }
        if let r = flowLoRAResult(inputs, specs, clipKey: "clip") { return r }
        var m = try modelInput(inputs, "model"), c = try modelInput(inputs, "clip")
        m.unetLoRAs += specs; c.clipLoRAs += specs
        return NodeResult(outputs: [.model(m), .model(c)])
    }
}
