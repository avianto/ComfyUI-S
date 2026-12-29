// Image and mask helpers for inpainting, Hires Fix and Tiled Upscale.

import Accelerate
import Foundation
import MLX

extension SDXLImages {
    /// High-quality resize (vImage, Lanczos-like) of every image in the batch.
    public func resized(width: Int, height: Int) -> SDXLImages {
        if width == self.width && height == self.height { return self }
        var outs: [MLXArray] = []
        for b in 0 ..< count {
            let rgb = pixels[b].asType(.uint8)
            let alpha = MLXArray.full([self.height, self.width, 1], values: MLXArray(UInt8(255)))
            var src = concatenated([rgb, alpha], axis: -1).asArray(UInt8.self)
            var dst = [UInt8](repeating: 0, count: width * height * 4)
            src.withUnsafeMutableBytes { sp in
                dst.withUnsafeMutableBytes { dp in
                    var s = vImage_Buffer(data: sp.baseAddress, height: vImagePixelCount(self.height),
                                          width: vImagePixelCount(self.width), rowBytes: self.width * 4)
                    var d = vImage_Buffer(data: dp.baseAddress, height: vImagePixelCount(height),
                                          width: vImagePixelCount(width), rowBytes: width * 4)
                    vImageScale_ARGB8888(&s, &d, nil, vImage_Flags(kvImageHighQualityResampling))
                }
            }
            outs.append(MLXArray(dst, [height, width, 4])[0..., 0..., ..<3].expandedDimensions(axis: 0))
        }
        return SDXLImages(pixels: concatenated(outs, axis: 0))
    }

    /// Pads with repeated edge pixels to (width, height), centred like SDMLX. Returns the crop to undo it.
    public func paddedEdge(width: Int, height: Int) -> (SDXLImages, (x: Int, y: Int, width: Int, height: Int)) {
        let pw = width - self.width, ph = height - self.height
        let left = pw / 2, top = ph / 2
        return (SDXLImages(pixels: padEdge(pixels, top: top, bottom: ph - top, left: left, right: pw - left)),
                (left, top, self.width, self.height))
    }
}

/// Edge-replicate padding for [B,H,W,C] arrays.
public func padEdge(_ x: MLXArray, top: Int, bottom: Int, left: Int, right: Int) -> MLXArray {
    var a = x
    if top > 0 { a = concatenated([repeated(a[0..., ..<1], count: top, axis: 1), a], axis: 1) }
    if bottom > 0 { a = concatenated([a, repeated(a[0..., (a.dim(1) - 1)...], count: bottom, axis: 1)], axis: 1) }
    if left > 0 { a = concatenated([repeated(a[0..., 0..., ..<1], count: left, axis: 2), a], axis: 2) }
    if right > 0 { a = concatenated([a, repeated(a[0..., 0..., (a.dim(2) - 1)...], count: right, axis: 2)], axis: 2) }
    return a
}

public enum MaskOps {
    /// Brings a ComfyUI MASK [1,H,W] (or [H,W]) to the image size (nearest; LoadImage's empty 64×64 mask stays empty).
    public static func fit(_ mask: MLXArray, width: Int, height: Int) -> MLXArray {
        var m = mask.asType(.float32)
        if m.ndim == 2 { m = m.expandedDimensions(axis: 0) }
        if m.dim(1) == height && m.dim(2) == width { return clip(m, min: 0, max: 1) }
        let ys = MLXArray((0 ..< height).map { Int32($0 * m.dim(1) / height) })
        let xs = MLXArray((0 ..< width).map { Int32($0 * m.dim(2) / width) })
        return clip(m.take(ys, axis: 1).take(xs, axis: 2), min: 0, max: 1)
    }

    /// Max-pool dilation by `by` pixels (SDMLX grow_mask_tensor). Mask [1,H,W].
    public static func grow(_ m: MLXArray, by: Int) -> MLXArray {
        guard by > 0 else { return m }
        let h = m.dim(1), w = m.dim(2)
        let p = padded(m, widths: [[0, 0], [by, by], [by, by]], value: MLXArray(Float(0)))
        var rows = p[0..., 0 ..< h, 0...]
        for d in 1 ... (2 * by) { rows = maximum(rows, p[0..., d ..< d + h, 0...]) }
        var out = rows[0..., 0..., 0 ..< w]
        for d in 1 ... (2 * by) { out = maximum(out, rows[0..., 0..., d ..< d + w]) }
        return out
    }

    /// Area downsample by 8 to latent size: [1,H,W] -> [1,H/8,W/8,1]
    static func toLatent(_ m: MLXArray) -> MLXArray {
        let h = m.dim(1) / 8, w = m.dim(2) / 8
        return m[0..., ..<(h * 8), ..<(w * 8)].reshaped(1, h, 8, w, 8).mean(axes: [2, 4]).reshaped(1, h, w, 1)
    }
}

extension SDXLModel {
    /// SDMLX_InpaintConditioning for SDXL: pad to a multiple of 64, encode the original, noise mask grown by 4 px.
    public func inpaintLatent(image: SDXLImages, mask: MLXArray, noiseMask: Bool) -> SDXLLatent {
        let w = max(64, Int((Double(image.width) / 64).rounded(.up)) * 64)
        let h = max(64, Int((Double(image.height) / 64).rounded(.up)) * 64)
        let source = SDXLImages(pixels: image.pixels[0 ..< 1])
        let m = MaskOps.fit(mask, width: image.width, height: image.height)
        let (padded, crop) = source.paddedEdge(width: w, height: h)
        let pm = padEdge(m.expandedDimensions(axis: -1), top: crop.y, bottom: h - image.height - crop.y,
                         left: crop.x, right: w - image.width - crop.x)[0..., 0..., 0..., 0]
        var latent = encodeImages(padded)
        if w != image.width || h != image.height { latent.decodeCrop = crop }
        if noiseMask {
            latent.noiseMask = clip(MaskOps.toLatent(MaskOps.grow(pm, by: 4)), min: 0, max: 1)
            latent.composite = (source, m)
        }
        return latent
    }
}

extension SDXLModel {
    /// SDMLX_HiresFix: encode, sample with denoise, decode (full or tiled).
    public func hiresFix(resized up: SDXLImages, vae: SDXLModel, positive: SDXLConditioning, negative: SDXLConditioning,
                         options: SampleOptions, decodeTiled: Bool, tilePixels: Int, overlapPixels: Int,
                         progress: (Int, Int) -> Bool, preview: ((MLXArray) -> Void)?) throws -> (SDXLImages, SDXLLatent) {
        let latent = vae.encodeImages(up)
        let out = try sample(positive: positive, negative: negative, latent: latent, options: options, progress: progress, preview: preview)
        let decoded = vae.decode(out, tiled: decodeTiled, tilePixels: tilePixels, overlapPixels: overlapPixels)
        return (options.upscaleMask?.protectingBlack(decoded, source: up) ?? decoded, out)
    }

    /// SDMLX_TiledUpscale with optional Tile ControlNet: resize, then re-render overlapping tiles and blend them.
    public func tiledUpscale(image: SDXLImages, width: Int, height: Int, tileSize: Int, overlap: Int,
                             positive: SDXLConditioning, negative: SDXLConditioning, options: SampleOptions,
                             tileControl: (net: SDXLControlNet, strength: Double)? = nil,
                             progress: (Int, Int) -> Bool, preview: ((MLXArray) -> Void)?) throws -> SDXLImages {
        let up = image.resized(width: width, height: height)
        if options.denoise <= 0 { return up }
        let decoded = try SDXLImages.renderTiles(width: width, height: height, batch: up.count,
                                                  tileSize: tileSize, overlap: overlap) { tile in
            var o = options
            o.seed = options.seed &+ UInt64(tile.index)
            o.upscaleMask = options.upscaleMask?.tile(x: tile.x, y: tile.y)
            let tileImg = tile.crop(up)
            var positive = positive
            if let t = tileControl, t.strength > 1e-6 {
                // the tile itself is the control image ("tile" type of the Union models)
                if positive.controls.isEmpty { positive.controls = negative.controls }
                positive.controls.append(SDXLControl(net: t.net, image: tileImg, types: t.net.isUnion ? [6] : [],
                                                     timing: .init(strength: t.strength), fit: .stretch))
            }
            let lat = try sample(positive: positive, negative: negative, latent: encodeImages(tileImg), options: o,
                                 progress: { done, steps in progress(tile.index * steps + done, tile.total * steps) },
                                 preview: preview)
            return decode(lat, tiled: false)
        }
        return options.upscaleMask?.protectingBlack(decoded, source: up) ?? decoded
    }
}

/// Pixel coordinates shared by the image, mask and any spatial controls.
public struct UpscaleTile {
    public let x: Range<Int>, y: Range<Int>
    public let index: Int, total: Int

    public func crop(_ image: SDXLImages) -> SDXLImages {
        SDXLImages(pixels: image.pixels[0..., y, x, 0...])
    }

    /// Channel-first latents use the pixel grid of their VAE.
    public func cropFlowLatent(_ latent: MLXArray, factor: Int) -> MLXArray {
        latent[0..., 0..., (y.lowerBound / factor)..<(y.upperBound / factor), (x.lowerBound / factor)..<(x.upperBound / factor)]
    }
}

extension SDXLImages {
    /// Render one tile at a time and normalize the overlapping ramps in pixel space.
    public static func renderTiles(width: Int, height: Int, batch: Int, tileSize: Int, overlap: Int,
                                   render: (UpscaleTile) throws -> SDXLImages) throws -> SDXLImages {
        let tile = max(64, tileSize / 64 * 64)
        let ov = min(max(0, overlap / 64 * 64), max(0, tile - 64))
        let tw = min(tile, width), th = min(tile, height)
        func starts(_ length: Int, _ t: Int) -> [Int] {
            if length <= t { return [0] }
            var s = [0]
            while s.last! + t < length {
                let n = min(length - t, s.last! + max(1, t - ov))
                if n <= s.last! { break }
                s.append(n)
            }
            return s
        }
        let xs = starts(width, tw), ys = starts(height, th)
        let total = xs.count * ys.count
        var output = MLXArray.zeros([batch, height, width, 3])
        var weight = MLXArray.zeros([1, height, width, 1])
        func ramp(_ n: Int, _ low: Bool, _ high: Bool) -> MLXArray {
            var r = [Float](repeating: 1, count: n)
            let o = min(ov, n)
            if o > 1 {
                for i in 0 ..< o {
                    let v = Float(i) / Float(o - 1)
                    if low { r[i] = min(r[i], v) }
                    if high { r[n - o + i] = min(r[n - o + i], 1 - v) }
                }
            }
            return MLXArray(r)
        }
        var index = 0
        for y0 in ys {
            let y1 = min(height, y0 + th)
            for x0 in xs {
                let x1 = min(width, x0 + tw)
                let part = UpscaleTile(x: x0 ..< x1, y: y0 ..< y1, index: index, total: total)
                let rendered = try render(part)
                guard rendered.width == part.x.count, rendered.height == part.y.count, rendered.count == batch else {
                    throw SDXLError.unsupported("Upscale tile dimensions do not match the output grid.")
                }
                let pix = rendered.pixels.asType(.float32) / 255
                let m = ramp(y1 - y0, y0 > 0, y1 < height).reshaped(1, y1 - y0, 1, 1) * ramp(x1 - x0, x0 > 0, x1 < width).reshaped(1, 1, x1 - x0, 1)
                output[0..., y0 ..< y1, x0 ..< x1, 0...] = output[0..., y0 ..< y1, x0 ..< x1, 0...] + pix * m
                weight[0..., y0 ..< y1, x0 ..< x1, 0...] = weight[0..., y0 ..< y1, x0 ..< x1, 0...] + m
                eval(output, weight)
                Memory.clearCache()
                index += 1
            }
        }
        let result = clip(output / maximum(weight, 1e-6), min: 0, max: 1) * 255
        return SDXLImages(pixels: result.round().asType(.uint8))
    }
}

extension MaskOps {
    /// Bilinear resize of a mask [1,H,W] (align_corners = false, like torch).
    /// torch "area" interpolation (adaptive average pooling). Mask [1, H, W] -> [1, height, width]
    public static func area(_ m: MLXArray, height: Int, width: Int) -> MLXArray {
        let ih = m.dim(1), iw = m.dim(2)
        let a = m[0].asType(.float32).asArray(Float.self)
        var out = [Float](repeating: 0, count: height * width)
        for y in 0 ..< height {
            let y0 = y * ih / height, y1 = max(y0 + 1, ((y + 1) * ih + height - 1) / height)
            for x in 0 ..< width {
                let x0 = x * iw / width, x1 = max(x0 + 1, ((x + 1) * iw + width - 1) / width)
                var s: Float = 0
                for yy in y0 ..< y1 { for xx in x0 ..< x1 { s += a[yy * iw + xx] } }
                out[y * width + x] = s / Float((y1 - y0) * (x1 - x0))
            }
        }
        return MLXArray(out, [1, height, width])
    }

    public static func bilinear(_ m: MLXArray, height: Int, width: Int) -> MLXArray {
        let h = m.dim(1), w = m.dim(2)
        if h == height && w == width { return m }
        func axis(_ out: Int, _ inn: Int) -> (MLXArray, MLXArray, MLXArray) {
            var i0 = [Int32](), i1 = [Int32](), f = [Float]()
            for o in 0 ..< out {
                let src = max(0, (Double(o) + 0.5) * Double(inn) / Double(out) - 0.5)
                let a = min(Int(src), inn - 1)
                i0.append(Int32(a)); i1.append(Int32(min(a + 1, inn - 1))); f.append(Float(src - Double(a)))
            }
            return (MLXArray(i0), MLXArray(i1), MLXArray(f))
        }
        let (y0, y1, fy) = axis(height, h), (x0, x1, fx) = axis(width, w)
        let top = m.take(y0, axis: 1), bottom = m.take(y1, axis: 1)
        let rows = top * (1 - fy.reshaped(1, height, 1)) + bottom * fy.reshaped(1, height, 1)
        let left = rows.take(x0, axis: 2), right = rows.take(x1, axis: 2)
        return left * (1 - fx.reshaped(1, 1, width)) + right * fx.reshaped(1, 1, width)
    }

    /// Exact Euclidean distance of every pixel to the nearest flagged pixel (flagged = 0), Felzenszwalb & Huttenlocher.
    public static func euclideanDistance(toNonzero flags: [UInt8], height h: Int, width w: Int) -> [Float] {
        let inf = 1e20
        var f = [Double](repeating: 0, count: h * w)
        for i in 0 ..< h * w { f[i] = flags[i] != 0 ? 0 : inf }
        func transform1D(_ g: [Double]) -> [Double] {
            let n = g.count
            var d = [Double](repeating: 0, count: n), v = [Int](repeating: 0, count: n), z = [Double](repeating: 0, count: n + 1)
            var k = 0
            v[0] = 0; z[0] = -.infinity; z[1] = .infinity
            for q in 1 ..< max(n, 1) {
                var s = ((g[q] + Double(q * q)) - (g[v[k]] + Double(v[k] * v[k]))) / Double(2 * q - 2 * v[k])
                while s <= z[k] {
                    k -= 1
                    s = ((g[q] + Double(q * q)) - (g[v[k]] + Double(v[k] * v[k]))) / Double(2 * q - 2 * v[k])
                }
                k += 1; v[k] = q; z[k] = s; z[k + 1] = .infinity
            }
            k = 0
            for q in 0 ..< n {
                while z[k + 1] < Double(q) { k += 1 }
                d[q] = Double((q - v[k]) * (q - v[k])) + g[v[k]]
            }
            return d
        }
        // columns, then rows
        for x in 0 ..< w {
            let col = transform1D((0 ..< h).map { f[$0 * w + x] })
            for y in 0 ..< h { f[y * w + x] = col[y] }
        }
        for y in 0 ..< h {
            let row = transform1D(Array(f[y * w ..< (y + 1) * w]))
            for x in 0 ..< w { f[y * w + x] = row[x] }
        }
        return f.map { Float($0.squareRoot()) }
    }

    /// Gaussian blur like torchvision.GaussianBlur(kernel = 2·amount+1, sigma = 10) with reflect padding. Mask [1,H,W].
    public static func gaussian(_ m: MLXArray, amount: Int, sigma: Double = 10) -> MLXArray {
        guard amount > 0 else { return m }
        var k = amount * 2 + 1
        let shortest = min(m.dim(1), m.dim(2))
        if shortest <= k {
            k = shortest / 2
            if k % 2 == 0 { k += 1 }
            if k < 3 { return m }
        }
        let r = k / 2
        var weights = (0 ..< k).map { exp(-pow(Double($0 - r), 2) / (2 * sigma * sigma)) }
        let sum = weights.reduce(0, +)
        weights = weights.map { $0 / sum }
        func blur(_ a: MLXArray, axis: Int) -> MLXArray {
            let n = a.dim(axis)
            // reflect padding
            let before = (1 ... r).reversed().map { a.take(MLXArray(Int32($0)), axis: axis).expandedDimensions(axis: axis) }
            let after = (1 ... r).map { a.take(MLXArray(Int32(n - 1 - $0)), axis: axis).expandedDimensions(axis: axis) }
            let p = concatenated(before + [a] + after, axis: axis)
            var out = MLXArray.zeros(a.shape)
            for (i, wgt) in weights.enumerated() {
                let slice = axis == 1 ? p[0..., i ..< i + n, 0...] : p[0..., 0..., i ..< i + n]
                out = out + slice * Float(wgt)
            }
            return out
        }
        return blur(blur(m, axis: 1), axis: 2)
    }
}

public struct DetailerSettings {
    public var crop = 2.0, guideSize = 512.0, guideForBBox = true, maxSize = 1024.0
    public var softMask = 0, cropBlend = 0, maxMegapixels = 4.5
    /// Grows and blurs (sigma in pixels) the mask before everything else, as MOSS inpainting wants it.
    /// soft_mask (`softMask`) is the same blur (sigma) when no MOSS patch sets `blurMask`.
    public var growMask = 0, blurMask = 0
    /// Moves the soft edge outwards: 0 = centred on the grown edge (MOSS), 1 = completely outside it (the grown mask
    /// stays about 98 % new, nothing of the original shows through inside it).
    public var edgeShift = 0.0
    /// > 0: enlarges the crop to this many megapixels instead of using guide_size / max_size.
    public var megapixels = 0.0
    public init() {}
}

/// The region the Inpaint Detailer renders: a crop around the mask, its enlarged render size and the way back.
public struct DetailerCrop {
    /// Soft sampling mask inside the crop [1, height, width].
    public let mask: MLXArray
    /// Computed once for the final image and all full-image previews.
    private let pasteAlpha: MLXArray
    public let x: Int, y: Int, width: Int, height: Int
    public let renderWidth: Int, renderHeight: Int

    /// nil when the mask is empty. `renderMultiple`: the render size is rounded up to it.
    public init?(width W: Int, height H: Int, mask full: MLXArray, settings d: DetailerSettings, renderMultiple multiple: Int) {
        var m = MaskOps.fit(full, width: W, height: H)
        let peak = m.max().item(Float.self)
        if peak <= 0.01 { return nil }
        // The mask editor paints with 70 % opacity, and only overlapping strokes get denser. A half-covering mask would mix
        // the old picture back in at every step (blurry result), so the painted area always counts fully, as in the
        // Impact Pack's detailer. Soft edges stay soft.
        m = clip(m * (2 / peak), min: 0, max: 1)
        // Grow and soften the sampling mask before measuring the crop for every model.
        let edgeSigma = d.blurMask > 0 ? d.blurMask : d.softMask
        m = MaskOps.grow(m, by: d.growMask + Int((max(0, min(1, d.edgeShift)) * 2 * Double(edgeSigma)).rounded()))
        if d.blurMask > 0 { m = MaskOps.gaussian(m, amount: d.blurMask * 3, sigma: Double(d.blurMask)) }
        else if d.softMask > 0 { m = MaskOps.gaussian(m, amount: d.softMask * 3, sigma: Double(d.softMask)) }

        // Mask bounding box (threshold 0.01)
        let rows = (m[0].max(axis: 1) .> 0.01).asArray(Bool.self), cols = (m[0].max(axis: 0) .> 0.01).asArray(Bool.self)
        // Wide feathering can dilute a tiny painted mark below the crop threshold.
        guard let my0 = rows.firstIndex(of: true), let lastY = rows.lastIndex(of: true),
              let mx0 = cols.firstIndex(of: true), let lastX = cols.lastIndex(of: true) else { return nil }
        let my1 = lastY + 1, mx1 = lastX + 1

        // Crop region: mask box × crop factor, kept inside the image, size aligned to 8
        func place(_ c: Double, _ size: Int, _ limit: Int) -> Int { min(max(0, Int((c - Double(size) * 0.5).rounded())), max(0, limit - size)) }
        let bw = max(1, mx1 - mx0), bh = max(1, my1 - my0)
        let f = max(1, min(10, d.crop))
        var cw = min(W, max(bw, Int((Double(bw) * f).rounded()))), ch = min(H, max(bh, Int((Double(bh) * f).rounded())))
        let cx = Double(mx0 + mx1) * 0.5, cy = Double(my0 + my1) * 0.5
        cw = min(W, (cw + 7) / 8 * 8); ch = min(H, (ch + 7) / 8 * 8)
        let x0 = place(cx, cw, W), y0 = place(cy, ch, H)

        // Render size from guide_size / max_size
        let guideBase = Double(d.guideForBBox ? min(bw, bh) : min(cw, ch))
        var scale = max(64, d.guideSize) / max(1, guideBase)
        var rw = Int(Double(cw) * scale), rh = Int(Double(ch) * scale)
        let maxSize = max(64, d.maxSize)
        if Double(rw) > maxSize || Double(rh) > maxSize {
            scale *= maxSize / Double(max(rw, rh))
            rw = Int(Double(cw) * scale); rh = Int(Double(ch) * scale)
        }
        if d.megapixels > 0 {
            scale = (d.megapixels * 1_000_000 / Double(cw * ch)).squareRoot()
            rw = Int((Double(cw) * scale).rounded()); rh = Int((Double(ch) * scale).rounded())
        }
        // Enlarging by a few percent and shrinking again only costs sharpness
        if scale < 1.1 || rw <= 0 || rh <= 0 { rw = cw; rh = ch }
        renderWidth = max(multiple, (rw + multiple - 1) / multiple * multiple)
        renderHeight = max(multiple, (rh + multiple - 1) / multiple * multiple)
        mask = m[0..., y0 ..< y0 + ch, x0 ..< x0 + cw]
        // The 0.01 threshold is only for sizing the crop. Keep even faint tips of
        // the soft mask at full opacity, including along holes and separate islands.
        let edited = mask .> 0
        if d.cropBlend > 0 {
            // Distance starts at the boundary between the last edited pixel and
            // the first exterior pixel. One pixel of blend gives the latter 50%.
            let flags = edited.asType(.uint8).asArray(UInt8.self)
            let distance = MLXArray(MaskOps.euclideanDistance(toNonzero: flags, height: ch, width: cw), [1, ch, cw, 1])
            let t = clip((distance - 0.5) / Float(d.cropBlend), min: 0, max: 1)
            pasteAlpha = 1 - t * t * (3 - 2 * t)
        } else {
            pasteAlpha = edited.reshaped(1, ch, cw, 1).asType(.float32)
        }
        x = x0; y = y0; width = cw; height = ch
    }

    public func cut(_ image: SDXLImages) -> SDXLImages {
        SDXLImages(pixels: image.pixels[0 ..< 1, y ..< y + height, x ..< x + width, 0...])
    }

    /// The crop with an unsharp mask (radius 2). Models continue the sharpness of the picture they get, so a soft source gives soft results.
    public func cutSharpened(_ image: SDXLImages, strength: Double) -> SDXLImages {
        let crop = cut(image)
        guard strength > 0 else { return crop }
        let planes = crop.pixels[0].asType(.float32)
        let blurred = stacked((0 ..< 3).map { MaskOps.gaussian(planes[0..., 0..., $0].expandedDimensions(axis: 0), amount: 6, sigma: 2)[0] }, axis: -1)
        let sharp = clip(planes + (planes - blurred) * Float(strength), min: 0, max: 255)
        return SDXLImages(pixels: sharp.round().asType(.uint8).expandedDimensions(axis: 0))
    }

    /// Paste the complete edit. Only the optional band outside the edit mixes in the original.
    public func composite(_ rendered: SDXLImages, into image: SDXLImages) -> SDXLImages {
        let mixed = rendered.resized(width: width, height: height).pixels.asType(.float32) * pasteAlpha
            + cut(image).pixels.asType(.float32) * (1 - pasteAlpha)
        var result = image.pixels[0 ..< 1].asType(.float32)
        result[0..., y ..< y + height, x ..< x + width, 0...] = mixed
        return SDXLImages(pixels: result.round().asType(.uint8))
    }
}

/// Refuses work crops above max_megapixels.
public func checkDetailerSize(_ width: Int, _ height: Int, _ d: DetailerSettings) throws {
    guard Double(width * height) <= max(1, d.maxMegapixels) * 1_000_000 else {
        throw SDXLError.unsupported("Inpaint Detailer: crop size \(width)×\(height) exceeds max_megapixels.")
    }
}

extension SDXLModel {
    /// SDMLX_InpaintDetailer for SDXL: crop around the mask, render it larger, inpaint, scale back and blend in.
    public func inpaintDetail(image: SDXLImages, mask: MLXArray, settings d: DetailerSettings,
                              positive: SDXLConditioning, negative: SDXLConditioning, options: SampleOptions,
                              progress: (Int, Int) -> Bool, preview: ((MLXArray) -> Void)?,
                              placed: ((DetailerCrop, Int, Int, Int, Int) -> Void)? = nil) throws -> SDXLImages {
        guard options.denoise != 0, let c = DetailerCrop(width: image.width, height: image.height, mask: mask, settings: d, renderMultiple: 8)
        else { return image }  // empty mask: nothing to do
        let rw = c.renderWidth, rh = c.renderHeight
        let ww = max(64, (rw + 63) / 64 * 64), wh = max(64, (rh + 63) / 64 * 64)
        try checkDetailerSize(ww, wh, d)

        // Crop, enlarge, pad (8-aligned) and encode
        let render = c.cut(image).resized(width: rw, height: rh)
        let left = Int((Double(ww - rw) * 0.5 / 8).rounded()) * 8, top = Int((Double(wh - rh) * 0.5 / 8).rounded()) * 8
        let padded = SDXLImages(pixels: padEdge(render.pixels, top: top, bottom: wh - rh - top, left: left, right: ww - rw - left))
        var latent = encodeImages(padded)
        let soft = c.mask
        let small = clip(MaskOps.bilinear(soft, height: rh / 8, width: rw / 8), min: 0, max: 1)
        var lm = MLXArray.zeros([1, wh / 8, ww / 8])
        lm[0..., (top / 8) ..< (top / 8 + rh / 8), (left / 8) ..< (left / 8 + rw / 8)] = small
        latent.noiseMask = lm.expandedDimensions(axis: -1)
        placed?(c, ww, wh, left, top)  // where the work area sits (live preview of the whole picture)

        // Sample, decode the render area, scale back to the crop size and blend
        let out = try sample(positive: positive, negative: negative, latent: latent, options: options, progress: progress, preview: preview)
        var plain = out
        plain.noiseMask = nil
        let decoded = decode(plain, tiled: false)
        return c.composite(SDXLImages(pixels: decoded.pixels[0..., top ..< top + rh, left ..< left + rw, 0...]), into: image)
    }
}
