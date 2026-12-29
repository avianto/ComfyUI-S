// Realigns an edited image to its source: edit models redraw a picture slightly larger or shifted. Measures the zoom and
// shift with block-wise phase correlation and warps the edit back.
//
// Port of "Realign to Source" (mode "zoom + shift") from ComfyUI-AusBoss (https://github.com/ausboss/ComfyUI-AusBoss),
// as bundled with the SDMLX Suite.
//
// MIT License, Copyright (c) 2026 ausboss
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
// documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
// rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
// persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice and
// this permission notice shall be included in all copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
// WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
// COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
// OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

import Foundation
import MLX

public enum Realign {
    /// One axis of the fitted model: source position p -> edit position scale · p + shift (pixel centres)
    public struct Axis {
        public var scale = 1.0, shift = 0.0
        func callAsFunction(_ p: Double) -> Double { scale * p + shift }
        /// self(other(p))
        func after(_ o: Axis) -> Axis { Axis(scale: scale * o.scale, shift: scale * o.shift + shift) }
        var inverse: Axis { Axis(scale: 1 / scale, shift: -shift / scale) }
    }

    public struct Map {
        public var x = Axis(), y = Axis()
        func after(_ o: Map) -> Map { Map(x: x.after(o.x), y: y.after(o.y)) }
        var inverse: Map { Map(x: x.inverse, y: y.inverse) }
    }

    public struct Measurement {
        public var map = Map()
        public var blocks = 0, inliers = 0, error = Double.infinity
        /// nil = the fit can be trusted
        public var problem: String?
    }

    static let coarseZooms = [1.0, 1.07, 1.14, 1.21, 1.28, 0.93, 0.86]

    /// Both images must have the same size. An unreliable fit keeps the edit as it is.
    public static func align(_ edit: SDXLImages, to source: SDXLImages) -> (SDXLImages, String) {
        func float(_ i: SDXLImages) -> MLXArray { i.pixels[0].asType(.float32) / 255 }
        let w = source.width, h = source.height
        guard edit.width == w, edit.height == h else { return (edit, "alignment skipped (different image size)") }
        let m = measure(source: float(source), edit: float(edit))
        if let p = m.problem { return (edit, "left unchanged: \(p)") }
        let out = SDXLImages(pixels: (clip(warp(float(edit), m.map, source: float(source)), min: 0, max: 1) * 255).round()
            .asType(.uint8).expandedDimensions(axis: 0))
        let cx = Double(w - 1) / 2, cy = Double(h - 1) / 2
        return (out, String(format: "Zoom x %+.2f %%, y %+.2f %%, offset x %+.1f, y %+.1f pixels (%d of %d regions agree)",
                            (m.map.x.scale - 1) * 100, (m.map.y.scale - 1) * 100, m.map.x(cx) - cx, m.map.y(cy) - cy, m.inliers, m.blocks))
    }

    // MARK: Measuring

    /// [H, W, 3] images in 0…1
    public static func measure(source: MLXArray, edit: MLXArray, maxZoom: Double = 0.2) -> Measurement {
        let h = source.dim(0), w = source.dim(1)
        func failed(_ blocks: Int, _ why: String) -> Measurement { Measurement(blocks: blocks, problem: why) }
        guard min(h, w) >= 64 else { return failed(0, "crop too small to measure") }
        let luma = MLXArray([0.299, 0.587, 0.114] as [Float])
        let srcGray = matmul(source, luma), editGray = matmul(edit, luma)
        var estimate: Map?
        var result = Measurement()
        // a coarse pass, then two fine ones on the edit warped by the estimate so far
        for (long, block0, sigma) in [(256.0, 64, 1.0), (768.0, 96, 1.5), (768.0, 96, 1.5)] {
            let s = min(1, long / Double(max(w, h)))
            let lw = max(16, Int((Double(w) * s).rounded(.toNearestOrEven))), lh = max(16, Int((Double(h) * s).rounded(.toNearestOrEven)))
            let block = min(block0, max(16, min(lw, lh) / 2 / 8 * 8))
            func level(_ full: Int, _ small: Int) -> Axis { let f = Double(full) / Double(small); return Axis(scale: f, shift: 0.5 * f - 0.5) }
            let toSource = Map(x: level(w, lw), y: level(h, lh))
            let srcEdges = edgeMap(resize(srcGray, lh, lw), sigma)
            let editLevel = resize(editGray, lh, lw)
            let scale = Double(lw) / Double(w)
            let combined: Map
            let agreed: Bool
            if let estimate {
                let current = toSource.inverse.after(estimate).after(toSource)
                let found = match(srcEdges, edgeMap(warpGray(editLevel, current), sigma), block, maxResidual: max(3, 0.2 * Double(block)))
                if found.count < 4 { return failed(found.count, "insufficient detail in the image") }
                let (fit, count, error) = fitModel(found, scale: scale, width: lw, height: lh)
                agreed = count >= 10 && Double(count) >= 0.25 * Double(found.count)
                if !agreed { break }  // keep the estimate so far
                combined = current.after(fit)
                (result.blocks, result.inliers, result.error) = (found.count, count, error)
            } else {
                let cx = Double(lw - 1) / 2, cy = Double(lh - 1) / 2
                var best: (count: Int, map: Map, blocks: Int, error: Double)?
                for zoom in coarseZooms {
                    let guess = Map(x: Axis(scale: zoom, shift: cx * (1 - zoom)), y: Axis(scale: zoom, shift: cy * (1 - zoom)))
                    let found = match(srcEdges, edgeMap(zoom == 1 ? editLevel : warpGray(editLevel, guess), sigma), block, maxResidual: nil)
                    if found.count < 4 { return failed(found.count, "insufficient detail in the image") }
                    let (fit, count, error) = fitModel(found, scale: scale, width: lw, height: lh)
                    if best == nil || count > best!.count { best = (count, guess.after(fit), found.count, error) }
                    if zoom == 1, Double(count) >= 0.5 * Double(found.count) { break }
                }
                combined = best!.map
                agreed = best!.count >= 6 && Double(best!.count) >= 0.25 * Double(best!.blocks)
                (result.blocks, result.inliers, result.error) = (best!.blocks, best!.count, best!.error)
            }
            estimate = toSource.after(combined).after(toSource.inverse)
            if !agreed { break }
        }
        result.map = estimate ?? Map()
        let zx = result.map.x.scale - 1, zy = result.map.y.scale - 1
        if result.inliers < 10 || Double(result.inliers) < 0.25 * Double(result.blocks) {
            result.problem = "only \(result.inliers) of \(result.blocks) regions agree"
        } else if abs(zx) > maxZoom || abs(zy) > maxZoom {
            result.problem = String(format: "measured zoom too large (%+.1f %%, %+.1f %%)", zx * 100, zy * 100)
        }
        return result
    }

    /// Separable resampling as a matrix [out, in]: `weights(i)` lists (input index, weight), indices are clamped to the edge.
    static func matrix(_ out: Int, _ inn: Int, _ weights: (Int) -> [(Int, Double)]) -> MLXArray {
        var m = [Float](repeating: 0, count: out * inn)
        for i in 0 ..< out { for (j, v) in weights(i) { m[i * inn + min(max(j, 0), inn - 1)] += Float(v) } }
        return MLXArray(m, [out, inn])
    }

    /// torch bilinear resize (antialiased when shrinking)
    static func resize(_ g: MLXArray, _ h: Int, _ w: Int) -> MLXArray {
        func axis(_ out: Int, _ inn: Int) -> MLXArray {
            let f = Double(inn) / Double(out), support = max(1, f)
            return matrix(out, inn) { i in
                let c = (Double(i) + 0.5) * f - 0.5
                let range = max(0, Int((c - support).rounded(.down))) ... min(inn - 1, max(0, Int((c + support).rounded(.up))))
                let ws = range.map { ($0, max(0, 1 - abs(Double($0) - c) / support)) }
                let sum = ws.reduce(0) { $0 + $1.1 }
                return ws.map { ($0.0, $0.1 / sum) }
            }
        }
        if g.dim(0) == h, g.dim(1) == w { return g }
        return matmul(matmul(axis(h, g.dim(0)), g), axis(w, g.dim(1)).T)
    }

    /// Filters rows and columns with replicated edges.
    static func filter(_ g: MLXArray, rows: [Double], columns: [Double]) -> MLXArray {
        func band(_ n: Int, _ k: [Double]) -> MLXArray { matrix(n, n) { i in k.indices.map { (i + $0 - k.count / 2, k[$0]) } } }
        return matmul(matmul(band(g.dim(0), rows), g), band(g.dim(1), columns).T)
    }

    static func blur(_ g: MLXArray, _ sigma: Double) -> MLXArray {
        let r = max(1, Int((sigma * 3).rounded(.up)))
        let k = (-r ... r).map { exp(-Double($0 * $0) / (2 * sigma * sigma)) }, sum = k.reduce(0, +)
        return filter(g, rows: k.map { $0 / sum }, columns: k.map { $0 / sum })
    }

    /// Gradient magnitude, normalised by its neighbourhood (ignores brightness, contrast and polarity)
    static func edgeMap(_ gray: MLXArray, _ sigma: Double) -> MLXArray {
        let s = blur(gray, sigma)
        let gx = filter(s, rows: [0.125, 0.25, 0.125], columns: [1, 0, -1]), gy = filter(s, rows: [1, 0, -1], columns: [0.125, 0.25, 0.125])
        let m = sqrt(gx * gx + gy * gy + 1e-12)
        let e = m / (blur(m, 6) + 0.5 * m.mean() + 1e-6)
        eval(e)
        return e
    }

    /// out(p) = gray(map(p)), bilinear with extended edges
    static func warpGray(_ g: MLXArray, _ map: Map) -> MLXArray {
        func axis(_ n: Int, _ a: Axis) -> MLXArray {
            matrix(n, n) { i in
                let q = min(max(a(Double(i)), 0), Double(n - 1)), f = q.rounded(.down)
                return [(Int(f), 1 - (q - f)), (Int(f) + 1, q - f)]
            }
        }
        return matmul(matmul(axis(g.dim(0), map.y), g), axis(g.dim(1), map.x).T)
    }

    struct Match { var x: Double, y: Double, dx: Double, dy: Double, weight: Double }

    /// Displacement of every textured block from source to edit.
    static func match(_ source: MLXArray, _ edit: MLXArray, _ block: Int, maxResidual: Double?) -> [Match] {
        let h = source.dim(0), w = source.dim(1)
        func axis(_ length: Int) -> [Int] {
            if length < block { return [Int((Double(length) / 2).rounded(.toNearestOrEven))] }
            let count = max(1, Int((Double(length - block) / Double(max(8, block / 2))).rounded(.toNearestOrEven)) + 1)
            let a = Double(block / 2), b = Double(length) - a
            return (0 ..< count).map { Int((count == 1 ? a : a + (b - a) * Double($0) / Double(count - 1)).rounded(.toNearestOrEven)) }
        }
        let xs = axis(w)
        var centres = axis(h).flatMap { y in xs.map { (x: $0, y: y) } }
        /// block × block crop around a centre, zero outside
        func crop(_ data: [Float], _ c: (x: Int, y: Int), into out: inout [Float]) {
            let top = min(max(c.y - block / 2, -block), h), left = min(max(c.x - block / 2, -block), w)
            for y in top ..< top + block {
                for x in left ..< left + block { out.append(y >= 0 && y < h && x >= 0 && x < w ? data[y * w + x] : 0) }
            }
        }
        let sd = source.asArray(Float.self), ed = edit.asArray(Float.self)
        let energy = centres.map { c -> Float in
            var t: [Float] = []
            crop(sd, c, into: &t)
            return t.reduce(0, +) / Float(block * block)
        }
        let median = energy.sorted()[(energy.count - 1) / 2]
        centres = zip(centres, energy).filter { $0.1 > 0.35 * median }.map(\.0)
        guard !centres.isEmpty else { return [] }
        var a: [Float] = [], b: [Float] = []
        for c in centres { crop(sd, c, into: &a); crop(ed, c, into: &b) }
        let shifts = phaseCorrelate(MLXArray(a, [centres.count, block, block]), MLXArray(b, [centres.count, block, block]))
        let floor = noiseFloor(block), centring = Double(block - 1) / 2 - Double(block / 2)
        return zip(centres, shifts).map { c, s in
            var weight = s.peak > floor ? s.peak : 0
            if let maxResidual, (s.dx * s.dx + s.dy * s.dy).squareRoot() > maxResidual { weight = 0 }
            return Match(x: Double(c.x) + centring, y: Double(c.y) + centring, dx: s.dx, dy: s.dy, weight: weight)
        }
    }

    static func frequency(_ i: Int, _ n: Int) -> Double { Double(i < (n + 1) / 2 ? i : i - n) / Double(n) }
    static func lowpass(_ fy: Double, _ fx: Double) -> Double { exp(-(fx * fx + fy * fy) / (2 * 0.15 * 0.15)) }

    /// Peak height a random match reaches
    static func noiseFloor(_ n: Int) -> Double {
        var sum = 0.0, squares = 0.0
        for y in 0 ..< n { for x in 0 ..< n { let v = lowpass(frequency(y, n), frequency(x, n)); sum += v; squares += v * v } }
        return 1.3 * squares.squareRoot() / sum * (2 * log(Double(n * n))).squareRoot()
    }

    /// Sub-pixel shift of each patch b relative to a ([N, P, P]) and its peak height (1 = perfect match)
    static func phaseCorrelate(_ a: MLXArray, _ b: MLXArray) -> [(dx: Double, dy: Double, peak: Double)] {
        let n = a.dim(1), count = a.dim(0)
        let hann = MLXArray((0 ..< n).map { Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(n - 1))) })
        func spectrum(_ p: MLXArray) -> MLXArray {
            MLXFFT.rfft2((p - p.mean(axes: [1, 2], keepDims: true)) * hann.reshaped(1, n, 1) * hann.reshaped(1, 1, n), s: [n, n], axes: [1, 2])
        }
        let half = n / 2 + 1
        var lp = [Float](), origin = 0.0
        for y in 0 ..< n { for x in 0 ..< half { lp.append(Float(lowpass(frequency(y, n), Double(x) / Double(n)))) } }
        for y in 0 ..< n { for x in 0 ..< n { origin += lowpass(frequency(y, n), frequency(x, n)) } }
        origin /= Double(n * n)
        var spec = spectrum(b) * conjugate(spectrum(a))
        spec = spec / (abs(spec) + 1e-9) * MLXArray(lp, [1, n, half])
        let surface = (MLXFFT.irfft2(spec, s: [n, n], axes: [1, 2]) / Float(origin)).asArray(Float.self)
        return (0 ..< count).map { i in
            let base = i * n * n
            var peak = -Float.infinity, at = 0
            for j in 0 ..< n * n where surface[base + j] > peak { peak = surface[base + j]; at = j }
            let py = at / n, px = at % n
            func v(_ y: Int, _ x: Int) -> Double { Double(surface[base + (y + n) % n * n + (x + n) % n]) }
            var dy = Double(py) + subpixel(v(py, px), v(py - 1, px), v(py + 1, px))
            var dx = Double(px) + subpixel(v(py, px), v(py, px - 1), v(py, px + 1))
            if dy > Double(n) / 2 { dy -= Double(n) }
            if dx > Double(n) / 2 { dx -= Double(n) }
            return (dx, dy, Double(peak))
        }
    }

    static func subpixel(_ centre: Double, _ minus: Double, _ plus: Double) -> Double {
        var step = 0.0
        let parabola = minus - 2 * centre + plus
        if centre > 1e-9, minus > 1e-9, plus > 1e-9, abs(log(minus) - 2 * log(centre) + log(plus)) > 1e-9 {
            step = 0.5 * (log(minus) - log(plus)) / (log(minus) - 2 * log(centre) + log(plus))
        } else if abs(parabola) > 1e-9 { step = 0.5 * (minus - plus) / parabola }
        return min(max(step, -0.5), 0.5)
    }

    /// Robust fit of zoom and shift (iteratively reweighted, Tukey). Returns the map, the agreeing blocks and their RMS in source px.
    static func fitModel(_ m: [Match], scale: Double, width: Int, height: Int) -> (Map, Int, Double) {
        let cx = Double(width - 1) / 2, cy = Double(height - 1) / 2, half = Double(max(width, height)) / 2
        let xs = m.map { ($0.x - cx) / half }, ys = m.map { ($0.y - cy) / half }
        var w = m.map(\.weight)
        /// weighted line d = a·p + t
        func line(_ p: [Double], _ d: (Match) -> Double) -> (a: Double, t: Double) {
            var s = 0.0, sp = 0.0, sd = 0.0
            for i in m.indices { s += w[i]; sp += w[i] * p[i]; sd += w[i] * d(m[i]) }
            let mp = sp / s, md = sd / s
            var pp = 0.0, pd = 0.0
            for i in m.indices { pp += w[i] * (p[i] - mp) * (p[i] - mp); pd += w[i] * (p[i] - mp) * (d(m[i]) - md) }
            let a = pp > 1e-12 * s ? pd / pp : 0
            return (a, md - a * mp)
        }
        var fx = (a: 0.0, t: 0.0), fy = (a: 0.0, t: 0.0), fitted = false
        func residuals() -> [Double] {
            m.indices.map { i in
                let ex = m[i].dx - (fx.a * xs[i] + fx.t), ey = m[i].dy - (fy.a * ys[i] + fy.t)
                return (ex * ex + ey * ey).squareRoot()
            }
        }
        for _ in 0 ..< 10 {
            if w.reduce(0, +) <= 0 { break }
            fx = line(xs) { $0.dx }
            fy = line(ys) { $0.dy }
            fitted = true
            let r = residuals()
            let active = m.indices.filter { w[$0] > 0 }.map { r[$0] }.sorted()
            let spread = 1.4826 * active[(active.count - 1) / 2], floor = 0.75 * scale
            let cutoff = min(max(4.685 * spread, 3 * floor), max(8 * scale, 3 * floor))
            for i in m.indices { let u = max(0, 1 - (r[i] / cutoff) * (r[i] / cutoff)); w[i] = m[i].weight * u * u }
        }
        guard fitted else { return (Map(), 0, .infinity) }
        let r = residuals(), inliers = m.indices.filter { w[$0] > 0 }
        let rms = inliers.isEmpty ? Double.infinity : (inliers.reduce(0) { $0 + r[$1] * r[$1] } / Double(inliers.count)).squareRoot() / scale
        return (Map(x: Axis(scale: 1 + fx.a / half, shift: fx.t - fx.a / half * cx),
                    y: Axis(scale: 1 + fy.a / half, shift: fy.t - fy.a / half * cy)), inliers.count, rms)
    }

    // MARK: Warping

    /// Resamples the edit [H, W, 3] onto the source's frame (bicubic); places it has no picture for show the source.
    /// A drift that is a whole-pixel shift is cut out without resampling.
    public static func warp(_ edit: MLXArray, _ map: Map, source: MLXArray) -> MLXArray {
        let h = edit.dim(0), w = edit.dim(1)
        func wholeShift(_ a: Axis, _ n: Int) -> Int? {
            let c = Double(n - 1) / 2, t = (a(c) - c).rounded(.toNearestOrEven)
            return max(abs(a(0) - t), abs(a(Double(n - 1)) - Double(n - 1) - t)) <= 0.5 ? Int(t) : nil
        }
        // only a frame that lies completely inside the edit can be cut out: same size, so only a shift of 0
        if wholeShift(map.x, w) == 0, wholeShift(map.y, h) == 0 { return edit }
        func axis(_ n: Int, _ a: Axis) -> MLXArray {
            matrix(n, n) { i in
                let q = a(Double(i)), f = q.rounded(.down), t = q - f, k = -0.75
                func near(_ x: Double) -> Double { ((k + 2) * x - (k + 3)) * x * x + 1 }
                func far(_ x: Double) -> Double { ((k * x - 5 * k) * x + 8 * k) * x - 4 * k }
                return [(Int(f) - 1, far(1 + t)), (Int(f), near(t)), (Int(f) + 1, near(1 - t)), (Int(f) + 2, far(2 - t))]
            }
        }
        let ay = axis(h, map.y), ax = axis(w, map.x)
        let planes = edit.transposed(2, 0, 1)
        let out = clip(matmul(matmul(ay, planes), ax.T).transposed(1, 2, 0), min: 0, max: 1)
        func inside(_ n: Int, _ a: Axis) -> MLXArray { MLXArray((0 ..< n).map { let q = a(Double($0)); return q >= -0.5 && q <= Double(n) - 0.5 }) }
        let known = logicalAnd(inside(h, map.y).reshaped(h, 1, 1), inside(w, map.x).reshaped(1, w, 1))
        return MLX.where(known, out, source)
    }
}
