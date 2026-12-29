// SDMLX Best-FaceID ArcFace identity tokens without Python: InsightFace buffalo_l (SCRFD det_10g face detection,
// 5-point similarity alignment to 112×112, ArcFace w600k_r50 embedding) run from the original .onnx files through
// ONNXLite, then the BFS ArcFace projector (Linear / exact GELU / LayerNorm) from its safetensors file.
// Same steps and retry order as the Suite's ltx2_identity_projector.face_embedding.

import Foundation
import MLX
import MLXNN

/// 8-bit RGB image on the CPU (row-major, 3 channels)
struct RGB8 {
    var width: Int, height: Int
    var px: [UInt8]

    init(width: Int, height: Int, px: [UInt8]) { self.width = width; self.height = height; self.px = px }
    init(_ a: MLXArray) {
        let a = a[0..., 0..., ..<3].asType(.uint8)
        height = a.dim(0); width = a.dim(1); px = a.asArray(UInt8.self)
    }
    func at(_ x: Int, _ y: Int, _ c: Int) -> Float { Float(px[(y * width + x) * 3 + c]) }
    static func sat(_ v: Float) -> UInt8 { UInt8(max(0, min(255, v.rounded()))) }

    /// cv2.copyMakeBorder(BORDER_REPLICATE)
    func replicatePad(_ p: Int) -> RGB8 {
        let w = width + 2 * p, h = height + 2 * p
        var out = [UInt8](repeating: 0, count: w * h * 3)
        for y in 0 ..< h {
            let sy = min(max(y - p, 0), height - 1)
            for x in 0 ..< w {
                let sx = min(max(x - p, 0), width - 1)
                for c in 0 ..< 3 { out[(y * w + x) * 3 + c] = px[(sy * width + sx) * 3 + c] }
            }
        }
        return RGB8(width: w, height: h, px: out)
    }

    /// cv2.resize INTER_LINEAR (half-pixel centres, edge clamped)
    func resizeLinear(_ ow: Int, _ oh: Int) -> RGB8 {
        func taps(_ n: Int, _ o: Int) -> [(Int, Int, Float)] {
            let s = Float(n) / Float(o)
            return (0 ..< o).map { i in
                var f = (Float(i) + 0.5) * s - 0.5
                var a = Int(f.rounded(.down))
                f -= Float(a)
                if a < 0 { a = 0; f = 0 }
                if a >= n - 1 { a = n - 1; f = 0 }
                return (a, min(a + 1, n - 1), f)
            }
        }
        let tx = taps(width, ow), ty = taps(height, oh)
        var out = [UInt8](repeating: 0, count: ow * oh * 3)
        for y in 0 ..< oh {
            let (y0, y1, fy) = ty[y]
            for x in 0 ..< ow {
                let (x0, x1, fx) = tx[x]
                for c in 0 ..< 3 {
                    let top = at(x0, y0, c) * (1 - fx) + at(x1, y0, c) * fx
                    let bot = at(x0, y1, c) * (1 - fx) + at(x1, y1, c) * fx
                    out[(y * ow + x) * 3 + c] = Self.sat(top * (1 - fy) + bot * fy)
                }
            }
        }
        return RGB8(width: ow, height: oh, px: out)
    }

    /// cv2.resize INTER_CUBIC (A = -0.75, half-pixel centres, edge replicated)
    func resizeCubic(_ ow: Int, _ oh: Int) -> RGB8 {
        func w4(_ t: Float) -> [Float] {
            let A: Float = -0.75
            func k1(_ x: Float) -> Float { ((A + 2) * x - (A + 3)) * x * x + 1 }
            func k2(_ x: Float) -> Float { ((A * x - 5 * A) * x + 8 * A) * x - 4 * A }
            return [k2(t + 1), k1(t), k1(1 - t), k2(2 - t)]
        }
        func taps(_ n: Int, _ o: Int) -> [([Int], [Float])] {
            let s = Float(n) / Float(o)
            return (0 ..< o).map { i in
                let f = (Float(i) + 0.5) * s - 0.5
                let a = Int(f.rounded(.down))
                return ((-1 ... 2).map { min(max(a + $0, 0), n - 1) }, w4(f - Float(a)))
            }
        }
        let tx = taps(width, ow), ty = taps(height, oh)
        var out = [UInt8](repeating: 0, count: ow * oh * 3)
        for y in 0 ..< oh {
            let (ys, wy) = ty[y]
            for x in 0 ..< ow {
                let (xs, wx) = tx[x]
                for c in 0 ..< 3 {
                    var v: Float = 0
                    for j in 0 ..< 4 {
                        var r: Float = 0
                        for i in 0 ..< 4 { r += at(xs[i], ys[j], c) * wx[i] }
                        v += r * wy[j]
                    }
                    out[(y * ow + x) * 3 + c] = Self.sat(v)
                }
            }
        }
        return RGB8(width: ow, height: oh, px: out)
    }

    /// cv2.resize INTER_AREA for shrinking: each output pixel averages the source area it covers
    func resizeArea(_ ow: Int, _ oh: Int) -> RGB8 {
        func spans(_ n: Int, _ o: Int) -> [[(Int, Float)]] {
            let s = Double(n) / Double(o)
            return (0 ..< o).map { i in
                let a = Double(i) * s, b = min(Double(n), Double(i + 1) * s)
                var r: [(Int, Float)] = []
                var k = Int(a.rounded(.down))
                while Double(k) < b {
                    let cover = min(b, Double(k + 1)) - max(a, Double(k))
                    if cover > 1e-9 { r.append((min(k, n - 1), Float(cover / (b - a)))) }
                    k += 1
                }
                return r
            }
        }
        let sx = spans(width, ow), sy = spans(height, oh)
        var out = [UInt8](repeating: 0, count: ow * oh * 3)
        for y in 0 ..< oh {
            for x in 0 ..< ow {
                for c in 0 ..< 3 {
                    var v: Float = 0
                    for (yy, wy) in sy[y] { for (xx, wx) in sx[x] { v += at(xx, yy, c) * wx * wy } }
                    out[(y * ow + x) * 3 + c] = Self.sat(v)
                }
            }
        }
        return RGB8(width: ow, height: oh, px: out)
    }

    /// cv2.warpAffine(INTER_LINEAR, BORDER_CONSTANT 0) with the forward 2×3 matrix `m` (src -> dst)
    func warpAffine(_ m: [Double], size: Int) -> RGB8 {
        let det = m[0] * m[4] - m[1] * m[3]
        let i0 = m[4] / det, i1 = -m[1] / det, i3 = -m[3] / det, i4 = m[0] / det
        let i2 = -(i0 * m[2] + i1 * m[5]), i5 = -(i3 * m[2] + i4 * m[5])
        var out = [UInt8](repeating: 0, count: size * size * 3)
        for y in 0 ..< size {
            for x in 0 ..< size {
                let sx = i0 * Double(x) + i1 * Double(y) + i2, sy = i3 * Double(x) + i4 * Double(y) + i5
                let x0 = Int(sx.rounded(.down)), y0 = Int(sy.rounded(.down))
                let fx = Float(sx - Double(x0)), fy = Float(sy - Double(y0))
                for c in 0 ..< 3 {
                    func p(_ xx: Int, _ yy: Int) -> Float { xx >= 0 && yy >= 0 && xx < width && yy < height ? at(xx, yy, c) : 0 }
                    let v = (p(x0, y0) * (1 - fx) + p(x0 + 1, y0) * fx) * (1 - fy) + (p(x0, y0 + 1) * (1 - fx) + p(x0 + 1, y0 + 1) * fx) * fy
                    out[(y * size + x) * 3 + c] = Self.sat(v)
                }
            }
        }
        return RGB8(width: size, height: size, px: out)
    }

    /// NHWC float [1, H, W, 3] of (px - mean) / std (RGB, as blobFromImage with swapRB on the BGR original)
    func blob(mean: Float, std: Float) -> MLXArray {
        (MLXArray(px.map { Float($0) }, [1, height, width, 3]) - mean) / std
    }
}

public final class ArcFace {
    struct Face { var box: [Float]; var score: Float; var kps: [Float] }
    static let arcfaceDst: [Double] = [38.2946, 51.6963, 73.5318, 51.5014, 56.0252, 71.7366, 41.5493, 92.3655, 70.7299, 92.2041]

    let detector: ONNXLite, recognizer: ONNXLite

    /// `buffalo`: the folder with det_10g.onnx and w600k_r50.onnx
    public init(buffalo: URL) throws {
        let det = buffalo.appending(path: "det_10g.onnx"), rec = buffalo.appending(path: "w600k_r50.onnx")
        guard FileManager.default.fileExists(atPath: det.path), FileManager.default.fileExists(atPath: rec.path) else {
            throw SDXLError.unsupported("ArcFace requires buffalo_l files det_10g.onnx and w600k_r50.onnx in \(buffalo.path).")
        }
        detector = try ONNXLite(url: det)
        recognizer = try ONNXLite(url: rec)
    }

    /// InsightFace root candidates: <models>/insightface/models/buffalo_l
    public static func buffaloFolder(modelRoots: [URL]) -> URL? {
        for r in modelRoots {
            let u = r.appending(path: "insightface/models/buffalo_l")
            if ["w600k_r50.onnx", "det_10g.onnx"].allSatisfy({ FileManager.default.fileExists(atPath: u.appending(path: $0).path) }) { return u }
        }
        return nil
    }

    /// SCRFD at 640×640: faces in image coordinates
    func detect(_ img: RGB8, size: Int = 640, threshold: Float = 0.5, nms: Float = 0.4) throws -> [Face] {
        let ratio = Double(img.height) / Double(img.width)
        let nh: Int, nw: Int
        if ratio > 1 { nh = size; nw = Int(Double(nh) / ratio) } else { nw = size; nh = Int(Double(nw) * ratio) }
        let detScale = Float(nh) / Float(img.height)
        let resized = img.resizeLinear(max(1, nw), max(1, nh))
        var canvas = [UInt8](repeating: 0, count: size * size * 3)
        for y in 0 ..< resized.height {
            for x in 0 ..< resized.width * 3 { canvas[y * size * 3 + x] = resized.px[y * resized.width * 3 + x] }
        }
        let out = try detector.run(RGB8(width: size, height: size, px: canvas).blob(mean: 127.5, std: 128))
        let names = detector.outputNames
        guard names.count == 9 else { throw SDXLError.unsupported("det_10g: unexpected outputs (\(names.count)).") }
        var faces: [Face] = []
        for (idx, stride) in [8, 16, 32].enumerated() {
            let scores = out[names[idx]]!.asArray(Float.self)
            let boxes = out[names[idx + 3]]!.asArray(Float.self), kps = out[names[idx + 6]]!.asArray(Float.self)
            let fw = size / stride
            for (i, s) in scores.enumerated() where s >= threshold {
                let cell = i / 2, cx = Float((cell % fw) * stride), cy = Float((cell / fw) * stride), st = Float(stride)
                let b = [cx - boxes[i * 4] * st, cy - boxes[i * 4 + 1] * st, cx + boxes[i * 4 + 2] * st, cy + boxes[i * 4 + 3] * st].map { $0 / detScale }
                var k: [Float] = []
                for p in 0 ..< 5 { k += [(cx + kps[i * 10 + 2 * p] * st) / detScale, (cy + kps[i * 10 + 2 * p + 1] * st) / detScale] }
                faces.append(Face(box: b, score: s, kps: k))
            }
        }
        faces.sort { $0.score > $1.score }
        var keep: [Face] = []
        func area(_ b: [Float]) -> Float { (b[2] - b[0] + 1) * (b[3] - b[1] + 1) }
        for f in faces {
            let overlaps = keep.contains { k in
                let w = max(0, min(f.box[2], k.box[2]) - max(f.box[0], k.box[0]) + 1)
                let h = max(0, min(f.box[3], k.box[3]) - max(f.box[1], k.box[1]) + 1)
                let inter = w * h
                return inter / (area(f.box) + area(k.box) - inter) > nms
            }
            if !overlaps { keep.append(f) }
        }
        return keep
    }

    /// least-squares similarity transform (Umeyama without reflection) from the 5 landmarks to the ArcFace template
    /// `size`: 112 = recognition; others scale the template like InsightFace's norm_crop
    static func similarity(_ src: [Float], size: Int = 112) -> [Double] {
        let s = src.map(Double.init)
        let ratio = size % 112 == 0 ? Double(size) / 112 : Double(size) / 128, shift = size % 112 == 0 ? 0 : 8 * ratio
        let d = arcfaceDst.enumerated().map { $1 * ratio + ($0 % 2 == 0 ? shift : 0) }
        var smx = 0.0, smy = 0.0, dmx = 0.0, dmy = 0.0
        for i in 0 ..< 5 { smx += s[2 * i]; smy += s[2 * i + 1]; dmx += d[2 * i]; dmy += d[2 * i + 1] }
        smx /= 5; smy /= 5; dmx /= 5; dmy /= 5
        var a = 0.0, b = 0.0, v = 0.0
        for i in 0 ..< 5 {
            let sx = s[2 * i] - smx, sy = s[2 * i + 1] - smy, dx = d[2 * i] - dmx, dy = d[2 * i + 1] - dmy
            a += sx * dx + sy * dy; b += sx * dy - sy * dx; v += sx * sx + sy * sy
        }
        let c = a / v, sn = b / v
        return [c, -sn, dmx - (c * smx - sn * smy), sn, c, dmy - (sn * smx + c * smy)]
    }

    /// normed 512-D embedding of the largest face, nil when no face is found
    func embedding(_ img: RGB8) throws -> [Float]? {
        guard let face = try detect(img).max(by: { ($0.box[2] - $0.box[0]) * ($0.box[3] - $0.box[1]) < ($1.box[2] - $1.box[0]) * ($1.box[3] - $1.box[1]) })
        else { return nil }
        let aligned = img.warpAffine(Self.similarity(face.kps), size: 112)
        let out = try recognizer.run(aligned.blob(mean: 127.5, std: 127.5))
        guard let e = out[recognizer.outputNames[0]]?.reshaped(-1).asArray(Float.self), e.count == 512 else {
            throw SDXLError.unsupported("ArcFace did not return a 512-dimensional vector.")
        }
        let n = sqrt(e.reduce(0) { $0 + $1 * $1 })
        guard n.isFinite, n > 0 else { throw SDXLError.unsupported("ArcFace returned an invalid vector.") }
        return e.map { $0 / n }
    }

    /// Suite retry order: original, (auto_adjust:) replicate pad 40 %, 2× cubic, 0.5× area. `image`: uint8 [H, W, 3]
    public func faceEmbedding(_ image: MLXArray, autoAdjust: Bool) throws -> [Float]? {
        let img = RGB8(image)
        if let e = try embedding(img) { return e }
        guard autoAdjust else { return nil }
        let pad = Int(0.4 * Double(max(img.width, img.height)))
        if let e = try embedding(img.replicatePad(pad)) { return e }
        if let e = try embedding(img.resizeCubic(img.width * 2, img.height * 2)) { return e }
        let hw = Int((Double(img.width) * 0.5).rounded(.toNearestOrEven)), hh = Int((Double(img.height) * 0.5).rounded(.toNearestOrEven))
        return try embedding(img.resizeArea(max(1, hw), max(1, hh)))
    }

    /// For IP-Adapter FaceID (InsightFace order): the first face found at 640…320 px. Returns the 512-D embedding (normed or raw)
    /// and the aligned face crop, uint8 [size, size, 3]. nil = no face.
    public func faceIDData(_ image: MLXArray, normed: Bool, cropSize: Int) throws -> (embedding: [Float], crop: MLXArray)? {
        let img = RGB8(image)
        for size in stride(from: 640, to: 256, by: -64) {
            guard let face = try detect(img, size: size).first else { continue }
            let out = try recognizer.run(img.warpAffine(Self.similarity(face.kps), size: 112).blob(mean: 127.5, std: 127.5))
            guard var e = out[recognizer.outputNames[0]]?.reshaped(-1).asArray(Float.self), e.count == 512 else {
                throw SDXLError.unsupported("ArcFace did not return a 512-dimensional vector.")
            }
            let n = sqrt(e.reduce(0) { $0 + $1 * $1 })
            guard n.isFinite, n > 0 else { throw SDXLError.unsupported("ArcFace returned an invalid vector.") }
            if normed { e = e.map { $0 / n } }
            let crop = img.warpAffine(Self.similarity(face.kps, size: cropSize), size: cropSize)
            return (e, MLXArray(crop.px, [cropSize, cropSize, 3]))
        }
        return nil
    }

    /// BFS ArcFace projector: proj.0, proj.2, … Linear with exact GELU between them, then LayerNorm(eps 1e-5) per token.
    /// Returns [1, tokens, dim] float32.
    public static func project(projector url: URL, embedding: [Float]) throws -> MLXArray {
        let w = try loadArrays(url: url)
        let idx = w.keys.compactMap { k -> Int? in
            let p = k.split(separator: ".")
            return p.count == 3 && p[0] == "proj" && p[2] == "weight" ? Int(p[1]) : nil
        }.sorted()
        guard !idx.isEmpty, idx == Array(stride(from: 0, to: 2 * idx.count, by: 2)),
              let nw = w["norm.weight"], let nb = w["norm.bias"], nw.ndim == 1,
              w.count == 2 + 2 * idx.count else {
            throw SDXLError.unsupported("Expected a BFS ArcFace projector. Select the projector file instead of a LoRA.")
        }
        var v = MLXArray(embedding, [1, 512])
        var incoming = 512
        for (j, i) in idx.enumerated() {
            guard let wt = w["proj.\(i).weight"], let b = w["proj.\(i).bias"], wt.ndim == 2, wt.dim(1) == incoming else {
                throw SDXLError.unsupported("ArcFace projector: incompatible linear layer dimensions. Expected a 512-dimensional adapter.")
            }
            v = matmul(v, wt.asType(.float32).T) + b.asType(.float32)
            if j < idx.count - 1 { v = gelu(v) }
            incoming = wt.dim(0)
        }
        let dim = nw.dim(0)
        guard incoming % dim == 0 else { throw SDXLError.unsupported("ArcFace projector: invalid token size.") }
        let out = MLXFast.layerNorm(v.reshaped(1, incoming / dim, dim), weight: nw.asType(.float32), bias: nb.asType(.float32), eps: 1e-5)
        eval(out)
        return out
    }
}
