// RIFE 4.25 frame interpolation (IFNet HDv3), port of the Suite's vendored rife_mlx (NHWC, MLX weight layout).

import Foundation
import MLX

public final class RIFE {
    let w: [String: MLXArray]
    let scales: [Float] = [16, 8, 4, 2, 1]

    public init(url: URL) throws {
        w = try loadArrays(url: url).mapValues { $0.asType(.float32) }
    }

    /// Fallback location: the Hugging Face cache of mlx-community/RIFE-4.25 (where the SDMLX Suite keeps it)
    public static func defaultWeights() -> URL? {
        let snaps = FileManager.default.homeDirectoryForCurrentUser.appending(path: ".cache/huggingface/hub/models--mlx-community--RIFE-4.25/snapshots")
        let dirs = ((try? FileManager.default.contentsOfDirectory(atPath: snaps.path)) ?? []).sorted()
        for d in dirs.reversed() {
            let f = snaps.appending(path: d).appending(path: "model.safetensors")
            if FileManager.default.fileExists(atPath: f.path) { return f }
        }
        return nil
    }

    func lrelu(_ x: MLXArray) -> MLXArray { maximum(x, 0.2 * x) }
    func conv(_ x: MLXArray, _ p: String, stride: Int = 1) -> MLXArray {
        conv2d(x, w[p + ".weight"]!, stride: .init(stride), padding: 1) + w[p + ".bias"]!
    }
    func deconv(_ x: MLXArray, _ p: String) -> MLXArray {
        convTransposed2d(x, w[p + ".weight"]!, stride: 2, padding: 1) + w[p + ".bias"]!
    }

    /// F.interpolate(bilinear, align_corners=False) along H and W
    static func resize(_ x: MLXArray, _ oh: Int, _ ow: Int) -> MLXArray {
        func axis(_ x: MLXArray, _ ax: Int, _ out: Int) -> MLXArray {
            let n = x.dim(ax)
            if n == out { return x }
            let s = Float(n) / Float(out)
            let src = (0 ..< out).map { (Float($0) + 0.5) * s - 0.5 }
            let i0 = src.map { Int32(min(max(floor($0), 0), Float(n - 1))) }
            let i1 = src.map { Int32(min(max(floor($0) + 1, 0), Float(n - 1))) }
            let w1 = src.map { $0 - floor($0) }
            var shape = [1, 1, 1, 1]; shape[ax] = out
            let wt = MLXArray(w1).reshaped(shape)
            return x.take(MLXArray(i0), axis: ax) * (1 - wt) + x.take(MLXArray(i1), axis: ax) * wt
        }
        return axis(axis(x, 1, oh), 2, ow)
    }

    static func scaled(_ x: MLXArray, _ f: Float) -> MLXArray {
        resize(x, Int((Float(x.dim(1)) * f).rounded()), Int((Float(x.dim(2)) * f).rounded()))
    }

    /// backward warp: grid_sample bilinear, border padding, align_corners=True; flow in pixels (x, y)
    static func warp(_ x: MLXArray, _ flow: MLXArray) -> MLXArray {
        let n = x.dim(0), h = x.dim(1), wd = x.dim(2), c = x.dim(3)
        let gx = MLXArray((0 ..< wd).map { Float($0) }).reshaped(1, 1, wd)
        let gy = MLXArray((0 ..< h).map { Float($0) }).reshaped(1, h, 1)
        // identity grid in pixels (linspace(-1,1) with align_corners maps back to the pixel index) plus the flow
        let ix = gx + flow[.ellipsis, 0], iy = gy + flow[.ellipsis, 1]
        let x0 = floor(ix), y0 = floor(iy)
        let wx1 = ix - x0, wy1 = iy - y0
        func cl(_ a: MLXArray, _ m: Int) -> MLXArray { clip(a, min: 0, max: Float(m - 1)).asType(.int32) }
        let x0c = cl(x0, wd), x1c = cl(x0 + 1, wd), y0c = cl(y0, h), y1c = cl(y0 + 1, h)
        let flat = x.reshaped(n, h * wd, c)
        func g(_ yc: MLXArray, _ xc: MLXArray) -> MLXArray {
            let idx = broadcast((yc * Int32(wd) + xc).reshaped(n, h * wd, 1), to: [n, h * wd, c])
            return takeAlong(flat, idx, axis: 1).reshaped(n, h, wd, c)
        }
        let a = wx1.expandedDimensions(axis: -1), b = wy1.expandedDimensions(axis: -1)
        return g(y0c, x0c) * (1 - b) * (1 - a) + g(y0c, x1c) * (1 - b) * a + g(y1c, x0c) * b * (1 - a) + g(y1c, x1c) * b * a
    }

    func encode(_ x: MLXArray) -> MLXArray {
        var y = lrelu(conv(x, "encode.cnn0", stride: 2))
        y = lrelu(conv(y, "encode.cnn1"))
        y = lrelu(conv(y, "encode.cnn2"))
        return deconv(y, "encode.cnn3")
    }

    func block(_ i: Int, _ xIn: MLXArray, flow: MLXArray?, scale: Float) -> (MLXArray, MLXArray, MLXArray) {
        let p = "block\(i)."
        var x = Self.scaled(xIn, 1 / scale)
        if let flow { x = concatenated([x, Self.scaled(flow, 1 / scale) * (1 / scale)], axis: -1) }
        var f = lrelu(conv(x, p + "conv0.0.conv", stride: 2))
        f = lrelu(conv(f, p + "conv0.1.conv", stride: 2))
        for j in 0 ..< 8 {
            let q = p + "convblock.\(j)."
            f = lrelu(conv(f, q + "conv") * w[q + "beta"]! + f)
        }
        var t = deconv(f, p + "lastconv")
        // pixel shuffle ×2, channel order (C, r, r)
        let n = t.dim(0), h = t.dim(1), wd = t.dim(2), c = t.dim(3) / 4
        t = t.reshaped(n, h, wd, c, 2, 2).transposed(0, 1, 4, 2, 5, 3).reshaped(n, h * 2, wd * 2, c)
        t = Self.scaled(t, scale)
        return (t[.ellipsis, 0 ..< 4] * scale, t[.ellipsis, 4 ..< 5], t[.ellipsis, 5...])
    }

    /// img0, img1 [H, W, 3] in 0…1 -> frame at `timestep`
    public func interpolate(_ a: MLXArray, _ b: MLXArray, timestep: Float = 0.5, scale: Float = 1) -> MLXArray {
        let h = a.dim(0), wd = a.dim(1)
        let pad = max(64, Int((64 / scale).rounded()))
        let ph = ((h - 1) / pad + 1) * pad, pw = ((wd - 1) / pad + 1) * pad
        let i0 = padded(a.expandedDimensions(axis: 0), widths: [0, [0, ph - h], [0, pw - wd], 0])
        let i1 = padded(b.expandedDimensions(axis: 0), widths: [0, [0, ph - h], [0, pw - wd], 0])
        let ts = MLXArray.full([1, ph, pw, 1], values: MLXArray(timestep))
        let f0 = encode(i0), f1 = encode(i1)
        var flow: MLXArray?, mask = MLXArray(0), feat = MLXArray(0)
        var w0 = i0, w1 = i1
        for k in 0 ..< 5 {
            let s = scales[k] / scale
            if let fl = flow {
                let wf0 = Self.warp(f0, fl[.ellipsis, 0 ..< 2]), wf1 = Self.warp(f1, fl[.ellipsis, 2 ..< 4])
                let (fd, m, ft) = block(k, concatenated([w0, w1, wf0, wf1, ts, mask, feat], axis: -1), flow: fl, scale: s)
                flow = fl + fd; mask = m; feat = ft
            } else {
                let (fl, m, ft) = block(k, concatenated([i0, i1, f0, f1, ts], axis: -1), flow: nil, scale: s)
                flow = fl; mask = m; feat = ft
            }
            w0 = Self.warp(i0, flow![.ellipsis, 0 ..< 2]); w1 = Self.warp(i1, flow![.ellipsis, 2 ..< 4])
        }
        let m = sigmoid(mask)
        return (w0 * m + w1 * (1 - m))[0, 0 ..< h, 0 ..< wd]
    }

    /// uint8 frames [F, H, W, 3] -> (F−1)·multiplier + 1 frames (inputs quantized to 8 bit like the Suite)
    public func interpolate(frames: MLXArray, multiplier: Int, scale: Float = 1, progress: ((Int, Int) -> Bool)? = nil) throws -> MLXArray {
        let f = frames.dim(0)
        guard f >= 2, multiplier >= 2 else { return frames }
        var out: [MLXArray] = []
        let total = (f - 1) * (multiplier - 1)
        var done = 0
        for i in 0 ..< f - 1 {
            out.append(frames[i])
            let a = frames[i].asType(.float32) / 255, b = frames[i + 1].asType(.float32) / 255
            for j in 1 ..< multiplier {
                let mid = interpolate(a, b, timestep: Float(j) / Float(multiplier), scale: scale)
                let u8 = (clip(mid, min: 0, max: 1) * 255).round().asType(.uint8)
                eval(u8)
                out.append(u8)
                done += 1
                if let progress, !progress(done, total) { throw SDXLError.interrupted }
            }
        }
        out.append(frames[f - 1])
        return stacked(out, axis: 0)
    }
}
