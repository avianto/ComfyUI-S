// Spatial denoise for image upscaling. The sampler follows one shared sigma schedule.
// Each location participates in the tail corresponding to its requested denoise.
import MLX

public struct UpscaleDenoise {
    private var fractions: MLXArray  // [batch, latent height, latent width]
    private let editable: MLXArray?  // full-resolution protection against VAE round-trip changes
    private let minimumFraction: Double
    private let detailSteps: Int
    private let factor: Int

    public init?(mask: MLXArray, width: Int, height: Int, batch: Int, factor: Int,
                 minimumDenoise: Double, denoise: Double, blur: Int, invert: Bool, detailSteps: Int = 0) throws {
        self.factor = factor
        var m = mask.asType(.float32)
        if m.ndim == 2 { m = m.expandedDimensions(axis: 0) }
        guard m.ndim == 3, m.dim(1) > 0, m.dim(2) > 0, m.dim(0) == 1 || m.dim(0) == batch else {
            throw SDXLError.unsupported("Connect one denoise mask or one per input image.")
        }
        guard factor > 0, width > 0, height > 0, width % factor == 0, height % factor == 0 else {
            throw SDXLError.unsupported("The denoise mask does not match the upscale dimensions.")
        }
        // A visually opaque PNG may contain alpha 254 as well as 255. Ignore
        // one 8-bit level of residual transparency when deciding whether a mask
        // exists. Inspect the full image before inversion, resizing and tiling.
        let threshold = Float(1) / 255
        let peaks = m.max(axes: [1, 2], keepDims: true)
        guard peaks.max().item(Float.self) > threshold else { return nil }

        let h = height / factor, w = width / factor
        minimumFraction = denoise > 0 ? max(0, min(1, minimumDenoise / denoise)) : 0
        self.detailSteps = denoise > 0 ? min(32, max(0, detailSteps)) : 0
        if denoise <= 0 {
            fractions = MLXArray.zeros([1, h, w])
            editable = (peaks .<= threshold).expandedDimensions(axis: -1)
            return
        }
        // Resize and feather before slicing. Overlapping tiles must see identical values.
        m = clip(MaskOps.bilinear(m, height: height, width: width), min: 0, max: 1)
        if invert { m = 1 - m }
        if blur > 0 { m = MaskOps.gaussian(m, amount: blur, sigma: Double(blur) / 3) }
        // In a mixed batch only the unpainted images use full, uniform denoise.
        if m.dim(0) > 1 { m = MLX.where(peaks .> threshold, m, MLXArray(Float(1))) }
        let floor = Float(minimumFraction)
        editable = floor == 0 ? (m .> Float(0)).expandedDimensions(axis: -1) : nil
        let cells = m.reshaped(m.dim(0), h, factor, w, factor).mean(axes: [2, 4])
        // Keep pure white at the full first step even after floating-point blur.
        let coverage = MLX.where(cells .>= Float(0.999999), MLXArray(Float(1)), cells)
        fractions = floor + (1 - floor) * coverage
        eval(fractions)
        if let editable { eval(editable) }
    }

    /// Use the same latent grid that was used to build the mask.
    public func tile(x: Range<Int>, y: Range<Int>) -> Self {
        var tile = self
        tile.fractions = fractions[0..., (y.lowerBound / factor)..<(y.upperBound / factor), (x.lowerBound / factor)..<(x.upperBound / factor)]
        return tile
    }

    func image(_ index: Int, channelFirst: Bool) -> MLXArray {
        let i = index % fractions.dim(0)
        return fractions[i ..< i + 1].expandedDimensions(axis: channelFirst ? 1 : -1)
    }

    /// Subdivide only the final intervals shared by all editable areas. A very
    /// low minimum can leave just a fractional last step. Zero stays protected.
    /// Keep every original sigma and use the original curve for mask activation.
    func refinedCurve<T: BinaryFloatingPoint>(_ base: [T]) -> [T] {
        let steps = base.count - 1
        guard detailSteps > 0, steps > 0 else { return base }
        let tail = max(1, Int((Double(steps) * minimumFraction + 1e-7).rounded(.down)))
        let start = steps - tail
        var result = Array(base.prefix(start + 1))
        // Allocate each extra evaluation to the widest remaining sigma gap.
        // Recompute the spacing inside each interval so its parts are equal.
        var parts = Array(repeating: 1, count: tail)
        let gaps = (start..<steps).map { Double(base[$0]) - Double(base[$0 + 1]) }
        for _ in 0..<detailSteps {
            guard let i = parts.indices.max(by: { gaps[$0] / Double(parts[$0]) < gaps[$1] / Double(parts[$1]) }),
                  gaps[i] > 0 else { break }
            parts[i] += 1
        }
        for i in parts.indices {
            let high = base[start + i], low = base[start + i + 1]
            for j in 1..<parts[i] {
                let sigma = T(Double(high) - gaps[i] * Double(j) / Double(parts[i]))
                if sigma > low && sigma < result[result.count - 1] { result.append(sigma) }
            }
            result.append(low)
        }
        return result
    }

    /// Use schedule position, not raw sigma, so non-linear schedulers keep the same
    /// step proportions. Interpolate solver substeps and fade the fractional first step.
    static func active(_ fractions: MLXArray, sigma: Double, curve: [Double]) -> MLXArray {
        let steps = curve.count - 1
        var i = 0
        while i < steps - 1 && sigma < curve[i + 1] { i += 1 }
        let span = curve[i] - curve[i + 1]
        let part = span > 0 ? max(0, min(1, (curve[i] - sigma) / span)) : 0
        let remaining = max(0, Double(steps - i - 1) - part)
        return clip(fractions * Float(steps) - Float(remaining), min: 0, max: 1)
    }

    /// Restore only zero-denoise pixels. Grey levels already controlled sampling.
    public func protectingBlack(_ result: SDXLImages, source: SDXLImages) -> SDXLImages {
        guard let editable else { return result }
        return SDXLImages(pixels: MLX.where(editable, result.pixels, source.pixels))
    }
}
