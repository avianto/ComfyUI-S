// MOSS regional LoRA: adapters that only act on the image tokens inside a box, like SDMLX's moss_native/regional.py.

import Foundation
import MLX

/// One box from Create Bounding Boxes; coordinates [y0, x0, y1, x1] on a 0…1000 canvas.
public struct LoRARegion: Hashable, Sendable {
    public let number: Int
    public let bbox: [Double]
    public let feather: Double, skirt: Double

    public init(number: Int, bbox: [Double], feather: Double, skirt: Double) throws {
        guard bbox.count == 4, bbox.allSatisfy({ (0 ... 1000).contains($0) }), bbox[0] < bbox[2], bbox[1] < bbox[3] else {
            throw SDXLError.unsupported("Box \(number) must cover an area inside the image.")
        }
        guard (0 ... 0.3).contains(feather), (0 ... 0.25).contains(skirt) else {
            throw SDXLError.unsupported("Regional LoRA: feather must be between 0 and 0.3, skirt between 0 and 0.25.")
        }
        self.number = number; self.bbox = bbox; self.feather = feather; self.skirt = skirt
    }
}

/// Masks of all boxes for the current image size. Only active while the target image is computed.
final class MossRegions {
    private let regions: [LoRARegion]
    private var grid = (0, 0)
    private var masks: [Int: MLXArray] = [:]
    private var count = 0
    var active = false

    init(_ regions: [LoRARegion]) {
        self.regions = Dictionary(regions.map { ($0.number, $0) }, uniquingKeysWith: { a, _ in a }).values.sorted { $0.number < $1.number }
    }

    func activate(height: Int, width: Int) {
        active = true
        if grid == (height, width) { return }
        grid = (height, width); count = height * width
        masks = Self.masks(regions, height: height, width: width).mapValues { MLXArray($0, [1, height * width, 1]).asType(.bfloat16) }
    }

    /// Soft masks per box number; boxes with lower numbers win where boxes overlap. `regions` sorted by number.
    static func masks(_ regions: [LoRARegion], height: Int, width: Int) -> [Int: [Float]] {
        func profile(_ lo: Double, _ hi: Double, _ size: Int, _ edge: Double) -> [Float] {
            var v = (0 ..< size).map { i -> Float in
                let c = Double(i) + 0.5
                if edge > 0 { return Float(min(max(min(c - lo, hi - c) / edge + 0.5, 0), 1)) }
                return c >= lo && c < hi ? 1 : 0
            }
            v[min(size - 1, Int((lo + hi) / 2))] = 1  // a tiny box still reaches one token
            return v
        }
        var available = [Float](repeating: 1, count: height * width)
        var out: [Int: [Float]] = [:]
        for r in regions {
            let grow = Double(min(height, width)) * r.skirt
            let y0 = max(0, r.bbox[0] / 1000 * Double(height) - grow), x0 = max(0, r.bbox[1] / 1000 * Double(width) - grow)
            let y1 = min(Double(height), r.bbox[2] / 1000 * Double(height) + grow), x1 = min(Double(width), r.bbox[3] / 1000 * Double(width) + grow)
            let edge = r.feather * min(y1 - y0, x1 - x0)
            let py = profile(y0, y1, height, edge), px = profile(x0, x1, width, edge)
            var m = [Float](repeating: 0, count: height * width)
            for y in 0 ..< height {
                for x in 0 ..< width {
                    let i = y * width + x, raw = py[y] * px[x]
                    m[i] = available[i] * raw
                    available[i] *= 1 - raw
                }
            }
            out[r.number] = m
        }
        return out
    }

    /// Adds the adapters to the image tokens (the first tokens of the sequence).
    func apply(_ adapters: [(pair: LoRAPair, region: Int)], x: MLXArray, base: MLXArray) -> MLXArray {
        let pixels = x[0..., ..<count]
        var y = base[0..., ..<count]
        for a in adapters { y = y + (a.pair.apply(pixels) * masks[a.region]!).asType(base.dtype) }
        return base.dim(1) == count ? y : concatenated([y, base[0..., count...]], axis: 1)
    }
}
