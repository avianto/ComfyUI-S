// Run after ./build.sh with Tools/sampler-tests/upscale-mask/run.sh.
import MLX
import SDXLEngine

func checkDetailerPaste() {
    let n = 256
    let original = SDXLImages(pixels: MLXArray.zeros([1, n, n, 3], dtype: .uint8))
    func settings(_ blend: Int, _ blur: Int = 0) -> DetailerSettings {
        var d = DetailerSettings()
        d.softMask = blur
        d.cropBlend = blend
        d.guideSize = 64
        return d
    }
    func make(_ mask: MLXArray, _ d: DetailerSettings, multiple: Int = 8) -> DetailerCrop? {
        DetailerCrop(width: n, height: n, mask: mask, settings: d, renderMultiple: multiple)
    }
    func pasted(_ crop: DetailerCrop) -> [UInt8] {
        let white = MLXArray.full([1, crop.renderHeight, crop.renderWidth, 3], values: MLXArray(UInt8(255)))
        let result = crop.composite(SDXLImages(pixels: white), into: original)
        return result.pixels[0, 0..., 0..., 0].asArray(UInt8.self)
    }

    let square = MLXArray.zeros([1, n, n])
    precondition(make(square, settings(8)) == nil)
    square[0, 64 ..< 192, 64 ..< 192] = MLXArray.ones([128, 128])
    for multiple in [8, 32] {
        for moss in [false, true] {
            var d = settings(0, moss ? 0 : 16)
            d.growMask = 8
            d.blurMask = moss ? 16 : 0
            let crop = make(square, d, multiple: multiple)!
            let mask = crop.mask.asArray(Float.self)
            let hard = pasted(crop)
            precondition(crop.width == n && crop.height == n)
            let edge = 128 * n + 64
            precondition(mask[edge] > 0.69 && mask[edge] < 0.71 && hard[edge] == 255)
            precondition(mask.contains { $0 > 0 && $0 < 0.01 })
            for i in mask.indices { precondition(hard[i] == (mask[i] > 0 ? 255 : 0)) }
            d.cropBlend = 8
            let faded = make(square, d, multiple: multiple)!
            precondition(faded.mask.asArray(Float.self) == mask)
            let outside = pasted(faded)
            for i in mask.indices where mask[i] > 0 { precondition(outside[i] == 255) }
        }
    }

    // One-pixel feather, holes, a faint disconnected island and untouched context.
    square[0, 96 ..< 160, 96 ..< 160] = MLXArray.zeros([64, 64])
    square[0, 18, 18] = MLXArray(Float(0.002))
    let single = pasted(make(square, settings(1))!)
    precondition(single[18 * n + 18] == 255 && single[0] == 0)
    precondition(single[128 * n + 95] == 255 && single[128 * n + 96] == 128 && single[128 * n + 97] == 0)
    let band = pasted(make(square, settings(8))!)
    let line = Array(band[128 * n + 55 ... 128 * n + 64])
    precondition(line.first == 0 && line.last == 255)
    precondition(zip(line, line.dropFirst()).allSatisfy { $0 < $1 })
    precondition(band[60 * n + 61] == band[128 * n + 59]) // 3-4-5 distance
    precondition(band[128 * n + 128] == 0)

    let corner = MLXArray.zeros([1, n, n])
    corner[0, 0 ..< 16, 0 ..< 16] = MLXArray.ones([16, 16])
    let edgeCrop = make(corner, settings(256))!
    let clipped = pasted(edgeCrop)
    precondition(clipped[0] == 255 && clipped[15 * n + 15] == 255)
    precondition(clipped[edgeCrop.width] == 0 && clipped[n * edgeCrop.height] == 0)
    print("Detailer paste, soft mask, MOSS blur, holes, islands and outward-only crop blend passed")
}
