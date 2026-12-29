import Foundation
import MLX
import SDXLEngine

let stripes = MLXArray((0..<64 * 192).map { Float(($0 % 192) / 64) / 2 }, [1, 64, 192])
func test(_ m: MLXArray, _ low: Double, _ blur: Int, _ inv: Bool) throws -> UpscaleDenoise {
    try UpscaleDenoise(
        mask: m, width: 192, height: 64, batch: 1, factor: 8, minimumDenoise: low, denoise: 0.5, blur: blur,
        invert: inv)!
}
// A connected but unpainted mask must select exactly the unmasked code path.
for empty in [MLXArray.zeros([1, 64, 64]), MLXArray.zeros([64, 192]), MLXArray.zeros([2, 64, 192])] {
    for invert in [false, true] {
        let map = try UpscaleDenoise(mask: empty, width: 192, height: 64, batch: 2, factor: 8,
                                     minimumDenoise: 0.15, denoise: 0.5, blur: 16, invert: invert)
        precondition(map == nil)
    }
}
// RGBA images can contain alpha 254 even when no mask has been drawn.
// Exercise both the loader's 1 - alpha and a direct 8-bit mask.
let residual = MLXArray.zeros([1, 64, 192])
residual[0, 1, 1] = MLXArray(1 - Float(254) / 255)
residual[0, 5, 5] = MLXArray(Float(1) / 255)
for invert in [false, true] {
    let map = try UpscaleDenoise(mask: residual, width: 192, height: 64, batch: 1, factor: 8,
                                 minimumDenoise: 0.15, denoise: 0.7, blur: 10, invert: invert, detailSteps: 6)
    precondition(map == nil)
}
let singleDot = MLXArray.zeros([1, 64, 192])
singleDot[0, 1, 1] = MLXArray(Float(2) / 255)
let faint = try test(singleDot, 0, 0, false)
let faintValue = faint.image(0, channelFirst: false).asArray(Float.self)[0]
precondition(abs(faintValue - 2 / Float(255 * 64)) < 0.000001)
let mixed = concatenated([residual, stripes], axis: 0)
for invert in [false, true] {
    let map = try UpscaleDenoise(mask: mixed, width: 192, height: 64, batch: 2, factor: 8,
                                 minimumDenoise: 0, denoise: 0.5, blur: 0, invert: invert)!
    precondition(map.image(0, channelFirst: false).asArray(Float.self).allSatisfy { $0 == 1 })
    let x = invert ? 128..<192 : 0..<64
    let protectedTile = map.tile(x: x, y: 0..<64).image(1, channelFirst: true)
    precondition(protectedTile.asArray(Float.self).allSatisfy { $0 == 0 })
}
let invertedWhite = try test(MLXArray.ones([64, 192]), 0, 0, true)
precondition(invertedWhite.image(0, channelFirst: true).asArray(Float.self).allSatisfy { $0 == 0 })
print("empty masks, inversion, alpha 254, 2/255 opacity, mixed batches and unpainted tiles passed")

let mask = try test(stripes, 0.15, 0, false)
let f = mask.image(0, channelFirst: false)
let curve: [Double] = [8, 5, 4, 3, 2, 1, 0.8, 0.6, 0.4, 0.1, 0]
let active = curve.dropLast().map { UpscaleDenoise.active(f, sigma: $0, curve: curve) }
let a = stacked(active).sum(axis: 0).asArray(Float.self)
print("steps black grey white", a[0], a[8], a[16])
precondition(abs(a[0] - 3) < 0.0001 && abs(a[8] - 6.5) < 0.0001 && a[16] == 10)
precondition(mask.refinedCurve(curve) == curve)

// For 0.15 / 0.70, only the last two complete intervals are shared.
// Inserting six sigmas must leave the original mask entry points intact.
let detailed = try UpscaleDenoise(
    mask: stripes, width: 192, height: 64, batch: 1, factor: 8, minimumDenoise: 0.15,
    denoise: 0.7, blur: 0, invert: false, detailSteps: 6)!
func checkDetail<T: BinaryFloatingPoint>(_ base: [T], channelFirst: Bool) {
    let refined = detailed.refinedCurve(base)
    precondition(refined.count == 17 && refined.prefix(9) == base.prefix(9))
    precondition(base.allSatisfy { refined.contains($0) } && zip(refined, refined.dropFirst()).allSatisfy(>))
    let m = detailed.image(0, channelFirst: channelFirst)
    let original = base.map(Double.init)
    func counts(_ schedule: [T]) -> [Float] {
        let weights = schedule.dropLast().map { UpscaleDenoise.active(m, sigma: Double($0), curve: original) }
        return stacked(weights).sum(axis: 0).asArray(Float.self)
    }
    let before = counts(base), after = counts(refined)
    for i in [0, 8, 16] { precondition(abs(after[i] - before[i] - 6) < 0.0001) }
    precondition(abs(after[0] - 8.142857) < 0.0001 && after[16] == 16)
    for start in [0, 64] {
        let tile = detailed.tile(x: start..<(start + 128), y: 0..<64)
        precondition(tile.refinedCurve(base) == refined)
    }
    print("detail steps", T.self, "black grey white", after[0], after[8], after[16])
}
checkDetail(curve, channelFirst: false)
let krea = try FlowSampler.comfyCurve("simple", steps: 14, timesteps: 10000) { timeSNRShift(exp(1.15), $0) }
checkDetail(Array(krea.suffix(11)), channelFirst: true)
let zeroFloor = try UpscaleDenoise(
    mask: stripes, width: 192, height: 64, batch: 1, factor: 8, minimumDenoise: 0,
    denoise: 0.7, blur: 0, invert: false, detailSteps: 6)!
let oneStep = [0.2, 0.0]
let tail = zeroFloor.refinedCurve(oneStep)
precondition(tail.count == 8 && tail.first == oneStep.first && tail.last == 0)
for sigma in tail.dropLast() {
    let w = UpscaleDenoise.active(zeroFloor.image(0, channelFirst: true), sigma: sigma, curve: oneStep)
    let values = w.asArray(Float.self)
    precondition(values[0] == 0 && values[16] == 1)
}
precondition(zeroFloor.refinedCurve([Double]()).isEmpty)
let inv = try test(stripes, 0, 0, true)
let i = inv.image(0, channelFirst: true).asArray(Float.self)
precondition(i[0] == 1 && i[8] == 0.5 && i[16] == 0)
let soft = try test(stripes, 0, 16, false)
let left = soft.tile(x: 0..<128, y: 0..<64).image(0, channelFirst: false)
let right = soft.tile(x: 64..<192, y: 0..<64).image(0, channelFirst: false)
precondition(left[0..., 0..., 8...].asArray(Float.self) == right[0..., 0..., ..<8].asArray(Float.self))
let img = SDXLImages(pixels: MLXArray.ones([1, 64, 192, 3], dtype: .uint8))
let src = SDXLImages(pixels: MLXArray.zeros([1, 64, 192, 3], dtype: .uint8))
let protected = soft.protectingBlack(img, source: src).pixels.asArray(UInt8.self)
precondition(protected[0] == 0 && protected[96 * 3] == 1 && protected[180 * 3] == 1)
let white = try test(MLXArray.ones([2, 4]), 0, 16, false)
precondition(white.image(0, channelFirst: false).asArray(Float.self).allSatisfy { $0 == 1 })
print("inversion, soft edges, tile overlap, zero protection, white, resize passed")
let off = try UpscaleDenoise(
    mask: stripes, width: 192, height: 64, batch: 1, factor: 8, minimumDenoise: 0, denoise: 0, blur: 16,
    invert: false)!
precondition(off.protectingBlack(img, source: src).pixels.asArray(UInt8.self).allSatisfy { $0 == 0 })
let mixedOff = try UpscaleDenoise(
    mask: mixed, width: 192, height: 64, batch: 2, factor: 8, minimumDenoise: 0, denoise: 0, blur: 0,
    invert: false)!
let pair = mixedOff.protectingBlack(img, source: src).pixels
precondition(pair[0].asArray(UInt8.self).allSatisfy { $0 == 1 })
precondition(pair[1].asArray(UInt8.self).allSatisfy { $0 == 0 })
let both = concatenated([stripes, 1 - stripes], axis: 0)
let batch = try UpscaleDenoise(
    mask: both, width: 192, height: 64, batch: 2, factor: 16, minimumDenoise: 0, denoise: 0.5, blur: 0,
    invert: false)!
precondition(batch.image(1, channelFirst: true).shape == [1, 1, 4, 12])
precondition(batch.image(1, channelFirst: true).asArray(Float.self)[0] == 1)
precondition(batch.image(0, channelFirst: true).asArray(Float.self)[0] == 0)
let first = soft.image(0, channelFirst: false).asArray(Float.self)
precondition(first[7] > 0 && first[7] < 0.5 && first[8] > first[7] && first[8] < 0.5)
print("zero denoise, batch, flow layout and blur gradient passed")

// Exercise the shared SDXL/Krea 2 grid. A pass-through renderer must reconstruct
// every pixel, including a partial final stride and the edges of overlapping tiles.
func checkTiles(width: Int, height: Int, tileSize: Int, overlap: Int, count: Int, factor: Int = 8) throws {
    let source = SDXLImages(pixels: MLXArray((0..<(2 * height * width * 3)).map { UInt8($0 % 251) }, [2, height, width, 3]))
    let rows = height / factor, cols = width / factor
    let values = MLXArray((0..<(rows * cols)).map { Float($0) / Float(rows * cols) }, [1, rows, cols])
    let latent = values.expandedDimensions(axis: 1)
    let weights = try UpscaleDenoise(mask: values, width: width, height: height, batch: 2, factor: factor,
                                      minimumDenoise: 0, denoise: 0.5, blur: 0, invert: false)!
    var seen = 0
    let result = try SDXLImages.renderTiles(width: width, height: height, batch: 2,
                                            tileSize: tileSize, overlap: overlap) { tile in
        precondition(tile.index == seen && tile.total == count)
        seen += 1
        let z = tile.cropFlowLatent(latent, factor: factor)
        precondition(z.shape == [1, 1, tile.y.count / factor, tile.x.count / factor])
        let first = (tile.y.lowerBound / factor * cols + tile.x.lowerBound / factor)
        precondition(z.asArray(Float.self)[0] == Float(first) / Float(rows * cols))
        let part = weights.tile(x: tile.x, y: tile.y).image(1, channelFirst: true)
        precondition(part.asArray(Float.self) == tile.cropFlowLatent(weights.image(0, channelFirst: true), factor: factor).asArray(Float.self))
        return tile.crop(source)
    }
    precondition(seen == count)
    precondition(result.pixels.asArray(UInt8.self) == source.pixels.asArray(UInt8.self))
}
try checkTiles(width: 336, height: 224, tileSize: 192, overlap: 64, count: 6)
try checkTiles(width: 336, height: 224, tileSize: 192, overlap: 64, count: 6, factor: 16)
try checkTiles(width: 192, height: 64, tileSize: 128, overlap: 0, count: 2)
try checkTiles(width: 80, height: 96, tileSize: 512, overlap: 128, count: 1)
print("tile placement, batch reconstruction, Krea 2 and MOSS latent alignment and overlap passed")

checkDetailerPaste()
