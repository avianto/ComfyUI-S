// GET /view?channel=rgb|a (ComfyUI): the mask editor reads the picture and its mask (alpha) as two images.
// Runs on the web server's threads, so it uses Core Graphics only, no MLX.

import Accelerate
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// PNG with only the colours ("rgb", opaque, also under fully transparent pixels) or only the alpha ("a", black) of an
/// image. nil: the file has no transparency and "rgb" can be served as it is, or it cannot be read.
func imageChannelPNG(_ url: URL, channel: String) -> Data? {
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil), let image = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
    let opaque = [.none, .noneSkipLast, .noneSkipFirst].contains(image.alphaInfo)
    if opaque, channel == "rgb" { return nil }
    let w = image.width, h = image.height, space = CGColorSpace(name: CGColorSpace.sRGB)!
    // straight alpha: premultiplied pixels would lose their colour under the mask
    var format = vImage_CGImageFormat(bitsPerComponent: 8, bitsPerPixel: 32, colorSpace: Unmanaged.passUnretained(space),
                                      bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                                      version: 0, decode: nil, renderingIntent: .defaultIntent)
    var buffer = vImage_Buffer()
    guard vImageBuffer_InitWithCGImage(&buffer, &format, nil, image, vImage_Flags(kvImageNoFlags)) == kvImageNoError else { return nil }
    defer { free(buffer.data) }
    var bytes = Data(count: w * h * 4)
    bytes.withUnsafeMutableBytes { (out: UnsafeMutableRawBufferPointer) in
        for y in 0 ..< h {
            let row = out.baseAddress!.advanced(by: y * w * 4).assumingMemoryBound(to: UInt8.self)
            memcpy(row, buffer.data.advanced(by: y * buffer.rowBytes), w * 4)
            for x in 0 ..< w {
                if channel == "rgb" { row[x * 4 + 3] = 255 } else {
                    row[x * 4] = 0; row[x * 4 + 1] = 0; row[x * 4 + 2] = 0
                    if opaque { row[x * 4 + 3] = 255 }
                }
            }
        }
    }
    let info: CGImageAlphaInfo = channel == "rgb" ? .noneSkipLast : .last
    let data = NSMutableData()
    guard let provider = CGDataProvider(data: bytes as CFData),
          let result = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4, space: space,
                               bitmapInfo: CGBitmapInfo(rawValue: info.rawValue), provider: provider, decode: nil,
                               shouldInterpolate: false, intent: .defaultIntent),
          let dest = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil) else { return nil }
    CGImageDestinationAddImage(dest, result, nil)
    return CGImageDestinationFinalize(dest) ? data as Data : nil
}
