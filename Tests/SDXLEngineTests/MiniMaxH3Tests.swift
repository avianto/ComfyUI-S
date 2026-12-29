import Foundation
import XCTest
import MLX
@testable import SDXLEngine

final class MiniMaxH3Tests: XCTestCase {
    /// ComfyUI MiniMaxH3Tokenizer: "Picture n: " <|vision_start|> picture tokens <|vision_end|> per picture, then the prompt.
    /// The whole vision block carries tag 0.
    func testPictureLayoutMatchesComfyUI() throws {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let tokenizer = try QwenTokenizer(directory: repository.appending(path: "Resources/qwen21/tokenizer"))
        let encoder = try MiniMaxH3TextEncoder(weights: URL(fileURLWithPath: "/unused"), tokenizer: tokenizer)
        let layout = try encoder.pictureLayout("a cat", grids: [(4, 6), (2, 2)])

        // ComfyUI's token ids for "Picture 1: " (from the 2026-12-29 parity dump)
        XCTAssertEqual(Array(layout.ids[0 ..< 5]), [24669, 220, 16, 25, 220])
        let first = layout.spans[0], second = layout.spans[1]
        XCTAssertEqual(first.start, 6)
        XCTAssertEqual(first.count, 6)
        XCTAssertEqual(layout.ids[first.start - 1], 151652)
        XCTAssertEqual(layout.ids[first.start + first.count], 151653)
        XCTAssertEqual(second.count, 1)
        XCTAssertEqual(Array(layout.ids.suffix(tokenizer.encode("a cat").count)), tokenizer.encode("a cat"))

        var expectedTags = [Int32](repeating: 1, count: layout.ids.count)
        for span in layout.spans { for i in span.start - 1 ... span.start + span.count { expectedTags[i] = 0 } }
        XCTAssertEqual(layout.tags, expectedTags)
        XCTAssertEqual(layout.tags.filter { $0 == 0 }.count, 6 + 2 + 1 + 2)
    }

    /// PyTorch F.pad(mode="reflect"): the edge is mirrored without repeating it. Downsample3D pads only bottom and right.
    func testReflectPadMatchesPyTorch() {
        let x = MLXArray(0 ..< 12).asType(.float32).reshaped(1, 3, 4, 1)
        let all = MiniMaxH3VAE.reflectPad(x, top: 1, bottom: 1, left: 1, right: 1).reshaped(5, 6).asArray(Float.self)
        XCTAssertEqual(Array(all[0 ..< 6]), [5, 4, 5, 6, 7, 6])
        XCTAssertEqual(Array(all[6 ..< 12]), [1, 0, 1, 2, 3, 2])
        XCTAssertEqual(Array(all[24 ..< 30]), [5, 4, 5, 6, 7, 6])
        let corner = MiniMaxH3VAE.reflectPad(x, top: 0, bottom: 1, left: 0, right: 1).reshaped(4, 5).asArray(Float.self)
        XCTAssertEqual(Array(corner[0 ..< 5]), [0, 1, 2, 3, 2])
        XCTAssertEqual(Array(corner[15 ..< 20]), [4, 5, 6, 7, 6])
    }
}
