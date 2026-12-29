import Foundation
import XCTest
@testable import SDXLEngine

final class MiniMaxH3LayoutTests: XCTestCase {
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
}
