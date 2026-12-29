import Foundation
import MLX
import XCTest
@testable import comfyui_s_server

final class MiniMaxH3NodeTests: XCTestCase {
    /// ComfyUI _size_short_edge, including Python's round-half-to-even (1040 / 32 = 32.5 -> 32).
    func testShortEdgeMatchesComfyUI() {
        XCTAssertTrue(miniMaxH3ShortEdge(1152, 2048, low: 1024, high: 2048) == (1152, 2048))
        XCTAssertTrue(miniMaxH3ShortEdge(1152, 2048, low: 1024, high: 1024) == (1024, 1824))
        XCTAssertTrue(miniMaxH3ShortEdge(500, 800, low: 1024, high: 2048) == (1024, 1632))
        XCTAssertTrue(miniMaxH3ShortEdge(1024, 1040, low: 1024, high: 2048) == (1024, 1024))
        XCTAssertTrue(miniMaxH3ShortEdge(3000, 4000, low: 1024, high: 2048) == (2048, 2720))
    }

    /// The negative branch (ConditioningZeroOut) keeps the picture tags; without them the image model would treat the
    /// picture tokens as text.
    func testZeroOutKeepsMiniMaxTags() {
        let tags: [Int32] = [1, 0, 0, 0, 1]
        let reference = MLXArray.ones([1, 24, 2, 2])
        let info = FlowPromptInfo(prompt: "a cat", minimaxTags: tags)
        guard case .flowConditioning(let c, let family, let refs, let kept) = zeroedFlowConditioning(MLXArray.ones([1, 5, 8]), family: "minimax_h3", refs: [reference], info: info) else {
            return XCTFail("expected flow conditioning")
        }
        XCTAssertEqual(kept?.minimaxTags, tags)
        XCTAssertEqual(family, "minimax_h3")
        XCTAssertEqual(refs.count, 1)
        XCTAssertEqual(c.shape, [1, 5, 8])
        XCTAssertEqual(abs(c).sum().item(Float.self), 0)
    }
}
