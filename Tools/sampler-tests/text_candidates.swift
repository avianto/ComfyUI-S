// Compile together with Sources/SDXLEngine/TextCandidates.swift.
@main
struct CandidateTests {
    static func main() {
        var seed: UInt64 = 12345
        var checks = 0
        for n in [0, 1, 5, 65, 257, 2048, 262144] {
            let tied = (0 ..< n).map { _ -> Float in
                seed = seed &* 6364136223846793005 &+ 1
                return Float((seed >> 32) % 97) - 48
            }
            let ramp = (0 ..< min(n, 2048)).map { Float($0) }
            for scores in [tied, ramp, Array(ramp.reversed()), [.infinity, 0, -.infinity, 0, .infinity]] {
                let sorted = scores.indices.sorted { scores[$0] > scores[$1] }
                for k in [-1, 0, 1, 2, 32, 64, 128, 256, 257, n, n + 1] {
                    let expected = k > 0 ? Array(sorted.prefix(k)) : sorted
                    precondition(TextCandidates.ranked(scores, topK: k) == expected)
                    checks += 1
                }
            }
        }
        print("Passed \(checks) stable candidate ranking checks")
    }
}
