/// Stable top-k for the CPU sampler shared by Gemma, Qwen3, MOSS and Magic Prompt.
enum TextCandidates {
    static func ranked(_ scores: [Float], topK: Int) -> [Int] {
        let count = topK > 0 ? min(topK, scores.count) : scores.count
        // Preserve the full-sort behavior for unrestricted or very large k.
        guard count > 0, count < scores.count, count <= 256, !scores.contains(where: { $0.isNaN }) else {
            let ordered = scores.indices.sorted { scores[$0] > scores[$1] }
            return count == scores.count ? ordered : Array(ordered.prefix(count))
        }
        var best = (0 ..< count).sorted { scores[$0] > scores[$1] }
        // Scan in vocabulary order. Strict comparisons preserve the original
        // order of equal scores, including at the cutoff, for seeded sampling.
        for i in count ..< scores.count where scores[i] > scores[best[count - 1]] {
            var j = count - 1
            while j > 0 && scores[i] > scores[best[j - 1]] {
                best[j] = best[j - 1]
                j -= 1
            }
            best[j] = i
        }
        return best
    }
}
