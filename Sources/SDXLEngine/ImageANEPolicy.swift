/// Per-model limits for shared memory. Check both installed
/// RAM and the space left after loading the transformer, on every sampling run.
enum ImageANEPolicy: String, CaseIterable {
    case krea2 = "Krea 2"
    case flux2_4B = "FLUX.2 Klein 4B"
    case flux2_9B = "FLUX.2 Klein 9B"
    case flux3BF16 = "FLUX.3 Klein BF16"
    case flux3INT8 = "FLUX.3 Klein INT8"

    // Total memory, sampling headroom and maximum credit for cached ANE weights, in GiB.
    private var limits: (total: Int, available: Int, credit: Int) {
        switch self {
        case .krea2: return (32, 12, 6)
        case .flux2_4B: return (24, 10, 2)
        case .flux2_9B: return (36, 12, 4)
        case .flux3BF16: return (24, 10, 3)
        case .flux3INT8: return (24, 11, 3)
        }
    }

    static func flux2(dim: Int, textDim: Int, doubleBlocks: Int, singleBlocks: Int) -> Self? {
        switch (dim, textDim, doubleBlocks, singleBlocks) {
        case (3072, 7680, 5, 20): return .flux2_4B
        case (4096, 12288, 8, 24): return .flux2_9B
        default: return nil
        }
    }

    func supports(chip: String, physical: UInt64, enabled: Bool, lowMemory: Bool) -> Bool {
        guard enabled, !lowMemory, physical >= UInt64(limits.total) << 30 else { return false }
        let parts = chip.split(separator: " ")
        return parts.count >= 2 && parts[0] == "Apple" && ["M1", "M2", "M3", "M4"].contains(parts[1])
            && !chip.contains("Virtual")
    }

    func fits(available: Int, cachedWeights: Int) -> Bool {
        let credit = min(max(0, cachedWeights), limits.credit << 30)
        return available >= (limits.available << 30) - credit
    }

    func fraction(_ requested: Double, rows: Int) -> Double {
        // At 50% the 9B fused projection requests 18,432 ANE rows and Core ML
        // rejects the buffer. The GPU computes the entire remaining suffix.
        self == .krea2 ? requested : min(requested, 16384.0 / Double(rows))
    }
}
