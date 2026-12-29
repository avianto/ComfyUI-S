// swiftc Sources/SDXLEngine/ImageANEPolicy.swift Tools/sampler-tests/image_ane.swift -o /tmp/image-ane && /tmp/image-ane
@main
struct ImageANEPolicyTests {
    static func main() {
        let limits: [(ImageANEPolicy, Int, Int, Int)] = [
            (.flux2_4B, 24, 10, 2), (.flux2_9B, 36, 12, 4),
            (.flux3BF16, 24, 10, 3), (.flux3INT8, 24, 11, 3), (.krea2, 32, 12, 6)
        ]
        precondition(limits.count == ImageANEPolicy.allCases.count)
        for (model, total, remaining, credit) in limits {
            let ram = UInt64(total) << 30
            func allowed(_ chip: String = "Apple M1 Max", bytes: UInt64 = ram,
                         enabled: Bool = true, lowMemory: Bool = false) -> Bool {
                model.supports(chip: chip, physical: bytes, enabled: enabled, lowMemory: lowMemory)
            }
            for chip in ["Apple M1 Max", "Apple M2 Ultra", "Apple M3 Pro", "Apple M4"] {
                precondition(allowed(chip))
            }
            for chip in ["Apple M5 Max", "Apple M10", "Apple M1 Virtual", "Intel", ""] {
                precondition(!allowed(chip))
            }
            precondition(!allowed(bytes: ram - 1))
            precondition(!allowed(enabled: false))
            precondition(!allowed(lowMemory: true))
            precondition(!model.fits(available: (remaining << 30) - 1, cachedWeights: 0))
            precondition(model.fits(available: remaining << 30, cachedWeights: 0))
            precondition(model.fits(available: (remaining - 1) << 30, cachedWeights: 1 << 30))
            precondition(!model.fits(available: ((remaining - credit) << 30) - 1, cachedWeights: 16 << 30))
            precondition(!model.fits(available: 0, cachedWeights: 16 << 30))
        }
        precondition(ImageANEPolicy.flux2(dim: 3072, textDim: 7680, doubleBlocks: 5, singleBlocks: 20) == .flux2_4B)
        precondition(ImageANEPolicy.flux2(dim: 4096, textDim: 12288, doubleBlocks: 8, singleBlocks: 24) == .flux2_9B)
        precondition(ImageANEPolicy.flux2(dim: 6144, textDim: 15360, doubleBlocks: 8, singleBlocks: 48) == nil)
        precondition(ImageANEPolicy.flux2_9B.fraction(0.5, rows: 36864) * 36864 == 16384)
        precondition(ImageANEPolicy.flux2_4B.fraction(0.5, rows: 27648) == 0.5)
        precondition(ImageANEPolicy.flux2_9B.fraction(0.4, rows: 4096) == 0.4)
        print("Image Neural Engine policy passed.")
    }
}
