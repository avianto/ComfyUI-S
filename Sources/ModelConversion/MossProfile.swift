import Foundation

/// MOSS Image stores Q/K/V stacked in output-row order. Adapters may target
/// that entire matrix or individual thirds, each with its own rank and alpha.
struct MossProfile {
    private(set) var imageWeights = Set<String>()
    private var aliases = [String: AdapterTarget]()

    static func prefix(in file: TensorFile) -> String? {
        ["", "model.diffusion_model.", "diffusion_model."].first { p in
            file.tensors[p + "layers.0.proj.qkv.weight"]?.shape == [9216, 3072]
                && file.tensors[p + "video_embedder.weight"]?.shape == [3072, 128]
        }
    }

    init(_ file: TensorFile, prefix: String) throws {
        guard file.meta["_quantization_metadata"] == nil,
              file.tensors.values.allSatisfy({ ["BF16", "F16", "F32"].contains($0.type) }) else {
            throw ConversionError("Choose an unquantized MOSS Image BF16 or FP16 checkpoint.")
        }
        var expected = [String: [Int]]()
        func alias(_ name: String, _ key: String, _ rows: Range<Int>) {
            let target = AdapterTarget(key: key, rows: rows)
            aliases[name] = target
            aliases[name.replacingOccurrences(of: ".", with: "_")] = target
        }
        func linear(_ name: String, _ rows: Int, _ cols: Int, image: Bool = false, bias: Bool = true) {
            let key = prefix + name + ".weight"
            expected[key] = [rows, cols]
            if bias { expected[prefix + name + ".bias"] = [rows] }
            if image { imageWeights.insert(key) }
            alias(name, key, 0 ..< rows)
            if image && name.hasSuffix(".qkv") {
                for (i, part) in ["q", "k", "v"].enumerated() {
                    alias(String(name.dropLast(3)) + part, key, (i * 3072) ..< ((i + 1) * 3072))
                }
            }
        }
        func norms(_ name: String) {
            for n in ["norm1", "norm2"] { expected[prefix + name + n + ".weight"] = [3072] }
            for n in ["q_norm", "k_norm"] { expected[prefix + name + n + ".weight"] = [128] }
        }
        for i in 0 ..< 42 {
            let p = "layers.\(i)."
            norms(p)
            linear(p + "proj.qkv", 9216, 3072, image: true, bias: false)
            linear(p + "proj.o", 3072, 3072, image: true, bias: false)
            linear(p + "proj.ffn_up_gate", 16384, 3072, image: true, bias: false)
            linear(p + "proj.ffn_down", 3072, 8192, image: true, bias: false)
        }
        for i in 0 ..< 2 {
            let p = "text_embedder.blocks.\(i)."
            norms(p)
            linear(p + "qkv", 9216, 3072)
            linear(p + "proj", 3072, 3072)
            linear(p + "ffn_gate", 8192, 3072)
            linear(p + "ffn_up", 8192, 3072)
            linear(p + "ffn_down", 3072, 8192)
        }
        linear("text_embedder.proj", 3072, 4096)
        linear("time_embedding.0", 3072, 256)
        linear("time_embedding.2", 3072, 3072)
        linear("shared_block_modulation", 18432, 3072)
        linear("video_head_modulation", 6144, 3072)
        linear("video_embedder", 3072, 128)
        linear("final_linear_video", 128, 3072, bias: false)
        expected[prefix + "final_norm_video.weight"] = [3072]
        if file.tensors[prefix + "rope.bands"] != nil { expected[prefix + "rope.bands"] = [16] }
        for (key, shape) in expected where file.tensors[key]?.shape != shape {
            throw ConversionError("Missing or incompatible MOSS layer: " + key)
        }
        guard expected.count == file.tensors.count,
              imageWeights.allSatisfy({ ["BF16", "F16"].contains(file.tensors[$0]?.type ?? "") }) else {
            throw ConversionError("Select a complete MOSS Image BF16 or FP16 checkpoint.")
        }
    }

    func target(_ stem: String) throws -> AdapterTarget {
        try AdapterTarget.lookup(stem, in: aliases, family: "MOSS")
    }
}
