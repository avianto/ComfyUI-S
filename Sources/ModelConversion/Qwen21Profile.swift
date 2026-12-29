import Foundation

/// Qwen Image 2.1 combines the gate and up projections in that order. The
/// Turbo adapter addresses them separately, just like Qwen21Transformer.
struct Qwen21Profile {
    private(set) var imageWeights = Set<String>()
    private var aliases = [String: AdapterTarget]()

    static func prefix(in file: TensorFile) -> String? {
        ["", "model.diffusion_model.", "diffusion_model."].first { p in
            file.tensors[p + "img_in.weight"]?.shape == [4096, 64] &&
            file.tensors[p + "transformer_blocks.31.attn.to_q.weight"]?.shape == [4096, 4096]
        }
    }

    init(_ file: TensorFile, prefix: String) throws {
        guard file.meta["_quantization_metadata"] == nil,
              file.tensors.values.allSatisfy({ $0.type == "BF16" }) else {
            throw ConversionError("Choose unquantized Qwen Image 2.1 BF16 weights.")
        }
        var expected: [String: [Int]] = [:]
        func alias(_ name: String, _ key: String, _ rows: Range<Int>) {
            let target = AdapterTarget(key: key, rows: rows)
            aliases[name] = target
            aliases[name.replacingOccurrences(of: ".", with: "_")] = target
        }
        func weight(_ name: String, _ shape: [Int], image: Bool = false) {
            let key = prefix + name + ".weight"
            expected[key] = shape
            if image { imageWeights.insert(key) }
            if shape.count == 2 { alias(name, key, 0 ..< shape[0]) }
        }
        weight("img_in", [4096, 64])
        weight("modulation.1", [16384, 4096])
        weight("norm_out.linear", [4096, 4096])
        weight("proj_out", [64, 4096])
        weight("time_text_embed.timestep_embedder.linear_1", [4096, 256])
        weight("time_text_embed.timestep_embedder.linear_2", [4096, 4096])
        weight("txt_in.in_layer", [4096, 4096])
        weight("txt_in.out_layer", [4096, 4096])
        weight("txt_in.text_norm", [4096])
        for i in 0 ..< 32 {
            let block = "transformer_blocks.\(i)."
            for part in ["to_q", "to_k", "to_v", "to_out.0"] {
                weight(block + "attn." + part, [4096, 4096], image: true)
            }
            weight(block + "attn.norm_q", [128])
            weight(block + "attn.norm_k", [128])
            let mlp = block + "img_mlp."
            let fused = prefix + mlp + "gate_up.weight"
            weight(mlp + "gate_up", [24576, 4096], image: true)
            alias(mlp + "gate_layer", fused, 0 ..< 12288)
            alias(mlp + "proj", fused, 12288 ..< 24576)
            weight(mlp + "out", [4096, 12288], image: true)
        }
        guard expected.count == file.tensors.count,
              expected.allSatisfy({ file.tensors[$0.key]?.shape == $0.value }) else {
            throw ConversionError("Select a complete Qwen Image 2.1 BF16 transformer.")
        }
    }

    func target(_ stem: String) throws -> AdapterTarget {
        try AdapterTarget.lookup(stem, in: aliases, family: "Qwen Image 2.1")
    }
}

extension CheckpointConversion {
    public static let qwenTurboID = "qwen-turbo-r128"

    public static func isQwenTurboAdapter(_ metadata: [String: String]) -> Bool {
        metadata["extract.tuned_repo"] == "Qwen/Qwen-Image-2.1-Turbo" && metadata["extract.rank"] == "128"
    }
}
