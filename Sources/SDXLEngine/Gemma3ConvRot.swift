import Foundation

extension Gemma3Text {
    /// Local 12B text-only packages. Check the header before handing signed
    /// weights to BlockStream. The legacy MLX loader expects affine groups.
    static func convRotWeights(_ file: URL, sparse: Bool) throws -> (weights: [String: StoredWeight], table: BlockStream?)? {
        let stream = try BlockStream(url: file)
        guard let profile = stream.metadata["comfys_gemma_convrot"] else { return nil }
        let prefix = "language_model.model."
        let invalid = SDXLError.unsupported("Incomplete or unsupported Gemma 3 ConvRot package: \(file.deletingLastPathComponent().lastPathComponent)")
        guard ["full", "mse", "hq"].contains(profile),
              let data = stream.metadata["_quantization_metadata"]?.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let layers = obj["layers"] as? [String: [String: Any]] else { throw invalid }
        var count = 0
        func check(_ name: String, _ dtype: String, _ shape: [Int]) throws {
            guard let e = stream.entries[prefix + name], e.dtype == dtype, e.shape == shape,
                  e.length == shape.reduce(1, *) * (dtype == "I8" ? 1 : dtype == "BF16" ? 2 : 4) else { throw invalid }
            count += 1
        }
        try check("embed_tokens.weight", "BF16", [262208, 3840])
        try check("norm.weight", "BF16", [3840])
        let projections = ["self_attn.q_proj": [4096, 3840], "self_attn.k_proj": [2048, 3840],
                           "self_attn.v_proj": [2048, 3840], "self_attn.o_proj": [3840, 4096],
                           "mlp.gate_proj": [15360, 3840], "mlp.up_proj": [15360, 3840],
                           "mlp.down_proj": [3840, 15360]]
        for i in 0..<48 {
            let block = "layers.\(i)."
            for name in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"] {
                try check(block + name + ".weight", "BF16", [3840])
            }
            for name in ["self_attn.q_norm", "self_attn.k_norm"] {
                try check(block + name + ".weight", "BF16", [256])
            }
            for (name, shape) in projections {
                let key = block + name
                if profile == "hq" && !(2..<46).contains(i) {
                    try check(key + ".weight", "BF16", shape)
                    continue
                }
                try check(key + ".weight", "I8", shape)
                try check(key + ".weight_scale", "F32", [shape[0], 1])
                guard let desc = layers[prefix + key], desc["format"] as? String == "int8_tensorwise",
                      desc["convrot"] as? Bool == true, desc["convrot_groupsize"] as? Int == 256 else { throw invalid }
            }
        }
        guard stream.entries.count == count else { throw invalid }
        defer { stream.finish() }
        let names = stream.entries.keys.filter { !sparse || $0 != prefix + "embed_tokens.weight" }
        let weights = try stream.orderedWeights(names, stripping: prefix)
        if ProcessInfo.processInfo.environment["LTX_TIMING"] != nil {
            let accelerated = weights.values.filter { Int8GPU.parts($0) != nil }.count
            print("  Gemma 3 ConvRot \(profile): \(accelerated) GPU INT8 projections")
        }
        return (weights, sparse ? stream : nil)
    }
}
