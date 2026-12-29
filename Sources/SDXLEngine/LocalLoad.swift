// Local loading for an SDMLX package (diffusers-style keys, PyTorch layout).
// Key remapping rules taken from mlx-swift-examples/Libraries/StableDiffusion/Load.swift (MIT, Apple).

import Foundation
import MLX
import MLXNN

func keyReplace(_ replace: String, _ with: String) -> (String) -> String? {
    return { key in key.contains(replace) ? key.replacingOccurrences(of: replace, with: with) : nil }
}
func dropPrefix(_ prefix: String) -> (String) -> String? {
    return { key in key.hasPrefix(prefix) ? String(key.dropFirst(prefix.count)) : nil }
}

let unetRules: [(String) -> String?] = [
    keyReplace("downsamplers.0.conv", "downsample"),
    keyReplace("upsamplers.0.conv", "upsample"),
    keyReplace("mid_block.resnets.0", "mid_blocks.0"),
    keyReplace("mid_block.attentions.0", "mid_blocks.1"),
    keyReplace("mid_block.resnets.1", "mid_blocks.2"),
    keyReplace("to_k", "key_proj"),
    keyReplace("to_out.0", "out_proj"),
    keyReplace("to_q", "query_proj"),
    keyReplace("to_v", "value_proj"),
    keyReplace("ff.net.2", "linear3"),
]

func unetRemap(key: String, value: MLXArray) -> [(String, MLXArray)] {
    var key = key
    var value = value
    for rule in unetRules { key = rule(key) ?? key }
    if key.contains("ff.net.0") {
        let k1 = key.replacingOccurrences(of: "ff.net.0.proj", with: "linear1")
        let k2 = key.replacingOccurrences(of: "ff.net.0.proj", with: "linear2")
        let (v1, v2) = value.split()
        return [(k1, v1), (k2, v2)]
    }
    if key.contains("conv_shortcut.weight") { value = value.squeezed() }
    if value.ndim == 4 && (key.contains("proj_in") || key.contains("proj_out")) { value = value.squeezed() }
    if value.ndim == 4 {
        value = value.transposed(0, 2, 3, 1)
        value = value.reshaped(-1).reshaped(value.shape)
    }
    return [(key, value)]
}

let clipRules: [(String) -> String?] = [
    dropPrefix("text_model."),
    dropPrefix("embeddings."),
    dropPrefix("encoder."),
    keyReplace("self_attn.", "attention."),
    keyReplace("q_proj.", "query_proj."),
    keyReplace("k_proj.", "key_proj."),
    keyReplace("v_proj.", "value_proj."),
    keyReplace("mlp.fc1", "linear1"),
    keyReplace("mlp.fc2", "linear2"),
]

func clipRemap(key: String, value: MLXArray) -> [(String, MLXArray)] {
    var key = key
    for rule in clipRules { key = rule(key) ?? key }
    if key == "position_ids" { return [] }
    return [(key, value)]
}

let vaeRules: [(String) -> String?] = [
    keyReplace("downsamplers.0.conv", "downsample"),
    keyReplace("upsamplers.0.conv", "upsample"),
    keyReplace("to_k", "key_proj"),
    keyReplace("to_out.0", "out_proj"),
    keyReplace("to_q", "query_proj"),
    keyReplace("to_v", "value_proj"),
    keyReplace("mid_block.resnets.0", "mid_blocks.0"),
    keyReplace("mid_block.attentions.0", "mid_blocks.1"),
    keyReplace("mid_block.resnets.1", "mid_blocks.2"),
    keyReplace("mid_blocks.1.key.", "mid_blocks.1.key_proj."),
    keyReplace("mid_blocks.1.query.", "mid_blocks.1.query_proj."),
    keyReplace("mid_blocks.1.value.", "mid_blocks.1.value_proj."),
    keyReplace("mid_blocks.1.proj_attn.", "mid_blocks.1.out_proj."),
]

func vaeRemap(key: String, value: MLXArray) -> [(String, MLXArray)] {
    var key = key
    var value = value
    for rule in vaeRules { key = rule(key) ?? key }
    if key.contains("quant_conv") {
        key = key.replacingOccurrences(of: "quant_conv", with: "quant_proj")
        value = value.squeezed()
    }
    if key.contains("conv_shortcut.weight") { value = value.squeezed() }
    // SDMLX packages keep the VAE attention projections as 1x1 convs; the model expects Linear
    if key.contains("mid_blocks.1.") && value.ndim == 4 { value = value.squeezed() }
    if value.ndim == 4 {
        value = value.transposed(0, 2, 3, 1)
        value = value.reshaped(-1).reshaped(value.shape)
    }
    return [(key, value)]
}

func loadWeights(url: URL, model: Module, mapper: (String, MLXArray) -> [(String, MLXArray)], dType: DType) throws {
    let weights = try loadArrays(url: url).flatMap { mapper($0.key, $0.value.asType(dType)) }
    try model.update(parameters: ModuleParameters.unflattened(weights), verify: .none)
}

func loadJSON<T: Decodable>(_ url: URL, _ type: T.Type) throws -> T {
    try JSONDecoder().decode(T.self, from: Data(contentsOf: url))
}

func loadTokenizer(configDir: URL) throws -> CLIPTokenizer {
    let vocabulary = try JSONDecoder().decode(
        [String: Int].self, from: Data(contentsOf: configDir.appending(path: "vocab.json")))
    let merges = try String(contentsOf: configDir.appending(path: "merges.txt"), encoding: .utf8)
        .components(separatedBy: .newlines).dropFirst().filter { !$0.isEmpty }
    return CLIPTokenizer(merges: Array(merges), vocabulary: vocabulary)
}
