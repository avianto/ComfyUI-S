import Foundation

/// Krea 2 Raw and Turbo use the same 28 image blocks and four text-fusion blocks.
/// Build the LoRA lookup from the validated shapes, including flattened Kohya keys.
struct Krea2Profile {
    private(set) var imageWeights = Set<String>()
    private(set) var aliases = [String:String]()

    static func prefix(in file: TensorFile) -> String? {
        ["", "model.diffusion_model.", "diffusion_model."].first { prefix in
            file.tensors[prefix+"txtfusion.projector.weight"]?.shape == [1,12]
        }
    }

    init(_ file: TensorFile, prefix: String) throws {
        guard file.meta["_quantization_metadata"] == nil,
              file.tensors.values.allSatisfy({ $0.type == "BF16" || $0.type == "F32" }) else {
            throw ConversionError("Choose an unquantized Krea 2 BF16 checkpoint.")
        }
        var expected = [String:[Int]]()
        func linear(_ name: String, _ diffusers: String, _ rows: Int, _ cols: Int,
                    bias: Bool = false, image: Bool = false) {
            let key = prefix + name + ".weight"
            expected[key] = [rows,cols]
            if bias { expected[prefix + name + ".bias"] = [rows] }
            if image { imageWeights.insert(key) }
            var names = [name,diffusers]
            if diffusers.hasSuffix(".to_out.0") { names.append(String(diffusers.dropLast(2))) }
            for alias in names {
                aliases[alias] = key
                aliases[alias.replacingOccurrences(of: ".", with: "_")] = key
            }
        }
        func block(_ name: String, _ diffusers: String, image: Bool) {
            let d = image ? 6144 : 2560, kv = image ? 1536 : 2560, ff = image ? 16384 : 6912
            let layers = [("attn.wq","attn.to_q",d,d), ("attn.wk","attn.to_k",kv,d),
                          ("attn.wv","attn.to_v",kv,d), ("attn.wo","attn.to_out.0",d,d),
                          ("attn.gate","attn.to_gate",d,d), ("mlp.gate","ff.gate",ff,d),
                          ("mlp.up","ff.up",ff,d), ("mlp.down","ff.down",d,ff)]
            for (native,alt,rows,cols) in layers {
                linear(name+native, diffusers+alt, rows, cols, image: image)
            }
            for part in ["prenorm","postnorm"] { expected[prefix+name+part+".scale"] = [d] }
            for part in ["knorm","qnorm"] { expected[prefix+name+"attn.qknorm."+part+".scale"] = [128] }
            if image { expected[prefix+name+"mod.lin"] = [36864] }
        }
        for i in 0..<28 { block("blocks.\(i).", "transformer_blocks.\(i).", image: true) }
        for kind in ["layerwise_blocks","refiner_blocks"] {
            for i in 0..<2 { block("txtfusion.\(kind).\(i).", "text_fusion.\(kind).\(i).", image: false) }
        }
        linear("first","img_in",6144,64,bias: true)
        linear("last.linear","final_layer.linear",64,6144,bias: true)
        linear("tmlp.0","time_embed.linear_1",6144,256,bias: true)
        linear("tmlp.2","time_embed.linear_2",6144,6144,bias: true)
        linear("tproj.1","time_mod_proj",36864,6144,bias: true)
        linear("txtmlp.1","txt_in.linear_1",6144,2560,bias: true)
        linear("txtmlp.3","txt_in.linear_2",6144,6144,bias: true)
        linear("txtfusion.projector","text_fusion.projector",1,12)
        expected[prefix+"txtmlp.0.scale"] = [2560]
        expected[prefix+"last.norm.scale"] = [6144]
        expected[prefix+"last.modulation.lin"] = [2,6144]
        for (key, shape) in expected where file.tensors[key]?.shape != shape {
            throw ConversionError("Missing or incompatible Krea 2 layer: " + key)
        }
        guard expected.count == file.tensors.count,
              imageWeights.allSatisfy({ file.tensors[$0]?.type == "BF16" }) else {
            throw ConversionError("Select a complete Krea 2 Raw or Turbo BF16 checkpoint.")
        }
    }

    func target(_ stem: String) throws -> String {
        var name = stem
        for p in ["base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.",
                  "lora_unet_", "lora_transformer_", "diffusion_model_"] where name.hasPrefix(p) {
            name.removeFirst(p.count)
        }
        guard let key = aliases[name] else {
            throw ConversionError("Incompatible Krea 2 LoRA layer: " + String(stem.prefix(96)))
        }
        return key
    }
}
