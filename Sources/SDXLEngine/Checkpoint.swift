// Reads an original single-file SDXL checkpoint (.safetensors as used by ComfyUI's CheckpointLoaderSimple)
// and renames its tensors to the diffusers layout the SDMLX packages use. No conversion step, no Python.

import Foundation
import MLX

enum SDXLComponent: String, CaseIterable {
    case unet, clipL, clipG, vae
}

private let resnetSGMToDiffusers = [
    "in_layers.0": "norm1", "in_layers.2": "conv1", "emb_layers.1": "time_emb_proj",
    "out_layers.0": "norm2", "out_layers.3": "conv2", "skip_connection": "conv_shortcut",
]

/// Maps an SGM UNet key (without "model.diffusion_model.") to the diffusers key.
func diffusersUNetKey(_ sgm: String) -> String? {
    let p = sgm.split(separator: ".").map(String.init)
    func tail(_ from: Int) -> String { p.count > from ? p[from...].joined(separator: ".") : "" }
    func resnet(_ from: Int) -> String? {
        // resnet sub-keys have two-part names like in_layers.0
        guard p.count > from + 1 else { return nil }
        if let m = resnetSGMToDiffusers[p[from] + "." + p[from + 1]] { return m + (p.count > from + 2 ? "." + tail(from + 2) : "") }
        if let m = resnetSGMToDiffusers[p[from]] { return m + "." + tail(from + 1) }
        return nil
    }
    switch p.first {
    case "time_embed":
        guard p.count > 2 else { return nil }
        return (p[1] == "0" ? "time_embedding.linear_1." : "time_embedding.linear_2.") + tail(2)
    case "label_emb":
        guard p.count > 3 else { return nil }
        return (p[2] == "0" ? "add_embedding.linear_1." : "add_embedding.linear_2.") + tail(3)
    case "out":
        guard p.count > 2 else { return nil }
        return (p[1] == "0" ? "conv_norm_out." : "conv_out.") + tail(2)
    case "input_blocks":
        guard p.count > 3, let i = Int(p[1]), let j = Int(p[2]) else { return nil }
        if i == 0 { return "conv_in." + tail(3) }
        let d = (i - 1) / 3, l = (i - 1) % 3
        if l == 2 { return p[3] == "op" ? "down_blocks.\(d).downsamplers.0.conv." + tail(4) : nil }
        if j == 0 { return resnet(3).map { "down_blocks.\(d).resnets.\(l).\($0)" } }
        return "down_blocks.\(d).attentions.\(l)." + tail(3)
    case "middle_block":
        guard p.count > 2, let j = Int(p[1]) else { return nil }
        if j == 1 { return "mid_block.attentions.0." + tail(2) }
        return resnet(2).map { "mid_block.resnets.\(j == 0 ? 0 : 1).\($0)" }
    case "output_blocks":
        guard p.count > 3, let i = Int(p[1]), let j = Int(p[2]) else { return nil }
        let u = i / 3, l = i % 3
        if j == 0 { return resnet(3).map { "up_blocks.\(u).resnets.\(l).\($0)" } }
        if p[3] == "conv" { return "up_blocks.\(u).upsamplers.0.conv." + tail(4) }
        return "up_blocks.\(u).attentions.\(l)." + tail(3)
    default:
        return nil
    }
}

/// Maps an LDM VAE key (without "first_stage_model.") to the diffusers key.
func diffusersVAEKey(_ ldm: String) -> String? {
    var p = ldm.split(separator: ".").map(String.init)
    guard let side = p.first, side == "encoder" || side == "decoder" || side.hasSuffix("quant_conv") else { return nil }
    if side.hasSuffix("quant_conv") { return ldm }
    p.removeFirst()
    func tail(_ from: Int) -> String { p.count > from ? p[from...].joined(separator: ".") : "" }
    func block(_ s: String) -> String { s.replacingOccurrences(of: "nin_shortcut", with: "conv_shortcut") }
    let up = side == "decoder"
    switch p.first {
    case "conv_in", "conv_out": return "\(side).\(ldm.dropFirst(side.count + 1))"
    case "norm_out": return "\(side).conv_norm_out." + tail(1)
    case "down", "up":
        guard p.count > 3, let i = Int(p[1]) else { return nil }
        let idx = up ? 3 - i : i
        let kind = up ? "up_blocks" : "down_blocks"
        if p[2] == "block", let j = Int(p[3]) { return "\(side).\(kind).\(idx).resnets.\(j)." + block(tail(4)) }
        if p[2] == "downsample" || p[2] == "upsample" {
            return "\(side).\(kind).\(idx).\(up ? "upsamplers" : "downsamplers").0." + tail(3)
        }
        return nil
    case "mid":
        guard p.count > 2 else { return nil }
        switch p[1] {
        case "block_1": return "\(side).mid_block.resnets.0." + block(tail(2))
        case "block_2": return "\(side).mid_block.resnets.1." + block(tail(2))
        case "attn_1":
            let map = ["norm": "group_norm", "q": "to_q", "k": "to_k", "v": "to_v", "proj_out": "to_out.0"]
            guard let m = map[p[2]] else { return nil }
            return "\(side).mid_block.attentions.0.\(m)." + tail(3)
        default: return nil
        }
    default: return nil
    }
}

/// Splits and renames a single-file SDXL checkpoint into the four components (diffusers names).
/// Arrays stay lazy; only what is used gets read from disk.
func loadSDXLCheckpoint(_ url: URL, only: Set<SDXLComponent> = Set(SDXLComponent.allCases)) throws -> [SDXLComponent: [String: MLXArray]] {
    let arrays = try loadArrays(url: url)
    var out: [SDXLComponent: [String: MLXArray]] = [:]
    for c in only { out[c] = [:] }

    for (k, v) in arrays {
        if k.hasPrefix("model.diffusion_model."), only.contains(.unet) {
            if let d = diffusersUNetKey(String(k.dropFirst(22))) { out[.unet]![d] = v }
        } else if k.hasPrefix("conditioner.embedders.0.transformer."), only.contains(.clipL) {
            out[.clipL]![String(k.dropFirst(36))] = v
        } else if k.hasPrefix("conditioner.embedders.1.model."), only.contains(.clipG) {
            let s = String(k.dropFirst(30))
            let p = s.split(separator: ".").map(String.init)
            if s == "token_embedding.weight" { out[.clipG]!["text_model.embeddings.token_embedding.weight"] = v }
            else if s == "positional_embedding" { out[.clipG]!["text_model.embeddings.position_embedding.weight"] = v }
            else if s == "text_projection" { out[.clipG]!["text_projection.weight"] = v.transposed() }
            else if p.first == "ln_final" { out[.clipG]!["text_model.final_layer_norm." + p[1]] = v }
            else if p.count >= 5, p[0] == "transformer", p[1] == "resblocks", let n = Int(p[2]) {
                let base = "text_model.encoder.layers.\(n)."
                let rest = p[3...].joined(separator: ".")
                switch rest {
                case "attn.in_proj_weight", "attn.in_proj_bias":
                    let kind = rest.hasSuffix("weight") ? "weight" : "bias"
                    let parts = split(v, parts: 3, axis: 0)
                    for (name, part) in zip(["q_proj", "k_proj", "v_proj"], parts) { out[.clipG]![base + "self_attn.\(name).\(kind)"] = part }
                default:
                    let renamed = rest.replacingOccurrences(of: "attn.out_proj", with: "self_attn.out_proj")
                        .replacingOccurrences(of: "ln_1", with: "layer_norm1").replacingOccurrences(of: "ln_2", with: "layer_norm2")
                        .replacingOccurrences(of: "mlp.c_fc", with: "mlp.fc1").replacingOccurrences(of: "mlp.c_proj", with: "mlp.fc2")
                    out[.clipG]![base + renamed] = v
                }
            }
        } else if k.hasPrefix("first_stage_model."), only.contains(.vae) {
            if let d = diffusersVAEKey(String(k.dropFirst(18))) { out[.vae]![d] = v }
        }
    }
    return out
}

/// True if the file looks like an SDXL base checkpoint (UNet with SDXL's label embedding and two text encoders).
public func isSDXLCheckpoint(_ url: URL) -> Bool {
    guard let h = try? FileHandle(forReadingFrom: url) else { return false }
    defer { try? h.close() }
    guard let lenData = try? h.read(upToCount: 8), lenData.count == 8 else { return false }
    let len = lenData.withUnsafeBytes { $0.load(as: UInt64.self) }
    guard len < 50_000_000, let header = try? h.read(upToCount: Int(len)),
          let s = String(data: header, encoding: .utf8) else { return false }
    return s.contains("model.diffusion_model.label_emb.0.0.weight") && s.contains("conditioner.embedders.1.model.")
}

/// Compares a checkpoint against an SDMLX package of the same model (development check).
public func compareCheckpoint(_ ckpt: URL, package: URL) throws -> String {
    var report: [String] = []
    let comps = try loadSDXLCheckpoint(ckpt)
    let files: [SDXLComponent: String] = [.unet: "unet", .clipL: "clip_l", .clipG: "clip_g", .vae: "vae"]
    for c in SDXLComponent.allCases {
        let pkg = try loadArrays(url: package.appending(path: files[c]! + ".safetensors")).filter { !$0.key.hasSuffix("position_ids") }
        let mine = comps[c]!.filter { !$0.key.hasSuffix("position_ids") }
        let missing = Set(pkg.keys).subtracting(mine.keys), extra = Set(mine.keys).subtracting(pkg.keys)
        var maxDiff: Float = 0
        var maxKey = ""
        var shapeMismatch = 0
        for (k, v) in pkg {
            guard let m = mine[k] else { continue }
            let a = m.asType(.float32), b = v.asType(.float32)
            if a.size != b.size { shapeMismatch += 1; continue }
            let d = abs(a.reshaped(-1) - b.reshaped(-1)).max().item(Float.self)
            if d > maxDiff { maxDiff = d; maxKey = "\(k) (values up to \(abs(b).max().item(Float.self)))" }
        }
        report.append("\(c): package \(pkg.count), checkpoint \(mine.count), missing \(missing.count) \(missing.sorted().prefix(3)), extra \(extra.count) \(extra.sorted().prefix(3)), mismatched shapes \(shapeMismatch), maximum difference \(maxDiff) at \(maxKey)")
    }
    return report.joined(separator: "\n")
}
