// Build as described in README.md. Supply a BF16 Krea 2 model and one compatible adapter.
import Foundation
import ModelConversion

@main
struct CheckKrea {
    static func main() async throws {
        let args = CommandLine.arguments
        guard args.count == 4 else {
            print("Usage: check_krea model.safetensors adapter.safetensors scratch_directory")
            exit(2)
        }
        let source = URL(fileURLWithPath: args[1])
        let lora = URL(fileURLWithPath: args[2])
        let dir = URL(fileURLWithPath: args[3]).appendingPathComponent(UUID().uuidString)
        let fm = FileManager.default
        try fm.createDirectory(at: dir, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: dir) }
        let output = dir.appendingPathComponent("test.safetensors")
        let detected = try CheckpointConversion.detect(source)
        precondition(detected == .krea)

        func plan(_ adapter: URL?, _ format: CheckpointConversion.Format, strength: Float = 0.75) throws -> CheckpointConversion {
            try CheckpointConversion(source: source, lora: adapter, strength: strength, format: format)
        }
        let full = try plan(nil, .full)
        let merge = try plan(lora, .full)
        let dense = try plan(lora, .bf16)
        precondition(full.family == .krea && full.quantizedCount == 224 && full.mergedCount == 0)
        precondition(full.suggestedName.hasSuffix("_int8_convrot_mse.safetensors"))
        precondition(merge.quantizedCount == 224 && merge.mergedCount > 0)
        precondition(dense.mergedCount == merge.mergedCount && dense.quantizedCount == 0)
        precondition(merge.outputBytes < dense.outputBytes)
        precondition((try? plan(nil, .hq)) == nil && (try? plan(nil, .bf16)) == nil)
        precondition((try? plan(source, .full)) == nil && (try? plan(lora, .full, strength: .nan)) == nil)
        precondition((try? plan(lora, .full, strength: 0)) == nil)
        precondition((try? full.validateDestination(source)) == nil)

        // Small synthetic LoRAs exercise the three naming conventions, alpha, and strict matching.
        let small = dir.appendingPathComponent("test-lora.safetensors")
        func adapter(_ entries: [(String,[Int])]) throws {
            var h = [String:Any](), offset = 0
            for (name,shape) in entries {
                let end = offset + 4 * shape.reduce(1, *)
                h[name] = ["shape":shape, "dtype":"F32", "data_offsets":[offset,end]] as [String:Any]
                offset = end
            }
            var json = try JSONSerialization.data(withJSONObject: h)
            while json.count % 8 != 0 { json.append(32) }
            var n = UInt64(json.count).littleEndian
            var data = withUnsafeBytes(of: &n) { Data($0) } + json
            data += [Float](repeating: 1, count: offset/4).withUnsafeBytes { Data($0) }
            try data.write(to: small)
        }
        let pairs = [("base_model.model.transformer.transformer_blocks.0.attn.to_q.lora_A.default.weight",[1,6144]),
                     ("base_model.model.transformer.transformer_blocks.0.attn.to_q.lora_B.default.weight",[6144,1]),
                     ("lora_unet_blocks_1_mlp_up.lora_down.weight",[1,6144]),
                     ("lora_unet_blocks_1_mlp_up.lora_up.weight",[16384,1]),
                     ("lora_unet_blocks_1_mlp_up.alpha",[]),
                     ("diffusion_model.txtfusion.projector.lora_A.weight",[1,12]),
                     ("diffusion_model.txtfusion.projector.lora_B.weight",[1,1])]
        try adapter(pairs)
        let valid = try plan(small, .full)
        precondition(valid.mergedCount == 3)
        for extra in ["orphan.lora_B.weight","blocks.1.attn.wq.dora_scale","unrecognized"] {
            try adapter(pairs + [(extra,[1])])
            precondition((try? plan(small, .full)) == nil)
        }
        try adapter([("blocks.0.attn.wq.lokr_w1",[4,4]),("blocks.0.attn.wq.lokr_w2",[1536,2])])
        precondition((try? plan(small, .full)) == nil)
        try fm.removeItem(at: small)
        let task = Task.detached {
            try full.run(to: output) { _ in withUnsafeCurrentTask { $0?.cancel() } }
        }
        do { try await task.value; fatalError("Cancellation ignored") } catch is CancellationError {}
        let files = try fm.contentsOfDirectory(atPath: dir.path)
        precondition(files.isEmpty)
        print("PASS Krea 2 detection, formats, adapter matching, invalid inputs, overwrite and cancellation")
    }
}
