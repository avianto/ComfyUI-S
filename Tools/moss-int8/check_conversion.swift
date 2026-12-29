// Build against ModelConversion after a Release build. Arguments are the
// SFT BF16 transformer, 8-step DMD, 12-step Turbo v9 and a scratch folder.
import Foundation
import ModelConversion

@main
struct CheckMoss {
    static func main() async throws {
        let args = CommandLine.arguments
        guard args.count == 5 || args.count == 6 else {
            print("Usage: check_moss source.safetensors dmd.safetensors turbo.safetensors scratch [reconstructed.safetensors]")
            exit(2)
        }
        let source = URL(fileURLWithPath: args[1])
        let dmd = URL(fileURLWithPath: args[2])
        let turbo = URL(fileURLWithPath: args[3])
        let dir = URL(fileURLWithPath: args[4]).appendingPathComponent(UUID().uuidString)
        let fm = FileManager.default
        try fm.createDirectory(at: dir, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: dir) }
        let detected = try CheckpointConversion.detect(source)
        precondition(detected == .moss)
        func plan(_ file: URL?, _ format: CheckpointConversion.Format, _ strength: Float = 1) throws -> CheckpointConversion {
            try CheckpointConversion(source: source, lora: file, strength: strength, format: format)
        }
        let dense = try plan(dmd, .bf16)
        let merged = try plan(dmd, .full)
        let fused = try plan(turbo, .full)
        let plain = try plan(nil, .full)
        precondition(dense.mergedCount == 252 && dense.quantizedCount == 0)
        precondition(!merged.mossRequantizationRisk && !dense.mossRequantizationRisk)
        if args.count == 6 {
            let restored = URL(fileURLWithPath: args[5])
            let risky = try CheckpointConversion(source: restored, lora: dmd, strength: 1, format: .full)
            let bf16 = try CheckpointConversion(source: restored, lora: dmd, strength: 1, format: .bf16)
            let unchanged = try CheckpointConversion(source: restored, lora: nil, strength: 1, format: .full)
            precondition(risky.mossRequantizationRisk && !bf16.mossRequantizationRisk && !unchanged.mossRequantizationRisk)
            print("PASS MOSS restored INT8 grid detection for INT8 LoRA merge only")
        }
        precondition(merged.mergedCount == 252 && merged.quantizedCount == 168)
        precondition(fused.mergedCount == 184 && fused.quantizedCount == 168)
        precondition(plain.mergedCount == 0 && plain.quantizedCount == 168)
        precondition(merged.outputBytes < dense.outputBytes && merged.suggestedName.hasSuffix("_int8_convrot_mse.safetensors"))
        precondition((try? plan(dmd, .hq)) == nil && (try? plan(nil, .bf16)) == nil)
        precondition((try? plan(dmd, .full, .nan)) == nil && (try? plan(dmd, .full, 0)) == nil)
        precondition((try? merged.validateDestination(source)) == nil)

        let sample = dir.appendingPathComponent("adapter.safetensors")
        func writePairs(_ pairs: [(String, Int)]) throws {
            var entries = [String: Any](), bytes = 0
            for (name, rows) in pairs {
                for (suffix, shape) in [(".lora_A.weight", [1, 3072]), (".lora_B.weight", [rows, 1])] {
                    let end = bytes + 4 * shape.reduce(1, *)
                    entries[name + suffix] = ["dtype": "F32", "shape": shape, "data_offsets": [bytes, end]] as [String: Any]
                    bytes = end
                }
            }
            var json = try JSONSerialization.data(withJSONObject: entries)
            while json.count % 8 != 0 { json.append(32) }
            var n = UInt64(json.count).littleEndian
            var data = withUnsafeBytes(of: &n) { Data($0) } + json
            data += [Float](repeating: 1, count: bytes / 4).withUnsafeBytes { Data($0) }
            try data.write(to: sample)
        }
        let k = ("diffusion_model.layers.0.proj.k", 3072)
        try writePairs([k, ("lora_unet_layers_0_proj_v", 3072)])
        let partial = try plan(sample, .bf16, -0.5)
        precondition(partial.mergedCount == 2)
        for bad in [("layers.0.proj.qkv", 9216), ("layers.0.proj.k", 3072),
                    ("layers.0.proj.q", 1024), ("layers.42.proj.o", 3072)] {
            try writePairs([k, bad])
            precondition((try? plan(sample, .full)) == nil)
        }
        try fm.removeItem(at: sample)
        let output = dir.appendingPathComponent("test.safetensors")
        let task = Task.detached {
            try merged.run(to: output) { _ in withUnsafeCurrentTask { $0?.cancel() } }
        }
        do { try await task.value; fatalError("Cancellation ignored") } catch is CancellationError {}
        let files = try fm.contentsOfDirectory(atPath: dir.path)
        precondition(files.isEmpty)
        print("PASS MOSS recognition, mixed and fused QKV, incompatible targets, overwrite and cancellation")
    }
}
