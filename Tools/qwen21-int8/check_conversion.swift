// Compile like Tools/moss-int8/check_conversion.swift. Supply the official
// BF16 transformer, Turbo r128, and a scratch folder on a local disk.
import Foundation
import ModelConversion

@main
struct CheckQwen {
    static func main() throws {
        let args = CommandLine.arguments
        guard args.count == 4 else {
            print("Usage: check_qwen bf16.safetensors turbo.safetensors scratch")
            exit(2)
        }
        let base = URL(fileURLWithPath: args[1])
        let patch = URL(fileURLWithPath: args[2])
        let dir = URL(fileURLWithPath: args[3])
        let family = try CheckpointConversion.detect(base)
        precondition(family == .qwen21)
        func plan(_ file: URL?, _ format: CheckpointConversion.Format, _ strength: Float = 1) throws -> CheckpointConversion {
            try CheckpointConversion(source: base, lora: file, strength: strength, format: format)
        }
        let dense = try plan(patch, .bf16)
        let quant = try plan(patch, .full)
        let plain = try plan(nil, .full)
        precondition(dense.mergedCount == 224 && dense.quantizedCount == 0)
        precondition(quant.mergedCount == 224 && quant.quantizedCount == 192)
        precondition(dense.includesQwenTurbo && quant.includesQwenTurbo)
        precondition(!plain.includesQwenTurbo && plain.mergedCount == 0 && plain.quantizedCount == 192)
        precondition(quant.suggestedName.contains("turbo_r128") && quant.outputBytes < dense.outputBytes)
        precondition((try? plan(patch, .hq)) == nil && (try? plan(nil, .bf16)) == nil)
        precondition((try? plan(patch, .bf16, 0)) == nil && (try? plan(patch, .full, .nan)) == nil)
        precondition((try? plan(base, .full)) == nil)
        for (name, conversion) in [("merged-bf16", dense), ("merged-int8", quant)] {
            let url = dir.appendingPathComponent(name + ".safetensors")
            try conversion.run(to: url) { _ in }
            precondition((try? CheckpointConversion(source: url, lora: patch, strength: 1, format: .full)) == nil)
            precondition((try? conversion.validateDestination(url)) == nil)
            print("PASS", name, conversion.mergedCount, conversion.outputBytes)
        }
    }
}
