// Run from the repository root after make-app.sh. See README.md.
import Foundation
import ModelConversion

@main
struct CheckConversion {
    static func main() async throws {
        let args = CommandLine.arguments
        guard args.count == 4 else {
            print("Usage: check_conversion checkpoint.safetensors adapter.safetensors scratch_directory")
            exit(2)
        }
        let source = URL(fileURLWithPath:args[1])
        let lora = URL(fileURLWithPath:args[2])
        let work = URL(fileURLWithPath:args[3]).appendingPathComponent(UUID().uuidString)
        let fm = FileManager.default
        try fm.createDirectory(at:work,withIntermediateDirectories:false)
        defer { try? fm.removeItem(at:work) }
        let output = work.appendingPathComponent("test.safetensors")
        let full = try LTXConversion(source:source,lora:nil,strength:1,format:.full)
        let hq = try LTXConversion(source:source,lora:lora,strength:1,format:.hq)
        let merged = try LTXConversion(source:source,lora:lora,strength:0.75,format:.bf16)
        precondition(full.quantizedCount == 1344 && full.mergedCount == 0)
        precondition(hq.quantizedCount == 1232 && hq.mergedCount > 0)
        precondition(merged.quantizedCount == 0 && merged.mergedCount == hq.mergedCount)
        precondition(full.outputBytes < hq.outputBytes && hq.outputBytes < merged.outputBytes)
        precondition((try? LTXConversion(source:source,lora:nil,strength:1,format:.bf16)) == nil)
        precondition((try? LTXConversion(source:source,lora:source,strength:1,format:.full)) == nil)
        precondition((try? LTXConversion(source:source,lora:lora,strength:.nan,format:.hq)) == nil)
        try Data("existing".utf8).write(to:output)
        precondition((try? full.validateDestination(output)) == nil)
        let saved = try Data(contentsOf: output)
        precondition(saved == Data("existing".utf8))
        try fm.removeItem(at:output)
        let task = Task.detached {
            try hq.run(to:output) { _ in withUnsafeCurrentTask { $0?.cancel() } }
        }
        do { try await task.value; fatalError("Cancellation ignored") } catch is CancellationError {}
        let remaining = try fm.contentsOfDirectory(atPath: work.path)
        precondition(remaining.isEmpty)
        print("PASS profiles, incompatible inputs, overwrite protection and cancellation cleanup")
    }
}
