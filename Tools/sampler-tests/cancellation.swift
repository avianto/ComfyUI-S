import Foundation
import MLX
import SDXLEngine

final class Flag: @unchecked Sendable {
    var count = 0
    var stop = false
    func poll() -> Bool { count += 1; return stop }
}
let flag = Flag()
final class TestModel: FlowImageModel {
    let family = "test", displayName = "Test"
    let transformerURL = URL(fileURLWithPath: "/")
    let textEncoderURL: URL? = nil, vaeURL: URL? = nil
    var policy: MemoryPolicy = .balanced
    let latentChannels = 4, latentFactor = 8, defaultScheduler = "simple"
    static let schedulers = ["simple"]
    var calls = 0
    func encodeText(_ text: String) throws -> MLXArray { fatalError() }
    func releaseTextEncoder() {}
    func sigmas(_ scheduler: String, steps: Int, shift: Double?) throws -> [Float] { [1, 0.5, 0] }
    func percentToSigma(_ percent: Double, shift: Double?) -> Float { Float(1 - percent) }
    func decode(_ latent: MLXArray) throws -> SDXLImages { fatalError() }
    func setLoRAs(_ specs: [LoRASpec]) throws -> (applied: Int, unmatched: Int) { (0,0) }
    func velocity(_ x: MLXArray, sigma: Float, context: MLXArray, skipLayers: Set<Int>) -> MLXArray {
        calls += 1
        flag.stop = true
        return x
    }
}
let model = TestModel()
var steps = 0, previews = 0
func sample() throws {
    var options = SampleOptions()
    options.steps = 2
    options.cfg = 3
    options.sampler = "euler"
    options.scheduler = "simple"
    let ctx = MLXArray.zeros([1, 1, 1])
    let output = try FlowSampler.sample(model, positive: ctx, negative: ctx, width: 128, height: 128, batch: 1, options: options,
                                        progress: { _,_ in steps += 1; return true }, preview: { _ in previews += 1 })
    eval(output)
}
let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".safetensors")
defer { try? FileManager.default.removeItem(at: url) }
try save(arrays: Dictionary(uniqueKeysWithValues: (1...24).map{ ("layer.\($0)", MLXArray.ones([2, 2])) }), url: url)
do {
    _ = try RunCancellation.$probe.withValue({ flag.count += 1; return flag.count > 6 }) { try loadStoredWeights(url) }
    fatalError("Missed cancellation in load")
} catch SDXLError.interrupted { print("PASS cancelled during loading",flag.count) }
let loaded = try loadStoredWeights(url)
precondition(loaded.count == 24)
do {
    try RunCancellation.$probe.withValue({ flag.poll() }) { try sample() }
    fatalError("Missed cancellation in sampling")
} catch SDXLError.interrupted { print("PASS cancelled inside sampling",model.calls,steps,previews) }
precondition(model.calls == 1 && steps == 0 && previews == 0)
try sample()
precondition(steps == 2 && previews == 2 && model.calls == 5)
print("PASS subsequent sampling",steps,previews)
