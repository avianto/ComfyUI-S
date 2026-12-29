// Qwen Image 2.1 runtime adapters. Run with check_runtime.zsh after a Release build.
import Foundation
import MLX
import MLXRandom
import SDXLEngine

let args = CommandLine.arguments
let work = URL(fileURLWithPath: args[1])
let model = try Qwen21Model(transformer: URL(fileURLWithPath: args[2]), textEncoder: nil, vae: nil, tokenizerDir: work)
let turbo = LoRASpec(path: args[3], strength: 1)
MLXRandom.seed(46)
let x = MLXRandom.normal([1, 64, 8, 8])
let context = MLXRandom.normal([1, 37, 4096]).asType(.bfloat16)
let reference = MLXRandom.normal([1, 64, 4, 4])
model.referenceSlots = [4]

func prediction(edit: Bool = false) -> [Float] {
    let v = model.velocity(x, sigma: 0.6, context: context, references: edit ? [reference] : [], skipLayers: [])
    let values = v.asType(.float32).asArray(Float.self)
    precondition(values.allSatisfy(\.isFinite))
    return values
}

func install(_ specs: [LoRASpec], count: Int) throws {
    let result = try model.setLoRAs(specs)
    precondition(result == (count, 0), "Unexpected adapter count \(result)")
}

let base = prediction(), edit = prediction(edit: true)
try install([turbo], count: 202)
let full = prediction(), fullEdit = prediction(edit: true)
precondition(full != base && fullEdit != edit)
try install([LoRASpec(path: turbo.path, strength: 0)], count: 202)
precondition(prediction() == base && prediction(edit: true) == edit)

// A separate gate adapter must not overwrite (or be overwritten by) a fused gate/up.
let gate = work.appending(path: "gate.safetensors")
let layer = "diffusion_model.transformer_blocks.8.img_mlp.gate_layer"
try save(arrays: [layer + ".lora_A.weight": MLXRandom.normal([4, 4096]) * 0.02,
                  layer + ".lora_B.weight": MLXRandom.normal([12288, 4]) * 0.02], url: gate)
let separate = LoRASpec(path: gate.path, strength: 1)
try install([turbo, separate], count: 203)
let stacked = prediction()
precondition(stacked != full)
try install([separate, turbo], count: 203)
precondition(prediction() == stacked)

// Use a larger synthetic correction so even a short sequence detects a missing norm update.
let key = "diffusion_model.transformer_blocks.8.attn.norm_k.diff"
let url = work.appending(path: "norm.safetensors")
try save(arrays: [key: MLXArray.ones([128])], url: url)
let norm = LoRASpec(path: url.path, strength: 1)
try install([norm], count: 1)
let corrected = prediction()
precondition(corrected != base)
let half = LoRASpec(path: url.path, strength: 0.5)
try install([half, half], count: 1)
precondition(prediction() == corrected)
let invalid = work.appending(path: "invalid.safetensors")
try save(arrays: [key: MLXArray.ones([127])], url: invalid)
do {
    _ = try model.setLoRAs([LoRASpec(path: invalid.path, strength: 1)])
    fatalError("Accepted a malformed norm correction")
} catch SDXLError.unsupported { }
precondition(prediction() == corrected)

let fade = StrengthSchedule(mode: "blend out", curve: "linear", minimum: 0, maximum: 1)
try install([LoRASpec(path: url.path, strength: 1, schedule: fade)], count: 1)
precondition(prediction() == corrected)
var options = SampleOptions()
options.sampler = "euler"
options.cfg = 1
options.steps = 2
let sample = try FlowSampler.sample(model, positive: context, negative: nil, width: 128, height: 128,
                                    batch: 1, options: options, progress: { _, _ in true })
eval(sample)
precondition(prediction() == base)
try install([turbo], count: 202)
precondition(prediction() == full && prediction(edit: true) == fullEdit)
try install([], count: 0)
precondition(prediction() == base && prediction(edit: true) == edit)
print("PASS: Turbo r256, T2I, edit, zero strength, stacked corrections, invalid shape, schedule and reset")
