// Pass a single LTX checkpoint and Gemma directories, BF16 reference first.
// Run with the same COMFYSWIFT_INT8_GPU setting as the app.
import Foundation
import MLX
import SDXLEngine

let args = CommandLine.arguments
precondition(args.count >= 4)
let checkpoint = URL(fileURLWithPath: args[1])
let fox="A red fox with thick winter fur trots through powdery snow in a quiet pine forest. The camera tracks it from the side in a medium shot, tiny snowflakes catch the warm sunlight. Realistic nature documentary. Soft crunching footsteps in snow, faint birdsong."
let lake="A single small yellow sailboat glides across a blue alpine lake, a white sail billows in the breeze. Sun glints on ripples in the foreground, distant snow-covered peaks. Steady wide shot, realistic photography, the sound of water gently lapping against the hull."
let prompts = [fox, lake,
    "Macro shot of a honeybee on a violet flower. Translucent wings shimmer against a green background. Wind rustles the leaves.",
    "A ceramic artist shapes a small bowl on a spinning wheel, daylight through the windows. The camera slowly approaches the wet ridges of the clay, revealing fingerprints. A quiet workshop with shelves of porcelain in the background. The low hum of the electric motor."]
typealias Pair = (MLXArray, MLXArray)
var refs = [Pair]()
func now() -> Double { ProcessInfo.processInfo.systemUptime }
func metric(_ a: MLXArray, _ b: MLXArray) -> Float {
    precondition(a.shape == b.shape)
    let x = a.asType(.float32), d = x - b.asType(.float32)
    let rel = sqrt((d*d).sum() / (x*x).sum()).item(Float.self)
    precondition(rel.isFinite)
    return rel
}
func run(_ dir: URL, baseline: Bool) throws {
    let name = dir.lastPathComponent
    let t0 = now()
    let te = try LTX2TextEncoder(gemmaDir: dir, connector: checkpoint)
    let warmup = try te.encode(fox)
    eval(warmup.0, warmup.1)
    print(name, "cold", now()-t0)
    fflush(stdout)
    for (i,p) in prompts.enumerated() {
        let start = now()
        let x = try te.encode(p)
        eval(x.0, x.1)
        let dt = now()-start
        if baseline { refs.append(x) }
        print(name, i, String(format: "warm %.4f video %.7f audio %.7f", dt, metric(refs[i].0, x.0), metric(refs[i].1, x.1)))
        fflush(stdout)
    }
}
for (index, path) in args.dropFirst(2).enumerated() {
    try run(URL(fileURLWithPath: path), baseline: index == 0)
    Memory.clearCache()
}
