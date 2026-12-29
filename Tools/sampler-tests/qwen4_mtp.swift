// Run via qwen4_mtp.sh with a local Qwen 4 oQ4e package.
import Foundation
import MLX
import SDXLEngine

Memory.cacheLimit = 1 << 30
let model = try Qwen35LM.load(directory: URL(fileURLWithPath: CommandLine.arguments[1]))
let prompt = "Write a detailed cinematic video prompt about a red fox trotting through a snowy pine forest at sunrise. Use 150 words. Focus on the light, motion and camera position. Respond with the prompt only."

func generate(_ limit: Int, cancelAt: Int? = nil, sampling: Bool = true, images: [MLXArray] = []) throws -> String {
    var settings = TextSampling()
    settings.seed = 12842
    settings.doSample = sampling
    var emitted = 0
    let text = try model.generate(prompt: images.isEmpty ? prompt : "Describe the image in detail.",
                                  systemPrompt: "", thinking: false, maxTokens: limit, sampling: settings,
                                  useTemplate: true, images: images) { count, maximum in
        emitted += 1
        precondition(count == emitted && maximum == limit && count <= limit)
        return count != cancelAt
    }
    precondition(cancelAt == nil && emitted > 0)
    return text
}

let expected = try generate(65)
for limit in [1, 2, 3, 32] {
    let prefix = try generate(limit)
    precondition(expected.hasPrefix(prefix))
}
for limit in [65, 2048] {
    do {
        _ = try generate(limit, cancelAt: 4)
        fatalError("Cancellation ignored")
    } catch SDXLError.interrupted {}
}
let repeatText = try generate(65)
precondition(repeatText == expected)
print(expected)
print(try generate(32, sampling: false))
let image = try SDXLImages.load(url: URL(fileURLWithPath: "Resources/sdmlx-templates/input/cup.png")).images.pixels[0]
print(try generate(48, images: [image.asType(.float32) / 255]))
