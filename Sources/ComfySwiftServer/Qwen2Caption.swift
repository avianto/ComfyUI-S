import Foundation
import CoreImage
import MLX
import MLXLMCommon
import MLXVLM
import SDXLEngine

/// Qwen2-VL uses the same byte-level BPE as the other Qwen generators.
/// The processor only needs this adapter for its tokenizer interface. We
/// build ChatML synchronously on the queue thread and never run remote code.
private struct CaptionTokenizer: MLXLMCommon.Tokenizer, @unchecked Sendable {
    let bpe: QwenTokenizer
    let bosToken: String? = nil
    let eosToken: String? = "<|im_end|>"
    let unknownToken: String? = nil
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { bpe.encode(text).map(Int.init) }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { bpe.decode(tokenIds.map(Int32.init)) }
    func convertTokenToId(_ token: String) -> Int? { bpe.token(token).map(Int.init) }
    func convertIdToToken(_ id: Int) -> String? { Int32(exactly: id).map { bpe.decode([$0]) } }
    func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
                           additionalContext: [String: any Sendable]?) throws -> [Int] {
        throw TokenizerError.missingChatTemplate
    }
}

final class Qwen2Caption {
    private let model: Qwen2VL
    private let processor: Qwen2VLProcessor
    private let tokenizer: QwenTokenizer
    private let context: Int
    private let imageToken: Int32
    private let stops: Set<Int32>

    init(_ dir: URL) throws {
        let config = try JSONDecoder().decode(Qwen2VLConfiguration.self, from: Data(contentsOf: dir.appending(path: "config.json")))
        try config.validateModelConfiguration()
        let vision = config.visionConfiguration
        let text = config.textConfiguration
        guard vision.spatialMergeSize == 2, vision.patchSize == 14, vision.temporalPatchSize == 2,
              vision.hiddenSize == text.hiddenSize, vision.numHeads > 0, vision.embedDimensions % vision.numHeads == 0,
              text.attentionHeads > 0, text.kvHeads > 0, text.hiddenSize % text.attentionHeads == 0,
              text.attentionHeads % text.kvHeads == 0, text.hiddenLayers > 0, text.hiddenLayers <= 96 else {
            throw NodeError("Unsupported Qwen2-VL configuration.")
        }
        // HF's fast processor uses shortest_edge / longest_edge under size.
        // MLX-Swift-LM expects min_pixels / max_pixels there or at the top level.
        guard var raw = parseJSON(try Data(contentsOf: dir.appending(path: "preprocessor_config.json"))) as? JSON else {
            throw NodeError("Missing Qwen2-VL image settings.")
        }
        if let size = raw.removeValue(forKey: "size") as? JSON {
            for (key, alias) in [("min_pixels", "shortest_edge"), ("max_pixels", "longest_edge")] where raw[key] == nil {
                raw[key] = size[key] ?? size[alias]
            }
        }
        let settings = try JSONDecoder().decode(Qwen2VLProcessorConfiguration.self, from: JSONSerialization.data(withJSONObject: raw))
        guard settings.imageMean.count == 3, settings.imageStd.count == 3, settings.imageStd.allSatisfy({ $0 > 0 }),
              settings.mergeSize == vision.spatialMergeSize, settings.patchSize == vision.patchSize,
              settings.temporalPatchSize == vision.temporalPatchSize, settings.minPixels > 0,
              settings.minPixels <= min(settings.maxPixels, 1280 * 28 * 28) else {
            throw NodeError("Incompatible Qwen2-VL image settings.")
        }
        let bpe = try QwenTokenizer(tokenizerJSON: dir.appending(path: "tokenizer.json"))
        guard let end = bpe.token("<|im_end|>"), let pad = bpe.token("<|image_pad|>"),
              Int(pad) == config.baseConfiguration.imageTokenId, bpe.token("<|vision_start|>") != nil else {
            throw NodeError("The tokenizer does not match Qwen2-VL.")
        }
        imageToken = pad
        tokenizer = bpe
        stops = Set([end, bpe.token("<|endoftext|>")].compactMap { $0 })
        context = text.maxpPositionEmbeddings
        processor = Qwen2VLProcessor(settings, tokenizer: CaptionTokenizer(bpe: bpe))
        model = Qwen2VL(config)
        try MLXLMCommon.loadWeights(modelDirectory: dir, model: model)
    }

    func generate(_ prompt: String, system: String, template: Bool, images: [MLXArray], maxTokens: Int,
                  sampling s: TextSampling, progress: (Int, Int) -> Bool) throws -> String {
        guard ![prompt, system].contains(where: { $0.contains("<|image_pad|>") || $0.contains("<|video_pad|>") || $0.contains("<|vision_start|>") }) else {
            throw NodeError("Connect images directly. Qwen2-VL inserts its own image placeholders.")
        }
        var chat = ""
        if template {
            let instruction = system.isEmpty ? "You are a helpful assistant." : system
            chat = "<|im_start|>system\n\(instruction)<|im_end|>\n"
        }
        chat += "<|im_start|>user\n"
        // Expand image tokens directly. Retokenizing thousands of repeated
        // placeholders makes the special-token scan quadratic.
        var ids = tokenizer.encode(chat)
        let start = tokenizer.encode("<|vision_start|>")
        let end = tokenizer.encode("<|vision_end|>")
        var frames: [THW] = []
        var pixels: [MLXArray] = []
        for image in images {
            // MLX-Swift-LM's array bridge reads the raw storage as RGBA8.
            // Our generator receives HWC RGB floats, including for dark images.
            let rgb = (image * 255 + 0.5).asType(.uint8)
            let rgba = padded(rgb, widths: [0, 0, [0, 1]], value: MLXArray(UInt8(255)))
            let ci = CIImage(bitmapData: rgba.asData().data, bytesPerRow: image.dim(1) * 4,
                             size: CGSize(width: image.dim(1), height: image.dim(0)),
                             format: .RGBA8, colorSpace: CGColorSpace(name: CGColorSpace.sRGB))
            let (patches, frame) = try processor.preprocess(images: [ci], processing: nil)
            pixels.append(patches)
            frames.append(frame)
            ids += start
            ids.append(contentsOf: repeatElement(imageToken, count: frame.product / 4))
            ids += end
            guard ids.count < context else { throw NodeError("Too many images for Qwen2-VL.") }
        }
        ids += tokenizer.encode(prompt + "<|im_end|>\n<|im_start|>assistant\n")
        guard ids.count < context, ids.allSatisfy({ $0 >= 0 && Int($0) < model.vocabularySize }) else {
            throw NodeError("Qwen2-VL prompt is too long or contains invalid tokens.")
        }
        let image = pixels.isEmpty ? nil : LMInput.ProcessedImage(pixels: concatenated(pixels), frames: frames)
        let input = LMInput(text: .init(tokens: MLXArray(ids)), image: image)
        let limit = min(maxTokens, context - ids.count)
        let params = GenerateParameters(maxTokens: limit, temperature: s.doSample ? s.temperature : 0,
                                        topP: s.topP, topK: s.topK, minP: s.minP,
                                        repetitionPenalty: s.doSample ? s.repetitionPenalty : nil,
                                        presencePenalty: s.doSample ? s.presencePenalty : nil, seed: s.seed)
        var iterator = try TokenIterator(input: input, model: model, parameters: params)
        var result: [Int32] = []
        while let token = iterator.next() {
            if stops.contains(Int32(token)) { break }
            result.append(Int32(token))
            if !progress(result.count, limit) { throw SDXLError.interrupted }
        }
        return tokenizer.decode(result)
    }
}
