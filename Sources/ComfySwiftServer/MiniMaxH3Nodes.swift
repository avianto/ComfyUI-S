// MiniMax H3 Image node as in ComfyUI 0.46 (comfy_extras/nodes_minimax_h3.py): prompt and reference pictures ->
// conditioning + empty latent. Loading (UNETLoader / CLIPLoader type minimax / VAELoader), KSampler (6 steps, cfg 1,
// euler, simple) and VAEDecode are the shared core nodes.

import Foundation
import MLX
import SDXLEngine

func miniMaxH3Nodes(env: Environment, add: AddNode) {
    add("MiniMaxH3ImageConditioning", ["clip", "prompt", "width", "height"], false) { inputs, _ in
        guard let te = flowClipInput(inputs, "clip"), te.family == "minimax_h3" else {
            throw NodeError("Connect the MiniMax H3 Image text encoder to clip (CLIP Loader type minimax).")
        }
        let prompt = stringInput(inputs, "prompt") ?? ""
        // images.image_N in numeric order: the first one is <Picture 1>, the picture to edit
        let pictures: [SDXLImages] = inputs.keys.filter { $0.hasPrefix("images.") }
            .sorted { (Int($0.split(separator: "_").last ?? "") ?? 0) < (Int($1.split(separator: "_").last ?? "") ?? 0) }
            .compactMap { key in
                guard case .images(let i)? = inputs[key] as? Value else { return nil }
                return SDXLImages(pixels: i.pixels[0 ..< 1])
            }
        // the model is made for about 2048 × 2048 pixels; 0 takes the first picture's size for the VAE
        let firstVAESize = pictures.first.map { miniMaxH3ShortEdge($0.width, $0.height, low: 1024, high: 2048) }
        func side(_ name: String, _ fromPicture: Int?) throws -> Int {
            let v = asInt(inputs[name]) ?? 0
            if v == 0 { return fromPicture ?? 2048 }
            guard v >= 32, v % 32 == 0 else { throw NodeError("MiniMax H3 Image requires width and height divisible by 32 (\(v)).") }
            return v
        }
        let width = try side("width", firstVAESize?.width), height = try side("height", firstVAESize?.height)
        let latent = Value.flowLatent(MLXArray.zeros([1, 24, height / 16, width / 16], dtype: .float32), family: te.family)
        guard !pictures.isEmpty else { return NodeResult(outputs: [try flowEncode(te, prompt), latent]) }

        let encode: ((String, [MLXArray]) throws -> (states: MLXArray, tags: [Int32]))?
        switch te {
        case let s as StandaloneTextEncoder: encode = s.minimaxPictures
        case let m as MiniMaxH3Model: encode = m.encodeText
        default: encode = nil
        }
        guard let encode else { throw NodeError("This MiniMax H3 text encoder cannot read pictures.") }
        // Qwen sees each picture at a 1024 short edge, the VAE within a 1024-2048 short edge (ComfyUI _image_refs)
        let t0 = Date()
        let vision = pictures.map { imageFloat(miniMaxH3Resized($0, miniMaxH3ShortEdge($0.width, $0.height, low: 1024, high: 1024)))[0] }
        let (states, tags) = try encode(prompt, vision)
        log(String(format: "  Text (minimax_h3): %d Tokens with %d picture(s), %.2f s", states.dim(1), pictures.count, Date().timeIntervalSince(t0)))
        // without a VAE the pictures only condition the text encoder
        var references: [MLXArray] = []
        if inputs["vae"] != nil {
            for picture in pictures {
                let sized = miniMaxH3Resized(picture, miniMaxH3ShortEdge(picture.width, picture.height, low: 1024, high: 2048))
                guard let (z, family) = try flowEncode(sized, vae: inputs["vae"]), family == "minimax_h3" else {
                    throw NodeError("Connect the MiniMax H3 Image VAE to vae.")
                }
                references.append(z)
            }
        }
        let info = FlowPromptInfo(prompt: prompt, encoder: te, minimaxTags: tags)
        return NodeResult(outputs: [.flowConditioning(states, family: te.family, refs: references, info: info), latent])
    }
}

/// ComfyUI _size_short_edge: aspect kept, short edge brought into [low, high], sides rounded to multiples of 32.
func miniMaxH3ShortEdge(_ width: Int, _ height: Int, low: Int, high: Int) -> (width: Int, height: Int) {
    let short = Double(min(width, height)), scale = min(max(short, Double(low)), Double(high)) / short
    func side(_ v: Int) -> Int { max(32, Int((Double(v) * scale / 32).rounded(.toNearestOrEven)) * 32) }
    return (side(width), side(height))
}

/// Lanczos like ComfyUI _resize_to; a picture already at the size stays untouched.
func miniMaxH3Resized(_ picture: SDXLImages, _ size: (width: Int, height: Int)) -> SDXLImages {
    if picture.width == size.width, picture.height == size.height { return picture }
    return imagesFrom(resizeImage(imageFloat(picture), width: size.width, height: size.height, method: "lanczos"))
}
