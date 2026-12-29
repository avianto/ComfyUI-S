// MiniMax H3 Image node as in ComfyUI 0.46 (comfy_extras/nodes_minimax_h3.py): prompt -> conditioning + empty latent.
// Loading (UNETLoader / CLIPLoader type minimax / VAELoader), KSampler (6 steps, cfg 1, euler, simple) and VAEDecode are the
// shared core nodes. Editing with reference pictures is not ported yet.

import Foundation
import MLX
import SDXLEngine

func miniMaxH3Nodes(env: Environment, add: AddNode) {
    add("MiniMaxH3ImageConditioning", ["clip", "prompt", "width", "height"], false) { inputs, _ in
        guard let te = flowClipInput(inputs, "clip"), te.family == "minimax_h3" else {
            throw NodeError("Connect the MiniMax H3 Image text encoder to clip (CLIP Loader type minimax).")
        }
        guard !inputs.keys.contains(where: { $0.hasPrefix("images.") }) else {
            throw NodeError("MiniMax H3 Image editing with reference images is unsupported. Disconnect the reference images.")
        }
        // the model is made for about 2048 × 2048 pixels
        func side(_ name: String) throws -> Int {
            let v = asInt(inputs[name]) ?? 0
            if v == 0 { return 2048 }
            guard v >= 32, v % 32 == 0 else { throw NodeError("MiniMax H3 Image requires width and height divisible by 32 (\(v)).") }
            return v
        }
        let width = try side("width"), height = try side("height")
        let positive = try flowEncode(te, stringInput(inputs, "prompt") ?? "")
        return NodeResult(outputs: [positive, .flowLatent(MLXArray.zeros([1, 24, height / 16, width / 16], dtype: .float32), family: te.family)])
    }
}
