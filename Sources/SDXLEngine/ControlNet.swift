// SDXL ControlNets (diffusers files): plain ones (canny, depth, pose, tile, inpaint …) and xinsir's Union / Union ProMax.
// Same network as the first half of the UNet; its outputs are added to the UNet's skip connections.

import Foundation
import MLX
import MLXNN

/// Control image [B, H, W, 3] in 0…1 -> features at latent size
final class ControlConditioningEmbedding: Module {
    @ModuleInfo(key: "conv_in") var convIn: Conv2d
    @ModuleInfo var blocks: [Conv2d]
    @ModuleInfo(key: "conv_out") var convOut: Conv2d

    init(inputChannels: Int = 3, channels: [Int] = [16, 32, 96, 256], output: Int = 320) {
        _convIn.wrappedValue = LowMemConv2d(inputChannels: inputChannels, outputChannels: channels[0], kernelSize: 3, padding: 1)
        _blocks.wrappedValue = zip(channels, channels.dropFirst()).flatMap { a, b in
            [LowMemConv2d(inputChannels: a, outputChannels: a, kernelSize: 3, padding: 1),
             Conv2d(inputChannels: a, outputChannels: b, kernelSize: 3, stride: 2, padding: 1)]
        }
        _convOut.wrappedValue = Conv2d(inputChannels: channels.last!, outputChannels: output, kernelSize: 3, padding: 1)
    }

    func callAsFunction(_ image: MLXArray) -> MLXArray {
        var x = silu(convIn(image))
        for b in blocks { x = silu(b(x)) }
        return convOut(x)
    }
}

/// CLIP-style block that lets the Union model weigh the control image against the latent
final class UnionAttentionBlock: Module {
    final class MLP: Module {
        @ModuleInfo(key: "c_fc") var fc: Linear
        @ModuleInfo(key: "c_proj") var proj: Linear
        init(_ d: Int) { _fc.wrappedValue = Linear(d, d * 4); _proj.wrappedValue = Linear(d * 4, d) }
        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let y = fc(x)
            return proj(y * sigmoid(1.702 * y))
        }
    }
    let attn: MultiHeadAttention
    let mlp: MLP
    @ModuleInfo(key: "ln_1") var ln1: LayerNorm
    @ModuleInfo(key: "ln_2") var ln2: LayerNorm

    init(_ d: Int, heads: Int) {
        attn = MultiHeadAttention(dimensions: d, numHeads: heads, bias: true)
        mlp = MLP(d)
        _ln1.wrappedValue = LayerNorm(dimensions: d)
        _ln2.wrappedValue = LayerNorm(dimensions: d)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = ln1(x)
        let h = x + attn(y, keys: y, values: y)
        return h + mlp(ln2(h))
    }
}

final class ControlNetModel: Module {
    /// Number of control types of a Union model, 0 for a plain ControlNet
    let unionTypes: Int

    @ModuleInfo(key: "conv_in") var convIn: Conv2d
    let timesteps: SinusoidalPositionalEncoding
    let sinus256: SinusoidalPositionalEncoding
    @ModuleInfo(key: "time_embedding") var timeEmbedding: TimestepEmbedding
    @ModuleInfo(key: "add_embedding") var addEmbedding: TimestepEmbedding
    @ModuleInfo(key: "controlnet_cond_embedding") var condEmbedding: ControlConditioningEmbedding
    @ModuleInfo(key: "down_blocks") var downBlocks: [UNetBlock2D]
    @ModuleInfo(key: "mid_blocks") var midBlocks: (ResnetBlock2D, Transformer2D, ResnetBlock2D)
    /// 1×1 convolutions, stored as linear layers
    @ModuleInfo(key: "controlnet_down_blocks") var zeroDown: [Linear]
    @ModuleInfo(key: "controlnet_mid_block") var zeroMid: Linear

    // Union only
    @ModuleInfo(key: "control_add_embedding") var controlAddEmbedding: TimestepEmbedding?
    @ParameterInfo(key: "task_embedding") var taskEmbedding: MLXArray?
    @ModuleInfo(key: "transformer_layes") var unionLayers: [UnionAttentionBlock]  // [sic] name in the files
    @ModuleInfo(key: "spatial_ch_projs") var spatialProjection: Linear?

    init(unionTypes: Int, conditionChannels: Int) {
        self.unionTypes = unionTypes
        func sinus(_ d: Int) -> SinusoidalPositionalEncoding {
            SinusoidalPositionalEncoding(dimensions: d, minFrequency: exp(-log(10_000) + 2 * log(10_000) / Float(d)),
                                         maxFrequency: 1, scale: 1, cosineFirst: true, fullTurns: false)
        }
        timesteps = sinus(320)
        sinus256 = sinus(256)
        _convIn.wrappedValue = Conv2d(inputChannels: 4, outputChannels: 320, kernelSize: 3, padding: 1)
        _timeEmbedding.wrappedValue = TimestepEmbedding(inputChannels: 320, timeEmbedDimensions: 1280)
        _addEmbedding.wrappedValue = TimestepEmbedding(inputChannels: 2816, timeEmbedDimensions: 1280)
        _condEmbedding.wrappedValue = ControlConditioningEmbedding(inputChannels: conditionChannels)
        let channels = [320, 640, 1280], layers = [1, 2, 10], heads = [5, 10, 20]
        _downBlocks.wrappedValue = (0 ..< 3).map { i in
            UNetBlock2D(inputChannels: i == 0 ? 320 : channels[i - 1], outputChannels: channels[i], timeEmbedChannels: 1280, numLayers: 2,
                        transformerLayersPerBlock: layers[i], numHeads: heads[i], crossAttentionDimension: 2048,
                        addDownSample: i < 2, addUpSample: false, addCrossAttention: i > 0)
        }
        _midBlocks.wrappedValue = (
            ResnetBlock2D(inputChannels: 1280, outputChannels: 1280, timeEmbedChannels: 1280),
            Transformer2D(inputChannels: 1280, modelDimensions: 1280, encoderDimensions: 2048, numHeads: 20, numLayers: 10),
            ResnetBlock2D(inputChannels: 1280, outputChannels: 1280, timeEmbedChannels: 1280))
        _zeroDown.wrappedValue = [320, 320, 320, 320, 640, 640, 640, 1280, 1280].map { Linear($0, $0) }
        _zeroMid.wrappedValue = Linear(1280, 1280)
        if unionTypes > 0 {
            _controlAddEmbedding.wrappedValue = TimestepEmbedding(inputChannels: 256 * unionTypes, timeEmbedDimensions: 1280)
            _taskEmbedding.wrappedValue = MLXArray.zeros([unionTypes, 320])
            _unionLayers.wrappedValue = [UnionAttentionBlock(320, heads: 8)]
            _spatialProjection.wrappedValue = Linear(320, 320)
        } else {
            _unionLayers.wrappedValue = []
        }
    }

    /// `condition`: result of `condEmbedding` for the control image. `types`: control types of a Union model ([] = none set).
    func callAsFunction(_ latent: MLXArray, timestep: MLXArray, encoderX: MLXArray, pooled: MLXArray, timeIds: MLXArray,
                        condition: MLXArray, types: [Int]) -> (down: [MLXArray], mid: MLXArray) {
        let dt = latent.dtype
        var temb = timeEmbedding(timesteps(timestep).asType(dt))
        let ids = sinus256(timeIds).flattened(start: 1).asType(dt)
        temb = temb + addEmbedding(concatenated([pooled, ids], axis: -1))

        var x = convIn(latent)
        var condition = condition
        if let controlAddEmbedding, let taskEmbedding, let spatialProjection {
            let flags = MLXArray((0 ..< unionTypes).map { types.contains($0) ? Float(1) : 0 })
            temb = temb + controlAddEmbedding(sinus256(flags).reshaped(1, -1).asType(dt))
            if let type = types.first {
                let feature = condition.mean(axes: [1, 2]) + taskEmbedding[type].asType(dt)
                let b = x.dim(0)
                var seq = stacked([broadcast(feature, to: [b, 320]), x.mean(axes: [1, 2])], axis: 1)
                for l in unionLayers { seq = l(seq) }
                condition = condition + spatialProjection(seq[0..., 0])[0..., .newAxis, .newAxis, 0...]
            }
        }
        x = x + condition

        var states = [x]
        for block in downBlocks {
            let res: [MLXArray]
            (x, res, _) = block(x, encoderX: encoderX, timeEmbedding: temb)
            states += res
        }
        x = midBlocks.0(x, timeEmbedding: temb)
        x = midBlocks.1(x, encoderX: encoderX, attentionMask: nil, encoderAttentionMask: nil)
        x = midBlocks.2(x, timeEmbedding: temb)
        return (zip(zeroDown, states).map { $0($1) }, zeroMid(x))
    }
}

private func controlNetRemap(_ key: String, _ value: MLXArray) -> [(String, MLXArray)] {
    if key.hasPrefix("down_blocks.") || key.hasPrefix("mid_block.") { return unetRemap(key: key, value: value) }
    if key.hasPrefix("transformer_layes.") {
        for kind in ["weight", "bias"] where key.hasSuffix(".attn.in_proj_" + kind) {
            let base = String(key.dropLast("in_proj_".count + kind.count))
            return zip(["query_proj", "key_proj", "value_proj"], split(value, parts: 3, axis: 0)).map { (base + $0 + "." + kind, $1) }
        }
        return [(key, value)]
    }
    if key.hasPrefix("controlnet_down_blocks.") || key.hasPrefix("controlnet_mid_block."), value.ndim == 4 {
        return [(key, value.reshaped(value.dim(0), value.dim(1)))]
    }
    if value.ndim == 4 { return [(key, contiguous(value.transposed(0, 2, 3, 1)))] }
    return [(key, value)]
}

/// A loaded SDXL ControlNet file.
public final class SDXLControlNet {
    /// SDMLX's names for the control types of the Union models
    public static let unionTypes = ["pose", "depth", "soft edge to scribble", "line to canny", "normal", "segment", "tile", "repaint"]

    public let url: URL
    public var isUnion: Bool { model.unionTypes > 0 }
    /// How many control types a Union file knows (6, or 8 for ProMax)
    public var typeCount: Int { model.unionTypes }
    let model: ControlNetModel
    private var compiled: [[Int]: ([MLXArray]) -> [MLXArray]] = [:]

    public init(url: URL) throws {
        self.url = url
        let name = url.lastPathComponent
        let w = try loadArrays(url: url)
        guard let cross = w["down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight"], cross.dim(1) == 2048,
              let cond = w["controlnet_cond_embedding.conv_in.weight"], w["controlnet_mid_block.weight"] != nil,
              w["down_blocks.2.attentions.1.transformer_blocks.9.attn2.to_k.weight"] != nil else {
            throw SDXLError.unsupported("\(name) is unsupported. Use a standard SDXL ControlNet or Union / Union ProMax in Diffusers format.")
        }
        model = ControlNetModel(unionTypes: w["control_add_embedding.linear_1.weight"].map { $0.dim(1) / 256 } ?? 0, conditionChannels: cond.dim(1))
        let mapped = w.flatMap { controlNetRemap($0.key, $0.value.asType(.float16)) }
        // every parameter must come from the file, otherwise random start values would slip in
        let shapes = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) })
        let given = Dictionary(mapped.map { ($0.0, $0.1.shape) }, uniquingKeysWith: { a, _ in a })
        let wrong = shapes.filter { given[$0.key] != $0.value }.keys.sorted(), extra = given.keys.filter { shapes[$0] == nil }.sorted()
        guard wrong.isEmpty, extra.isEmpty else {
            throw SDXLError.unsupported("ControlNet \(name): incompatible architecture (\((wrong + extra).prefix(3).joined(separator: ", "))).")
        }
        try model.update(parameters: ModuleParameters.unflattened(mapped), verify: .none)
        eval(model)
    }

    /// Features of the control image [1, H, W, C] (0…1) at latent size; the same for all steps.
    func embed(_ image: MLXArray) -> MLXArray {
        let e = model.condEmbedding(image.asType(.float16))
        eval(e)
        return e
    }

    /// 9 skip residuals + the middle one, already multiplied by `strength`.
    func residuals(latent: MLXArray, timestep: MLXArray, context: MLXArray, pooled: MLXArray, timeIds: MLXArray,
                   condition: MLXArray, types: [Int], strength: Float) -> [MLXArray] {
        let f = compiled[types] ?? {
            let model = self.model
            let g: ([MLXArray]) -> [MLXArray] = { a in
                let r = model(a[0], timestep: a[1], encoderX: a[2], pooled: a[3], timeIds: a[4], condition: a[5], types: types)
                // half precision can overflow in single places; like the Suite those count as "no control"
                return (r.down + [r.mid]).map { nanToNum($0 * a[6], nan: 0, posInf: 0, negInf: 0) }
            }
            let c = compile(inputs: [model], outputs: [], g)
            compiled[types] = c
            return c
        }()
        return f([latent, timestep, context, pooled, timeIds, condition, MLXArray(strength).asType(latent.dtype)])
    }
}

/// One ControlNet applied to a conditioning.
public struct SDXLControl {
    public enum Fit: String, CaseIterable { case cropCenter = "crop center", cropTop = "crop top", pad = "fit pad", stretch }

    public let net: SDXLControlNet
    public let image: SDXLImages
    /// Control types of a Union model; [] = not set
    public var types: [Int]
    public var timing: AdapterTiming
    public var fit: Fit
    /// ComfyUI resizes control images without interpolation, SDMLX with bicubic
    public var nearest: Bool

    public init(net: SDXLControlNet, image: SDXLImages, types: [Int], timing: AdapterTiming, fit: Fit = .cropCenter, nearest: Bool = false) {
        self.net = net; self.image = image; self.types = types; self.timing = timing; self.fit = fit; self.nearest = nearest
    }

    /// The control image at sampling size (SDMLX resize_control_pil), [1, H, W, 3] in 0…1
    func prepared(index: Int, width: Int, height: Int) -> MLXArray {
        let one = SDXLImages(pixels: image.pixels[min(index, image.count - 1)].expandedDimensions(axis: 0))
        return fitControlImage(one, width: width, height: height, fit: fit, nearest: nearest).pixels.asType(.float32) / 255
    }
}

func fitControlImage(_ image: SDXLImages, width: Int, height: Int, fit: SDXLControl.Fit, nearest: Bool) -> SDXLImages {
    if image.width == width && image.height == height { return image }
    let aspect = Double(image.width) / Double(image.height), target = Double(width) / Double(height)
    if nearest {
        // ComfyUI common_upscale("nearest-exact", "center"): crop first, then pick pixels
        var cx = 0, cy = 0
        if fit == .cropCenter, aspect > target { cx = Int(((Double(image.width) - Double(image.width) * (target / aspect)) / 2).rounded(.toNearestOrEven)) }
        if fit == .cropCenter, aspect < target { cy = Int(((Double(image.height) - Double(image.height) * (aspect / target)) / 2).rounded(.toNearestOrEven)) }
        let w = image.width - 2 * cx, h = image.height - 2 * cy
        let ys = MLXArray((0 ..< height).map { Int32(cy + min(h - 1, Int((Double($0) + 0.5) * Double(h) / Double(height)))) })
        let xs = MLXArray((0 ..< width).map { Int32(cx + min(w - 1, Int((Double($0) + 0.5) * Double(w) / Double(width)))) })
        return SDXLImages(pixels: image.pixels.take(ys, axis: 1).take(xs, axis: 2))
    }
    switch fit {
    case .stretch:
        return pilBicubic(image, width: width, height: height)
    case .cropCenter, .cropTop:
        let w = aspect > target ? max(width, Int((Double(height) * aspect).rounded(.toNearestOrEven))) : width
        let h = aspect > target ? height : max(height, Int((Double(width) / aspect).rounded(.toNearestOrEven)))
        let r = pilBicubic(image, width: w, height: h)
        let x = (w - width) / 2, y = fit == .cropTop ? 0 : (h - height) / 2
        return SDXLImages(pixels: r.pixels[0..., y ..< y + height, x ..< x + width])
    case .pad:
        let w = aspect > target ? width : max(1, Int((Double(height) * aspect).rounded(.toNearestOrEven)))
        let h = aspect > target ? max(1, Int((Double(width) / aspect).rounded(.toNearestOrEven))) : height
        let r = pilBicubic(image, width: w, height: h)
        let x = (width - w) / 2, y = (height - h) / 2
        return SDXLImages(pixels: padded(r.pixels, widths: [0, [y, height - h - y], [x, width - w - x], 0]))
    }
}

/// Pillow's Image.resize(BICUBIC): a = −0.5, widened when shrinking, 8-bit rounding after each direction (width first).
func pilBicubic(_ image: SDXLImages, width: Int, height: Int) -> SDXLImages {
    func round8(_ x: MLXArray) -> MLXArray { clip(floor(x + 0.5), min: 0, max: 255) }
    var x = image.pixels.asType(.float32)  // [B, H, W, C]
    if width != image.width { x = round8(matmul(bicubicKernel(image.width, width), x)) }
    if height != image.height { x = round8(matmul(bicubicKernel(image.height, height), x.transposed(0, 2, 1, 3)).transposed(0, 2, 1, 3)) }
    return SDXLImages(pixels: x.asType(.uint8))
}
