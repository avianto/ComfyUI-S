// MOSS AnyPaint and regional LoRAs like the SDMLX Suite, plus ComfyUI's "Create Bounding Boxes" and "MOSS-Image Layout
// Prompt" that the regional workflow uses.

import CoreGraphics
import CoreText
import Foundation
import MLX
import SDXLEngine

// MARK: - AnyPaint

func mossNodes(env: Environment, loras: [String]) -> [NodeDef] {
    func padding(_ name: String) -> (String, [Any]) { (name, ["INT", ["default": 0, "min": 0, "max": 8192, "step": 16]]) }
    return [
        NodeDef(
            name: "SDMLX_MOSSAnyPaintPrepare", displayName: "🍏 SDMLX MOSS AnyPaint Prepare", category: "MOSS/AnyPaint",
            pythonModule: "custom_nodes.sdmlx",
            description: "Connect source IMAGE and a MASK from SAM, Mask Editor or another mask node. White generates, black preserves. Padding defaults to zero; add padding only for outpainting.",
            required: [("source", ["IMAGE"]), padding("left"), padding("top"), padding("right"), padding("bottom"),
                       ("reference_max_edge", ["INT", ["default": 384, "min": 128, "max": 768, "step": 16]]),
                       ("boundary_redraw_px", ["INT", ["default": 32, "min": 0, "max": 256, "step": 1]])],
            optional: [("generated_mask", ["MASK"])],
            outputs: ["IMAGE", "IMAGE", "MASK", "MASK", "INT", "INT"],
            outputNames: ["semantic_reference", "known_image", "generated_mask", "keep_mask", "canvas_width", "canvas_height"],
            run: { inputs, _ in
                let c = try anyPaintCanvas(
                    try imageInput(inputs, "source"), mask: maskInput(inputs, "generated_mask"),
                    left: asInt(inputs["left"]) ?? 0, top: asInt(inputs["top"]) ?? 0, right: asInt(inputs["right"]) ?? 0,
                    bottom: asInt(inputs["bottom"]) ?? 0, referenceEdge: asInt(inputs["reference_max_edge"]) ?? 384,
                    seam: asInt(inputs["boundary_redraw_px"]) ?? 32)
                return NodeResult(outputs: [.images(c.reference), .images(c.known), .mask(c.generated), .mask(c.keep),
                                            .int(c.known.width), .int(c.known.height)])
            }),
        NodeDef(
            name: "SDMLX_MOSSAnyPaintEncode", displayName: "🍏 SDMLX MOSS AnyPaint Encode", category: "MOSS/AnyPaint",
            pythonModule: "custom_nodes.sdmlx",
            required: [("clip", ["mlx_clip"]), ("prompt", ["STRING", ["multiline": true, "dynamicPrompts": true]]), ("vae", ["mlx_vae"]),
                       ("semantic_reference", ["IMAGE"]), ("known_image", ["IMAGE"]), ("keep_mask", ["MASK"])],
            outputs: ["mlx_conditioning", "LATENT"], outputNames: ["positive", "latent"],
            run: { inputs, _ in
                guard let te = flowClipInput(inputs, "clip"), te.family == "moss-image" else { throw NodeError("AnyPaint requires the MOSS text encoder.") }
                guard let keep = maskInput(inputs, "keep_mask") else { throw NodeError("Missing keep_mask") }
                func encode(_ key: String) throws -> MLXArray {
                    var image = try imageInput(inputs, key)
                    // the reference is encoded whole, not cropped
                    if key == "semantic_reference" { image = image.resized(width: align16(image.width), height: align16(image.height)) }
                    guard let (z, family) = try flowEncode(image, vae: inputs["vae"]), flowLatentSpace(family) == "flux2" else {
                        throw NodeError("AnyPaint requires the MOSS VAE.")
                    }
                    return z
                }
                let reference = try encode("semantic_reference"), latent = try encode("known_image")
                eval(reference, latent)
                guard case .flowConditioning(let c, let family, _, let info) = try flowEncode(te, stringInput(inputs, "prompt") ?? "") else {
                    throw NodeError("AnyPaint requires the MOSS text encoder.")
                }
                return NodeResult(outputs: [.flowConditioning(c, family: family, refs: [reference], info: info),
                                            .flowLatent(latent, family: "moss-image", mask: anyPaintNoiseMask(keep, height: latent.dim(2), width: latent.dim(3)))])
            }),
        NodeDef(
            name: "SDMLX_MOSSAnyPaintModelPatch", displayName: "🍏 SDMLX MOSS AnyPaint Model Patch", category: "MOSS/AnyPaint",
            pythonModule: "custom_nodes.sdmlx",
            required: [("model", ["sdmlx_model"]), ("kv_cache", ["BOOLEAN", ["default": true]])],
            outputs: ["sdmlx_model"], outputNames: ["sdmlx_model"],
            run: { inputs, _ in
                guard var ref = flowInput(inputs, "model"), ref.model is MossModel else { throw NodeError("AnyPaint requires a MOSS model.") }
                ref.anyPaintCache = asBool(inputs["kv_cache"]) ?? true
                return NodeResult(outputs: [.flow(ref)])
            }),
        NodeDef(
            name: "SDMLX_MOSSRegionalLoraLoader", displayName: "🍏 SDMLX MOSS Regional LoRA Loader", category: "SDMLX/Loaders",
            pythonModule: "custom_nodes.sdmlx",
            description: "Assign a character LoRA to a box from Create Bounding Boxes. Chain loaders for additional characters. Lower box numbers take priority where boxes overlap.",
            required: [("sdmlx_model", ["sdmlx_model"]), ("elements", ["ARRAY"]),
                       ("box_number", ["INT", ["default": 1, "min": 1, "max": 2147483647]]), ("lora_name", [loras]),
                       ("strength_model", ["FLOAT", ["default": 1.0, "min": -20.0, "max": 20.0, "step": 0.01]]),
                       ("feather", ["FLOAT", ["default": 0.1, "min": 0.0, "max": 0.3, "step": 0.01,
                                              "tooltip": "Soft edge as a fraction of the shorter box side."]]),
                       ("skirt", ["FLOAT", ["default": 0.0, "min": 0.0, "max": 0.25, "step": 0.01,
                                            "tooltip": "Expand the box by a fraction of the shorter canvas side."]])],
            outputs: ["sdmlx_model"], outputNames: ["sdmlx_model"],
            looseCombos: ["lora_name"],
            run: { inputs, ctx in
                guard var ref = flowInput(inputs, "sdmlx_model"), ref.model is MossModel else { throw NodeError("Regional LoRA requires a MOSS model.") }
                if var spec = try loraSpec(ctx.env, inputs["lora_name"] as? String ?? "", asDouble(inputs["strength_model"]) ?? 1) {
                    let number = asInt(inputs["box_number"]) ?? 1
                    guard case .data(let d)? = inputs["elements"] as? Value, let boxes = d as? [JSON], number >= 1, number <= boxes.count else {
                        throw NodeError("Regional LoRA: box \(number) is missing from Create Bounding Boxes.")
                    }
                    do {
                        spec.region = try LoRARegion(number: number, bbox: (boxes[number - 1]["bbox"] as? [Any] ?? []).compactMap { asDouble($0) },
                                                     feather: asDouble(inputs["feather"]) ?? 0.1, skirt: asDouble(inputs["skirt"]) ?? 0)
                    } catch let e as SDXLError { throw NodeError(e.localizedDescription) }
                    ref.loras.append(spec)
                }
                return NodeResult(outputs: [.flow(ref)])
            }),
    ]
}

private func align16(_ v: Int) -> Int { max(16, (v + 15) / 16 * 16) }

/// torch interpolate(mode="nearest") for [B, H, W]
private func nearestMask(_ m: MLXArray, height: Int, width: Int) -> MLXArray {
    let h = m.dim(1), w = m.dim(2)
    if h == height && w == width { return m }
    return m.take(MLXArray((0 ..< height).map { Int32($0 * h / height) }), axis: 1).take(MLXArray((0 ..< width).map { Int32($0 * w / width) }), axis: 2)
}

/// Median colour of the pixels that `use` accepts, like numpy (nil = no pixel).
private func medianColor(_ px: [UInt8], _ use: (Int) -> Bool) -> [UInt8]? {
    var hist = [[Int]](repeating: [Int](repeating: 0, count: 256), count: 3)
    var n = 0
    for i in 0 ..< px.count / 3 where use(i) {
        n += 1
        for c in 0 ..< 3 { hist[c][Int(px[i * 3 + c])] += 1 }
    }
    guard n > 0 else { return nil }
    func value(_ h: [Int], _ rank: Int) -> Int {
        var seen = 0
        for (v, count) in h.enumerated() { seen += count; if seen > rank { return v } }
        return 255
    }
    return hist.map { UInt8((Double(value($0, (n - 1) / 2) + value($0, n / 2)) / 2).rounded(.toNearestOrEven)) }
}

/// The whole canvas: source plus padding, what to paint and what to keep. The source itself is never resized.
func anyPaintCanvas(_ source: SDXLImages, mask: MLXArray?, left: Int, top: Int, right: Int, bottom: Int, referenceEdge: Int, seam: Int) throws
    -> (reference: SDXLImages, known: SDXLImages, generated: MLXArray, keep: MLXArray) {
    guard min(left, top, right, bottom) >= 0 else { throw NodeError("AnyPaint: padding must be zero or positive.") }
    let sw = source.width, sh = source.height, w = align16(sw + left + right), h = align16(sh + top + bottom)
    let masks = mask.map { (nearestMask($0, height: sh, width: sw) .> 0.5).asType(.uint8) }
    if let m = masks, m.dim(0) != 1 && m.dim(0) != source.count { throw NodeError("AnyPaint: provide a single mask for all images or one per image.") }
    // the seam is only redrawn on sides that were extended
    let keepX = left + (left > 0 ? seam : 0) ..< max(left + (left > 0 ? seam : 0), left + sw - (w > left + sw ? seam : 0))
    let keepY = top + (top > 0 ? seam : 0) ..< max(top + (top > 0 ? seam : 0), top + sh - (h > top + sh ? seam : 0))
    var references: [MLXArray] = [], knowns: [MLXArray] = [], generateds: [MLXArray] = [], keeps: [MLXArray] = []
    for b in 0 ..< source.count {
        let px = source.pixels[b].asArray(UInt8.self)
        let sm = masks.map { $0[min(b, $0.dim(0) - 1)].asArray(UInt8.self) }
        let median = medianColor(px) { _ in true }!
        var known = [UInt8](repeating: 0, count: w * h * 3)
        for i in 0 ..< w * h * 3 { known[i] = median[i % 3] }
        var generated = [Float](repeating: 1, count: w * h), keep = [Float](repeating: 0, count: w * h)
        for y in 0 ..< sh {
            for x in 0 ..< sw {
                let s = y * sw + x, d = (y + top) * w + x + left
                for c in 0 ..< 3 { known[d * 3 + c] = px[s * 3 + c] }
                generated[d] = sm.map { Float($0[s]) } ?? 0
                if generated[d] == 0, keepX.contains(x + left), keepY.contains(y + top) { keep[d] = 1 }
            }
        }
        guard generated.contains(1) else { throw NodeError("AnyPaint: the mask is empty. Paint an area or add padding.") }
        let fill = medianColor(known) { generated[$0] == 0 } ?? median
        var condition = known
        for i in 0 ..< w * h where generated[i] == 1 { for c in 0 ..< 3 { condition[i * 3 + c] = fill[c] } }
        let scale = min(1, Double(referenceEdge) / Double(max(w, h)))
        func edge(_ v: Int) -> Int { max(16, Int((Double(v) * scale).rounded(.toNearestOrEven)) / 16 * 16) }
        references.append(SDXLImages(pixels: MLXArray(condition, [1, h, w, 3])).resized(width: edge(w), height: edge(h)).pixels)
        knowns.append(MLXArray(known, [1, h, w, 3]))
        generateds.append(MLXArray(generated, [1, h, w]))
        keeps.append(MLXArray(keep, [1, h, w]))
    }
    return (SDXLImages(pixels: concatenated(references, axis: 0)), SDXLImages(pixels: concatenated(knowns, axis: 0)),
            concatenated(generateds, axis: 0), concatenated(keeps, axis: 0))
}

/// Latent mask (1 = paint): a latent position only stays when all four sampled places in it are kept.
func anyPaintNoiseMask(_ keep: MLXArray, height: Int, width: Int) -> MLXArray {
    let k = nearestMask(keep, height: height * 2, width: width * 2).reshaped(keep.dim(0), height, 2, width, 2)
    return (k.min(axes: [2, 4]) .<= 0.5).asType(.float32)
}

// MARK: - Bounding boxes

private func number(_ v: Any?) -> Double { asDouble(v) ?? 0 }
private func pyRound(_ v: Double) -> Int { Int(v.rounded(.toNearestOrEven)) }

/// The `bboxes` input in any of its forms -> editor boxes in pixels.
private func boxesFromInput(_ input: Any?, width: Int, height: Int) throws -> [JSON] {
    var data: Any? = input
    if case .data(let d)? = input as? Value { data = d }
    if case .string(let s)? = input as? Value { data = s }
    if let s = data as? String {
        if s.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { return [] }
        guard let j = parseJSON(Data(s.utf8)) else { throw NodeError("Invalid JSON in bboxes.") }
        data = j
    }
    if let d = data as? JSON { data = [d] }
    if let frames = data as? [[Any]] { data = frames.first ?? [] }  // one list of boxes per frame
    guard let data else { return [] }
    guard let list = data as? [JSON] else { throw NodeError("bboxes requires boxes or elements.") }
    return try list.map { box in
        if let b = box["bbox"] as? [Any], b.count == 4 {  // element: [ymin, xmin, ymax, xmax] on 0…1000
            let v = b.map { number($0) / 1000 }
            let text = box["type"] as? String == "text"
            return ["x": pyRound(min(v[1], v[3]) * Double(width)), "y": pyRound(min(v[0], v[2]) * Double(height)),
                    "width": pyRound(abs(v[3] - v[1]) * Double(width)), "height": pyRound(abs(v[2] - v[0]) * Double(height)),
                    "metadata": ["type": text ? "text" : "obj", "text": text ? box["text"] as? String ?? "" : "",
                                 "desc": box["desc"] as? String ?? "", "palette": box["color_palette"] as? [Any] ?? []] as JSON]
        }
        guard box["x"] != nil, box["y"] != nil, box["width"] != nil, box["height"] != nil else { throw NodeError("bboxes requires boxes or elements.") }
        var out: JSON = ["x": box["x"]!, "y": box["y"]!, "width": box["width"]!, "height": box["height"]!]
        if let m = box["metadata"] as? JSON { out["metadata"] = m }
        return out
    }
}

private struct BoxRegion {
    var x: Double, y: Double, w: Double, h: Double  // fractions of the canvas
    var isText: Bool, text: String, desc: String, palette: [String]
}

func boundingBoxNodes(env: Environment, add: AddNode) {
    add("CreateBoundingBoxes", ["width", "height"], true) { inputs, ctx in
        let width = asInt(inputs["width"]) ?? 1024, height = asInt(inputs["height"]) ?? 1024
        let incoming = try boxesFromInput(inputs["bboxes"], width: width, height: height)
        // new boxes from outside start the canvas again; until they change, the edits on the canvas count
        let applied = inputs["last_incoming"] as? [Any] ?? []
        let source = !incoming.isEmpty && !(incoming as NSArray).isEqual(to: applied) ? incoming : inputs["editor_state"] as? [JSON] ?? []
        let regions = source.map { box -> BoxRegion in
            let m = box["metadata"] as? JSON ?? [:]
            return BoxRegion(x: number(box["x"]) / Double(max(1, width)), y: number(box["y"]) / Double(max(1, height)),
                             w: number(box["width"]) / Double(max(1, width)), h: number(box["height"]) / Double(max(1, height)),
                             isText: m["type"] as? String == "text", text: m["text"] as? String ?? "", desc: m["desc"] as? String ?? "",
                             palette: (m["palette"] as? [Any] ?? []).compactMap { $0 as? String }.filter { !$0.isEmpty })
        }
        let frame = regions.map { r -> JSON in
            ["x": pyRound(min(r.x, r.x + r.w) * Double(width)), "y": pyRound(min(r.y, r.y + r.h) * Double(height)),
             "width": pyRound(abs(r.w) * Double(width)), "height": pyRound(abs(r.h) * Double(height))]
        }
        let elements = regions.map { r -> JSON in
            func grid(_ v: Double) -> Int { max(0, min(1000, pyRound(v * 1000))) }
            let y = [grid(r.y), grid(r.y + r.h)].sorted(), x = [grid(r.x), grid(r.x + r.w)].sorted()
            var e: JSON = ["type": r.isText ? "text" : "obj", "bbox": [y[0], x[0], y[1], x[1]], "desc": r.desc]
            if r.isText { e["text"] = r.text }
            if !r.palette.isEmpty { e["color_palette"] = r.palette.prefix(5).map { $0.uppercased() } }
            return e
        }
        var ui: JSON = ["dims": [width, height]]
        if !incoming.isEmpty { ui["input_bboxes"] = incoming }
        var background: SDXLImages?
        if inputs["background"] is Value {
            let b = try imageInput(inputs, "background")
            background = SDXLImages(pixels: b.pixels[0 ..< 1])
            ui["background_images"] = try env.save(background!, prefix: "comfy.bboxes.background", kind: "temp", ctx: ctx)
        }
        let preview = ctx.usedOutputs.contains(0) ? Value.images(boxPreview(regions, width: width, height: height, background: background)) : nil
        return NodeResult(outputs: [preview, .data(frame.isEmpty ? [] : [frame]), .data(elements)], ui: ui)
    }

    add("MOSSImageLayoutPrompt", ["prompt", "element", "width", "height"], false) { inputs, _ in
        let prompt = stringInput(inputs, "prompt") ?? ""
        var elements: [JSON] = []
        if case .data(let d)? = inputs["element"] as? Value { elements = d as? [JSON] ?? [] }
        if elements.isEmpty { return NodeResult(outputs: [.string(prompt)]) }
        let width = asInt(inputs["width"]) ?? 1024, height = asInt(inputs["height"]) ?? 1024
        let characters = Set((stringInput(inputs, "character_boxes") ?? "").split { !$0.isNumber }.compactMap { Int($0) })
        func quoted(_ v: Any) -> String { String(decoding: jsonData(v), as: UTF8.self) }
        // written by hand: the model was trained on this key order
        let items = elements.enumerated().map { i, e -> String in
            let label = e["type"] as? String == "text" ? "text" : characters.contains(i + 1) ? "character" : "object"
            var parts = ["\"label\":\"\(label)\"", "\"caption\":" + quoted(e["desc"] as? String ?? "")]
            if label == "text" { parts.append("\"text\":" + quoted(e["text"] as? String ?? "")) }
            if let p = e["color_palette"] as? [Any], !p.isEmpty { parts.append("\"palette\":" + quoted(p)) }
            let b = (e["bbox"] as? [Any] ?? []).map { number($0) }
            func edge(_ v: Double, _ size: Int, up: Bool) -> Int {
                let p = (v * Double(size) / 1000 * 1e9).rounded() / 1e9
                return Int(up ? p.rounded(.up) : p.rounded(.down)) - size / 2
            }
            if b.count == 4 {
                parts.append("\"bbox\":[\(edge(b[0], height, up: false)),\(edge(b[1], width, up: false)),\(edge(b[2], height, up: true)),\(edge(b[3], width, up: true))]")
            }
            return "{" + parts.joined(separator: ",") + "}"
        }
        let summary = quoted(prompt.trimmingCharacters(in: .whitespacesAndNewlines))
        return NodeResult(outputs: [.string("{\"summary\":{\"caption\":\(summary)},\"items\":[\(items.joined(separator: ","))],"
            + "\"bbox_coord_space\":\"abs_centralized\",\"bbox_format\":\"yxyx\"}")])
    }
}

/// Numbered boxes with their descriptions on a dark canvas.
private func boxPreview(_ regions: [BoxRegion], width: Int, height: Int, background: SDXLImages?) -> SDXLImages {
    let bw = background?.width ?? width, bh = background?.height ?? height
    let scale = min(1, 1024 / Double(max(bw, bh, 1)))
    let w = max(1, pyRound(Double(bw) * scale)), h = max(1, pyRound(Double(bh) * scale))
    var px = [UInt8](repeating: 32, count: w * h * 4)
    if let bg = background?.resized(width: w, height: h).pixels[0].asArray(UInt8.self) {
        for i in 0 ..< w * h { for c in 0 ..< 3 { px[i * 4 + c] = bg[i * 3 + c] / 4 } }
    }
    let font = CTFontCreateWithName("Helvetica" as CFString, CGFloat(max(10, h / 64)), nil)
    let size = CTFontGetSize(font)
    px.withUnsafeMutableBytes { p in
        guard let g = CGContext(data: p.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return }
        func draw(_ s: String, _ color: CGColor, in rect: CGRect) {
            let a = NSAttributedString(string: s, attributes: [NSAttributedString.Key(kCTFontAttributeName as String): font,
                                                               NSAttributedString.Key(kCTForegroundColorAttributeName as String): color])
            let setter = CTFramesetterCreateWithAttributedString(a)
            CTFrameDraw(CTFramesetterCreateFrame(setter, CFRange(), CGPath(rect: rect, transform: nil), nil), g)
        }
        for (i, r) in regions.enumerated() {
            var rgb: [CGFloat] = [140, 140, 140]
            if let hex = r.palette.first.map({ $0.replacingOccurrences(of: "#", with: "") }), hex.count == 6, let v = Int(hex, radix: 16) {
                rgb = [CGFloat(v >> 16), CGFloat(v >> 8 & 255), CGFloat(v & 255)]
            }
            let color = CGColor(srgbRed: rgb[0] / 255, green: rgb[1] / 255, blue: rgb[2] / 255, alpha: 1)
            // CoreGraphics counts from the bottom
            let box = CGRect(x: r.x * Double(w), y: (1 - r.y - r.h) * Double(h), width: r.w * Double(w), height: r.h * Double(h)).standardized
                .intersection(CGRect(x: 0, y: 0, width: w, height: h))
            if box.isNull || box.isEmpty { continue }
            g.setStrokeColor(color)
            g.stroke(box.insetBy(dx: 1, dy: 1), width: 2)
            let tag = CGRect(x: box.minX, y: box.maxY - size - 4, width: size * 1.7, height: size + 4)
            g.setFillColor(color)
            g.fill(tag)
            let bright = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] > 140
            draw(String(format: "%02d", i + 1), CGColor(gray: bright ? 0 : 1, alpha: 1), in: tag.insetBy(dx: 3, dy: -2))
            let body = r.isText && !r.text.isEmpty ? "\"\(r.text)\"" + (r.desc.isEmpty ? "" : " — " + r.desc) : r.desc
            let area = CGRect(x: box.minX + 4, y: box.minY, width: box.width - 8, height: box.height - size - 8)
            if !body.isEmpty, area.width > 8, area.height > size { draw(body, CGColor(gray: 0.85, alpha: 1), in: area) }
        }
    }
    return SDXLImages(pixels: MLXArray(px, [1, h, w, 4])[0..., 0..., 0..., ..<3])
}

/// Canvas preparation against SDMLX (`--moss-reference-test`)
func anyPaintSelfTest(_ ref: URL) throws -> String {
    let r = try loadArrays(url: ref)
    var lines: [String] = []
    let src = imagesFrom(r["src"]!)
    for (i, p) in [(16, 0, 0, 32, 7), (0, 0, 0, 0, 32)].enumerated() {
        let c = try anyPaintCanvas(src, mask: r["mask"]!, left: p.0, top: p.1, right: p.2, bottom: p.3, referenceEdge: 384, seam: p.4)
        func diff(_ a: MLXArray, _ key: String) -> String {
            let b = r[key + "\(i)"]!
            return a.shape == b.shape ? "\(key) \(abs(a - b).max().item(Float.self))" : "\(key) shape \(a.shape), expected \(b.shape)"
        }
        lines.append("  Canvas \(i), maximum difference: " + [
            diff(imageFloat(c.reference), "cond"), diff(imageFloat(c.known), "known"), diff(c.generated, "gen"), diff(c.keep, "keep"),
            diff(anyPaintNoiseMask(c.keep, height: c.known.height / 16, width: c.known.width / 16).expandedDimensions(axis: 1), "nm"),
        ].joined(separator: ", "))
    }
    // transparent PNG: colours and alpha must come back unchanged
    let one = SDXLImages(pixels: src.pixels[0 ..< 1], alpha: src.pixels[1 ..< 2, 0..., 0..., ..<1])
    let file = ref.deletingLastPathComponent().appending(path: "alpha.png")
    try PNGWriter.png(one, index: 0, text: [:]).write(to: file)
    let (back, mask) = try SDXLImages.load(url: file)
    lines.append("  Transparent PNG: color \(abs(imageFloat(back) - imageFloat(one)).max().item(Float.self)), "
        + "Alpha \(abs(1 - maskBatch(mask)[0] - one.alpha![0, 0..., 0..., 0].asType(.float32) / 255).max().item(Float.self))")
    return lines.joined(separator: "\n")
}
