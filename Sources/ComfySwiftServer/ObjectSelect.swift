import ComfyStorage
// "Objekt auswählen" for the mask editor: SAM 2.1 (Apple's Core ML conversion, Apache 2.0) turns clicks and a
// rectangle into a mask. The frontend tool (web/object_select.js) sends the editor's picture once (encode) and then
// the points / rectangle (predict); the answer is the mask as one byte per pixel (0 or 255) in the picture's size.
//
// Models: models/sam2/ in any ComfyUI models folder, the three parts of one size from huggingface.co/apple/coreml-sam2.1-*
// (SAM2_1<Size>ImageEncoderFLOAT16, ...PromptEncoderFLOAT16, ...MaskDecoderFLOAT16 as .mlpackage or .mlmodelc).
// Largest size wins. .mlpackage is compiled once into the SAM2 cache.

import CoreGraphics
import CoreML
import Foundation
import Hummingbird
import ImageIO
import NIOCore

final class ObjectSelector: @unchecked Sendable {
    static let shared = ObjectSelector()

    struct Failure: Error { let message: String }

    private let work = DispatchQueue(label: "comfyswift.objectselect")  // Core ML calls one after another
    private var models: (encoder: MLModel, prompt: MLModel, decoder: MLModel, name: String)?
    private var embeddings: [(id: String, features: MLFeatureProvider, width: Int, height: Int)] = []
    private var warmedUp = false  // Core ML prepares the decoder on its first call (~2.5 s): done once right after encode

    /// Folders searched for models/sam2
    var modelRoots: () -> [URL] = { [] }

    private func run<T>(_ body: @escaping () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { c in
            work.async { c.resume(with: Result { try body() }) }
        }
    }

    // MARK: model files

    private struct ModelSet { let name: String; let encoder: URL; let prompt: URL; let decoder: URL }

    private func findModels() -> ModelSet? {
        let fm = FileManager.default
        var sets: [String: [String: URL]] = [:]
        for root in modelRoots() {
            let dir = root.appending(path: "sam2")
            for f in (try? fm.contentsOfDirectory(atPath: dir.path)) ?? [] where f.hasSuffix(".mlpackage") || f.hasSuffix(".mlmodelc") {
                for part in ["ImageEncoder", "PromptEncoder", "MaskDecoder"] {
                    guard let r = f.range(of: part) else { continue }
                    let key = String(f[..<r.lowerBound])
                    if sets[key]?[part] == nil { sets[key, default: [:]][part] = dir.appending(path: f) }
                }
            }
        }
        func rank(_ name: String) -> Int {
            let n = name.lowercased()
            if n.contains("large") { return 4 }
            if n.contains("baseplus") || n.contains("base_plus") { return 3 }
            if n.contains("small") { return 2 }
            if n.contains("tiny") { return 1 }
            return 0
        }
        let complete = sets.filter { $0.value.count == 3 }.sorted { rank($0.key) > rank($1.key) }
        guard let best = complete.first else { return nil }
        return ModelSet(name: best.key, encoder: best.value["ImageEncoder"]!, prompt: best.value["PromptEncoder"]!,
                        decoder: best.value["MaskDecoder"]!)
    }

    /// .mlmodelc as is; .mlpackage compiled once into the cache (again when the package is newer).
    private func compiled(_ url: URL) throws -> URL {
        if url.pathExtension == "mlmodelc" { return url }
        let fm = FileManager.default
        let cache = AppDataPaths.server?.sam2 ?? fm.urls(for: .cachesDirectory, in: .userDomainMask)[0].appending(path: "ComfyUI-S/sam2")
        try fm.createDirectory(at: cache, withIntermediateDirectories: true)
        let target = cache.appending(path: url.deletingPathExtension().lastPathComponent + ".mlmodelc")
        let src = (try? fm.attributesOfItem(atPath: url.path)[.modificationDate] as? Date) ?? .distantPast
        if let dst = try? fm.attributesOfItem(atPath: target.path)[.modificationDate] as? Date, dst >= src { return target }
        log("  Object selection: compiling \(url.lastPathComponent) for Core ML (one time)…")
        let tmp = try MLModel.compileModel(at: url)
        try? fm.removeItem(at: target)
        try fm.moveItem(at: tmp, to: target)
        return target
    }

    private func loadModels() throws -> (encoder: MLModel, prompt: MLModel, decoder: MLModel, name: String) {
        if let models { return models }
        guard let set = findModels() else {
            throw Failure(message: "Object selection requires SAM 2.1. Download ImageEncoder, PromptEncoder and MaskDecoder from huggingface.co/apple/coreml-sam2.1-large and put them in models/sam2.")
        }
        let t0 = Date()
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndGPU
        let m = (try MLModel(contentsOf: compiled(set.encoder), configuration: config),
                 try MLModel(contentsOf: compiled(set.prompt), configuration: config),
                 try MLModel(contentsOf: compiled(set.decoder), configuration: config), set.name)
        log(String(format: "  Object selection: loaded %@ (%.1f s)", set.name, Date().timeIntervalSince(t0)))
        models = m
        return m
    }

    func status() async throws -> JSON {
        try await run { [self] in
            if let models { return ["available": true, "loaded": true, "model": models.name] }
            if let set = findModels() { return ["available": true, "loaded": false, "model": set.name] }
            return ["available": false, "hint": "SAM 2.1 is missing from models/sam2 (huggingface.co/apple/coreml-sam2.1-large)."]
        }
    }

    func unload() {
        work.async { [self] in
            if models != nil { log("  Object selection: unloaded SAM 2.1") }
            AppleEngine.unload()
            models = nil
            warmedUp = false
            embeddings.removeAll()
        }
    }

    // MARK: encode / predict

    /// Picture (PNG/JPEG) → id of the stored image embedding
    func encode(_ data: Data) async throws -> (id: String, width: Int, height: Int, seconds: Double) {
        try await run { [self] in
            let m = try loadModels()
            guard let src = CGImageSourceCreateWithData(data as CFData, nil),
                  let image = CGImageSourceCreateImageAtIndex(src, 0, nil) else { throw Failure(message: "Cannot read image.") }
            let t0 = Date()
            guard let (name, desc) = m.encoder.modelDescription.inputDescriptionsByName.first(where: { $0.value.type == .image }),
                  let constraint = desc.imageConstraint else { throw Failure(message: "Unexpected SAM model (missing image input).") }
            // stretched to the model's square like Apple's sample app; the masks are stretched back
            let side = (constraint.pixelsWide, constraint.pixelsHigh)
            guard let ctx = CGContext(data: nil, width: side.0, height: side.1, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { throw Failure(message: "Out of memory.") }
            ctx.setFillColor(gray: 0.5, alpha: 1)
            ctx.fill(CGRect(x: 0, y: 0, width: side.0, height: side.1))
            ctx.interpolationQuality = .high
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: side.0, height: side.1))
            guard let square = ctx.makeImage() else { throw Failure(message: "Out of memory.") }
            let value = try MLFeatureValue(cgImage: square, constraint: constraint, options: nil)
            let out = try m.encoder.prediction(from: MLDictionaryFeatureProvider(dictionary: [name: value]))
            let id = UUID().uuidString
            embeddings.append((id, out, image.width, image.height))
            if embeddings.count > 4 { embeddings.removeFirst() }
            let seconds = Date().timeIntervalSince(t0)
            if !warmedUp {
                warmedUp = true
                _ = try? predictNow(m, id: id, points: [(Double(image.width) / 2, Double(image.height) / 2)], labels: [1], box: nil)
            }
            return (id, image.width, image.height, seconds)
        }
    }

    /// points in picture pixels, labels 1 = object, 0 = background; box = x0, y0, x1, y1 in picture pixels.
    /// Returns width × height bytes (255 = object).
    func predict(id: String, points: [(Double, Double)], labels: [Int], box: [Double]?) async throws -> (mask: Data, width: Int, height: Int, score: Float, seconds: Double) {
        try await run { [self] in try predictNow(try loadModels(), id: id, points: points, labels: labels, box: box) }
    }

    /// The Core ML prompt encoder takes at most 16 points and adds one padding point; the decoder takes at most 15
    /// prompt embeddings: so 14 points including the two box corners. Older clicks are dropped first.
    private static let maxPoints = 14

    private func predictNow(_ m: (encoder: MLModel, prompt: MLModel, decoder: MLModel, name: String), id: String,
                            points: [(Double, Double)], labels: [Int], box: [Double]?) throws -> (mask: Data, width: Int, height: Int, score: Float, seconds: Double) {
        guard let e = embeddings.first(where: { $0.id == id }) else { throw Failure(message: "Image no longer in memory. Click again.") }
        let t0 = Date()
        let keep = Self.maxPoints - (box?.count == 4 ? 2 : 0)
        var pts = Array(points.suffix(keep)), labs = Array(labels.suffix(keep))
        let clicks = Array(zip(pts, labs))
        if let b = box, b.count == 4 {
            // SAM's box prompt: corners with labels 2 (top left) and 3 (bottom right), before the points
            pts.insert((min(b[0], b[2]), min(b[1], b[3])), at: 0); labs.insert(2, at: 0)
            pts.insert((max(b[0], b[2]), max(b[1], b[3])), at: 1); labs.insert(3, at: 1)
        }
        guard !pts.isEmpty else { throw Failure(message: "Missing point.") }

        // prompt encoder: coordinates in the model's square
        let inputs = m.prompt.modelDescription.inputDescriptionsByName
        let pointsName = inputs.keys.first { $0.lowercased().contains("point") } ?? "points"
        let labelsName = inputs.keys.first { $0.lowercased().contains("label") } ?? "labels"
        let side = Double(m.encoder.modelDescription.inputDescriptionsByName.values.first { $0.type == .image }?.imageConstraint?.pixelsWide ?? 1024)
        let pArr = try MLMultiArray(shape: [1, NSNumber(value: pts.count), 2],
                                    dataType: inputs[pointsName]?.multiArrayConstraint?.dataType ?? .float32)
        let lArr = try MLMultiArray(shape: [1, NSNumber(value: pts.count)],
                                    dataType: inputs[labelsName]?.multiArrayConstraint?.dataType ?? .int32)
        for (i, p) in pts.enumerated() {
            pArr[[0, i, 0] as [NSNumber]] = NSNumber(value: p.0 / Double(e.width) * side)
            pArr[[0, i, 1] as [NSNumber]] = NSNumber(value: p.1 / Double(e.height) * side)
            lArr[[0, i] as [NSNumber]] = NSNumber(value: labs[i])
        }
        let prompt = try m.prompt.prediction(from: MLDictionaryFeatureProvider(dictionary: [pointsName: pArr, labelsName: lArr]))

        // mask decoder: inputs by name from the encoder / prompt encoder outputs (sparse_embeddings → sparse_embedding)
        var dict: [String: Any] = [:]
        for name in m.decoder.modelDescription.inputDescriptionsByName.keys {
            if let v = e.features.featureValue(for: name) ?? prompt.featureValue(for: name)
                ?? prompt.featureValue(for: name + "s") ?? e.features.featureValue(for: name + "s") {
                dict[name] = v
            } else { throw Failure(message: "SAM decoder: input \(name) not found.") }
        }
        let out = try m.decoder.prediction(from: MLDictionaryFeatureProvider(dictionary: dict))
        let outNames = Array(m.decoder.modelDescription.outputDescriptionsByName.keys)
        guard let masksName = outNames.first(where: { $0.lowercased().contains("mask") }),
              let masks = out.featureValue(for: masksName)?.multiArrayValue else { throw Failure(message: "SAM decoder returned no masks.") }
        // Apple's decoder gives only SAM's three multimask outputs (not the single-mask one meant for several
        // points), and the best IoU score alone often picks the whole object over a minus click. So: fewest
        // clicks on the wrong side (plus outside / minus inside) first, then the score.
        let scores = outNames.first(where: { $0.lowercased().contains("score") }).flatMap { out.featureValue(for: $0)?.multiArrayValue }
        let count = masks.shape.count == 4 ? masks.shape[1].intValue : 1
        var best = 0, bestKey = (Int.max, -Float.infinity)
        for i in 0 ..< count {
            let misses = clicks.filter { (p, label) in
                let inside = Self.logit(masks, index: i, x: p.0 / Double(e.width), y: p.1 / Double(e.height)) > 0
                return label == 1 ? !inside : label == 0 ? inside : false
            }.count
            let score = scores.map { i < $0.count ? $0[i].floatValue : 0 } ?? 0
            if misses < bestKey.0 || (misses == bestKey.0 && score > bestKey.1) { best = i; bestKey = (misses, score) }
        }
        let mask = Self.upscale(masks, index: best, width: e.width, height: e.height)
        return (mask, e.width, e.height, bestKey.1, Date().timeIntervalSince(t0))
    }

    /// logit of mask `index` at x, y in 0…1 of the picture (nearest low-res cell)
    private static func logit(_ a: MLMultiArray, index: Int, x: Double, y: Double) -> Float {
        let shape = a.shape.map(\.intValue), strides = a.strides.map(\.intValue)
        let (h, w) = (shape[shape.count - 2], shape[shape.count - 1])
        let cx = max(0, min(w - 1, Int(x * Double(w)))), cy = max(0, min(h - 1, Int(y * Double(h))))
        let i = (shape.count == 4 ? index * strides[1] : 0) + cy * strides[strides.count - 2] + cx * strides[strides.count - 1]
        switch a.dataType {
        case .float16: return Float(a.dataPointer.assumingMemoryBound(to: Float16.self)[i])
        case .double: return Float(a.dataPointer.assumingMemoryBound(to: Double.self)[i])
        default: return a.dataPointer.assumingMemoryBound(to: Float.self)[i]
        }
    }

    /// low-res logits [1, n, h, w] of mask `index` → bilinear to width × height, logit > 0 → 255
    private static func upscale(_ a: MLMultiArray, index: Int, width: Int, height: Int) -> Data {
        let shape = a.shape.map(\.intValue), strides = a.strides.map(\.intValue)
        let (h, w) = (shape[shape.count - 2], shape[shape.count - 1])
        let base = shape.count == 4 ? index * strides[1] : 0
        let sy = strides[strides.count - 2], sx = strides[strides.count - 1]
        var logits = [Float](repeating: 0, count: h * w)
        let raw = a.dataPointer
        for y in 0 ..< h {
            for x in 0 ..< w {
                let i = base + y * sy + x * sx
                switch a.dataType {
                case .float16: logits[y * w + x] = Float(raw.assumingMemoryBound(to: Float16.self)[i])
                case .double: logits[y * w + x] = Float(raw.assumingMemoryBound(to: Double.self)[i])
                default: logits[y * w + x] = raw.assumingMemoryBound(to: Float.self)[i]
                }
            }
        }
        var out = Data(count: width * height)
        out.withUnsafeMutableBytes { (o: UnsafeMutableRawBufferPointer) in
            let o = o.bindMemory(to: UInt8.self)
            let fx = Float(w) / Float(width), fy = Float(h) / Float(height)
            for y in 0 ..< height {
                let gy = max(0, min(Float(h - 1), (Float(y) + 0.5) * fy - 0.5))
                let y0 = Int(gy), y1 = min(h - 1, y0 + 1), ty = gy - Float(y0)
                for x in 0 ..< width {
                    let gx = max(0, min(Float(w - 1), (Float(x) + 0.5) * fx - 0.5))
                    let x0 = Int(gx), x1 = min(w - 1, x0 + 1), tx = gx - Float(x0)
                    let top = logits[y0 * w + x0] * (1 - tx) + logits[y0 * w + x1] * tx
                    let bottom = logits[y1 * w + x0] * (1 - tx) + logits[y1 * w + x1] * tx
                    o[y * width + x] = top * (1 - ty) + bottom * ty > 0 ? 255 : 0
                }
            }
        }
        return out
    }
}

// MARK: - Routes

func registerObjectSelectRoutes() {
    ObjectSelector.shared.modelRoots = { [env.modelsRoot] + env.extraModelRoots }
    func failure(_ e: Error) -> Response {
        if let f = e as? ObjectSelector.Failure { return textResponse(f.message, status: .badRequest) }
        return textResponse("Object selection: \(e.localizedDescription)", status: .internalServerError)
    }
    // engine: "sam" (default) or "apple" (?engine= on encode, "engine" in the predict body)
    api(.get, "/comfyswift/objectselect/status") { _, _ in
        var j = try await ObjectSelector.shared.status()
        j["apple"] = await AppleEngine.status()
        return jsonResponse(j)
    }
    api(.post, "/comfyswift/objectselect/encode") { req, _ in
        do {
            let apple = req.formQuery.get("engine") == "apple"
            let body = try await readBody(req, limit: 256 << 20)
            let r = apple ? try await AppleEngine.encode(body) : try await ObjectSelector.shared.encode(body)
            log(String(format: "  Object selection%@: analyzed %d×%d image (%.2f s)", apple ? " (Apple)" : "", r.width, r.height, r.seconds))
            return jsonResponse(["id": r.id, "width": r.width, "height": r.height, "seconds": r.seconds])
        } catch { return failure(error) }
    }
    api(.post, "/comfyswift/objectselect/predict") { req, _ in
        do {
            let body = parseJSON(try await readBody(req)) as? JSON ?? [:]
            guard let id = body["id"] as? String else { return textResponse("Missing id", status: .badRequest) }
            let pts = (body["points"] as? [[Double]] ?? []).compactMap { $0.count == 2 ? ($0[0], $0[1]) : nil }
            let labels = (body["labels"] as? [Any] ?? []).map { ($0 as? NSNumber)?.intValue ?? 1 }
            guard pts.count == labels.count else { return textResponse("Mismatched points and labels", status: .badRequest) }
            let r: (mask: Data, width: Int, height: Int, score: Float, seconds: Double)
            if body["engine"] as? String == "apple" {
                let strokes = (body["strokes"] as? [[[Double]]] ?? []).map { $0.compactMap { $0.count == 2 ? ($0[0], $0[1]) : nil } }
                r = try await AppleEngine.predict(id: id, prompt: ApplePrompt(points: pts, labels: labels, box: body["box"] as? [Double],
                                                                               strokes: strokes))
            } else {
                r = try await ObjectSelector.shared.predict(id: id, points: pts, labels: labels, box: body["box"] as? [Double])
            }
            var headers = HTTPFields()
            headers[.contentType] = "application/octet-stream"
            headers[.cacheControl] = "no-cache"
            headers[HTTPFields.Element.Name("X-Mask-Width")!] = String(r.width)
            headers[HTTPFields.Element.Name("X-Mask-Height")!] = String(r.height)
            headers[HTTPFields.Element.Name("X-Mask-Score")!] = String(format: "%.3f", r.score)
            headers[HTTPFields.Element.Name("X-Mask-Seconds")!] = String(format: "%.3f", r.seconds)
            return Response(status: .ok, headers: headers, body: .init(byteBuffer: ByteBuffer(bytes: r.mask)))
        } catch { return failure(error) }
    }
}

// MARK: - Apple Vision (macOS 27)

// Second engine: Apple's GenerateIterativeSegmentationRequest (Vision, macOS 27). Seed = first positive click, the
// rectangle or scribble strokes; then included / excluded points. macOS downloads the model itself (downloadAssets).
// Every predict builds the request anew from all prompts (stateless, so undo/redo in the editor match). Keeping one
// request object across clicks was tried: same masks for the first clicks, and later clicks were partly ignored.
// Points and rectangles in Vision are normalized 0…1 with the origin at the bottom left.
// Builds with older SDKs too (then Apple simply reports unavailable).

struct ApplePrompt: Sendable {
    var points: [(Double, Double)] = []
    var labels: [Int] = []
    var box: [Double]?
    var strokes: [[(Double, Double)]] = []  // scribble lines in picture pixels
}

#if compiler(>=6.4)
import CoreVideo
import Vision

@available(macOS 27, *)
actor AppleSegmenter {
    static let shared = AppleSegmenter()

    private var images: [(id: String, image: CGImage, handler: ImageRequestHandler)] = []
    private var download: Task<Void, Error>?
    private var downloadError: String?

    private func probe() -> GenerateIterativeSegmentationRequest {
        GenerateIterativeSegmentationRequest(seedPoint: NormalizedPoint(x: 0.5, y: 0.5))
    }

    /// "ready" | "downloading" | "notReady" | "error"
    func state() async -> (state: String, message: String?) {
        if let downloadError { return ("error", downloadError) }
        switch await probe().assetStatus {
        case .ready: return ("ready", nil)
        case .downloading: return ("downloading", nil)
        case .notReady: return (download != nil ? "downloading" : "notReady", nil)
        case .error(let e): return ("error", e.localizedDescription)
        }
    }

    /// starts the model download once; predict waits for it
    func ensureModel() async throws {
        if case .ready = await probe().assetStatus { return }
        if download == nil {
            log("  Object selection: loading Apple segmentation model…")
            let req = probe()
            downloadError = nil
            download = Task {
                let t0 = Date()
                do { try await req.downloadAssets() } catch {
                    await self.failed(error.localizedDescription)
                    throw error
                }
                log(String(format: "  Object selection: Apple model ready (%.1f s)", Date().timeIntervalSince(t0)))
            }
        }
        do { try await download!.value } catch {
            download = nil
            throw ObjectSelector.Failure(message: "Could not load the Apple model: \(error.localizedDescription)")
        }
    }

    private func failed(_ m: String) { downloadError = m }

    func encode(_ data: Data) async throws -> (id: String, width: Int, height: Int, seconds: Double) {
        let t0 = Date()
        guard let src = CGImageSourceCreateWithData(data as CFData, nil),
              let image = CGImageSourceCreateImageAtIndex(src, 0, nil) else { throw ObjectSelector.Failure(message: "Cannot read image.") }
        let id = UUID().uuidString
        images.append((id, image, ImageRequestHandler(image)))
        if images.count > 4 { images.removeFirst() }
        Task { try? await self.ensureModel() }  // download in the background while the user aims
        return (id, image.width, image.height, Date().timeIntervalSince(t0))
    }

    func unload() {
        images.removeAll()
    }

    func predict(id: String, prompt p: ApplePrompt) async throws -> (mask: Data, width: Int, height: Int, score: Float, seconds: Double) {
        guard let img = images.first(where: { $0.id == id }) else {
            throw ObjectSelector.Failure(message: "Image no longer in memory. Click again.")
        }
        try await ensureModel()
        let t0 = Date()
        let (w, h) = (Double(img.image.width), Double(img.image.height))
        func np(_ x: Double, _ y: Double) -> NormalizedPoint {
            NormalizedPoint(x: max(0, min(1, x / w)), y: max(0, min(1, 1 - y / h)))
        }

        // seed: strokes, else box, else the first positive click; then the other clicks in order
        var rest = Array(zip(p.points, p.labels))
        let request: GenerateIterativeSegmentationRequest
        if !p.strokes.isEmpty {
            request = GenerateIterativeSegmentationRequest(
                seedScribbleBuffer: try Self.scribble(p.strokes, width: img.image.width, height: img.image.height))
        } else if let b = p.box, b.count == 4 {
            let (x0, x1) = (min(b[0], b[2]) / w, max(b[0], b[2]) / w)
            let (y0, y1) = (min(b[1], b[3]) / h, max(b[1], b[3]) / h)
            request = GenerateIterativeSegmentationRequest(seedBox: NormalizedRect(x: x0, y: 1 - y1, width: x1 - x0, height: y1 - y0))
        } else if let i = rest.firstIndex(where: { $0.1 == 1 }) {
            let s = rest.remove(at: i).0
            request = GenerateIterativeSegmentationRequest(seedPoint: np(s.0, s.1))
        } else {
            throw ObjectSelector.Failure(message: "With Apple, click the object to add a positive point before removing areas.")
        }
        request.qualityLevel = .accurate
        for (pt, label) in rest {
            if label == 0 { try request.addExcludedPoint(np(pt.0, pt.1)) } else { try request.addIncludedPoint(np(pt.0, pt.1)) }
        }
        guard let obs = try await img.handler.perform(request) else {
            throw ObjectSelector.Failure(message: "Apple Vision found no object here.")
        }
        let mask = try Self.toBytes(obs.cgImage, width: img.image.width, height: img.image.height)
        return (mask, img.image.width, img.image.height, obs.confidence, Date().timeIntervalSince(t0))
    }

    /// mask picture (any size / format) → width × height bytes, > 50 % → 255
    private static func toBytes(_ m: CGImage, width: Int, height: Int) throws -> Data {
        var gray = [UInt8](repeating: 0, count: width * height)
        let ok = gray.withUnsafeMutableBytes { p -> Bool in
            guard let ctx = CGContext(data: p.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width,
                                      space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return false }
            ctx.interpolationQuality = .high
            ctx.draw(m, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard ok else { throw ObjectSelector.Failure(message: "Out of memory.") }
        return Data(gray.map { $0 >= 128 ? 255 : 0 })
    }

    /// strokes → one-channel picture in the image's size. Apple reads the scribble as "painted over the object": thin
    /// lines select only a sliver, so the brush is broad (1/14 of the long side, the same width the editor shows).
    private static func scribble(_ strokes: [[(Double, Double)]], width: Int, height: Int) throws -> CVReadOnlyPixelBuffer {
        var pb: CVPixelBuffer?
        CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_OneComponent8, nil, &pb)
        guard let pb else { throw ObjectSelector.Failure(message: "Out of memory.") }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        guard let ctx = CGContext(data: CVPixelBufferGetBaseAddress(pb), width: width, height: height, bitsPerComponent: 8,
                                  bytesPerRow: CVPixelBufferGetBytesPerRow(pb), space: CGColorSpaceCreateDeviceGray(),
                                  bitmapInfo: CGImageAlphaInfo.none.rawValue) else { throw ObjectSelector.Failure(message: "Out of memory.") }
        ctx.setFillColor(gray: 0, alpha: 1)
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
        // CGContext rows start at the bottom: flip so picture rows match
        ctx.translateBy(x: 0, y: CGFloat(height))
        ctx.scaleBy(x: 1, y: -1)
        ctx.setStrokeColor(gray: 1, alpha: 1)
        ctx.setLineWidth(max(8, CGFloat(max(width, height)) / 14))
        ctx.setLineCap(.round)
        ctx.setLineJoin(.round)
        for s in strokes where !s.isEmpty {
            ctx.beginPath()
            ctx.move(to: CGPoint(x: s[0].0, y: s[0].1))
            for q in s.dropFirst() { ctx.addLine(to: CGPoint(x: q.0, y: q.1)) }
            if s.count == 1 { ctx.addLine(to: CGPoint(x: s[0].0 + 0.5, y: s[0].1)) }
            ctx.strokePath()
        }
        return CVReadOnlyPixelBuffer(unsafeBuffer: pb)
    }
}
#endif

/// Apple engine behind an availability check; everything else in the server stays version-free
enum AppleEngine {
    static var available: Bool {
        #if compiler(>=6.4)
        if #available(macOS 27, *) { return true }
        #endif
        return false
    }

    static func status() async -> JSON {
        #if compiler(>=6.4)
        if #available(macOS 27, *) {
            let s = await AppleSegmenter.shared.state()
            var j: JSON = ["available": true, "state": s.state]
            if let m = s.message { j["message"] = m }
            return j
        }
        #endif
        return ["available": false, "hint": "Apple object selection requires macOS 27."]
    }

    static func encode(_ data: Data) async throws -> (id: String, width: Int, height: Int, seconds: Double) {
        #if compiler(>=6.4)
        if #available(macOS 27, *) { return try await AppleSegmenter.shared.encode(data) }
        #endif
        throw ObjectSelector.Failure(message: "Apple object selection requires macOS 27.")
    }

    static func predict(id: String, prompt: ApplePrompt) async throws -> (mask: Data, width: Int, height: Int, score: Float, seconds: Double) {
        #if compiler(>=6.4)
        if #available(macOS 27, *) { return try await AppleSegmenter.shared.predict(id: id, prompt: prompt) }
        #endif
        throw ObjectSelector.Failure(message: "Apple object selection requires macOS 27.")
    }

    static func unload() {
        #if compiler(>=6.4)
        if #available(macOS 27, *) { Task { await AppleSegmenter.shared.unload() } }
        #endif
    }
}
