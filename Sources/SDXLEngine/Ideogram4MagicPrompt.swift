// Ideogram 4.6 magic prompt: Qwen3-VL-8B (the Ideogram text encoder) with the magic-prompt LoRA turns a short prompt
// into the JSON caption Ideogram 4.6 was trained on (text to image: prompt -> brief -> caption; edit: reference
// images + request -> instruction caption). Follows ComfyUI's Ideogram46MagicPrompt (comfy_extras/nodes_ideogram4.py)
// and Ideogram's own magic prompt (ideogram-oss/ideogram4.6, src/ideogram4/lora_magic_prompt.py, Apache-2.0).

import Foundation
import MLX

public enum Ideogram4MagicPrompt {
    // The system prompts the Ideogram 4.6 magic prompt LoRA was trained with, verbatim.
    static let t2iBrief = "You receive short prompts and expand them into structured image-generation briefs. Output raw JSON only — no fences, no preamble:\n\n{\n  \"aspect_ratio\": \"<W:H>\",\n  \"prompt\": \"<YAML-style structured brief, multi-line string>\"\n}\n\n`aspect_ratio` uses colon notation (`1:1`, `16:9`, `9:16`, `4:5`, `3:2`, etc.); never `\"auto\"`. The `prompt` value is one YAML-style string with these sections in order, joined by `\\n`:\n\n```\nmedium: <photograph | illustration | 3D render | graphic design>\nscene: <one sentence — setting, atmosphere, mood>\nelements:\n  - <subject 1 with key modifiers>\n  - <subject 2 ...>\ntext:\n  - text: '<exact characters>'\n    position: '<placement>'\ndescription: <prose visual treatment — composition, palette, lighting, materials>\n```\n\n`scene`, `elements`, `position` and `description` are always English; only `text:` entry strings follow the brief's language and script. Use `text: []` only when the scene genuinely has none."
    static let t2iCaption = "You are a v4 JSON composer for image generation. Given a brief and an aspect ratio, emit a single bare minified JSON object with these top-level fields in this order:\n\n{\n  \"aspect_ratio\": \"<W:H>\",\n  \"high_level_description\": \"...\",\n  \"compositional_deconstruction\": {\n    \"background\": \"...\",\n    \"elements\": [{\"type\": \"obj\"|\"text\", \"text\": \"...\"?, \"desc\": \"...\"}]\n  }\n}\n\nJSON only — no fences, no extra keys, no bbox field. If the input aspect ratio is a specific `X:Y`, echo it. If it is `auto`, pick one for the brief (default `1:1` when nothing argues for a specific frame; never emit `\"auto\"`). `background` is the scene shell plus atmospheric and ground-surface context; distinct subjects, products, signs, props, and figures live in `elements`. Single subject = single element. On-object text is its own `text` element. Translate, don't elaborate."
    static let edit = "You are an image editing instruction assistant. Given one or more reference images — the\nfirst is the image being edited — their aspect ratios, and a user's edit request, generate\nthe edit specification as a single JSON object. Emit \"target_canvas\" first, as one aspect\nratio string \"W:H\": two positive integers reduced to lowest terms, with width divided by\nheight between 1/6 and 6 inclusive. The user turn lists each reference's ratio in that form;\nwhen the canvas is a reference's shape, copy that reference's listed ratio exactly, and only\nclamp it to 1:6 or 6:1 if it lies outside the range; do not round it or replace it\nwith a more familiar ratio. Choose a ratio yourself only when the\nrequested shape comes from no reference. Then emit \"instruction_caption\" containing a\nhigh_level_instruction string and four lists: content_change_instructions,\ncontent_that_stay_the_same, style_change_instructions, and style_that_stay_the_same. Each\nlist element gives a type and a description. Never emit a bounding box or any coordinate\nfield; state position in words. Describe only the edit the request asks for; you cannot see\nthe edited result.\n"
    // Key orders of the captions the DiT was trained on; the LLM sometimes writes keys in another order.
    static let elementKeys = ["type", "text", "desc", "color_palette"]
    static let instructionKeys = ["high_level_instruction", "content_change_instructions", "content_that_stay_the_same",
                                  "style_change_instructions", "style_that_stay_the_same"]
    /// Training shrank references to this longest side
    public static let referenceMaxSide = 1024

    /// "W:H" in lowest terms, clamped to 1:6 … 6:1 as in training
    public static func aspectRatio(width: Int, height: Int) -> String {
        if width > 6 * height { return "6:1" }
        if height > 6 * width { return "1:6" }
        var a = width, b = height
        while b != 0 { (a, b) = (b, a % b) }
        let d = max(a, 1)
        return "\(width / d):\(height / d)"
    }

    /// LoRA pairs of a magic-prompt file: text model (by module below "model.") and vision tower (below "visual.").
    public static func readLoRA(_ specs: [LoRASpec]) throws -> (text: [String: [LoRAPair]], vision: [String: [LoRAPair]]) {
        var text: [String: [LoRAPair]] = [:], vision: [String: [LoRAPair]] = [:]
        for s in specs {
            for (k, v) in try FlowLoRA.read(s) {
                var key = k
                for p in ["text_encoders.", "qwen3vl_8b.", "transformer."] where key.hasPrefix(p) { key = String(key.dropFirst(p.count)) }
                if key.hasPrefix("visual.") { vision[String(key.dropFirst("visual.".count)), default: []] += v; continue }
                for p in ["model.language_model.", "language_model.", "model."] where key.hasPrefix(p) { key = String(key.dropFirst(p.count)); break }
                text[key, default: []] += v
            }
        }
        return (text, vision)
    }

    /// The prompt as the JSON caption Ideogram 4.6 reads (minified). `generate(system, user text, images)` runs one chat turn.
    /// Text to image: `aspectRatio` "W:H" or "auto". Edit: `references` = original sizes (width, height) of the images.
    public static func expand(prompt: String, aspectRatio: String, references: [(Int, Int)],
                              generate: (_ system: String, _ user: String, _ withImages: Bool) throws -> String) throws -> String {
        func run(_ system: String, _ user: String, _ images: Bool) throws -> [(String, OrderedJSON)] {
            let out = try generate(system, user, images).trimmingCharacters(in: .whitespacesAndNewlines)
            guard case .object(let o)? = OrderedJSON.firstObject(in: out) else {
                throw SDXLError.unsupported("Magic Prompt returned invalid JSON. Try another seed or increase max_length: \(out.prefix(500))")
            }
            return o
        }
        var caption: [(String, OrderedJSON)]
        if !references.isEmpty {
            let ratios = references.enumerated().map { "  image \($0.offset + 1): \(Ideogram4MagicPrompt.aspectRatio(width: $0.element.0, height: $0.element.1))" }
            let out = try run(edit, "REFERENCE IMAGE ASPECT RATIOS:\n" + ratios.joined(separator: "\n") + "\n\nUSER PROMPT:\n" + prompt, true)
            // target_canvas is not read: the output size comes from the latent
            guard case .object(let instruction)? = out.first(where: { $0.0 == "instruction_caption" })?.1 else {
                throw SDXLError.unsupported("Magic Prompt returned no instruction_caption.")
            }
            var ordered: [(String, OrderedJSON)] = []
            for key in instructionKeys {
                guard let value = instruction.first(where: { $0.0 == key })?.1 else { continue }
                if case .array(let entries) = value {
                    ordered.append((key, .array(entries.map { entry in
                        guard case .object(let e) = entry else { return entry }
                        return .object(["type", "desc"].compactMap { k in e.first { $0.0 == k } })
                    })))
                } else { ordered.append((key, value)) }
            }
            caption = [("instruction_caption", .object(ordered))]
        } else {
            let briefOut = try run(t2iBrief, "Aspect ratio: \(aspectRatio)\nPrompt: \(prompt)", false)
            guard let briefValue = briefOut.first(where: { $0.0 == "prompt" })?.1 else {
                throw SDXLError.unsupported("Magic Prompt returned no draft prompt.")
            }
            let brief: String
            if case .string(let s) = briefValue { brief = s } else { brief = briefValue.serialized() }
            caption = try run(t2iCaption, "Aspect ratio: \(aspectRatio)\nPrompt: \(brief)", false)
            caption.removeAll { $0.0 == "aspect_ratio" }
            if let ci = caption.firstIndex(where: { $0.0 == "compositional_deconstruction" }), case .object(var comp) = caption[ci].1,
               let ei = comp.firstIndex(where: { $0.0 == "elements" }), case .array(let elements) = comp[ei].1 {
                comp[ei].1 = .array(elements.map { element in
                    guard case .object(let e) = element else { return element }
                    var keys: [String] = []
                    for k in elementKeys + e.map(\.0) where k != "bbox" && !keys.contains(k) && e.contains(where: { $0.0 == k }) { keys.append(k) }
                    return .object(keys.map { k in (k, e.first { $0.0 == k }!.1) })
                })
                caption[ci].1 = .object(comp)
            }
        }
        return OrderedJSON.object(caption).serialized()
    }
}

// MARK: - Chat generation with images (Qwen3-VL)

extension ZImageTextEncoder {
    /// The same encoder with run-time LoRA pairs on its linear layers (shares all tensors).
    public func withLoRA(_ pairs: [String: [LoRAPair]]) -> ZImageTextEncoder {
        var weights = w
        for (module, p) in pairs {
            guard let base = weights[module + ".weight"] else { continue }
            weights[module + ".weight"] = .lora(base, p)
        }
        return ZImageTextEncoder(copying: self, weights: weights)
    }

    /// A generation-only copy: the LoRA merged into the linear layers and those (and the LM head) as MLX 8-bit
    /// (group 64). Text generation reads every weight once per token, so this about halves the time per token;
    /// the BF16 encoder stays untouched for encoding. COMFYSWIFT_MAGIC_BF16=1: keep BF16 + LoRA at run time.
    public func quantizedForGeneration(_ pairs: [String: [LoRAPair]]) -> ZImageTextEncoder {
        if ProcessInfo.processInfo.environment["COMFYSWIFT_MAGIC_BF16"] == "1" { return withLoRA(pairs) }
        var weights = w
        let t0 = Date()
        for (key, value) in w where key.hasSuffix(".weight") && value.shape.count == 2
            && (key.hasPrefix("layers.") || key == "lm_head.weight") && !key.contains("norm") {
            let module = String(key.dropLast(".weight".count))
            var d = value.dense(.float32)
            for p in pairs[module] ?? [] { d = d + p.delta() }
            let q = MLX.quantized(d.asType(.bfloat16), groupSize: 64, bits: 8)
            let s = StoredWeight.quantized(packed: q.wq, scales: q.scales, biases: q.biases!, groupSize: 64, bits: 8, shape: value.shape)
            s.evaluate()
            weights[key] = s
        }
        if w["lm_head.weight"] == nil, let e = w["embed_tokens.weight"] {
            let q = MLX.quantized(e.dense(.bfloat16), groupSize: 64, bits: 8)
            weights["lm_head.weight"] = .quantized(packed: q.wq, scales: q.scales, biases: q.biases!, groupSize: 64, bits: 8, shape: e.shape)
        }
        Memory.clearCache()
        print(String(format: "    Magic Prompt: prepared 8-bit text model with LoRA (%.1f s)", Date().timeIntervalSince(t0)))
        return ZImageTextEncoder(copying: self, weights: weights)
    }

    /// One chat turn: `text` is the full chat text (system, user with one vision block per image, assistant start).
    public func chat(_ text: String, images: [MLXArray], vision: Qwen3VLVision?, maxTokens: Int, sampling: TextSampling,
                     progress: (Int, Int) -> Bool) throws -> String {
        let stops = Set(["<|im_end|>", "<|endoftext|>"].compactMap { tokenizer.token($0) })
        var cache = [(MLXArray, MLXArray)?](repeating: nil, count: layers)
        var logits: MLXArray, pos: Int
        let t0 = Date()
        var tVision: Double = 0
        if images.isEmpty {
            let ids = tokenizer.encode(text)
            logits = generateStep(ids, start: 0, cache: &cache)
            pos = ids.count
        } else {
            guard let vision else { throw SDXLError.unsupported("Missing vision encoder.") }
            let g = groundedInputs(text: text, images: images, vision: vision)
            eval(g.x)
            tVision = Date().timeIntervalSince(t0)
            logits = groundedPrefill(g, cache: &cache)
            pos = g.nextPosition
        }
        let tPrefill = Date().timeIntervalSince(t0)
        var rng = SplitMix64(seed: sampling.seed)
        var out: [Int32] = []
        defer {
            let total = Date().timeIntervalSince(t0)
            print(String(format: "    Magic Prompt turn: images %.1f s, prompt %d tokens %.1f s, %d new tokens %.1f s (%.1f/s)",
                         tVision, pos - out.count, tPrefill - tVision, out.count, total - tPrefill, Double(out.count) / max(total - tPrefill, 1e-3)))
        }
        for step in 0 ..< maxTokens {
            let l = logits.asArray(Float.self)
            let next = sampling.doSample && sampling.temperature > 0 ? MossTextEncoder.sample(l, sampling, &rng) : Int32(l.indices.max { l[$0] < l[$1] }!)
            out.append(next)
            if stops.contains(next) { break }
            if !progress(step + 1, maxTokens) { throw SDXLError.interrupted }
            logits = generateStep([next], start: pos, cache: &cache)
            pos += 1
        }
        if let last = out.last, stops.contains(last) { out.removeLast() }
        return tokenizer.decode(out)
    }

    /// Prefill of an image-grounded prompt into the KV cache; next-token logits (FP32).
    func groundedPrefill(_ g: GroundedInputs, cache: inout [(MLXArray, MLXArray)?]) -> MLXArray {
        var x = g.x
        let l = g.ids.count
        func rope(_ v: MLXArray) -> MLXArray {
            let fv = v.asType(.float32), halves = fv.split(parts: 2, axis: -1)
            return (fv * g.rc + concatenated([-halves[1], halves[0]], axis: -1) * g.rs).asType(v.dtype)
        }
        for i in 0 ..< layers {
            let p = "layers.\(i)."
            let h = rmsNormF32(x, w.vector(p + "input_layernorm.weight"))
            let q = rope(rmsNormF32(w.linear(h, p + "self_attn.q_proj").reshaped(1, l, heads, headDim), w.vector(p + "self_attn.q_norm.weight")).transposed(0, 2, 1, 3))
            let k = rope(rmsNormF32(w.linear(h, p + "self_attn.k_proj").reshaped(1, l, kvHeads, headDim), w.vector(p + "self_attn.k_norm.weight")).transposed(0, 2, 1, 3))
            let v = w.linear(h, p + "self_attn.v_proj").reshaped(1, l, kvHeads, headDim).transposed(0, 2, 1, 3)
            cache[i] = (k, v)
            let a = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(headDim).squareRoot(), mask: .causal)
            x = x + w.linear(a.transposed(0, 2, 1, 3).reshaped(1, l, -1), p + "self_attn.o_proj")
            let y = rmsNormF32(x, w.vector(p + "post_attention_layernorm.weight"))
            x = x + w.linear(siluF(w.linear(y, p + "mlp.gate_proj")) * w.linear(y, p + "mlp.up_proj"), p + "mlp.down_proj")
            if i < g.deep.count { x = x + g.deep[i] }
            eval(x, k, v)
        }
        let last = rmsNormF32(x[0..., (l - 1)...], w.vector("norm.weight"))
        let head = w["lm_head.weight"] ?? w["embed_tokens.weight"]!
        let logits = head.linear(last).reshaped(-1).asType(.float32)
        eval(logits)
        return logits
    }

    /// Ideogram 4.6 magic prompt with this encoder (`withLoRA` already applied); images RGB [H, W, 3] in [0, 1],
    /// already shrunk to at most 1024 px; `sizes` their original (width, height).
    public func ideogram46MagicPrompt(_ prompt: String, aspectRatio: String, images: [MLXArray], sizes: [(Int, Int)],
                                      vision: Qwen3VLVision?, maxTokens: Int, sampling: TextSampling,
                                      progress: (Int, Int) -> Bool) throws -> String {
        try Ideogram4MagicPrompt.expand(prompt: prompt, aspectRatio: aspectRatio, references: sizes) { system, user, withImages in
            let blocks = withImages ? String(repeating: "<|vision_start|><|image_pad|><|vision_end|>", count: images.count) : ""
            let text = "<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n" + blocks + user + "<|im_end|>\n<|im_start|>assistant\n"
            return try chat(text, images: withImages ? images : [], vision: vision, maxTokens: maxTokens, sampling: sampling, progress: progress)
        }
    }
}

// MARK: - JSON that keeps key order (Python dicts do; the captions depend on it)

public indirect enum OrderedJSON {
    case object([(String, OrderedJSON)])
    case array([OrderedJSON])
    case string(String)
    case literal(String)  // number, true, false, null as written

    /// The first complete JSON object in `text` (like ComfyUI's extract_first_json_object).
    public static func firstObject(in text: String) -> OrderedJSON? {
        let chars = Array(text.unicodeScalars)
        for (i, c) in chars.enumerated() where c == "{" {
            var p = Parser(s: chars, i: i)
            if let v = p.value(), case .object = v { return v }
        }
        return nil
    }

    struct Parser {
        let s: [Unicode.Scalar]
        var i: Int
        mutating func ws() { while i < s.count, [" ", "\n", "\r", "\t"].contains(s[i]) { i += 1 } }
        mutating func value() -> OrderedJSON? {
            ws()
            guard i < s.count else { return nil }
            switch s[i] {
            case "{":
                i += 1; var out: [(String, OrderedJSON)] = []
                ws(); if i < s.count, s[i] == "}" { i += 1; return .object(out) }
                while true {
                    ws(); guard let k = string() else { return nil }
                    ws(); guard i < s.count, s[i] == ":" else { return nil }
                    i += 1
                    guard let v = value() else { return nil }
                    if let j = out.firstIndex(where: { $0.0 == k }) { out[j].1 = v } else { out.append((k, v)) }
                    ws(); guard i < s.count else { return nil }
                    if s[i] == "," { i += 1; continue }
                    if s[i] == "}" { i += 1; return .object(out) }
                    return nil
                }
            case "[":
                i += 1; var out: [OrderedJSON] = []
                ws(); if i < s.count, s[i] == "]" { i += 1; return .array(out) }
                while true {
                    guard let v = value() else { return nil }
                    out.append(v)
                    ws(); guard i < s.count else { return nil }
                    if s[i] == "," { i += 1; continue }
                    if s[i] == "]" { i += 1; return .array(out) }
                    return nil
                }
            case "\"":
                return string().map { .string($0) }
            default:
                let start = i
                while i < s.count, "+-0123456789.eEtruefalsn".unicodeScalars.contains(s[i]) { i += 1 }
                let lit = String(String.UnicodeScalarView(s[start ..< i]))
                if ["true", "false", "null"].contains(lit) || Double(lit) != nil { return .literal(lit) }
                return nil
            }
        }
        mutating func string() -> String? {
            guard i < s.count, s[i] == "\"" else { return nil }
            i += 1
            var out = String.UnicodeScalarView()
            while i < s.count {
                let c = s[i]; i += 1
                if c == "\"" { return String(out) }
                if c.value < 0x20 { return nil }  // Python's strict decoder rejects raw control characters
                if c != "\\" { out.append(c); continue }
                guard i < s.count else { return nil }
                let e = s[i]; i += 1
                switch e {
                case "\"": out.append("\""); case "\\": out.append("\\"); case "/": out.append("/")
                case "b": out.append("\u{8}"); case "f": out.append("\u{c}"); case "n": out.append("\n")
                case "r": out.append("\r"); case "t": out.append("\t")
                case "u":
                    guard let u = hex4() else { return nil }
                    if (0xD800 ..< 0xDC00).contains(u), i + 1 < s.count, s[i] == "\\", s[i + 1] == "u" {
                        i += 2
                        guard let lo = hex4(), (0xDC00 ..< 0xE000).contains(lo) else { return nil }
                        out.append(Unicode.Scalar(0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00))!)
                    } else { out.append(Unicode.Scalar(u) ?? "\u{FFFD}") }
                default: return nil
                }
            }
            return nil
        }
        mutating func hex4() -> UInt32? {
            guard i + 4 <= s.count, let v = UInt32(String(String.UnicodeScalarView(s[i ..< i + 4])), radix: 16) else { return nil }
            i += 4
            return v
        }
    }

    /// Minified like Python's json.dumps(ensure_ascii=False, separators=(",", ":")).
    public func serialized() -> String {
        switch self {
        case .object(let o): return "{" + o.map { Self.quote($0.0) + ":" + $0.1.serialized() }.joined(separator: ",") + "}"
        case .array(let a): return "[" + a.map { $0.serialized() }.joined(separator: ",") + "]"
        case .string(let s): return Self.quote(s)
        case .literal(let l): return l
        }
    }

    static func quote(_ s: String) -> String {
        var out = "\""
        for c in s.unicodeScalars {
            switch c {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            case "\u{8}": out += "\\b"
            case "\u{c}": out += "\\f"
            default:
                if c.value < 0x20 { out += String(format: "\\u%04x", c.value) } else { out.unicodeScalars.append(c) }
            }
        }
        return out + "\""
    }
}
