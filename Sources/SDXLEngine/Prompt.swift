// ComfyUI-compatible prompt handling for SDXL: emphasis weights like (word:1.2), ((word)), \( escapes,
// and prompts longer than 77 tokens split into 77-token chunks (same rules as comfy/sd1_clip.py).

import Foundation
import MLX

enum PromptParser {
    /// comfy escape_important / unescape_important
    static func escape(_ s: String) -> String {
        s.replacingOccurrences(of: "\\)", with: "\u{0}\u{1}").replacingOccurrences(of: "\\(", with: "\u{0}\u{2}")
    }
    static func unescape(_ s: String) -> String {
        s.replacingOccurrences(of: "\u{0}\u{1}", with: ")").replacingOccurrences(of: "\u{0}\u{2}", with: "(")
    }

    /// comfy parse_parentheses: splits top-level "(...)" groups from plain text.
    static func parseParentheses(_ s: String) -> [String] {
        var result: [String] = []
        var current = ""
        var level = 0
        for ch in s {
            if ch == "(" {
                if level == 0 {
                    if !current.isEmpty { result.append(current) }
                    current = "("
                } else {
                    current.append(ch)
                }
                level += 1
            } else if ch == ")" {
                level -= 1
                if level == 0 {
                    result.append(current + ")")
                    current = ""
                } else {
                    current.append(ch)
                }
            } else {
                current.append(ch)
            }
        }
        if !current.isEmpty { result.append(current) }
        return result
    }

    /// comfy token_weights: "(a:1.3)" sets the weight, a bare "(a)" multiplies by 1.1, nesting multiplies.
    static func tokenWeights(_ s: String, _ weight: Double) -> [(String, Double)] {
        var out: [(String, Double)] = []
        for part in parseParentheses(s) {
            if part.count >= 2, part.first == "(", part.last == ")" {
                var inner = String(part.dropFirst().dropLast())
                var w = weight * 1.1
                if let colon = inner.lastIndex(of: ":"), colon > inner.startIndex {
                    if let v = Double(inner[inner.index(after: colon)...].trimmingCharacters(in: .whitespaces)) {
                        w = v
                        inner = String(inner[..<colon])
                    }
                }
                out += tokenWeights(inner, w)
            } else {
                out.append((part, weight))
            }
        }
        return out
    }

    /// Splits a prompt into CLIP chunks of 77 (start + up to 75 tokens + end + padding), like ComfyUI.
    /// Returns per chunk the token ids and weights; padding uses `pad`.
    static func chunks(_ text: String, tokenizer: CLIPTokenizer, pad: Int32) -> [[(Int32, Float)]] {
        let maxLength = 77, maxWordLength = 8
        let start = Int32(tokenizer.bosToken), end = Int32(tokenizer.eosToken)
        var groups: [[(Int32, Float)]] = []
        for (segment, weight) in tokenWeights(escape(text), 1.0) {
            let ids = tokenizer.tokenizeContent(unescape(segment))
            if !ids.isEmpty { groups.append(ids.map { ($0, Float(weight)) }) }
        }

        var batches: [[(Int32, Float)]] = [[(start, 1)]]
        for var group in groups {
            let isLarge = group.count >= maxWordLength
            while !group.isEmpty {
                var batch = batches[batches.count - 1]
                if group.count + batch.count > maxLength - 1 {
                    let remaining = maxLength - batch.count - 1
                    if isLarge {
                        // long groups are split across the chunk boundary
                        batch += group.prefix(remaining)
                        batch.append((end, 1))
                        group = Array(group.dropFirst(remaining))
                    } else {
                        // short groups move to the next chunk as a whole
                        batch.append((end, 1))
                        batch += Array(repeating: (pad, Float(1)), count: remaining)
                    }
                    batches[batches.count - 1] = batch
                    batches.append([(start, 1)])
                } else {
                    batch += group
                    batches[batches.count - 1] = batch
                    group = []
                }
            }
        }
        var last = batches[batches.count - 1]
        last.append((end, 1))
        if last.count < maxLength { last += Array(repeating: (pad, Float(1)), count: maxLength - last.count) }
        batches[batches.count - 1] = last
        return batches
    }
}

extension SDXLModel {
    /// Encodes one text encoder ComfyUI-style: all chunks (plus an empty prompt when weights are used) in one batch,
    /// weighted tokens blended against the empty encoding, chunks joined along the token axis.
    func encodeWeighted(_ text: String, model: CLIPTextModel, padWithEnd: Bool, layer: Int? = nil) -> (context: MLXArray, pooled: MLXArray) {
        let pad: Int32 = padWithEnd ? Int32(tokenizer.eosToken) : 0
        let chunks = PromptParser.chunks(text, tokenizer: tokenizer, pad: pad)
        let hasWeights = chunks.contains { $0.contains { $0.1 != 1 } }
        var rows = chunks.map { $0.map(\.0) }
        if hasWeights {
            // comfy gen_empty_tokens: start, end, then padding
            rows.append([Int32(tokenizer.bosToken), Int32(tokenizer.eosToken)] + Array(repeating: pad, count: 75))
        }
        let out = model(MLXArray(rows.flatMap { $0 }).reshaped(rows.count, 77))
        // default: penultimate layer; ComfyUI CLIPSetLastLayer: hidden layer `layer` (-1 = last), beyond the depth: final output
        let hidden: MLXArray
        if let layer {
            hidden = abs(layer) > out.hiddenStates.count ? out.lastHiddenState : out.hiddenStates[out.hiddenStates.count + layer]
        } else {
            hidden = out.hiddenStates.dropLast().last!
        }
        var parts: [MLXArray] = []
        for k in 0 ..< chunks.count {
            var z = hidden[k ..< k + 1]
            if hasWeights {
                let empty = hidden[(rows.count - 1) ..< rows.count]
                let w = MLXArray(chunks[k].map(\.1)).reshaped(1, 77, 1).asType(z.dtype)
                z = (z - empty) * w + empty
            }
            parts.append(z)
        }
        return (concatenated(parts, axis: 1), out.pooledOutput[0 ..< 1])
    }
}
