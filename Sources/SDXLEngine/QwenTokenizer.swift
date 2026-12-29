// Byte-level BPE tokenizer for Qwen tokenizer.json files (Qwen2/2.5/3/3.5 style): added special tokens,
// NFC, the Qwen split regex, GPT-2 byte mapping and ranked merges. No Python, no external packages.

import Foundation

public final class QwenTokenizer {
    private let vocab: [String: Int32]
    private let ranks: [String: Int]
    private let added: [(String, Int32)]  // longest first
    private let regex: NSRegularExpression
    private let byteToChar: [Character]
    private var cache: [String: [Int32]] = [:]

    public convenience init(tokenizerJSON url: URL) throws {
        guard let obj = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any],
              let model = obj["model"] as? [String: Any],
              let vocab = model["vocab"] as? [String: Int], !vocab.isEmpty,
              vocab.values.allSatisfy({ $0 >= 0 && $0 <= Int(Int32.max) }),
              let merges = model["merges"] as? [Any] else {
            throw SDXLError.unsupported("Expected a Qwen BPE tokenizer.")
        }
        let added = ((obj["added_tokens"] as? [[String: Any]]) ?? []).compactMap { t -> (String, Int32)? in
            guard let c = t["content"] as? String, !c.isEmpty, let id = t["id"] as? Int, id >= 0,
                  let value = Int32(exactly: id) else { return nil }
            return (c, value)
        }
        var pattern: String?
        if let pre = obj["pre_tokenizer"] as? [String: Any], let seq = pre["pretokenizers"] as? [[String: Any]],
           let split = seq.first(where: { $0["type"] as? String == "Split" }),
           let p = (split["pattern"] as? [String: Any])?["Regex"] as? String {
            pattern = p
        }
        try self.init(vocab: vocab, merges: merges, added: added, pattern: pattern)
    }

    /// Hugging Face slow-tokenizer folder: vocab.json, merges.txt, tokenizer_config.json (added_tokens_decoder).
    public convenience init(directory: URL) throws {
        let json = directory.appending(path: "tokenizer.json")
        if FileManager.default.fileExists(atPath: json.path) { try self.init(tokenizerJSON: json); return }
        let vocab = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appending(path: "vocab.json"))) as! [String: Int]
        let mergesText = try String(contentsOf: directory.appending(path: "merges.txt"), encoding: .utf8)
        let merges: [Any] = mergesText.split(separator: "\n").filter { !$0.hasPrefix("#version") && !$0.isEmpty }.map { String($0) }
        var added: [(String, Int32)] = []
        if let d = try? Data(contentsOf: directory.appending(path: "tokenizer_config.json")),
           let cfg = try JSONSerialization.jsonObject(with: d) as? [String: Any],
           let dec = cfg["added_tokens_decoder"] as? [String: [String: Any]] {
            for (id, t) in dec { if let c = t["content"] as? String, let i = Int32(id) { added.append((c, i)) } }
        }
        try self.init(vocab: vocab, merges: merges, added: added, pattern: nil)
    }

    init(vocab v: [String: Int], merges: [Any], added addedTokens: [(String, Int32)], pattern custom: String?) throws {
        vocab = v.mapValues { Int32($0) }
        var r: [String: Int] = [:]
        for (i, m) in merges.enumerated() {
            if let pair = m as? [String], pair.count == 2 { r[pair[0] + " " + pair[1]] = i } else if let s = m as? String { r[s] = i }
        }
        ranks = r
        added = addedTokens.sorted { $0.0.count > $1.0.count }
        let pattern = custom ?? #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
        regex = try NSRegularExpression(pattern: pattern)
        // GPT-2 bytes_to_unicode
        var bs = Array(33 ... 126) + Array(161 ... 172) + Array(174 ... 255)
        var cs = bs
        var n = 0
        for b in 0 ..< 256 where !bs.contains(b) {
            bs.append(b); cs.append(256 + n); n += 1
        }
        var table = [Character](repeating: " ", count: 256)
        for (b, c) in zip(bs, cs) { table[b] = Character(Unicode.Scalar(c)!) }
        byteToChar = table
    }

    private lazy var idToToken: [Int32: String] = {
        var d: [Int32: String] = [:]
        for (k, v) in vocab { d[v] = k }
        for (k, v) in added { d[v] = k }
        return d
    }()
    private lazy var charToByte: [Character: UInt8] = {
        var d: [Character: UInt8] = [:]
        for (b, c) in byteToChar.enumerated() { d[c] = UInt8(b) }
        return d
    }()

    /// Token ids back to text (byte-level BPE; added tokens stay as written).
    public func decode(_ ids: [Int32]) -> String {
        var bytes: [UInt8] = []
        let addedSet = Set(added.map(\.1))
        for id in ids {
            guard let t = idToToken[id] else { continue }
            if addedSet.contains(id) { bytes += Array(t.utf8); continue }
            for ch in t { if let b = charToByte[ch] { bytes.append(b) } }
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    public func token(_ s: String) -> Int32? { vocab[s] ?? added.first { $0.0 == s }?.1 }

    public func encode(_ text: String) -> [Int32] {
        var out: [Int32] = []
        var rest = Substring(text)
        // Split on added (special) tokens first
        while !rest.isEmpty {
            var earliest: (range: Range<Substring.Index>, id: Int32)?
            for (content, id) in added {
                if let r = rest.range(of: content), earliest == nil || r.lowerBound < earliest!.range.lowerBound {
                    earliest = (r, id)
                }
            }
            guard let e = earliest else { out += encodeOrdinary(String(rest)); break }
            if e.range.lowerBound > rest.startIndex { out += encodeOrdinary(String(rest[..<e.range.lowerBound])) }
            out.append(e.id)
            rest = rest[e.range.upperBound...]
        }
        return out
    }

    private func encodeOrdinary(_ text: String) -> [Int32] {
        let s = text.precomposedStringWithCanonicalMapping as NSString
        var out: [Int32] = []
        for m in regex.matches(in: s as String, range: NSRange(location: 0, length: s.length)) {
            let piece = s.substring(with: m.range)
            let mapped = String(piece.utf8.map { byteToChar[Int($0)] })
            if let c = cache[mapped] { out += c; continue }
            let ids = bpe(mapped).compactMap { vocab[$0] }
            cache[mapped] = ids
            out += ids
        }
        return out
    }

    private func bpe(_ word: String) -> [String] {
        var parts = word.map { String($0) }
        if parts.count < 2 { return parts }
        while true {
            var best: (rank: Int, index: Int)?
            for i in 0 ..< parts.count - 1 {
                if let r = ranks[parts[i] + " " + parts[i + 1]], best == nil || r < best!.rank { best = (r, i) }
            }
            guard let b = best else { break }
            let a = parts[b.index], c = parts[b.index + 1]
            var merged: [String] = []
            var i = 0
            while i < parts.count {
                if i < parts.count - 1 && parts[i] == a && parts[i + 1] == c {
                    merged.append(a + c); i += 2
                } else {
                    merged.append(parts[i]); i += 1
                }
            }
            parts = merged
            if parts.count == 1 { break }
        }
        return parts
    }
}
