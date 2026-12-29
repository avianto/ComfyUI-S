import Foundation

/// Comfy's MP4 reader expects UTF-8 "mdta" keys in moov/udta/meta. AVAssetWriter
/// discards custom QuickTime keys for .mp4. Extend only the final movie box of
/// our own non-fragmented export, without reading or moving audio/video samples.
public enum MP4Metadata {
    private enum Failure: LocalizedError {
        case layout, size
        var errorDescription: String? {
            switch self {
            case .layout: return "Cannot embed workflow in this MP4 layout."
            case .size: return "The workflow is too large to embed in an MP4."
            }
        }
    }

    private static func word(_ n: Int) -> Data {
        withUnsafeBytes(of: UInt32(n).bigEndian) { Data($0) }
    }

    private static func box(_ type: String, _ body: Data) -> Data {
        word(8 + body.count) + Data(type.utf8) + body
    }

    private static func userData(_ tags: [String: String]) throws -> Data {
        // Leave space for the headers within the editor's 64 MiB parser limit.
        guard tags.keys.allSatisfy({ $0 == "prompt" || $0 == "workflow" }),
              tags.values.reduce(0, { $0 + $1.utf8.count }) < 63 * 1024 * 1024 else { throw Failure.size }
        var keys = word(0) + word(tags.count)
        var items = Data()
        for (index, key) in tags.keys.sorted().enumerated() {
            keys += box("mdta", Data(key.utf8))
            let value = box("data", word(1) + word(0) + Data(tags[key]!.utf8))
            items += word(8 + value.count) + word(index + 1) + value
        }
        let handler = box("hdlr", word(0) + word(0) + Data("mdta".utf8) + Data(count: 13))
        let meta = word(0) + handler + box("keys", keys) + box("ilst", items)
        return box("udta", box("meta", meta))
    }

    public static func append(_ tags: [String: String], to url: URL) throws {
        let data = try userData(tags)
        let file = try FileHandle(forUpdating: url)
        defer { try? file.close() }
        let end = try file.seekToEnd()
        var shortHeaders: [(UInt64, Data)] = []
        var pos: UInt64 = 0
        while end - pos >= 8 {
            try file.seek(toOffset: pos)
            guard let header = try file.read(upToCount: 16), header.count >= 8 else { throw Failure.layout }
            let type = String(decoding: header[4..<8], as: UTF8.self)
            let extended = header.prefix(4).elementsEqual(word(1))
            guard !extended || header.count == 16 else { throw Failure.layout }
            let bytes = extended ? header[8..<16] : header[0..<4]
            let size = bytes.reduce(UInt64(0)) { ($0 << 8) | UInt64($1) }
            guard size >= (extended ? 16 : 8), size <= end - pos else { throw Failure.layout }
            if type == "moov" {
                guard !extended, pos + size == end else { throw Failure.layout }
                let length = Int(size) + data.count
                guard length <= Int(UInt32.max) else { throw Failure.size }
                for (offset, replacement) in shortHeaders {
                    try file.seek(toOffset: offset)
                    try file.write(contentsOf: replacement)
                }
                try file.seek(toOffset: end)
                try file.write(contentsOf: data)
                try file.seek(toOffset: pos)
                try file.write(contentsOf: word(length))
                return
            }
            // Small files also open in readers that only understand 32-bit box sizes.
            // Replace the extended header with two ordinary headers of the same total length.
            if type == "mdat", extended, size <= UInt32.max {
                shortHeaders.append((pos, box("free", Data()) + word(Int(size) - 8) + Data("mdat".utf8)))
            }
            pos += size
        }
        throw Failure.layout
    }
}
