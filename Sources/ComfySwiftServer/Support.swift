// Small helpers: JSON, HTTP responses, paths, time.

import Foundation
import Hummingbird
import NIOCore

typealias JSON = [String: Any]

func nowMillis() -> Int { Int(Date().timeIntervalSince1970 * 1000) }

func jsonData(_ value: Any, asciiOnly: Bool = false) -> Data {
    let opts: JSONSerialization.WritingOptions = [.fragmentsAllowed, .withoutEscapingSlashes]
    var data = (try? JSONSerialization.data(withJSONObject: value, options: opts)) ?? Data("null".utf8)
    if asciiOnly {
        // Escape non-ASCII as \uXXXX so the JSON fits a PNG tEXt chunk unchanged.
        var out = ""
        for u in String(decoding: data, as: UTF8.self).utf16 {
            if u < 0x80 { out.unicodeScalars.append(Unicode.Scalar(u)!) } else { out += String(format: "\\u%04x", u) }
        }
        data = Data(out.utf8)
    }
    return data
}

func jsonString(_ value: Any) -> String { String(decoding: jsonData(value), as: UTF8.self) }

func parseJSON(_ data: Data) -> Any? { try? JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed]) }

func jsonResponse(_ value: Any, status: HTTPResponse.Status = .ok) -> Response {
    var headers = HTTPFields()
    headers[.contentType] = "application/json; charset=utf-8"
    headers[.cacheControl] = "no-cache"
    return Response(status: status, headers: headers, body: .init(byteBuffer: ByteBuffer(bytes: jsonData(value))))
}

func dataResponse(_ data: Data, contentType: String, status: HTTPResponse.Status = .ok) -> Response {
    var headers = HTTPFields()
    headers[.contentType] = contentType
    headers[.cacheControl] = "no-cache"
    return Response(status: status, headers: headers, body: .init(byteBuffer: ByteBuffer(bytes: data)))
}

/// WebKit only plays <video> when the server answers byte ranges (206 Partial Content).
func rangedResponse(_ data: Data, contentType: String, range: String?) -> Response {
    var headers = HTTPFields()
    headers[.contentType] = contentType
    headers[.cacheControl] = "no-cache"
    headers[.acceptRanges] = "bytes"
    let n = data.count
    if let range, range.hasPrefix("bytes="), n > 0 {
        let spec = range.dropFirst(6).split(separator: ",").first.map(String.init) ?? ""
        let parts = spec.split(separator: "-", omittingEmptySubsequences: false).map { String($0).trimmingCharacters(in: .whitespaces) }
        var lo = 0, hi = n - 1
        if parts.count == 2 {
            if parts[0].isEmpty, let suffix = Int(parts[1]) { lo = max(0, n - suffix) }
            else {
                lo = Int(parts[0]) ?? 0
                if let h = Int(parts[1]) { hi = min(h, n - 1) }
            }
        }
        guard lo <= hi, lo < n else {
            headers[.contentRange] = "bytes */\(n)"
            return Response(status: .rangeNotSatisfiable, headers: headers, body: .init())
        }
        headers[.contentRange] = "bytes \(lo)-\(hi)/\(n)"
        return Response(status: .partialContent, headers: headers,
                        body: .init(byteBuffer: ByteBuffer(bytes: data.subdata(in: lo ..< hi + 1))))
    }
    return Response(status: .ok, headers: headers, body: .init(byteBuffer: ByteBuffer(bytes: data)))
}

func textResponse(_ text: String, status: HTTPResponse.Status) -> Response {
    dataResponse(Data(text.utf8), contentType: "text/plain; charset=utf-8", status: status)
}

func readBody(_ request: Request, limit: Int = 200 << 20) async throws -> Data {
    var req = request
    let buf = try await req.collectBody(upTo: limit)
    return Data(buf.readableBytesView)
}

func mimeType(for url: URL) -> String {
    switch url.pathExtension.lowercased() {
    case "png": return "image/png"
    case "mp4": return "video/mp4"
    case "webm": return "video/webm"
    case "mov": return "video/quicktime"
    case "wav": return "audio/wav"
    case "mp3": return "audio/mpeg"
    case "jpg", "jpeg": return "image/jpeg"
    case "webp": return "image/webp"
    case "gif": return "image/gif"
    case "json": return "application/json"
    case "txt": return "text/plain"
    default: return "application/octet-stream"
    }
}

/// Resolves `relative` inside `base`; nil if it would escape `base`.
func safeChild(_ base: URL, _ relative: String) -> URL? {
    // lexical: resolve "." and ".." without leaving `base` (standardizedFileURL treats /private/... differently for
    // existing and missing paths, which wrongly rejected new files below such a base)
    var parts: [String] = []
    for c in relative.replacingOccurrences(of: "\\", with: "/").split(separator: "/", omittingEmptySubsequences: true) {
        if c == "." { continue }
        if c == ".." { if parts.isEmpty { return nil }; parts.removeLast(); continue }
        parts.append(String(c))
    }
    return parts.isEmpty ? base : base.appending(path: parts.joined(separator: "/"))
}

extension NSNumber {
    var isBool: Bool { CFGetTypeID(self) == CFBooleanGetTypeID() }
}

func asInt(_ v: Any?) -> Int? {
    if case .int(let i)? = v as? Value { return i }
    if case .float(let d)? = v as? Value { return Int(d) }
    if let n = v as? NSNumber, !n.isBool { return n.intValue }
    if let s = v as? String { return Int(s) }
    return nil
}

func asUInt64(_ v: Any?) -> UInt64? {
    if case .int(let i)? = v as? Value { return i >= 0 ? UInt64(i) : nil }
    if let n = v as? NSNumber, !n.isBool {
        if n.doubleValue < 0 { return nil }
        return n.uint64Value
    }
    if let s = v as? String { return UInt64(s) }
    return nil
}

func asDouble(_ v: Any?) -> Double? {
    if case .float(let d)? = v as? Value { return d }
    if case .int(let i)? = v as? Value { return Double(i) }
    if let n = v as? NSNumber, !n.isBool { return n.doubleValue }
    if let s = v as? String { return Double(s) }
    return nil
}

func asBool(_ v: Any?) -> Bool? {
    if case .int(let i)? = v as? Value { return i != 0 }
    if let n = v as? NSNumber { return n.boolValue }
    if let s = v as? String { return s == "true" }
    return nil
}

func log(_ s: String) {
    let f = DateFormatter()
    f.dateFormat = "HH:mm:ss"
    print("[\(f.string(from: Date()))] \(s)")
    fflush(stdout)
}

// MARK: - Memory measurement

/// The process memory as macOS counts it (Activity Monitor "Memory"), in bytes.
func physFootprint() -> Int {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return kr == KERN_SUCCESS ? Int(info.phys_footprint) : 0
}

/// Samples the footprint every 50 ms and keeps the highest value since the last reset.
final class PeakMonitor: @unchecked Sendable {
    private let lock = NSLock()
    private var peak = 0
    // A sampler can reset the phase counter between sampling and decoding.
    // Preserve each phase's high water mark for the node and the entire job.
    private var jobPeak = 0
    private var nodePeak = 0

    func beginNode() {
        lock.lock(); defer { lock.unlock() }
        peak = physFootprint()
        nodePeak = peak
    }

    func finishNode() -> Int {
        lock.lock(); defer { lock.unlock() }
        let result = max(nodePeak, peak, physFootprint())
        jobPeak = max(jobPeak, result)
        return result
    }

    func beginJob() {
        lock.lock(); defer { lock.unlock() }
        jobPeak = physFootprint()
    }

    func jobHighWaterMark() -> Int {
        lock.lock(); defer { lock.unlock() }
        return max(jobPeak, physFootprint())
    }
    init() {
        let t = Thread { [self] in
            while true {
                let f = physFootprint()
                lock.lock(); peak = max(peak, f); jobPeak = max(jobPeak, f); lock.unlock()
                Thread.sleep(forTimeInterval: 0.05)
            }
        }
        t.name = "peak-monitor"
        t.start()
    }
    /// Returns the peak since the last call and starts a new window.
    func take() -> Int {
        lock.lock(); defer { lock.unlock() }
        let p = max(peak, physFootprint())
        nodePeak = max(nodePeak, p)
        jobPeak = max(jobPeak, p)
        peak = physFootprint()
        return p
    }
}

let peakMonitor = PeakMonitor()

func gbString(_ bytes: Int) -> String { String(format: "%.1f GB", Double(bytes) / 1e9) }

/// Query parameters with HTML form decoding: the browser's URLSearchParams writes spaces as "+", which Hummingbird's
/// queryParameters leaves as "+" (folder "Li Moon" arrived as "Li+Moon" -> 404).
struct FormQuery: Sequence {
    let values: [String: String]
    init(_ raw: String?) {
        var v: [String: String] = [:]
        for pair in (raw ?? "").split(separator: "&", omittingEmptySubsequences: true) {
            let kv = pair.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
            func dec(_ s: Substring) -> String { let p = s.replacingOccurrences(of: "+", with: " "); return p.removingPercentEncoding ?? p }
            let key = dec(kv[0])
            if v[key] == nil { v[key] = kv.count > 1 ? dec(kv[1]) : "" }
        }
        values = v
    }
    func get(_ key: String) -> String? { values[key] }
    func makeIterator() -> Dictionary<String, String>.Iterator { values.makeIterator() }
}

extension Request {
    var formQuery: FormQuery { FormQuery(uri.query) }
}
