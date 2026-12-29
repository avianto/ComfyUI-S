import Foundation

/// A pipe read can split a UTF-8 character or contain several messages.
/// A leading carriage return marks a transient progress line for both log views.
public struct ServerLogLines {
    private var partial = Data()
    public init() {}

    public mutating func read(_ data: Data) -> [(text: String, live: Bool)] {
        var lines: [(String, Bool)] = []
        func finish() {
            let live = partial.first == 13
            if partial.last == 13 { partial.removeLast() }
            lines.append((String(decoding: partial.dropFirst(live ? 1 : 0), as: UTF8.self), live))
            partial.removeAll(keepingCapacity: true)
        }
        for byte in data {
            if byte == 10 { finish() }
            else {
                partial.append(byte)
                if partial.count >= 262144 { finish() }
            }
        }
        return lines
    }
}
