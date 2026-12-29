// Builds the tiny Core ML programs for the Neural Engine matmul directly in Swift (no Python, no coremltools):
// a compiled model folder (.mlmodelc) holds the MIL program as text (model.mil) and a small binary description
// (coremldata.bin: fixed header + protobuf ModelDescription with input/output names, shapes and types).
//
// Program: w int8 [1,1,N,K], x int8 [1,1,M,K] -> per K piece: dequantize (scalar 1/sqrt(K)) -> matmul (transpose_y)
// -> sum of pieces -> fp16 [1,1,M,N] named "mm".

import Foundation

public enum AneProgram {
    /// K pieces: the ANE gets slow for long reductions; split only when M is large enough to pay for it.
    public static func pieces(k: Int, m: Int) -> Int {
        if m < 512 { return 1 }
        let kmax = Int(ProcessInfo.processInfo.environment["ANE_KMAX"] ?? "3072") ?? 3072
        for p in 1 ... 16 where k % p == 0 && k / p <= kmax && (k / p) % 64 == 0 { return p }
        return 1
    }

    /// Input formats: q = int8 weights and int8 activations (fastest, activations lose precision),
    /// w = int8 weights and fp16 activations, h = fp16 both.
    public enum Mode: String { case q, w, h }

    /// Scale the program applies to the int8 weights. q: 1/sqrt(K) on both sides (product 1/K).
    /// w: a power of two near 1/(32·sqrt(K)), so the fp16 result stays near the real output range.
    public static func weightScale(k: Int, mode: Mode) -> Double {
        mode == .q ? 1 / Double(k).squareRoot() : pow(2, -(log2(32 * Double(k).squareRoot())).rounded())
    }

    static func mil(n: Int, k: Int, m: Int, pieces p: Int, mode: Mode) -> String {
        let kp = k / p
        let wType = mode == .h ? "fp16" : "int8", xType = mode == .q ? "int8" : "fp16"
        let sw = String(format: "%a", weightScale(k: k, mode: mode)), sx = String(format: "%a", 1 / Double(k).squareRoot())
        func t(_ dt: String, _ s: [Int]) -> String { "tensor<\(dt), [\(s.map(String.init).joined(separator: ", "))]>" }
        func ints(_ v: [Int]) -> String { "\(t("int32", [v.count]))([\(v.map(String.init).joined(separator: ", "))])" }
        var ops: [String] = []
        func op(_ type: String, _ name: String, _ expr: String) {
            ops.append("\(type) \(name) = \(expr)[name = string(\"\(name)\")];")
        }
        func cst(_ type: String, _ name: String, _ val: String) {
            ops.append("\(type) \(name) = const()[name = string(\"\(name)\"), val = \(val)];")
        }
        var outs: [String] = []
        for i in 0 ..< p {
            let b = [0, 0, 0, i * kp]
            var wi = "w", xi = "x"
            if p > 1 {
                cst(t("int32", [4]), "b\(i)", ints(b))
                cst(t("int32", [4]), "ws\(i)", ints([1, 1, n, kp]))
                cst(t("int32", [4]), "xs\(i)", ints([1, 1, m, kp]))
                op(t(wType, [1, 1, n, kp]), "w\(i)", "slice_by_size(begin = b\(i), size = ws\(i), x = w)")
                op(t(xType, [1, 1, m, kp]), "x\(i)", "slice_by_size(begin = b\(i), size = xs\(i), x = x)")
                wi = "w\(i)"; xi = "x\(i)"
            }
            if xType == "int8" {
                cst("fp16", "sx\(i)", "fp16(\(sx))")
                op(t("fp16", [1, 1, m, kp]), "xd\(i)", "dequantize(input = \(xi), scale = sx\(i))")
                xi = "xd\(i)"
            }
            if wType == "int8" {
                cst("fp16", "sw\(i)", "fp16(\(sw))")
                op(t("fp16", [1, 1, n, kp]), "wd\(i)", "dequantize(input = \(wi), scale = sw\(i))")
                wi = "wd\(i)"
            }
            cst("bool", "ty\(i)", "bool(true)")
            cst("bool", "tx\(i)", "bool(false)")
            op(t("fp16", [1, 1, m, n]), "mm\(i)", "matmul(transpose_x = tx\(i), transpose_y = ty\(i), x = \(xi), y = \(wi))")
            outs.append("mm\(i)")
        }
        var acc = outs[0]
        for i in 1 ..< max(p, 1) {
            op(t("fp16", [1, 1, m, n]), "acc\(i)", "add(x = \(acc), y = \(outs[i]))")
            acc = "acc\(i)"
        }
        op(t("fp16", [1, 1, m, n]), "mm", "identity(x = \(acc))")
        return program([Port(name: "w", shape: [1, 1, n, k], int8: wType == "int8"), Port(name: "x", shape: [1, 1, m, k], int8: xType == "int8")],
                       ops, output: "mm")
    }

    // MARK: protobuf (just enough for ModelDescription)

    static func varint(_ v: Int) -> [UInt8] {
        var v = UInt64(v), out: [UInt8] = []
        repeat { var b = UInt8(v & 0x7F); v >>= 7; if v != 0 { b |= 0x80 }; out.append(b) } while v != 0
        return out
    }
    static func field(_ num: Int, _ bytes: [UInt8]) -> [UInt8] { varint(num << 3 | 2) + varint(bytes.count) + bytes }
    static func feature(_ name: String, shape: [Int], dataType: Int) -> [UInt8] {
        let packed = shape.flatMap { varint($0) }
        let multiArray = field(1, packed) + varint(2 << 3) + varint(dataType)
        return field(1, Array(name.utf8)) + field(3, field(5, multiArray))
    }

    /// Program input or output: name, shape, int8 (else fp16).
    public struct Port { let name: String; let shape: [Int]; let int8: Bool }

    static func description(inputs: [Port], outputs: [Port]) -> Data {
        let int8 = 0x20008, fp16 = 0x10010  // ArrayFeatureType.ArrayDataType
        let pb = inputs.flatMap { field(1, feature($0.name, shape: $0.shape, dataType: $0.int8 ? int8 : fp16)) }
            + outputs.flatMap { field(10, feature($0.name, shape: $0.shape, dataType: $0.int8 ? int8 : fp16)) }
        // header as written by coremlc 3520 for an ML Program ("generic" model, spec version 9)
        var h = [UInt8](repeating: 0, count: 0x4B)
        h[0] = 0xF6; h[1] = 0x01; h[4] = 0x09; h[0x1C] = 0x07
        for (i, c) in "generic\n".utf8.enumerated() { h[0x24 + i] = c }
        var len = UInt64(pb.count).littleEndian
        let lenBytes = withUnsafeBytes(of: &len) { Array($0) }
        var trailer = [UInt8](repeating: 0, count: 16); trailer[0] = 0xF6; trailer[1] = 0x01
        return Data(h + lenBytes + pb + trailer)
    }

    static func program(_ inputs: [Port], _ body: [String], output: String) -> String {
        func t(_ p: Port) -> String { "tensor<\(p.int8 ? "int8" : "fp16"), [\(p.shape.map(String.init).joined(separator: ", "))]> \(p.name)" }
        return """
        program(1.3)
        [buildInfo = dict<string, string>({{"coremlc-component-MIL", "3520.4.1"}, {"coremlc-version", "3520.5.1"}})]
        {
            func main<ios19>(\(inputs.map(t).joined(separator: ", "))) {
        \(body.map { "            " + $0 }.joined(separator: "\n"))
            } -> (\(output));
        }
        """
    }

    /// Writes `<dir>/<name>.mlmodelc` once (MIL text + description) and returns it.
    static func write(name: String, mil: () -> String, inputs: [Port], outputs: [Port], in dir: URL) throws -> URL {
        let url = dir.appendingPathComponent(name + ".mlmodelc")
        let fm = FileManager.default
        if fm.fileExists(atPath: url.appendingPathComponent("coremldata.bin").path) { return url }
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        let tmp = dir.appendingPathComponent(".tmp-\(UUID().uuidString).mlmodelc")
        try fm.createDirectory(at: tmp, withIntermediateDirectories: true)
        try mil().data(using: .utf8)!.write(to: tmp.appendingPathComponent("model.mil"))
        try description(inputs: inputs, outputs: outputs).write(to: tmp.appendingPathComponent("coremldata.bin"))
        try? fm.removeItem(at: url)
        try fm.moveItem(at: tmp, to: url)
        return url
    }

    /// Plain matmul `mm = x · wᵀ` (see `mil`).
    public static func compiledModel(n: Int, k: Int, m: Int, mode: Mode = .q, in dir: URL) throws -> URL {
        let p = pieces(k: k, m: m)
        return try write(name: "mm\(mode.rawValue)_\(n)x\(k)_m\(m)_p\(p)", mil: { mil(n: n, k: k, m: m, pieces: p, mode: mode) },
                         inputs: [Port(name: "w", shape: [1, 1, n, k], int8: mode != .h), Port(name: "x", shape: [1, 1, m, k], int8: mode == .q)],
                         outputs: [Port(name: "mm", shape: [1, 1, m, n], int8: false)], in: dir)
    }

    /// GEGLU feed-forward (SDXL transformer blocks), int8 weights, fp16 activations:
    /// a = x·w1ᵀ·s1 + b1, g = x·w2ᵀ·s2 + b2, h = a·gelu(g), out = h·w3ᵀ·s3 + b3.
    /// w1, w2: int8 [H, D]; w3: int8 [D, H]; s*, b*: fp16 [1,1,1,N] (row scales already divided by the program's
    /// dequantize scale); x: fp16 [1,1,M,D] -> out fp16 [1,1,M,D].
    public static func gegluFeedForward(d: Int, h: Int, m: Int, in dir: URL) throws -> URL {
        let inputs = [
            Port(name: "x", shape: [1, 1, m, d], int8: false),
            Port(name: "w1", shape: [1, 1, h, d], int8: true), Port(name: "w2", shape: [1, 1, h, d], int8: true),
            Port(name: "w3", shape: [1, 1, d, h], int8: true),
            Port(name: "s1", shape: [1, 1, 1, h], int8: false), Port(name: "b1", shape: [1, 1, 1, h], int8: false),
            Port(name: "s2", shape: [1, 1, 1, h], int8: false), Port(name: "b2", shape: [1, 1, 1, h], int8: false),
            Port(name: "s3", shape: [1, 1, 1, d], int8: false), Port(name: "b3", shape: [1, 1, 1, d], int8: false),
        ]
        let out = Port(name: "out", shape: [1, 1, m, d], int8: false)
        let gm = ProcessInfo.processInfo.environment["ANE_GELU"] ?? "EXACT"
        return try write(name: "geglu_\(d)x\(h)_m\(m)_\(gm)_t\(ProcessInfo.processInfo.environment["ANE_TILE"] ?? "0")", mil: {
            func t(_ s: [Int]) -> String { "tensor<fp16, [\(s.map(String.init).joined(separator: ", "))]>" }
            let c1 = String(format: "%a", weightScale(k: d, mode: .w)), c3 = String(format: "%a", weightScale(k: h, mode: .w))
            let tile = Int(ProcessInfo.processInfo.environment["ANE_TILE"] ?? "0") ?? 0
            var body = [
                "fp16 c1 = const()[name = string(\"c1\"), val = fp16(\(c1))];",
                "fp16 c3 = const()[name = string(\"c3\"), val = fp16(\(c3))];",
                "bool tt = const()[name = string(\"tt\"), val = bool(true)];",
                "bool ff = const()[name = string(\"ff\"), val = bool(false)];",
                "string gm = const()[name = string(\"gm\"), val = string(\"\(gm)\")];",
                "\(t([1, 1, h, d])) w1d = dequantize(input = w1, scale = c1)[name = string(\"w1d\")];",
                "\(t([1, 1, h, d])) w2d = dequantize(input = w2, scale = c1)[name = string(\"w2d\")];",
                "\(t([1, 1, d, h])) w3d = dequantize(input = w3, scale = c3)[name = string(\"w3d\")];",
            ]
            func chain(_ x: String, _ r: Int, _ sfx: String, out: String) {
                body += [
                    "\(t([1, 1, r, h])) a0\(sfx) = matmul(transpose_x = ff, transpose_y = tt, x = \(x), y = w1d)[name = string(\"a0\(sfx)\")];",
                    "\(t([1, 1, r, h])) a1\(sfx) = mul(x = a0\(sfx), y = s1)[name = string(\"a1\(sfx)\")];",
                    "\(t([1, 1, r, h])) a\(sfx) = add(x = a1\(sfx), y = b1)[name = string(\"a\(sfx)\")];",
                    "\(t([1, 1, r, h])) g0\(sfx) = matmul(transpose_x = ff, transpose_y = tt, x = \(x), y = w2d)[name = string(\"g0\(sfx)\")];",
                    "\(t([1, 1, r, h])) g1\(sfx) = mul(x = g0\(sfx), y = s2)[name = string(\"g1\(sfx)\")];",
                    "\(t([1, 1, r, h])) g2\(sfx) = add(x = g1\(sfx), y = b2)[name = string(\"g2\(sfx)\")];",
                    "\(t([1, 1, r, h])) g\(sfx) = gelu(mode = gm, x = g2\(sfx))[name = string(\"g\(sfx)\")];",
                    "\(t([1, 1, r, h])) hh\(sfx) = mul(x = a\(sfx), y = g\(sfx))[name = string(\"hh\(sfx)\")];",
                    "\(t([1, 1, r, d])) o0\(sfx) = matmul(transpose_x = ff, transpose_y = tt, x = hh\(sfx), y = w3d)[name = string(\"o0\(sfx)\")];",
                    "\(t([1, 1, r, d])) o1\(sfx) = mul(x = o0\(sfx), y = s3)[name = string(\"o1\(sfx)\")];",
                    "\(t([1, 1, r, d])) \(out) = add(x = o1\(sfx), y = b3)[name = string(\"\(out)\")];",
                ]
            }
            if tile <= 0 || tile >= m {
                chain("x", m, "", out: "out")
            } else {
                var parts: [String] = []
                var start = 0, i = 0
                while start < m {
                    let r = min(tile, m - start)
                    body.append("tensor<int32, [4]> tb\(i) = const()[name = string(\"tb\(i)\"), val = tensor<int32, [4]>([0, 0, \(start), 0])];")
                    body.append("tensor<int32, [4]> ts\(i) = const()[name = string(\"ts\(i)\"), val = tensor<int32, [4]>([1, 1, \(r), \(d)])];")
                    body.append("\(t([1, 1, r, d])) xt\(i) = slice_by_size(begin = tb\(i), size = ts\(i), x = x)[name = string(\"xt\(i)\")];")
                    chain("xt\(i)", r, "_\(i)", out: "ot\(i)")
                    parts.append("ot\(i)"); start += r; i += 1
                }
                body.append("int32 cax = const()[name = string(\"cax\"), val = int32(2)];")
                body.append("bool cil = const()[name = string(\"cil\"), val = bool(false)];")
                body.append("\(t([1, 1, m, d])) out = concat(axis = cax, interleave = cil, values = (\(parts.joined(separator: ", "))))[name = string(\"out\")];")
            }
            return program(inputs, body, output: "out")
        }, inputs: inputs, outputs: [out], in: dir)
    }
}
