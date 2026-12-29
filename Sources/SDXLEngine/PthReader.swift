// Reads PyTorch checkpoints (.pth / .pt / .ckpt) without Python: the zip format (archive/data.pkl + archive/data/<key>)
// and the legacy format (magic, protocol, sys info, main pickle, storage key list, raw storages). Only the pickle
// opcodes a state_dict needs; tensors are rebuilt from their storages (contiguous, standard strides).

import Compression
import Foundation
import MLX

public enum PthReader {
    indirect enum PV {
        case none, bool(Bool), int(Int), float(Double), string(String), bytes([UInt8])
        case list([PV]), tuple([PV]), dict([(PV, PV)])
        case global(String)          // module.name
        case storage(key: String, dtype: String, numel: Int)
        case tensor(storageKey: String, dtype: String, offset: Int, shape: [Int], stride: [Int])
        case object(String, [PV])    // reduced unknown objects
        case mark

        var str: String? { if case .string(let s) = self { return s }; return nil }
        var int: Int? { if case .int(let i) = self { return i }; return nil }
        var items: [PV] {
            switch self { case .tuple(let a), .list(let a): return a; default: return [] }
        }
    }

    struct PickleError: Error, LocalizedError {
        let message: String
        var errorDescription: String? { "Cannot read PyTorch file: \(message)" }
    }

    /// Pickle machine; `persistentLoad` turns a persistent id into a value (storages)
    static func unpickle(_ data: [UInt8], start: Int = 0, persistentLoad: (PV) throws -> PV) throws -> (PV, Int) {
        var i = start
        var stack: [PV] = []
        var memo: [Int: PV] = [:]
        func u8() throws -> UInt8 { guard i < data.count else { throw PickleError(message: "Unexpected end of file") }; defer { i += 1 }; return data[i] }
        func le(_ n: Int) throws -> Int {
            guard i + n <= data.count else { throw PickleError(message: "Unexpected end of file") }
            var v = 0
            for k in 0 ..< n { v |= Int(data[i + k]) << (8 * k) }
            i += n
            return v
        }
        func text(_ n: Int) throws -> String {
            guard i + n <= data.count else { throw PickleError(message: "Unexpected end of file") }
            defer { i += n }
            return String(decoding: data[i ..< i + n], as: UTF8.self)
        }
        func line() throws -> String {
            var s: [UInt8] = []
            while true { let c = try u8(); if c == 10 { break }; s.append(c) }
            return String(decoding: s, as: UTF8.self)
        }
        func popMark() -> [PV] {
            var items: [PV] = []
            while let last = stack.popLast() {
                if case .mark = last { break }
                items.append(last)
            }
            return items.reversed()
        }
        func reduce(_ f: PV, _ args: [PV]) throws -> PV {
            guard case .global(let name) = f else { return .object("?", args) }
            switch name {
            case "collections.OrderedDict", "builtins.dict": return .dict([])
            case "torch._utils._rebuild_tensor_v2", "torch._utils._rebuild_tensor":
                guard case .storage(let key, let dtype, _) = args[0] else { throw PickleError(message: "Tensor without storage") }
                let shape = args[2].items.compactMap(\.int), stride = args[3].items.compactMap(\.int)
                return .tensor(storageKey: key, dtype: dtype, offset: args[1].int ?? 0, shape: shape, stride: stride)
            case "torch._utils._rebuild_parameter":
                return args[0]
            default:
                return .object(name, args)
            }
        }
        while true {
            let op = try u8()
            switch op {
            case 0x80: _ = try u8()                                    // PROTO
            case 0x95: i += 8                                          // FRAME
            case 0x2E: return (stack.last ?? .none, i)                  // STOP
            case 0x28: stack.append(.mark)                              // MARK
            case 0x4E: stack.append(.none)                              // NONE
            case 0x88: stack.append(.bool(true))
            case 0x89: stack.append(.bool(false))
            case 0x4B: stack.append(.int(try le(1)))                    // BININT1
            case 0x4D: stack.append(.int(try le(2)))                    // BININT2
            case 0x4A: stack.append(.int(Int(Int32(truncatingIfNeeded: try le(4)))))  // BININT
            case 0x8A:                                                  // LONG1
                let n = Int(try u8())
                var v = 0
                for k in 0 ..< n { v |= Int(data[i + k]) << (8 * k) }
                if n > 0 && n < 8 && data[i + n - 1] & 0x80 != 0 { v -= 1 << (8 * n) }
                i += n
                stack.append(.int(v))
            case 0x47:                                                  // BINFLOAT (big endian)
                var bits: UInt64 = 0
                for k in 0 ..< 8 { bits = bits << 8 | UInt64(data[i + k]) }
                i += 8
                stack.append(.float(Double(bitPattern: bits)))
            case 0x58: let n = try le(4); stack.append(.string(try text(n)))      // BINUNICODE
            case 0x8C: let n = Int(try u8()); stack.append(.string(try text(n)))  // SHORT_BINUNICODE
            case 0x55: let n = Int(try u8()); stack.append(.string(try text(n)))  // SHORT_BINSTRING
            case 0x54: let n = try le(4); stack.append(.string(try text(n)))      // BINSTRING
            case 0x43: let n = Int(try u8()); stack.append(.bytes(Array(data[i ..< i + n]))); i += n  // SHORT_BINBYTES
            case 0x42: let n = try le(4); stack.append(.bytes(Array(data[i ..< i + n]))); i += n       // BINBYTES
            case 0x7D: stack.append(.dict([]))                          // EMPTY_DICT
            case 0x5D: stack.append(.list([]))                          // EMPTY_LIST
            case 0x29: stack.append(.tuple([]))                         // EMPTY_TUPLE
            case 0x74: stack.append(.tuple(popMark()))                  // TUPLE
            case 0x85: let a = stack.removeLast(); stack.append(.tuple([a]))
            case 0x86: let b = stack.removeLast(), a = stack.removeLast(); stack.append(.tuple([a, b]))
            case 0x87: let c = stack.removeLast(), b = stack.removeLast(), a = stack.removeLast(); stack.append(.tuple([a, b, c]))
            case 0x6C: stack.append(.list(popMark()))                   // LIST
            case 0x64:                                                  // DICT
                let items = popMark()
                stack.append(.dict(stride(from: 0, to: items.count - 1, by: 2).map { (items[$0], items[$0 + 1]) }))
            case 0x63:                                                  // GLOBAL
                let module = try line(), name = try line()
                stack.append(.global(module + "." + name))
            case 0x93:                                                  // STACK_GLOBAL
                let name = stack.removeLast(), module = stack.removeLast()
                stack.append(.global((module.str ?? "") + "." + (name.str ?? "")))
            case 0x71: memo[Int(try u8())] = stack.last!                // BINPUT
            case 0x72: memo[try le(4)] = stack.last!                    // LONG_BINPUT
            case 0x94: memo[memo.count] = stack.last!                   // MEMOIZE
            case 0x68: stack.append(memo[Int(try u8())] ?? .none)       // BINGET
            case 0x6A: stack.append(memo[try le(4)] ?? .none)           // LONG_BINGET
            case 0x51: let pid = stack.removeLast(); stack.append(try persistentLoad(pid))  // BINPERSID
            case 0x52:                                                  // REDUCE
                let args = stack.removeLast(), f = stack.removeLast()
                stack.append(try reduce(f, args.items))
            case 0x81:                                                  // NEWOBJ
                let args = stack.removeLast(), cls = stack.removeLast()
                stack.append(try reduce(cls, args.items))
            case 0x62: _ = stack.removeLast()                           // BUILD (state ignored)
            case 0x73:                                                  // SETITEM
                let v = stack.removeLast(), k = stack.removeLast()
                if case .dict(var d) = stack.removeLast() { d.append((k, v)); stack.append(.dict(d)) }
            case 0x75:                                                  // SETITEMS
                let items = popMark()
                if case .dict(var d) = stack.removeLast() {
                    for j in stride(from: 0, to: items.count - 1, by: 2) { d.append((items[j], items[j + 1])) }
                    stack.append(.dict(d))
                }
            case 0x61:                                                  // APPEND
                let v = stack.removeLast()
                if case .list(var l) = stack.removeLast() { l.append(v); stack.append(.list(l)) }
            case 0x65:                                                  // APPENDS
                let items = popMark()
                if case .list(var l) = stack.removeLast() { l += items; stack.append(.list(l)) }
            default:
                throw PickleError(message: String(format: "Opcode 0x%02X at offset %d", op, i - 1))
            }
        }
    }

    static func dtypeOf(_ storageType: String) -> (DType, Int) {
        switch storageType {
        case let s where s.hasSuffix("HalfStorage"): return (.float16, 2)
        case let s where s.hasSuffix("BFloat16Storage"): return (.bfloat16, 2)
        case let s where s.hasSuffix("DoubleStorage"): return (.float32, 8)
        case let s where s.hasSuffix("LongStorage"): return (.int64, 8)
        case let s where s.hasSuffix("IntStorage"): return (.int32, 4)
        case let s where s.hasSuffix("ByteStorage"): return (.uint8, 1)
        default: return (.float32, 4)
        }
    }

    /// state_dict of a PyTorch checkpoint (unwrapping "params_ema" / "params" / "state_dict" / "model")
    public static func load(_ url: URL) throws -> [String: MLXArray] {
        var data = [UInt8](try Data(contentsOf: url, options: .alwaysMapped))
        var storages: [String: (offset: Int, count: Int)] = [:]
        var root: PV
        func persistent(_ pid: PV) throws -> PV {
            let t = pid.items
            guard t.count >= 5, t[0].str == "storage", case .global(let type) = t[1] else { return .none }
            let key = t[2].str ?? String(t[2].int ?? 0)
            return .storage(key: key, dtype: type, numel: t[4].int ?? 0)
        }
        if data.count > 4, data[0] == 0x50, data[1] == 0x4B {
            // zip: read central directory
            let entries = try zipEntries(data)
            guard let pkl = entries.first(where: { $0.key.hasSuffix("/data.pkl") || $0.key == "data.pkl" }) else { throw PickleError(message: "Missing data.pkl") }
            let prefix = String(pkl.key.dropLast("data.pkl".count))
            func bytes(_ name: String, _ e: (offset: Int, count: Int)) throws -> [UInt8] {
                if let size = deflated[name] { return try inflate(data[e.offset ..< e.offset + e.count], size: size) }
                return Array(data[e.offset ..< e.offset + e.count])
            }
            root = try unpickle(try bytes(pkl.key, pkl.value), persistentLoad: persistent).0
            for (name, e) in entries where name.hasPrefix(prefix + "data/") {
                if deflated[name] != nil {
                    // keep inflated storages in an extra buffer appended to `data`
                    let b = try bytes(name, e)
                    storages[String(name.dropFirst(prefix.count + 5))] = (data.count, b.count)
                    data += b
                } else {
                    storages[String(name.dropFirst(prefix.count + 5))] = e
                }
            }
        } else {
            // legacy: magic number, protocol, sys info, root, storage keys, storages
            var pos = 0
            for _ in 0 ..< 3 { pos = try unpickle(data, start: pos, persistentLoad: persistent).1 }
            let (r, p1) = try unpickle(data, start: pos, persistentLoad: persistent)
            root = r
            let (keys, p2) = try unpickle(data, start: p1, persistentLoad: persistent)
            pos = p2
            var types: [String: Int] = [:]
            func collect(_ v: PV) {
                switch v {
                case .tensor(let k, let dt, _, _, _): types[k] = dtypeOf(dt).1
                case .dict(let d): d.forEach { collect($0.1) }
                case .list(let a), .tuple(let a): a.forEach(collect)
                default: break
                }
            }
            collect(root)
            for k in keys.items.compactMap({ $0.str }) {
                let numel = Int(Int64(littleEndian: data.withUnsafeBufferPointer { $0.baseAddress!.advanced(by: pos).withMemoryRebound(to: Int64.self, capacity: 1) { $0.pointee } }))
                let size = types[k] ?? 4
                storages[k] = (pos + 8, numel * size)
                pos += 8 + numel * size
            }
        }
        // unwrap common containers
        func dict(_ v: PV) -> [(PV, PV)]? { if case .dict(let d) = v { return d }; return nil }
        guard var d = dict(root) else { throw PickleError(message: "Missing state_dict") }
        for wrapper in ["params_ema", "params", "state_dict", "model", "net_g"] {
            if let inner = d.first(where: { $0.0.str == wrapper }), let id = dict(inner.1), id.contains(where: { if case .tensor = $0.1 { return true }; return false }) || id.count > 0 {
                d = id
                break
            }
        }
        // nested dictionaries (IP-Adapter: image_proj / ip_adapter) become "outer.inner" names
        d = d.flatMap { k, v -> [(PV, PV)] in
            guard let outer = k.str, let inner = dict(v) else { return [(k, v)] }
            return inner.compactMap { e in e.0.str.map { (.string(outer + "." + $0), e.1) } }
        }
        var out: [String: MLXArray] = [:]
        for (k, v) in d {
            guard let name = k.str, case .tensor(let key, let type, let offset, let shape, let strides) = v, let st = storages[key] else { continue }
            let (dt, size) = dtypeOf(type)
            let n = shape.reduce(1, *)
            // contiguous strides? otherwise (e.g. channels_last) gather from the whole storage
            var contiguous = true, expect = 1
            for (d, s) in zip(shape, strides).reversed() where d > 1 { if s != expect { contiguous = false }; expect *= d }
            if !contiguous {
                let count = st.count / size
                let flat = MLXArray(Data(data[st.offset ..< st.offset + count * size]), [count], dtype: dt)
                out[name] = asStrided(flat, shape, strides: strides, offset: offset).asType(dt) + MLXArray.zeros(shape, dtype: dt)
                continue
            }
            let start = st.offset + offset * size
            let bytes = Data(data[start ..< start + n * size])
            var a: MLXArray
            if type.hasSuffix("DoubleStorage") {
                let doubles = bytes.withUnsafeBytes { Array($0.bindMemory(to: Double.self)) }
                a = MLXArray(doubles.map { Float($0) }, shape.isEmpty ? [1] : shape)
            } else {
                a = MLXArray(bytes, shape.isEmpty ? [1] : shape, dtype: dt)
            }
            if shape.isEmpty { a = a.reshaped([]) }
            out[name] = a
        }
        return out
    }

    /// deflated zip entries of the last zipEntries call: name -> uncompressed size
    nonisolated(unsafe) static var deflated: [String: Int] = [:]

    /// raw DEFLATE -> bytes
    static func inflate(_ d: ArraySlice<UInt8>, size: Int) throws -> [UInt8] {
        var out = [UInt8](repeating: 0, count: size)
        let n = d.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                compression_decode_buffer(dst.baseAddress!, size, src.baseAddress!, src.count, nil, COMPRESSION_ZLIB)
            }
        }
        guard n == size else { throw PickleError(message: "Decompression failed") }
        return out
    }

    /// zip central directory -> name: (data offset, size); stored or deflated entries
    static func zipEntries(_ d: [UInt8]) throws -> [String: (offset: Int, count: Int)] {
        func u16(_ p: Int) -> Int { Int(d[p]) | Int(d[p + 1]) << 8 }
        func u32(_ p: Int) -> Int { u16(p) | u16(p + 2) << 16 }
        func u64(_ p: Int) -> Int { u32(p) | u32(p + 4) << 32 }
        var eocd = d.count - 22
        while eocd >= 0 && !(d[eocd] == 0x50 && d[eocd + 1] == 0x4B && d[eocd + 2] == 5 && d[eocd + 3] == 6) { eocd -= 1 }
        guard eocd >= 0 else { throw PickleError(message: "Missing ZIP directory") }
        var count = u16(eocd + 10), cd = u32(eocd + 16)
        if cd == 0xFFFF_FFFF || count == 0xFFFF {  // zip64
            let loc = eocd - 20
            if loc >= 0, u32(loc) == 0x0706_4B50 {
                let z = u64(loc + 8)
                count = u64(z + 32); cd = u64(z + 48)
            }
        }
        var out: [String: (Int, Int)] = [:]
        deflated = [:]
        var p = cd
        for _ in 0 ..< count {
            guard u32(p) == 0x0201_4B50 else { break }
            let method = u16(p + 10)
            var csize = u32(p + 20), local = u32(p + 42)
            let nlen = u16(p + 28), elen = u16(p + 30), clen = u16(p + 32)
            let name = String(decoding: d[(p + 46) ..< (p + 46 + nlen)], as: UTF8.self)
            // zip64 extra field
            var e = p + 46 + nlen
            let eEnd = e + elen
            while e + 4 <= eEnd {
                let id = u16(e), sz = u16(e + 2)
                if id == 1 {
                    var q = e + 4
                    if u32(p + 24) == 0xFFFF_FFFF { q += 8 }
                    if csize == 0xFFFF_FFFF { csize = u64(q); q += 8 }
                    if local == 0xFFFF_FFFF { local = u64(q) }
                }
                e += 4 + sz
            }
            guard method == 0 || method == 8 else { throw PickleError(message: "ZIP method \(method) for \(name)") }
            let dataStart = local + 30 + u16(local + 26) + u16(local + 28)
            out[name] = (dataStart, csize)
            if method == 8 { deflated[name] = u32(p + 24) }
            p += 46 + nlen + elen + clen
        }
        return out
    }
}
