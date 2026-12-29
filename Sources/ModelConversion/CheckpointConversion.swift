import Foundation
import ConversionKernels

struct ConversionError: LocalizedError {
    let errorDescription: String?
    init(_ text: String) { errorDescription = text }
}

struct Tensor {
    let type: String
    let shape: [Int]
    let start: Int
    let count: Int

    init(_ entry: Any, fileSize: Int) throws {
        guard let item = entry as? [String: Any], let dtype = item["dtype"] as? String,
              let width = ["BF16": 2, "F16": 2, "F32": 4, "I8": 1][dtype],
              let dims = item["shape"] as? [Int], let pos = item["data_offsets"] as? [Int],
              pos.count == 2, pos[0] >= 0, pos[1] > pos[0], pos[1] <= fileSize else {
            throw ConversionError("Unsupported tensor. Choose unquantized weights or a standard LoRA. MOSS supports BF16 and FP16.")
        }
        var bytes = width
        for d in dims {
            guard d > 0, d <= fileSize / bytes else { throw ConversionError("Invalid tensor dimensions.") }
            bytes *= d
        }
        guard bytes == pos[1] - pos[0] else { throw ConversionError("Inconsistent tensor length.") }
        type = dtype; shape = dims; start = pos[0]; count = bytes
    }
}

private extension FileHandle {
    func exact(_ n: Int) throws -> Data {
        guard let bytes = try read(upToCount: n), bytes.count == n else {
            throw ConversionError("Unexpected end of file. Check the download.")
        }
        return bytes
    }
}

struct TensorFile {
    let url: URL
    let dataStart: Int
    let size: Int
    let meta: [String: String]
    let tensors: [String: Tensor]
    let ordered: [String]
    let modified: Date?

    init(_ url: URL) throws {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        self.url = url
        let attrs = try url.resolvingSymlinksInPath().resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey])
        modified = attrs.contentModificationDate
        let n = try handle.exact(8).withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        guard let length = attrs.fileSize, n > 0, n <= 100_000_000, Int(n)+8 < length,
              var entries = try JSONSerialization.jsonObject(with: handle.exact(Int(n))) as? [String: Any] else {
            throw ConversionError("Invalid safetensors file.")
        }
        size = length
        dataStart = Int(n) + 8
        meta = entries.removeValue(forKey: "__metadata__") as? [String: String] ?? [:]
        let payload = length - Int(n) - 8
        let parsed = try entries.mapValues { try Tensor($0, fileSize: payload) }
        let sorted = parsed.keys.sorted { parsed[$0]!.start < parsed[$1]!.start }
        var offset = 0
        for key in sorted {
            let item = parsed[key]!
            guard item.start == offset else { throw ConversionError("Invalid tensor layout.") }
            offset += item.count
        }
        guard offset == payload else { throw ConversionError("File size does not match the header.") }
        tensors = parsed; ordered = sorted
    }

    func unchanged() throws {
        let attrs = try url.resolvingSymlinksInPath().resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey])
        guard attrs.contentModificationDate == modified, attrs.fileSize == size else {
            throw ConversionError("An input file changed. Select it again.")
        }
    }

    func values(_ t: Tensor, from handle: FileHandle) throws -> [Float] {
        try handle.seek(toOffset: UInt64(dataStart + t.start))
        let data = try handle.exact(t.count)
        switch t.type {
        case "BF16":
            var result = [Float](repeating: 0, count: t.count / 2)
            data.withUnsafeBytes { unpack_bf16($0.bindMemory(to: UInt16.self).baseAddress!, &result, Int32(t.count / 2)) }
            return result
        case "F32": return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        case "F16": return data.withUnsafeBytes { $0.bindMemory(to: Float16.self).map(Float.init) }
        default: throw ConversionError("Only floating-point LoRA weights are supported.")
        }
    }
}

struct AdapterTarget {
    let key: String
    let rows: Range<Int>

    static func lookup(_ stem: String, in aliases: [String: Self], family: String) throws -> Self {
        var name = stem
        for p in ["base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.",
                  "lora_unet_", "lora_transformer_", "diffusion_model_"] where name.hasPrefix(p) {
            name.removeFirst(p.count)
        }
        guard let target = aliases[name] else {
            throw ConversionError("Incompatible \(family) LoRA layer: " + String(stem.prefix(96)))
        }
        return target
    }
}

struct AdapterPair {
    let a: Tensor
    let b: Tensor
    let scale: Float
    let isLoKr: Bool
    let rows: Range<Int>
}

public struct CheckpointConversion {
    public enum Family: String {
        case ltx = "LTX 2.3"
        case krea = "Krea 2"
        case moss = "MOSS Image"
        case qwen21 = "Qwen Image 2.1"
    }

    public let family: Family
    public let includesQwenTurbo: Bool
    private let reduceToBF16: Set<String>

    public static func detect(_ url: URL) throws -> Family {
        let base = try TensorFile(url)
        if Krea2Profile.prefix(in: base) != nil { return .krea }
        if MossProfile.prefix(in: base) != nil { return .moss }
        if Qwen21Profile.prefix(in: base) != nil { return .qwen21 }
        if base.meta["model_version"]?.hasPrefix("2.3.") == true { return .ltx }
        throw ConversionError("Choose an LTX 2.3 22B, Krea 2, Qwen Image 2.1 or MOSS Image checkpoint. MOSS accepts BF16 and FP16.")
    }

    public enum Format: String, CaseIterable, Identifiable {
        case full = "INT8 ConvRot Full"
        case hq = "INT8 ConvRot HQ"
        case bf16 = "BF16"
        public var id: String { rawValue }
        var suffix: String { self == .bf16 ? "bf16" : "int8_convrot_" + (self == .full ? "full" : "hq") }
    }

    let source: TensorFile
    let adapter: TensorFile?
    let pairs: [String: [AdapterPair]]
    let selected: Set<String>
    let header: Data
    public let outputBytes: Int
    public let suggestedName: String
    public var mergedCount: Int { pairs.values.reduce(0) { $0 + $1.count } }
    public var quantizedCount: Int { selected.count }

    /// Repeating the same INT8 rounding after a small LoRA update can erase the update.
    public let mossRequantizationRisk: Bool

    // Some packages contain BF16 tensors reconstructed from a ConvRot checkpoint.
    // Probe the actual grid, independent of filenames and optional package metadata.
    // Relative RMS after round-trip was ~0.17% for those weights vs ~0.9% for
    // ordinary BF16. Require agreement across blocks rather than trusting one row.
    private static func onMossInt8Grid(_ file: TensorFile, prefix: String) throws -> Bool {
        let handle = try FileHandle(forReadingFrom: file.url)
        defer { try? handle.close() }
        let rows = 8, cols = 3072
        var output = [Int8](repeating: 0, count: rows * cols)
        var scales = [Float](repeating: 0, count: rows)
        var matches = 0
        for layer in [0, 10, 20, 30, 41] {
            let key = prefix + "layers.\(layer).proj.qkv.weight"
            guard let t = file.tensors[key], t.type == "BF16", t.shape == [9216, cols] else { continue }
            try handle.seek(toOffset: UInt64(file.dataStart + t.start))
            let sample = try handle.exact(rows * cols * 2)
            let error = sample.withUnsafeBytes {
                convrot($0.bindMemory(to: UInt16.self).baseAddress!, &output, &scales, Int32(rows), Int32(cols))
            }
            if error.isFinite && error < 0.003 && output.contains(where: { $0 != 0 }) { matches += 1 }
        }
        return matches >= 4
    }

    public init(source url: URL, lora: URL?, strength: Float, format: Format) throws {
        let base = try TensorFile(url)
        var krea: Krea2Profile?
        var moss: MossProfile?
        var qwen: Qwen21Profile?
        let keys: Set<String>
        if let prefix = Krea2Profile.prefix(in: base) {
            guard format != .hq else { throw ConversionError("HQ is only available for LTX 2.3.") }
            let profile = try Krea2Profile(base, prefix: prefix)
            krea = profile
            family = .krea
            keys = format == .bf16 ? [] : profile.imageWeights
            // Match the Comfy-Org layout. Keep norm scales in their original precision.
            reduceToBF16 = format == .bf16 ? [] : Set(base.ordered.filter {
                base.tensors[$0]?.type == "F32" && !$0.hasSuffix(".scale")
            })
        } else if let prefix = MossProfile.prefix(in: base) {
            guard format != .hq else { throw ConversionError("HQ is only available for LTX 2.3.") }
            let profile = try MossProfile(base, prefix: prefix)
            moss = profile
            family = .moss
            keys = format == .bf16 ? [] : profile.imageWeights
            reduceToBF16 = Set(base.ordered.filter { base.tensors[$0]?.type == "F16" && !keys.contains($0) })
        } else if let prefix = Qwen21Profile.prefix(in: base) {
            guard format != .hq else { throw ConversionError("HQ is only available for LTX 2.3.") }
            let profile = try Qwen21Profile(base, prefix: prefix)
            qwen = profile
            family = .qwen21
            keys = format == .bf16 ? [] : profile.imageWeights
            reduceToBF16 = []
        } else {
            family = .ltx
            keys = try Self.ltxWeights(base, format: format)
            reduceToBF16 = []
        }
        guard lora != nil || format != .bf16 else { throw ConversionError("Choose a LoRA to merge for BF16 output.") }
        if family == .moss, format == .full, lora != nil, let prefix = MossProfile.prefix(in: base) {
            mossRequantizationRisk = try Self.onMossInt8Grid(base, prefix: prefix)
        } else {
            mossRequantizationRisk = false
        }
        var metadata = base.meta
        var name = url.deletingPathExtension().lastPathComponent
        if name.lowercased().hasSuffix("_bf16") || (moss != nil && name.lowercased().hasSuffix("_fp16")) { name.removeLast(5) }
        if qwen != nil && name == "model" { name = "qwen_image_2.1" }
        metadata["comfys_source"] = url.lastPathComponent
        if let lora {
            guard strength.isFinite, strength != 0, abs(strength) <= 10 else {
                throw ConversionError("Choose a nonzero strength between −10 and 10.")
            }
            guard base.meta["comfys_merged_lora"] == nil else {
                throw ConversionError("This checkpoint already contains a merged LoRA. Choose the original.")
            }
            let file = try TensorFile(lora)
            pairs = try Self.match(file, to: base, strength: strength, krea: krea, moss: moss, qwen: qwen)
            adapter = file
            metadata["comfys_merged_lora"] = lora.lastPathComponent
            metadata["comfys_merged_strength"] = String(strength)
            if (moss != nil || qwen != nil) && format == .full { metadata["comfys_merge_precision"] = "fp32_direct_int8" }
            var adapterName = lora.deletingPathExtension().lastPathComponent
            if let qwen, Self.isQwenTurboAdapter(file.meta),
               Set(pairs.keys) == qwen.imageWeights,
               pairs.values.reduce(0, { $0 + $1.count }) == 224,
               pairs.values.joined().allSatisfy({ $0.a.shape[0] == 128 }) {
                metadata["comfys_qwen21_patch"] = Self.qwenTurboID
                adapterName = "turbo_r128"
            }
            name += "_" + adapterName + "_" + String(strength)
        } else {
            adapter = nil; pairs = [:]
        }
        includesQwenTurbo = metadata["comfys_qwen21_patch"] == Self.qwenTurboID
        while name.utf8.count > 210 { name.removeLast() }
        let suffix = family != .ltx && format == .full ? "int8_convrot_mse" : format.suffix
        suggestedName = name + "_" + suffix + ".safetensors"
        var entries = [String: Any](), descriptors = [String: Any]()
        var offset = 0
        func add(_ key: String, _ type: String, _ dims: [Int], _ count: Int) throws {
            guard entries[key] == nil else { throw ConversionError("Duplicate output tensor.") }
            entries[key] = ["dtype":type, "shape":dims, "data_offsets":[offset,offset+count]] as [String:Any]
            offset += count
        }
        for key in base.ordered {
            let t = base.tensors[key]!
            if keys.contains(key) {
                let stem = String(key.dropLast(7))
                descriptors[stem] = ["format":"int8_tensorwise","convrot":true,"convrot_groupsize":256] as [String:Any]
                try add(key,"I8",t.shape,t.count/2)
                try add(stem+".weight_scale","F32",[t.shape[0],1],t.shape[0]*4)
            } else if reduceToBF16.contains(key) {
                try add(key,"BF16",t.shape,t.type == "F16" ? t.count : t.count/2)
            } else { try add(key,t.type,t.shape,t.count) }
        }
        if !keys.isEmpty {
            let desc = try JSONSerialization.data(withJSONObject: ["format_version":"1.0", "layers":descriptors] as [String:Any])
            metadata["_quantization_metadata"] = String(decoding: desc, as: UTF8.self)
            switch family {
            case .qwen21: metadata["comfys_qwen21_profile"] = "convrot_mse"
            case .moss: metadata["comfys_moss_profile"] = "convrot_mse"
            case .krea: metadata["comfys_krea2_profile"] = "convrot_mse"
            case .ltx:
                metadata["comfys_ltx_profile"] = format == .hq ? "hq" : "full"
                metadata["comfys_ltx_preserve_bf16"] = "1"
            }
        }
        entries["__metadata__"] = metadata
        var json = try JSONSerialization.data(withJSONObject: entries, options: [.withoutEscapingSlashes])
        while json.count % 8 != 0 { json.append(32) }
        guard json.count < 100_000_000 else { throw ConversionError("Output header too large.") }
        var length = UInt64(json.count).littleEndian
        header = withUnsafeBytes(of: &length) { Data($0) } + json
        outputBytes = header.count + offset
        source = base; selected = keys
    }

    private static func ltxWeights(_ base: TensorFile, format: Format) throws -> Set<String> {
        let prefix = "model.diffusion_model.transformer_blocks."
        guard base.meta["model_version"]?.hasPrefix("2.3.") == true,
              base.meta["_quantization_metadata"] == nil,
              base.tensors.values.allSatisfy({ ["BF16", "F32"].contains($0.type) }),
              base.tensors["model.diffusion_model.audio_patchify_proj.weight"] != nil,
              base.tensors["text_embedding_projection.video_aggregate_embed.weight"] != nil,
              ["vae.decoder.", "vae.encoder.", "audio_vae.decoder.", "vocoder.bwe_generator.", "model.diffusion_model.prompt_adaln_single."].allSatisfy({ part in base.ordered.contains { $0.hasPrefix(part) } }) else {
            throw ConversionError("Select a complete LTX 2.3 22B BF16 checkpoint. Quantized files cannot be converted again.")
        }
        var counts = Array(repeating: 0, count: 48)
        var keys = Set<String>()
        for (key,t) in base.tensors where key.hasPrefix(prefix) && key.hasSuffix(".weight") {
            guard t.shape.count == 2, t.shape[0] >= 1024, t.shape[1] >= 1024, t.shape[1] % 256 == 0 else { continue }
            guard let block = Int(key.dropFirst(prefix.count).prefix(while: { $0 != "." })),
                  counts.indices.contains(block), t.type == "BF16", t.shape.max()! <= 65536 else {
                throw ConversionError("Expected unquantized LTX 2.3 BF16 weights.")
            }
            counts[block] += 1
            if format == .full || (format == .hq && (2...45).contains(block)) { keys.insert(key) }
        }
        guard counts.allSatisfy({ $0 == 28 }) else { throw ConversionError("Expected all 48 LTX 2.3 22B blocks.") }
        return keys
    }

    private static func match(_ file: TensorFile, to base: TensorFile, strength: Float, krea: Krea2Profile?,
                              moss: MossProfile?, qwen: Qwen21Profile?) throws -> [String:[AdapterPair]] {
        let input = try FileHandle(forReadingFrom: file.url)
        defer { try? input.close() }
        var result = [String:[AdapterPair]](), unused = Set(file.ordered)
        var formats = [(".lora_A.weight",".lora_B.weight"),(".lora_down.weight",".lora_up.weight"),(".lora.down.weight",".lora.up.weight")]
        if krea != nil || moss != nil {
            guard !file.ordered.contains(where: { $0.contains(".dora_scale") || $0.contains(".lora_magnitude_vector") }) else {
                throw ConversionError("DoRA merging is not supported. Choose a standard LoRA or LoKr.")
            }
            formats += [(".lora_A",".lora_B"), (".A",".B"), (".lokr_w1",".lokr_w2")]
        }
        for key in file.ordered {
            let stem: String, up: String
            if let (down, other) = formats.first(where: { key.hasSuffix($0.0) }) {
                stem = String(key.dropLast(down.count))
                up = other
            } else if krea != nil || moss != nil || qwen != nil, let r = key.range(of: #"\.lora_A\.[^.]+\.weight$"#, options: .regularExpression) {
                stem = String(key[..<r.lowerBound])
                up = key[r].replacingOccurrences(of: ".lora_A.", with: ".lora_B.")
            } else { continue }
            let target: String
            var slice: Range<Int>?
            if let match = try moss?.target(stem) ?? qwen?.target(stem) {
                target = match.key
                slice = match.rows
            } else if let krea {
                target = try krea.target(stem)
            } else {
                var name = stem
                for prefix in ["model.diffusion_model.","diffusion_model.","transformer.","base_model.model."] where name.hasPrefix(prefix) {
                    name.removeFirst(prefix.count); break
                }
                target = "model.diffusion_model." + name + ".weight"
            }
            let isLoKr = up == ".lokr_w2"
            guard let a = file.tensors[key], let b = file.tensors[stem+up],
                  let weight = base.tensors[target], weight.shape.count == 2,
                  weight.type == "BF16" || (moss != nil && weight.type == "F16") || ((krea != nil || moss != nil) && weight.type == "F32"),
                  a.type != "I8", b.type != "I8", a.shape.count == 2, b.shape.count == 2,
                  max(a.count,b.count) <= 256 << 20 else {
                throw ConversionError("Incompatible LoRA layer: " + String(stem.prefix(96)))
            }
            let rows = slice ?? (0 ..< weight.shape[0])
            guard !(result[target] ?? []).contains(where: { $0.rows.overlaps(rows) }),
                  Self.matches(a: a, b: b, shape: [rows.count, weight.shape[1]], isLoKr: isLoKr) else {
                throw ConversionError("Incompatible LoRA layer: " + String(stem.prefix(96)))
            }
            var scale = strength
            if let alpha = file.tensors[stem+".alpha"] {
                guard alpha.count <= 4, alpha.shape.allSatisfy({ $0 == 1 }) else { throw ConversionError("Invalid LoRA alpha.") }
                let value = try file.values(alpha, from: input)[0]
                guard value.isFinite else { throw ConversionError("Invalid LoRA alpha.") }
                // FlowLoRA applies alpha/rank only to low-rank pairs, not full LoKr factors.
                if !isLoKr { scale *= value / Float(a.shape[0]) }
                unused.remove(stem+".alpha")
            }
            guard scale.isFinite else { throw ConversionError("Invalid LoRA scale.") }
            result[target, default: []].append(AdapterPair(a: a, b: b, scale: scale, isLoKr: isLoKr, rows: rows))
            unused.remove(key); unused.remove(stem+up)
        }
        guard !result.isEmpty, unused.isEmpty else {
            throw ConversionError("Unsupported LoRA. All layers must match the checkpoint. No partial merges.")
        }
        return result
    }

    private static func matches(a: Tensor, b: Tensor, shape: [Int], isLoKr: Bool) -> Bool {
        guard shape.allSatisfy({ $0 <= 65536 }) else { return false }
        if isLoKr {
            return (a.shape + b.shape).allSatisfy { $0 <= 65536 }
                && shape == [a.shape[0]*b.shape[0], a.shape[1]*b.shape[1]]
        }
        return a.shape[0] == b.shape[1] && a.shape[0] <= 4096 && shape == [b.shape[0],a.shape[1]]
    }

    public static func available(in folder: URL) throws -> Int {
        let v = try folder.resourceValues(forKeys: [.volumeAvailableCapacityKey])
        guard let n = v.volumeAvailableCapacity else { throw ConversionError("Cannot determine free space.") }
        return n
    }

    public func validateDestination(_ url: URL) throws {
        let dir = url.deletingLastPathComponent()
        guard url.pathExtension.lowercased() == "safetensors", !url.lastPathComponent.hasPrefix("."),
              url.lastPathComponent.utf8.count <= 255 else { throw ConversionError("Choose a valid .safetensors filename.") }
        guard !FileManager.default.fileExists(atPath: url.path) else { throw ConversionError("File already exists. Choose a different name.") }
        guard FileManager.default.isWritableFile(atPath: dir.path) else { throw ConversionError("Choose a writable output folder.") }
        guard try Self.available(in: dir) >= outputBytes else { throw ConversionError("Not enough free space in the output folder.") }
    }

    /// Keep a private sibling file until the complete output has been checked.
    public func run(to url: URL, progress: (Double) -> Void) throws {
        try Task.checkCancellation()
        try validateDestination(url)
        let temp = url.deletingLastPathComponent().appendingPathComponent(".comfys-" + UUID().uuidString + ".partial")
        let fd = open(temp.path, O_WRONLY | O_CREAT | O_EXCL, 0o600)
        guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        let out = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        defer { try? out.close(); try? FileManager.default.removeItem(at: temp) }
        try out.write(contentsOf: header)
        try stream(progress: progress, emit: { _, data, _ in try out.write(contentsOf: data) }, finish: { _ in })
        try out.synchronize()
        try out.close()
        let result = try TensorFile(temp)
        guard result.size == outputBytes, result.tensors.count == source.tensors.count + selected.count,
              reduceToBF16.allSatisfy({ result.tensors[$0]?.type == "BF16" }),
              selected.allSatisfy({ result.tensors[$0]?.type == "I8" }) else {
            throw ConversionError("The output failed verification.")
        }
        try Task.checkCancellation()
        guard renamex_np(temp.path, url.path, UInt32(RENAME_EXCL)) == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        progress(1)
    }
    /// The optional cache consumes one tensor at a time. Never writes a second checkpoint.
    public func streamMoss(progress: (Double) throws -> Void,
                           receive: (String, [Int], String, Data, Data?) throws -> Void) throws {
        guard family == .moss, (selected.isEmpty || selected.count == 168), adapter != nil,
              let prefix = MossProfile.prefix(in: source) else { throw ConversionError("Expected a MOSS BF16 or INT8 merge.") }
        var values = Data()
        var scales: Data?
        try stream(progress: progress, emit: { _, data, isScale in
            if isScale { scales = data } else { values.append(data) }
        }, finish: { key in
            let t = source.tensors[key]!
            let dtype = selected.contains(key) ? "I8" : reduceToBF16.contains(key) ? "BF16" : t.type
            try receive(String(key.dropFirst(prefix.count)), t.shape, dtype, values, scales)
            values = Data()
            scales = nil
        })
    }

    private func stream(progress: (Double) throws -> Void,
                        emit: (String, Data, Bool) throws -> Void,
                        finish: (String) throws -> Void) throws {
        try source.unchanged()
        try adapter?.unchanged()
        let input = try FileHandle(forReadingFrom: source.url)
        defer { try? input.close() }
        let lora = try adapter.map { try FileHandle(forReadingFrom: $0.url) }
        defer { try? lora?.close() }
        try input.seek(toOffset: UInt64(source.dataStart))
        var last = 0.0
        func writeTensor(_ key: String) throws {
            try Task.checkCancellation()
            let t = source.tensors[key]!
            let quantize = selected.contains(key)
            let updates = pairs[key] ?? []
            let reduce = reduceToBF16.contains(key)
            if !quantize && updates.isEmpty && !reduce {
                var left = t.count
                while left > 0 {
                    try Task.checkCancellation()
                    let n = min(left, 16 << 20)
                    try emit(key, input.exact(n), false)
                    left -= n
                }
            } else {
                // Krea also has FP32 vectors and biases, streamed as rows of width one.
                let cols = t.shape.count == 2 ? t.shape[1] : 1
                let width = t.type == "F32" ? 4 : 2
                let rows = t.count / width / cols
                let loaded = try updates.map { pair in
                    guard let adapter, let lora else { throw ConversionError("Missing LoRA input.") }
                    return (pair, try adapter.values(pair.a, from: lora), try adapter.values(pair.b, from: lora))
                }
                var scales = [Float](repeating: 0, count: rows)
                let chunk = min(cols == 1 ? rows : 2048, (16 << 20) / cols)
                for row in stride(from: 0, to: rows, by: chunk) {
                    try Task.checkCancellation()
                    let n = min(rows - row, chunk)
                    var raw = try input.exact(n*cols*width)
                    // Preserve small LoRA deltas through rotation and scale selection.
                    let direct = (family == .moss || family == .qwen21) && (t.type == "F16" || (quantize && !loaded.isEmpty))
                    if direct {
                        var fp = Data(count: 4*n*cols)
                        raw.withUnsafeBytes { source in
                            fp.withUnsafeMutableBytes { dest in
                                let floats = dest.bindMemory(to: Float.self)
                                if t.type == "F16" {
                                    let halves = source.bindMemory(to: Float16.self)
                                    for i in halves.indices { floats[i] = Float(halves[i]) }
                                } else {
                                    unpack_bf16(source.bindMemory(to: UInt16.self).baseAddress!, floats.baseAddress!, Int32(n*cols))
                                }
                            }
                        }
                        raw = fp
                    }
                    // A read can straddle two Q/K/V slices. Offset the base within
                    // this chunk and the adapter within its own slice independently.
                    for (pair, a, b) in loaded {
                        let span = pair.rows.clamped(to: row ..< (row + n))
                        guard !span.isEmpty else { continue }
                        let rank = pair.a.shape[0]
                        let first = span.lowerBound - pair.rows.lowerBound
                        let count = Int32(span.count)
                        let ok = raw.withUnsafeMutableBytes { data in
                            let start = data.baseAddress!.advanced(by: (span.lowerBound - row) * cols * (direct ? 4 : width))
                            if pair.isLoKr {
                                return merge_lokr(start, direct || t.type == "F32", a, b, Int32(first), count,
                                                  Int32(cols), Int32(pair.b.shape[0]), Int32(pair.b.shape[1]), pair.scale)
                            }
                            return b.withUnsafeBufferPointer { right in
                                let up = right.baseAddress! + first * rank
                                if direct || t.type == "F32" {
                                    return merge_f32(start.assumingMemoryBound(to: Float.self), a, up,
                                                     count, Int32(cols), Int32(rank), pair.scale)
                                }
                                return merge_bf16(start.assumingMemoryBound(to: UInt16.self), a, up,
                                                  count, Int32(cols), Int32(rank), pair.scale)
                            }
                        }
                        guard ok else { throw ConversionError("Invalid merge result in " + key) }
                    }
                    if quantize {
                        var q = Data(count: n*cols)
                        let ok = raw.withUnsafeBytes { input in
                            q.withUnsafeMutableBytes { bytes in
                                scales.withUnsafeMutableBufferPointer { s in
                                    let dst = bytes.bindMemory(to: Int8.self).baseAddress!
                                    let scale = s.baseAddress! + row
                                    if direct {
                                        return convrot_mse_f32(input.bindMemory(to: Float.self).baseAddress!, dst, scale, Int32(n), Int32(cols))
                                    }
                                    let src = input.bindMemory(to: UInt16.self).baseAddress!
                                    if family != .ltx {
                                        return convrot_mse(src, dst, scale, Int32(n), Int32(cols))
                                    }
                                    let error = convrot(src, dst, scale, Int32(n), Int32(cols))
                                    return error.isFinite && error < 1
                                }
                            }
                        }
                        guard ok else { throw ConversionError("Invalid INT8 result in " + key) }
                        try emit(key, q, false)
                    } else if reduce {
                        var packed = Data(count: n*cols*2)
                        let ok = raw.withUnsafeBytes { src in
                            packed.withUnsafeMutableBytes { dst in
                                pack_bf16(src.bindMemory(to: Float.self).baseAddress!,
                                          dst.bindMemory(to: UInt16.self).baseAddress!, Int32(n*cols))
                            }
                        }
                        guard ok else { throw ConversionError("Invalid BF16 result in " + key) }
                        try emit(key, packed, false)
                    } else { try emit(key, raw, false) }
                }
                if quantize { try emit(key, scales.withUnsafeBytes { Data($0) }, true) }
            }
            try finish(key)
        }
        // A server worker can live for the entire session. Release Foundation
        // read buffers per tensor instead of keeping a checkpoint per merge.
        for key in source.ordered {
            try autoreleasepool { try writeTensor(key) }
            let t = source.tensors[key]!
            let done = Double(t.start+t.count) / Double(source.size)
            if done-last >= 0.002 { try progress(done); last = done }
        }
        try source.unchanged()
        try adapter?.unchanged()
    }
}

// Compatibility with the original LTX conversion tools.
public typealias LTXConversion = CheckpointConversion
