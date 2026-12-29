// Development: do two files of the same model (e.g. int8 ConvRot and FP8) hold the same weights after loading? CPU only.

import Foundation
import MLX

public enum QuantCompareDebug {
    /// Cosine similarity per layer (first `rows` outputs) through both loaders: whole file and block by block.
    public static func run(_ a: URL, against b: URL, layers: [String], prefix: String = "model.diffusion_model.", rows: Int = 64) throws {
        try onCPU {
            let x = try pick(a, layers, prefix), y = try pick(b, layers, prefix)
            let stream = try BlockStream(url: a)
            for l in layers {
                guard let wx = x[prefix + l + ".weight"], let wy = y[prefix + l + ".weight"] else {
                    throw SDXLError.unsupported("Missing weight: \(l)")
                }
                let ids = MLXArray(Int32(0) ..< Int32(min(rows, wx.shape[0])))
                let r = wy.rows(ids, dtype: .float32)
                var line = String(format: "%@: entire file %.5f", l, cosine(wx.rows(ids, dtype: .float32), r))
                if let s = try stream.block(prefix + l + ".")["weight"] {
                    line += String(format: ", block by block %.5f", cosine(s.rows(ids, dtype: .float32), r))
                }
                print(line)
            }
            stream.finish()
        }
    }

    private static func pick(_ url: URL, _ layers: [String], _ prefix: String) throws -> [String: StoredWeight] {
        // everything else is skipped, so the test stays small
        let wanted = Set(layers.map { prefix + $0 + ".weight" })
        let others = safetensorsDTypes(url).keys.filter { k in k.hasSuffix(".weight") && !wanted.contains(k) }
        return try loadStoredWeights(url, skipPrefixes: Array(others).filter { o in !wanted.contains { $0.hasPrefix(o) } })
    }

    private static func cosine(_ a: MLXArray, _ b: MLXArray) -> Float {
        ((a * b).sum() / sqrt((a * a).sum() * (b * b).sum())).item(Float.self)
    }
}
