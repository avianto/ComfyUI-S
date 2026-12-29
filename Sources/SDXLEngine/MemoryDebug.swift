// Development: memory of Krea 2's parts (loading, one model pass, VAE decode), on the CPU unless `gpu`.

import Foundation
import MLX

public enum MemoryDebug {
    public static func krea2(_ url: URL, vae: URL?, size: Int?, gpu: Bool, cacheGB: Double?) throws {
        let body = {
            if let cacheGB { Memory.cacheLimit = Int(cacheGB * 1e9) }
            func gb(_ n: Int) -> String { String(format: "%.2f GB", Double(n) / 1e9) }
            func report(_ what: String, _ f: () throws -> Void) rethrows {
                Memory.clearCache()
                let base = Memory.activeMemory, t0 = Date()
                Memory.peakMemory = 0
                var most = 0
                let done = DispatchSemaphore(value: 0), ended = DispatchSemaphore(value: 0)
                Thread.detachNewThread {
                    while done.wait(timeout: .now() + 0.005) == .timedOut { most = max(most, Memory.activeMemory + Memory.cacheMemory) }
                    ended.signal()
                }
                try f()
                done.signal(); ended.wait()
                print("\(what): \(String(format: "%.1f", Date().timeIntervalSince(t0))) s, before \(gb(base)), peak usage \(gb(Memory.peakMemory)), with cache \(gb(most)), after \(gb(Memory.activeMemory))")
            }
            var model: Krea2Transformer?
            if url.path != "/none" { try report("Load") { model = try Krea2Transformer(url: url) } }
            guard let size else { return }
            let latent = MLXRandom.normal([1, 16, size / 8, size / 8], key: MLXRandom.key(1)), context = MLXRandom.normal([1, 120, 12 * 2560], key: MLXRandom.key(2)).asType(.bfloat16)
            eval(latent, context)
            if model != nil { report("One pass \(size)²") { eval(model!(latent, sigma: 0.7, context: context)) } }
            if let vae {
                let v = try WanImageVAE(url: vae)
                eval(Array(v.w.values))
                let z = latent * 0.5
                eval(z)
                let usual = v.bandPixels, taps = 1_000_000_000
                // reference: the whole image on the CPU
                v.bandPixels = .max
                let reference: MLXArray? = try onCPU { v.decode(z).pixels }
                for (name, band, limit) in [("precise, untiled", Int.max, 0), ("precise, striped", usual, 0), ("untiled", .max, taps), ("striped", usual, taps)] {
                    v.bandPixels = band; v.tapBytes = limit
                    var px: MLXArray?
                    report("VAE decode \(size)² \(name)") { px = v.decode(z).pixels }
                    if let r = reference {
                        let d = abs(r.asType(.int32) - px!.asType(.int32))
                        print("  Reference difference: maximum \(d.max().item(Int.self)) out of 255, mean \(d.asType(.float32).mean().item(Float.self))")
                    }
                }
            }
        }
        if gpu { try body() } else { try onCPU(body) }
    }
}
