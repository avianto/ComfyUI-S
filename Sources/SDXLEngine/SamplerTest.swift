// Runs schedules and samplers on the cases written by Tools/sampler-tests/convergence.py (toy model, fixed sigmas and noise).

import Foundation
import MLX

public enum SamplerDebug {
    /// `cases`: folder with cases.json and data.safetensors; writes swift.json (curves) and swift.safetensors (results).
    public static func run(cases dir: URL) throws -> String {
        struct Curve: Decodable { var id: String, name: String, steps: Int, table: String }
        struct Run: Decodable { var id: String, sampler: String, sigmas: [Double], flow: Bool, sigma_min: Double, sigma_max: Double, first: Double? }
        struct Cases: Decodable { var tables: [String: [Double]], curves: [Curve], runs: [Run] }
        let cases = try JSONDecoder().decode(Cases.self, from: Data(contentsOf: dir.appending(path: "cases.json")))
        let data = try loadArrays(url: dir.appending(path: "data.safetensors"))

        var curves: [String: [Double]] = [:]
        for c in cases.curves { curves[c.id] = Schedules.curve(c.name, steps: c.steps, table: cases.tables[c.table] ?? []) }
        try JSONEncoder().encode(curves).write(to: dir.appending(path: "swift.json"))

        var out: [String: MLXArray] = [:], failed: [String] = []
        let a = data["a"]!, b = data["b"]!, start = data["x"]!, noises = data["noise"]!
        for r in cases.runs {
            var draws = 0, last: MLXArray?
            // a smooth nonlinear "model": x0 = tanh(x·a / (1 + σ)) + b·σ/(1 + σ); uncond with half of b
            func toy(_ x: MLXArray, _ s: Double, _ k: Float) -> MLXArray {
                tanh(x * a / Float(1 + s)) + b * Float(s / (1 + s)) * k
            }
            let tMax = r.sigma_max
            let model = SamplerModel(flow: r.flow, firstSigmaForSNR: r.first, sigmaMin: r.sigma_min, sigmaMax: tMax,
                                     percentToSigma: { r.flow ? 1 - $0 : tMax * pow(1 - $0, 3) }, uncond: { last })
            do {
                out[r.id] = try runSampler(
                    r.sampler, x: start * Float(r.flow ? 1 : r.sigmas[0]), sigmas: r.sigmas,
                    denoise: { x, s in
                        let u = toy(x, s, 0.5), c = toy(x, s, 1)
                        last = u
                        return u + (c - u) * 2
                    },
                    noise: { draws += 1; return noises[(draws - 1) % noises.dim(0)] },
                    step: { _, _ in }, model: model)
            } catch { failed.append("\(r.id): \(error.localizedDescription)") }
        }
        eval(Array(out.values))
        try save(arrays: out, url: dir.appending(path: "swift.safetensors"))
        return "\(curves.count) curves, \(out.count) runs, \(failed.count) failed\n" + failed.joined(separator: "\n")
    }
}
