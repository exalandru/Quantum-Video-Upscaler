import Foundation

/// `stage_job.json` as written by the app (the stage job contract shared by every stage):
/// `{"stage":"seedvr2","input":path,"output":path,"params":{...},"range":{"start":n,"count":n}}`.
/// Weights in `params`: `precision` ("q8" | "q6", informational: the bits come from the DiT file), `dit`, `vae`, `text_pos` (file paths).
public struct StageJob: Equatable, Sendable {
    public var stage: String
    public var input: String
    public var output: String
    public var model: String
    public var outputSpec: String
    public var softness: Double
    public var colour: String
    public var seed: Int
    public var batch: String
    public var precision: String
    public var ditPath: String?
    public var vaePath: String?
    public var textPosPath: String?
    public var rangeStart: Int
    public var rangeCount: Int

    public static func parse(_ data: Data) throws -> StageJob {
        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any] else { throw EngineError("stage job is not a JSON object") }
        guard let stage = obj["stage"] as? String else { throw EngineError("stage job: missing \"stage\"") }
        guard let input = obj["input"] as? String, let output = obj["output"] as? String else { throw EngineError("stage job: missing \"input\"/\"output\"") }
        let p = (obj["params"] as? [String: Any]) ?? [:]
        func num(_ v: Any?) -> Double? { (v as? NSNumber)?.doubleValue }
        let range = (obj["range"] as? [String: Any]) ?? [:]
        // "batch" is "auto" | "whole" | "<n>" (a number is accepted too)
        let batch: String
        if let s = p["batch"] as? String { batch = s } else if let n = p["batch"] as? NSNumber { batch = n.stringValue } else { batch = "auto" }
        let spec: String
        if let s = p["output"] as? String { spec = s } else if let n = p["output"] as? NSNumber { spec = n.stringValue } else { spec = "x4" }
        return StageJob(stage: stage, input: input, output: output, model: (p["model"] as? String) ?? "7b_sharp", outputSpec: spec,
                        softness: num(p["softness"]) ?? 0, colour: (p["color"] as? String) ?? "lab", seed: Int(num(p["seed"]) ?? 42),
                        batch: batch, precision: (p["precision"] as? String) ?? "q8",
                        ditPath: p["dit"] as? String, vaePath: p["vae"] as? String, textPosPath: p["text_pos"] as? String,
                        rangeStart: Int(num(range["start"]) ?? 0), rangeCount: Int(num(range["count"]) ?? 0))
    }

    public static func load(_ path: String) throws -> StageJob {
        guard let d = FileManager.default.contents(atPath: path) else { throw EngineError("cannot read \(path)") }
        return try parse(d)
    }
}

/// The weight files of a SeedVR2 run, named explicitly by the app in the job's params (`dit`, `vae`, `text_pos`):
/// the quantised DiT (`<models>/seedvr2-<model>/<q8|q6>/dit.safetensors`), the shared VAE (`<models>/seedvr2-vae/vae.safetensors`)
/// and the positive text embedding (bundled with the app). DiT and VAE each sit next to a `qvu-model.json` manifest.
public struct SeedWeights: Sendable, Equatable {
    public let dit: URL
    public let vae: URL
    public let textPos: URL

    public init(dit: URL, vae: URL, textPos: URL) { self.dit = dit; self.vae = vae; self.textPos = textPos }

    public static func resolve(job: StageJob) throws -> SeedWeights {
        guard let d = job.ditPath, let v = job.vaePath, let t = job.textPosPath else {
            throw EngineError("seedvr2 job: params \"dit\", \"vae\" and \"text_pos\" (weight file paths) are required")
        }
        return SeedWeights(dit: URL(fileURLWithPath: d), vae: URL(fileURLWithPath: v), textPos: URL(fileURLWithPath: t))
    }

    /// Bits of the quantised DiT as recorded in its manifest.
    public func ditBits() -> Int? {
        let m = dit.deletingLastPathComponent().appendingPathComponent(SeedVR2Converter.manifestFile)
        guard let d = try? Data(contentsOf: m), let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return nil }
        return (o["bits"] as? NSNumber)?.intValue
    }

    /// The files exist and DiT / VAE have the byte size their manifest records (the full SHA-256 check is the app's job and is cached).
    public func checkSizes() throws {
        for f in [dit, vae, textPos] {
            guard FileManager.default.fileExists(atPath: f.path) else { throw EngineError("SeedVR2 weights missing: \(f.path)") }
        }
        for f in [dit, vae] {
            let man = f.deletingLastPathComponent().appendingPathComponent(SeedVR2Converter.manifestFile)
            guard let d = try? Data(contentsOf: man), let m = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
                  let files = m["files"] as? [[String: Any]] else { throw EngineError("SeedVR2 weights: \(man.path) missing or unreadable") }
            guard let e = files.first(where: { $0["path"] as? String == f.lastPathComponent }), let bytes = (e["bytes"] as? NSNumber)?.int64Value else {
                throw EngineError("SeedVR2 weights: \(f.lastPathComponent) is not listed in \(man.path)")
            }
            let size = ((try? FileManager.default.attributesOfItem(atPath: f.path)[.size]) as? NSNumber)?.int64Value ?? -1
            if size != bytes { throw EngineError("SeedVR2 weights: \(f.lastPathComponent) has \(size) bytes, the manifest says \(bytes); the file is damaged or incomplete") }
        }
    }
}
