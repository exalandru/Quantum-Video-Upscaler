import Foundation
import SeedVR2MLX

/// `stage_job.json` of the non-SeedVR2 stages (the app's stage job contract):
/// `{"stage": "hone"|"final"|"stabilise", "input", "output", "params": {...}, "range": {"start", "count"}, "audio_from"}`.
public struct StageSpec {
    public var stage: String
    public var input: String
    public var output: String
    public var params: [String: Any]
    public var rangeStart: Int
    public var rangeCount: Int
    public var audioFrom: String?

    public init(stage: String, input: String, output: String, params: [String: Any] = [:], rangeStart: Int = 0, rangeCount: Int = 0, audioFrom: String? = nil) {
        self.stage = stage; self.input = input; self.output = output; self.params = params
        self.rangeStart = rangeStart; self.rangeCount = rangeCount; self.audioFrom = audioFrom
    }

    public static func parse(_ data: Data) throws -> StageSpec {
        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any] else { throw EngineError("stage job is not a JSON object") }
        guard let stage = obj["stage"] as? String else { throw EngineError("stage job: missing \"stage\"") }
        guard let input = obj["input"] as? String, let output = obj["output"] as? String else { throw EngineError("stage job: missing \"input\"/\"output\"") }
        let range = (obj["range"] as? [String: Any]) ?? [:]
        return StageSpec(stage: stage, input: input, output: output, params: (obj["params"] as? [String: Any]) ?? [:],
                         rangeStart: (range["start"] as? NSNumber)?.intValue ?? 0, rangeCount: (range["count"] as? NSNumber)?.intValue ?? 0,
                         audioFrom: obj["audio_from"] as? String)
    }

    public static func load(_ path: String) throws -> StageSpec {
        guard let d = FileManager.default.contents(atPath: path) else { throw EngineError("cannot read \(path)") }
        return try parse(d)
    }

    // typed params with the reference defaults
    public func double(_ k: String, _ def: Double) -> Double { (params[k] as? NSNumber)?.doubleValue ?? def }
    public func int(_ k: String, _ def: Int) -> Int { (params[k] as? NSNumber)?.intValue ?? def }
    public func string(_ k: String, _ def: String) -> String { (params[k] as? String) ?? def }
    /// Truthiness of the reference `params.get(k, def)` for the JSON values the app writes (bool / number / string / null).
    public func bool(_ k: String, _ def: Bool) -> Bool {
        guard let v = params[k] else { return def }
        if v is NSNull { return false }
        if let n = v as? NSNumber { return n.doubleValue != 0 }
        if let s = v as? String { return !s.isEmpty }
        return true
    }
}

/// The engine's non-SeedVR2 stages (every stage of the former worker).
public enum NativeStages {
    /// Runs a hone / final / stabilise job; throws for unknown stages.
    public static func run(_ job: StageSpec, events: EventSink, cancel: CancelToken? = nil) throws {
        switch job.stage {
        case "hone": try HoneStage(events: events, cancel: cancel).run(job)
        case "final": try FinalStage(events: events, cancel: cancel).run(job)
        case "stabilise": try StabiliseStage(events: events, cancel: cancel).run(job)
        default: throw EngineError("unknown stage '\(job.stage)'")
        }
    }

    /// The stage name of a job file without parsing the rest (the executable dispatches on it).
    public static func stageName(ofJobAt path: String) -> String? {
        guard let d = FileManager.default.contents(atPath: path), let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return nil }
        return o["stage"] as? String
    }
}

/// Stops a decode early (the analyse pass reads only up to the last sampled frame).
struct StopDecoding: Error {}
