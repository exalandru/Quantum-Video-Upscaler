import Foundation

public enum BatchRule {
    public static let wholeShotMaxFrames = 145
    public static let wholeShotMaxShortSide = 1080
    public static let tiledBatch = 33
    public static let tiledOverlap = 4

    /// Auto: whole shot in one batch when <= 145 frames at <= 1080 short side; otherwise 33 frames with 4 frames overlap.
    public static func batch(frames: Int, shortOut: Int) -> (batch: Int, overlap: Int) {
        if frames <= wholeShotMaxFrames && shortOut <= wholeShotMaxShortSide { return (frames, 0) }
        return (tiledBatch, tiledOverlap)
    }

    /// "Whole shot": the frame count when it is 4n+1, otherwise the next 4n+1 above (numz pads the missing frames).
    public static func wholeShotBatch(frames: Int) -> Int {
        frames <= 1 ? 1 : (frames % 4 == 1 ? frames : (frames / 4 + 1) * 4 + 1)
    }

    /// Custom 4n+1 values the stepper offers: 5, 9, 13 ... up to the processed frame count.
    public static func customOptions(frames: Int) -> [Int] {
        guard frames >= 5 else { return [] }
        return stride(from: 5, through: frames, by: 4).map { $0 }
    }

    /// Batch size and temporal overlap for a choice. A single frame is always batch 1 (numz treats T=1 as an image).
    /// Overlap is 4 when the batches are smaller than the shot, 0 otherwise (Auto keeps the v1 rule).
    public static func resolve(_ c: BatchChoice, frames: Int, shortOut: Int) -> (batch: Int, overlap: Int) {
        if frames <= 1 { return (1, 0) }
        switch c {
        case .auto: return batch(frames: frames, shortOut: shortOut)
        case .whole: return (wholeShotBatch(frames: frames), 0)
        case .custom(let n):
            let b = max(5, min(n, wholeShotBatch(frames: frames)))
            return (b, b < frames ? tiledOverlap : 0)
        }
    }

    /// Frames numz really holds per batch (it never batches more frames than the shot has).
    public static func effectiveBatch(_ batch: Int, frames: Int) -> Int { max(1, min(batch, frames)) }
}

/// Per-machine measured speed, refined from finished jobs.
public struct TimingHistory: Codable, Equatable, Sendable {
    /// seconds per (frame * pixel), most recent last, per kind raw value.
    public var samples: [String: [Double]] = [:]
    public init() {}
    public init(from decoder: Decoder) throws {
        samples = try decoder.container(keyedBy: CodingKeys.self).decodeIfPresent([String: [Double]].self, forKey: .samples) ?? [:]
    }
    enum CodingKeys: String, CodingKey { case samples }

    public mutating func record(kind: StageKind, seconds: Double, frames: Int, pixels: Int) {
        guard frames > 0, pixels > 0, seconds > 0 else { return }
        var s = samples[kind.rawValue] ?? []
        s.append(seconds / Double(frames) / Double(pixels))
        samples[kind.rawValue] = Array(s.suffix(8))
    }
    public func coefficient(_ kind: StageKind) -> Double? {
        guard let s = samples[kind.rawValue], !s.isEmpty else { return nil }
        let sorted = s.sorted()
        return sorted[sorted.count / 2]
    }
}

public enum Estimate {
    /// Initial SeedVR2 model: seconds per frame = 4.3e-6 * output pixels (measured 8.9 s at 1920x1080, 36.9 s at 3842x2160).
    public static let seedvr2SecondsPerOutputPixel = 4.3e-6
    /// Hone (Real-ESRGAN x4 tiled on MPS + filters): ~1.0 s/frame measured at 1920x1080 input; cost follows input pixels.
    public static let honeSecondsPerInputPixel = 4.8e-7
    /// Final ProRes encode of 4K frames.
    public static let finalSecondsPerPixel = 6e-8
    public static let seedvr2ModelLoadSeconds = 20.0

    public struct StageEstimate: Equatable, Sendable {
        public var seconds: Double
        public var measured: Bool   // false = initial "est." model
    }

    public static func stage(_ st: Stage, input: Size, frames: Int, history: TimingHistory = .init()) -> StageEstimate {
        let out = Resolution.output(of: st, input: input)
        switch st.kind {
        case .seedvr2:
            if let c = history.coefficient(.seedvr2) { return .init(seconds: c * Double(frames) * Double(out.pixels), measured: true) }
            return .init(seconds: seedvr2SecondsPerOutputPixel * Double(out.pixels) * Double(frames) + seedvr2ModelLoadSeconds, measured: false)
        case .hone:
            if let c = history.coefficient(.hone) { return .init(seconds: c * Double(frames) * Double(input.pixels), measured: true) }
            return .init(seconds: honeSecondsPerInputPixel * Double(input.pixels) * Double(frames), measured: false)
        }
    }

    /// Total job estimate including the final encode (not for previews).
    public static func job(source: Size, stages: [Stage], output: OutputSettings, frames: Int, preview: Bool, history: TimingHistory = .init()) -> StageEstimate {
        var cur = source
        var total = 0.0
        var allMeasured = true
        for st in stages where st.enabled {
            let e = stage(st, input: cur, frames: frames, history: history)
            total += e.seconds; allMeasured = allMeasured && e.measured
            cur = Resolution.output(of: st, input: cur)
        }
        if !preview {
            let f = Resolution.finalSize(source: source, stages: stages, output: output)
            total += finalSecondsPerPixel * Double(f.pixels) * Double(frames)
        }
        return .init(seconds: total, measured: allMeasured)
    }

    /// Peak GPU/unified memory estimate (GB) of a SeedVR2 stage.
    public static func seedvr2PeakGB(_ st: Stage, input: Size, frames: Int, model: MemoryModel = .seededQ8, batchOverride: Int? = nil) -> Double {
        let out = Resolution.output(of: st, input: input)
        let short = Resolution.seedvr2ShortOut(st.seedvr2.output, input: input)
        let b = batchOverride ?? BatchRule.resolve(st.seedvr2.batch, frames: frames, shortOut: short).batch
        return model.estimate(outputPixels: out.pixels, batch: BatchRule.effectiveBatch(b, frames: frames))
    }

    /// "2 h 20", "34 min", "45 s"
    public static func format(_ seconds: Double) -> String {
        let s = Int(seconds.rounded())
        if s >= 3600 { return "\(s / 3600) h \(String(format: "%02d", (s % 3600) / 60))" }
        if s >= 60 { return "\((s + 30) / 60) min" }
        return "\(s) s"
    }
}
