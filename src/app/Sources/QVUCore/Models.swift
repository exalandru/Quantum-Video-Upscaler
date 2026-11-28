import Foundation

// MARK: - Probe result

public struct ShotInfo: Codable, Equatable, Sendable {
    public var width: Int
    public var height: Int
    public var fps: String            // "24/1"
    public var frames: Int
    public var duration: Double
    public var colorSpace: String?    // ffprobe color_space, e.g. "smpte170m"
    public var colorPrimaries: String?
    public var colorTransfer: String?
    public var colorRange: String?
    public var codec: String
    public var hasAudio: Bool
    public var audioDescription: String?

    public init(width: Int, height: Int, fps: String, frames: Int, duration: Double, colorSpace: String? = nil,
                colorPrimaries: String? = nil, colorTransfer: String? = nil, colorRange: String? = nil,
                codec: String = "", hasAudio: Bool = false, audioDescription: String? = nil) {
        self.width = width; self.height = height; self.fps = fps; self.frames = frames; self.duration = duration
        self.colorSpace = colorSpace; self.colorPrimaries = colorPrimaries; self.colorTransfer = colorTransfer
        self.colorRange = colorRange; self.codec = codec; self.hasAudio = hasAudio; self.audioDescription = audioDescription
    }

    public var fpsValue: Double {
        let parts = fps.split(separator: "/").compactMap { Double($0) }
        if parts.count == 2, parts[1] != 0 { return parts[0] / parts[1] }
        return parts.first ?? 24
    }

    /// Short colour description for the card tags, e.g. "SMPTE 170M".
    public var colourTag: String {
        switch colorSpace {
        case "smpte170m": return "SMPTE 170M"
        case "bt470bg": return "BT.470BG"
        case "bt709": return "BT.709"
        case .some(let s): return s
        case nil: return "untagged"
        }
    }
    public var isSDMatrix: Bool { colorSpace == "smpte170m" || colorSpace == "bt470bg" }
}

// MARK: - Stage parameters

public enum StageKind: String, Codable, Sendable, CaseIterable {
    case seedvr2, hone
    public var title: String { self == .seedvr2 ? "SeedVR2" : "Hone 1.0" }
}

public enum SeedModel: String, Codable, Sendable, CaseIterable {
    case b3 = "3b", b7 = "7b", b7sharp = "7b_sharp"
    public var label: String { switch self { case .b3: "3B"; case .b7: "7B"; case .b7sharp: "7B sharp" } }
}

/// SeedVR2 output size: a whole factor of the input short side, x1 (same size: restoration only) ... x6. Stored as "x1" ... "x6".
public enum SeedOutput: String, Codable, Equatable, Sendable, Hashable, CaseIterable {
    case x1, x2, x3, x4, x5, x6

    public var factor: Int { Self.all.firstIndex(of: self)! + 1 }
    public static func factor(_ n: Int) -> SeedOutput { all[min(6, max(1, n)) - 1] }
    public var label: String { "×\(factor)" }
    /// Engine spec: "x1" ... "x6".
    public var spec: String { rawValue }
    public static let all: [SeedOutput] = [.x1, .x2, .x3, .x4, .x5, .x6]
}

public enum ColourFix: String, Codable, Sendable, CaseIterable {
    case lab, wavelet, none
    public var label: String { switch self { case .lab: "LAB"; case .wavelet: "Wavelet"; case .none: "Off" } }
}

/// SeedVR2 batch size: Auto (the v1 rule), the whole shot in one batch, or a custom 4n+1 value.
public enum BatchChoice: Codable, Equatable, Hashable, Sendable {
    case auto, whole, custom(Int)
    public var spec: String {
        switch self { case .auto: "auto"; case .whole: "whole"; case .custom(let n): String(n) }
    }
    public init(spec: String) {
        switch spec { case "auto": self = .auto; case "whole": self = .whole
        default: self = Int(spec).map { .custom($0) } ?? .auto }
    }
    public init(from decoder: Decoder) throws { self.init(spec: try decoder.singleValueContainer().decode(String.self)) }
    public func encode(to encoder: Encoder) throws { var c = encoder.singleValueContainer(); try c.encode(spec) }
}

/// Which band the temporal stabilisation covers.
public enum StabBand: String, Codable, Sendable, CaseIterable {
    case fine, medium
    public var label: String { self == .fine ? "Fine" : "Fine + medium" }
}

public struct SeedVR2Params: Codable, Equatable, Sendable {
    public var model: SeedModel = .b7sharp
    public var output: SeedOutput = .x4
    /// 0..1 -> `--latent_noise_scale`
    public var softness: Double = 0
    public var colour: ColourFix = .lab
    /// Fixed seed, used only when `seedAuto` is off.
    public var seed: Int = 42
    /// On (default): a new random seed for every run; the seed used is stored in the step record.
    public var seedAuto: Bool = true
    public var batch: BatchChoice = .auto
    /// DiT weights: q8 (default) or q6 (MLX affine 8 / 6 bit, converted on this Mac when the model is installed).
    public var precision: SeedPrecision = .q8
    /// Temporal stabilisation of the high-pass band, run right after the engine on the stage output (OFF by default since v7).
    public var stabilise: Bool = false
    /// 0..1 (blend weight of the motion-compensated neighbours).
    public var stabiliseStrength: Double = 1.0
    /// Neighbours on each side: 1...6 (default 4).
    public var stabiliseRadius: Int = 4
    /// Band that is stabilised: Fine (below 2 px) or Fine + medium (below 8 px on the 1920-line grid). Default Fine + medium.
    public var stabiliseBand: StabBand = .medium
    public init(model: SeedModel = .b7sharp, output: SeedOutput = .x4, softness: Double = 0, colour: ColourFix = .lab, seed: Int = 42,
                seedAuto: Bool = true, batch: BatchChoice = .auto, precision: SeedPrecision = .q8,
                stabilise: Bool = false, stabiliseStrength: Double = 1.0, stabiliseRadius: Int = 4, stabiliseBand: StabBand = .medium) {
        self.model = model; self.output = output; self.softness = softness; self.colour = colour; self.seed = seed
        self.seedAuto = seedAuto; self.batch = batch; self.precision = precision
        self.stabilise = stabilise; self.stabiliseStrength = stabiliseStrength; self.stabiliseRadius = stabiliseRadius; self.stabiliseBand = stabiliseBand
    }
    /// The stabilise step runs (a strength of 0 is the same as off).
    public var stabilises: Bool { stabilise && stabiliseStrength > 0 }
    /// Single-frame previews skip it (a one-frame T cannot be stabilised).
    public func stilises(for job: Job) -> Bool { stabilises && !job.isPreview }
    enum CodingKeys: String, CodingKey { case model, output, softness, colour, seed, seedAuto, batch, precision, stabilise, stabiliseStrength, stabiliseRadius, stabiliseBand }
    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        model = try c.decodeIfPresent(SeedModel.self, forKey: .model) ?? .b7sharp
        output = try c.decodeIfPresent(SeedOutput.self, forKey: .output) ?? .x4
        softness = try c.decodeIfPresent(Double.self, forKey: .softness) ?? 0
        colour = try c.decodeIfPresent(ColourFix.self, forKey: .colour) ?? .lab
        seed = try c.decodeIfPresent(Int.self, forKey: .seed) ?? 42
        seedAuto = try c.decodeIfPresent(Bool.self, forKey: .seedAuto) ?? true
        batch = try c.decodeIfPresent(BatchChoice.self, forKey: .batch) ?? .auto
        precision = try c.decodeIfPresent(SeedPrecision.self, forKey: .precision) ?? .q8
        stabilise = try c.decodeIfPresent(Bool.self, forKey: .stabilise) ?? false
        stabiliseStrength = try c.decodeIfPresent(Double.self, forKey: .stabiliseStrength) ?? 1.0
        stabiliseBand = try c.decodeIfPresent(StabBand.self, forKey: .stabiliseBand) ?? .medium
        stabiliseRadius = min(6, max(1, try c.decodeIfPresent(Int.self, forKey: .stabiliseRadius) ?? 4))
    }
}

public enum HoneMode: String, Codable, Sendable, CaseIterable {
    case auto, relative, manual
    public var label: String { rawValue.capitalized }
}

/// Hone output size: a factor of the stage input, a standard size, or a custom size.
/// A size whose aspect matches the input (within 0.5 %) is produced exactly (the 1-3 px remainder is cropped, centred);
/// otherwise it is a box the picture is fitted into with its aspect kept (never stretched).
public enum HoneScale: Codable, Equatable, Hashable, Sendable {
    case x1, x2, x4
    case size(Int, Int)
    case custom(Int, Int)

    public static let uhd = HoneScale.size(3840, 2160)

    /// Value the engine understands: "1x" / "2x" / "4x" / "WxH".
    public var spec: String {
        switch self {
        case .x1: "1x"; case .x2: "2x"; case .x4: "4x"
        case .size(let w, let h), .custom(let w, let h): "\(w)x\(h)"
        }
    }
    public var label: String {
        switch self {
        case .x1: "1×"; case .x2: "2×"; case .x4: "4×"
        case .size(let w, let h): "\(w)×\(h)"
        case .custom: "Custom"
        }
    }
    /// Storage form: spec, with "custom:" in front of a custom size.
    var stored: String { if case .custom = self { return "custom:" + spec }; return spec }

    public init?(stored s: String) {
        func wh(_ t: Substring) -> (Int, Int)? {
            let p = t.split(separator: "x").compactMap { Int($0) }
            return p.count == 2 && p[0] > 0 && p[1] > 0 ? (p[0], p[1]) : nil
        }
        switch s {
        case "1x": self = .x1; case "2x": self = .x2; case "4x": self = .x4
        default:
            if s.hasPrefix("custom:"), let (w, h) = wh(s.dropFirst(7)) { self = .custom(w, h) }
            else if let (w, h) = wh(Substring(s)) { self = .size(w, h) }
            else { return nil }
        }
    }
    public init(from decoder: Decoder) throws {
        let s = try decoder.singleValueContainer().decode(String.self)
        guard let v = HoneScale(stored: s) else { throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "bad HoneScale \(s)")) }
        self = v
    }
    public func encode(to encoder: Encoder) throws { var c = encoder.singleValueContainer(); try c.encode(stored) }
}

public struct HoneParams: Codable, Equatable, Sendable {
    public var mode: HoneMode = .auto
    public var scale: HoneScale = .uhd
    /// Manual values, or offsets in Relative mode. -1..1
    public var noise: Double = 0
    public var details: Double = 0
    public var sharpen: Double = 0
    /// 0..0.1
    public var grain: Double = 0
    public var grainSize: Double = 1
    /// 0..1
    public var recover: Double = 0.2
    /// Temporal stabilisation of the finished Hone frames (v6; OFF by default since v7): Fine band, radius 4 (measured).
    public var stabilise: Bool = false
    public init(mode: HoneMode = .auto, scale: HoneScale = .uhd, noise: Double = 0, details: Double = 0, sharpen: Double = 0,
                grain: Double = 0, grainSize: Double = 1, recover: Double = 0.2, stabilise: Bool = false) {
        self.mode = mode; self.scale = scale; self.noise = noise; self.details = details; self.sharpen = sharpen
        self.grain = grain; self.grainSize = grainSize; self.recover = recover; self.stabilise = stabilise
    }
    enum CodingKeys: String, CodingKey { case mode, scale, noise, details, sharpen, grain, grainSize, recover, stabilise }
    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        mode = try c.decodeIfPresent(HoneMode.self, forKey: .mode) ?? .auto
        scale = try c.decodeIfPresent(HoneScale.self, forKey: .scale) ?? .uhd
        noise = try c.decodeIfPresent(Double.self, forKey: .noise) ?? 0
        details = try c.decodeIfPresent(Double.self, forKey: .details) ?? 0
        sharpen = try c.decodeIfPresent(Double.self, forKey: .sharpen) ?? 0
        grain = try c.decodeIfPresent(Double.self, forKey: .grain) ?? 0
        grainSize = try c.decodeIfPresent(Double.self, forKey: .grainSize) ?? 1
        recover = try c.decodeIfPresent(Double.self, forKey: .recover) ?? 0.2
        stabilise = try c.decodeIfPresent(Bool.self, forKey: .stabilise) ?? false
    }
}

public struct Stage: Codable, Equatable, Identifiable, Sendable {
    public var id: UUID
    public var kind: StageKind
    public var enabled: Bool
    public var seedvr2: SeedVR2Params
    public var hone: HoneParams

    public init(id: UUID = UUID(), kind: StageKind, enabled: Bool = true, seedvr2: SeedVR2Params = .init(), hone: HoneParams = .init()) {
        self.id = id; self.kind = kind; self.enabled = enabled; self.seedvr2 = seedvr2; self.hone = hone
    }
    enum CodingKeys: String, CodingKey { case id, kind, enabled, seedvr2, hone }
    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        id = try c.decode(UUID.self, forKey: .id); kind = try c.decode(StageKind.self, forKey: .kind)
        enabled = try c.decode(Bool.self, forKey: .enabled)
        seedvr2 = try c.decodeIfPresent(SeedVR2Params.self, forKey: .seedvr2) ?? .init()
        hone = try c.decodeIfPresent(HoneParams.self, forKey: .hone) ?? .init()
    }
    public func encode(to e: Encoder) throws {
        var c = e.container(keyedBy: CodingKeys.self)
        try c.encode(id, forKey: .id); try c.encode(kind, forKey: .kind); try c.encode(enabled, forKey: .enabled)
        try c.encode(seedvr2, forKey: .seedvr2); try c.encode(hone, forKey: .hone)
    }
    public static func seedvr2(_ p: SeedVR2Params = .init()) -> Stage { Stage(kind: .seedvr2, seedvr2: p) }
    public static func hone(_ p: HoneParams = .init()) -> Stage { Stage(kind: .hone, hone: p) }

    /// Parameters in the shape the engine's stage_job.json wants. `seed` is the seed resolved for this run (Auto -> random),
    /// `batchOverride` forces a batch size (single-frame previews use 1).
    public func engineParams(seed: Int? = nil, batchOverride: Int? = nil) -> [String: Any] {
        switch kind {
        case .seedvr2:
            return ["model": seedvr2.model.rawValue, "output": seedvr2.output.spec, "softness": seedvr2.softness,
                    "color": seedvr2.colour.rawValue, "seed": seed ?? seedvr2.seed,
                    "batch": batchOverride.map(String.init) ?? seedvr2.batch.spec,
                    "precision": seedvr2.precision.rawValue]
        case .hone:
            return ["mode": hone.mode.rawValue, "scale": hone.scale.spec, "noise": hone.noise, "details": hone.details,
                    "sharpen": hone.sharpen, "grain": hone.grain, "grain_size": hone.grainSize, "recover": hone.recover,
                    "stabilise": hone.stabilise, "stab_band": "fine", "stab_radius": 4, "seed": 42]
        }
    }
}

// MARK: - Output

public enum OutputSizeMode: String, Codable, Sendable, CaseIterable {
    case uhd, lastStage, custom
    /// A standard size picked from the list (uses customWidth/customHeight like `.custom`, but without the free-form fields).
    case standard
    public var label: String { switch self { case .uhd: "4K UHD"; case .lastStage: "Last stage"; case .custom: "Custom"; case .standard: "Standard" } }
}
public enum ColourMode: String, Codable, Sendable, CaseIterable {
    /// `log` = DaVinci Wide Gamut / DaVinci Intermediate (the grading space), converted from Rec.709 Gamma 2.4.
    case rec709, flat, log
    public var label: String { switch self { case .rec709: "Rec.709"; case .flat: "Flat"; case .log: "Log" } }
    /// Added to the output file name: `<name>_QVU<suffix>.mov`.
    public var fileSuffix: String { self == .log ? "_DWG-DI" : "" }
}

public struct OutputSettings: Codable, Equatable, Sendable {
    public var size: OutputSizeMode = .uhd
    public var customWidth: Int = 3840
    public var customHeight: Int = 2160
    public var copyAudio: Bool = true
    public var colour: ColourMode = .flat
    /// nil = `<source dir>/QVU/`
    public var folder: String? = nil
    /// File name template (v6), see `OutputNaming`. Resolved when the job is added to the queue.
    public var fileTemplate: String = OutputNaming.defaultTemplate
    public init() {}
    enum CodingKeys: String, CodingKey { case size, customWidth, customHeight, copyAudio, colour, folder, fileTemplate }
    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        size = try c.decodeIfPresent(OutputSizeMode.self, forKey: .size) ?? .uhd
        customWidth = try c.decodeIfPresent(Int.self, forKey: .customWidth) ?? 3840
        customHeight = try c.decodeIfPresent(Int.self, forKey: .customHeight) ?? 2160
        copyAudio = try c.decodeIfPresent(Bool.self, forKey: .copyAudio) ?? true
        colour = try c.decodeIfPresent(ColourMode.self, forKey: .colour) ?? .flat
        folder = try c.decodeIfPresent(String.self, forKey: .folder)
        fileTemplate = try c.decodeIfPresent(String.self, forKey: .fileTemplate) ?? OutputNaming.defaultTemplate
    }
}

// MARK: - Job

public enum JobState: String, Codable, Sendable {
    case ready, running, done, failed, cancelled
}

/// Result of one finished step (a stage or the final encode). A step with a record whose file exists is a resume point.
public struct StepRecord: Codable, Equatable, Sendable {
    public var stepID: String          // stage UUID string, or "final"
    public var file: String            // output path
    public var frames: Int
    public var width: Int
    public var height: Int
    public var seconds: Double
    public var peakGB: Double
    /// Hone Auto estimates measured on that stage's input (noise / details / sharpen), shown greyed in the UI.
    public var estimates: [String: Double]?
    /// SeedVR2 steps: the seed actually used (Auto picks a random one per run).
    public var seed: Int?
    /// SeedVR2 steps: what ran it, e.g. "MLX q8" / "MLX q6".
    public var runtime: String?
    public init(stepID: String, file: String, frames: Int, width: Int, height: Int, seconds: Double, peakGB: Double, estimates: [String: Double]? = nil, seed: Int? = nil, runtime: String? = nil) {
        self.stepID = stepID; self.file = file; self.frames = frames; self.width = width; self.height = height
        self.seconds = seconds; self.peakGB = peakGB; self.estimates = estimates; self.seed = seed; self.runtime = runtime
    }
}

/// A run of frames of the source shot: `start` is 0-based, `count` >= 1.
public struct PreviewRange: Codable, Equatable, Sendable {
    public var start: Int
    public var count: Int
    public init(start: Int, count: Int) { self.start = start; self.count = count }
    /// Last frame, inclusive.
    public var end: Int { start + count - 1 }
}
public typealias FrameRange = PreviewRange

public struct Job: Codable, Equatable, Identifiable, Sendable {
    public var id: String
    public var shotPath: String
    public var name: String
    public var info: ShotInfo
    public var pipeline: [Stage]
    public var output: OutputSettings
    public var state: JobState
    public var order: Int
    public var createdAt: Date
    public var records: [StepRecord]
    public var error: String?
    public var failedStep: String?
    public var outputPath: String?
    public var outputBytes: Int64?
    public var startedAt: Date?
    public var finishedAt: Date?
    /// The frames the real render processes (nil = Full shot). Part of the shot's job settings.
    public var range: FrameRange?
    /// Preview jobs (`previewOf` set): the single source frame they render (count == 1); they write a 16-bit PNG, not a movie.
    public var previewRange: PreviewRange?
    public var previewOf: String?
    /// Hone Auto estimates measured at the last run, keyed by the stage's 1-based position among active stages.
    public var autoEstimates: [String: [String: Double]]?
    /// Preset name of the tab when the job was added (the `{preset}` token).
    public var presetName: String?
    /// Output file name without colour suffix and extension, frozen when the job is added to the queue (nil in jobs of v1-v5).
    public var outputName: String?
    /// The path the final encode writes to, chosen when that step starts (a file that exists is never overwritten).
    public var reservedPath: String?

    /// Queue card title (v7): the frozen output file name; old jobs show their output file's name, else the source name.
    public var displayTitle: String {
        if let n = outputName, !n.isEmpty { return n }
        if let p = outputPath ?? reservedPath, !p.isEmpty { return URL(fileURLWithPath: p).deletingPathExtension().lastPathComponent }
        return name
    }

    public var isPreview: Bool { previewOf != nil }

    public init(id: String = Job.makeID(), shotPath: String, info: ShotInfo, pipeline: [Stage], output: OutputSettings = .init(), order: Int = 0,
                previewRange: PreviewRange? = nil, previewOf: String? = nil) {
        self.id = id; self.shotPath = shotPath
        self.name = URL(fileURLWithPath: shotPath).deletingPathExtension().lastPathComponent
        self.info = info; self.pipeline = pipeline; self.output = output; self.state = .ready; self.order = order
        self.createdAt = Date(); self.records = []; self.previewRange = previewRange; self.previewOf = previewOf
    }

    public static func makeID() -> String {
        let f = DateFormatter(); f.dateFormat = "yyyyMMdd-HHmmss"; f.locale = Locale(identifier: "en_US_POSIX")
        return f.string(from: Date()) + "-" + String(UUID().uuidString.prefix(4)).lowercased()
    }

    public var activeStages: [Stage] { pipeline.filter(\.enabled) }
    /// Frames this job processes (a preview: its one frame; otherwise the chosen range or the full shot).
    public var processedRange: FrameRange { previewRange ?? range ?? FrameRange(start: 0, count: info.frames) }
    public var frameCount: Int { processedRange.count }
    public var isFullShot: Bool { range == nil }
    /// Range handed to the first engine step (nil = read the whole file).
    public var sourceRange: FrameRange? { previewRange ?? range }
    /// Source audio window of the final encode: starts and ends with the processed frames.
    public var audioRange: FrameRange { processedRange }
    /// Single-frame previews: the still the job writes.
    public static let previewFileName = "preview.png"
    public var processedDuration: Double { Double(frameCount) / max(info.fpsValue, 1) }

    public func record(for stepID: String) -> StepRecord? { records.first { $0.stepID == stepID } }
}

// MARK: - Steps and resume

public enum JobStep: Equatable, Sendable {
    case stage(Int, Stage)    // index among active stages (1-based file name stage-<n>.mov)
    case final
    public var id: String {
        switch self { case .stage(_, let s): s.id.uuidString; case .final: "final" }
    }
}

public enum Steps {
    /// Ordered steps of a job: active stages, then the final encode (for a preview: the 16-bit PNG still).
    public static func steps(for job: Job) -> [JobStep] {
        var out: [JobStep] = job.activeStages.enumerated().map { .stage($0.offset + 1, $0.element) }
        out.append(.final)
        return out
    }

    /// First step without a finished record. A record counts only while its output file still exists, and every
    /// step after an unfinished one is invalid, because it was computed from different input.
    public static func resumeIndex(for job: Job, fileExists: (String) -> Bool = { FileManager.default.fileExists(atPath: $0) }) -> Int {
        let all = steps(for: job)
        for (i, step) in all.enumerated() {
            guard let r = job.record(for: step.id), fileExists(r.file) else { return i }
        }
        return all.count
    }

    /// Records valid up to (excluding) the resume index.
    public static func validRecords(for job: Job, fileExists: (String) -> Bool = { FileManager.default.fileExists(atPath: $0) }) -> [StepRecord] {
        let all = steps(for: job)
        let upTo = resumeIndex(for: job, fileExists: fileExists)
        return all.prefix(upTo).compactMap { job.record(for: $0.id) }
    }
}
