import Foundation

/// One measured SeedVR2 run: output pixels (per frame), batch actually held, peak GB.
public struct MemoryPoint: Codable, Equatable, Sendable {
    public var outputPixels: Int
    public var batch: Int
    public var peakGB: Double
    public var seed: Bool?      // true = measured by hand and shipped with the app
    /// "mlx-q8" or "mlx-q6": each precision has its own curve.
    public var family: String
    public init(outputPixels: Int, batch: Int, peakGB: Double, seed: Bool? = nil, family: String) {
        self.outputPixels = outputPixels; self.batch = batch; self.peakGB = peakGB; self.seed = seed; self.family = family
    }
}

/// peakGB ~ a + b * P + c * P * B  (P = output Mpx per frame, B = batch). Least-squares fit on measured points.
/// 7B sharp with tiled VAE; the seed points were measured on this machine (96 GB Mac Studio).
public struct MemoryModel: Equatable, Sendable {
    public var points: [MemoryPoint]
    public private(set) var coefficients: [Double]

    /// Measured MLX footprints: peak memory footprint (`/usr/bin/time -l`) of the engine process, tiled VAE 1024/128, DiT freed
    /// before the decode, face closeup 854x480. q8 = the former int8 measurements (the q8 files are byte-identical to the int8 files
    /// they were taken with): 7B sharp 21 frames x2 / x4 and the whole 145-frame shot x4 (batches of 33), 3B x2 / x4 and 5 frames x4.
    /// q6: measured with `qvu-engine` on the converted q6 files (portable release), same clip and settings.
    public static func seedPoints(family: String) -> [MemoryPoint] {
        family == "mlx-q6" ? mlxQ6Seeds : mlxQ8Seeds
    }
    static let mlxQ8Seeds: [MemoryPoint] = [
        MemoryPoint(outputPixels: 1708 * 960, batch: 21, peakGB: 22.2, seed: true, family: "mlx-q8"),
        MemoryPoint(outputPixels: 3416 * 1920, batch: 21, peakGB: 25.0, seed: true, family: "mlx-q8"),
        MemoryPoint(outputPixels: 3416 * 1920, batch: 33, peakGB: 31.6, seed: true, family: "mlx-q8"),
        // 3B: x2 22.1 GB / 110.9 s, x4 24.8 GB / 486.1 s at 21 frames; 5 frames x4 22.1 GB. The footprint is set by the VAE decode, not the DiT.
        MemoryPoint(outputPixels: 1708 * 960, batch: 21, peakGB: 22.1, seed: true, family: "mlx-q8"),
        MemoryPoint(outputPixels: 3416 * 1920, batch: 21, peakGB: 24.8, seed: true, family: "mlx-q8"),
        MemoryPoint(outputPixels: 3416 * 1920, batch: 5, peakGB: 22.1, seed: true, family: "mlx-q8"),
    ]
    static let mlxQ6Seeds: [MemoryPoint] = [
        // 7B sharp x2 / x4 at 21 frames (130.1 s / 575.6 s), 3B x2 at 21 frames (121.7 s) and x4 at 5 frames (137.1 s); the q8 runs
        // of the same jobs measured 22.1 / 25.0 / 22.1 / 22.1 GB: the footprint is the VAE decode's, the DiT phase is 2.6 GB (7B) /
        // 1.6 GB (3B) lower with q6.
        MemoryPoint(outputPixels: 1708 * 960, batch: 21, peakGB: 22.1, seed: true, family: "mlx-q6"),
        MemoryPoint(outputPixels: 3416 * 1920, batch: 21, peakGB: 24.8, seed: true, family: "mlx-q6"),
        MemoryPoint(outputPixels: 1708 * 960, batch: 21, peakGB: 22.1, seed: true, family: "mlx-q6"),
        MemoryPoint(outputPixels: 3416 * 1920, batch: 5, peakGB: 22.1, seed: true, family: "mlx-q6"),
    ]

    /// The q8 curve with its seed points only (what an estimate uses before any run was measured).
    public static let seededQ8 = MemoryModel(points: seedPoints(family: "mlx-q8"), family: "mlx-q8")

    public init(points: [MemoryPoint], family: String) {
        self.points = points
        // The pixel term may come out negative (the peak is dominated by the batch, not the frame size) as long as the curve stays sane.
        self.coefficients = Self.fit(points, relaxed: true) ?? Self.fitLinear(points) ?? Self.fit(Self.seedPoints(family: family), relaxed: true) ?? [25, 0.25, 0.18]
    }

    /// Few points (< 3 distinct): peak = a + b * P by least squares (one point: proportional), batch ignored. nil when empty.
    static func fitLinear(_ pts: [MemoryPoint]) -> [Double]? {
        guard !pts.isEmpty else { return nil }
        let xs = pts.map { Double($0.outputPixels) / 1e6 }, ys = pts.map(\.peakGB)
        let n = Double(pts.count)
        let mx = xs.reduce(0, +) / n, my = ys.reduce(0, +) / n
        let sxx = xs.reduce(0) { $0 + ($1 - mx) * ($1 - mx) }
        if pts.count == 1 || sxx < 1e-9 { return [0, my / max(mx, 1e-9), 0] }
        let b = zip(xs, ys).reduce(0) { $0 + ($1.0 - mx) * ($1.1 - my) } / sxx
        let a = my - b * mx
        return b >= 0 && a >= 0 ? [a, b, 0] : [0, my / max(mx, 1e-9), 0]
    }

    static func features(_ pixels: Int, _ batch: Int) -> [Double] {
        let p = Double(pixels) / 1e6
        return [1, p, p * Double(batch)]
    }

    /// Normal equations, Gaussian elimination. nil when singular or when a coefficient would be negative (non-physical).
    static func fit(_ pts: [MemoryPoint], relaxed: Bool = false) -> [Double]? {
        guard pts.count >= 3 else { return nil }
        var m = [[Double]](repeating: [Double](repeating: 0, count: 4), count: 3)
        for pt in pts {
            let f = features(pt.outputPixels, pt.batch)
            for i in 0..<3 { for j in 0..<3 { m[i][j] += f[i] * f[j] }; m[i][3] += f[i] * pt.peakGB }
        }
        for col in 0..<3 {
            guard let piv = (col..<3).max(by: { abs(m[$0][col]) < abs(m[$1][col]) }), abs(m[piv][col]) > 1e-9 else { return nil }
            m.swapAt(col, piv)
            for r in 0..<3 where r != col {
                let k = m[r][col] / m[col][col]
                for c in col...3 { m[r][c] -= k * m[col][c] }
            }
        }
        let x = (0..<3).map { m[$0][3] / m[$0][$0] }
        guard x.allSatisfy({ $0.isFinite }) else { return nil }
        if x.allSatisfy({ $0 >= 0 }) { return x }
        guard relaxed, x[0] >= 0, x[2] >= 0 else { return nil }
        // sane inside the range people use: never below zero, never decreasing with the batch
        for px in stride(from: 500_000, through: 10_000_000, by: 500_000) { for b in [1, 5, 33, 145] where zip(x, features(px, b)).reduce(0, { $0 + $1.0 * $1.1 }) < 4 { return nil } }
        return x
    }

    public func estimate(outputPixels: Int, batch: Int) -> Double {
        zip(coefficients, Self.features(outputPixels, batch)).reduce(0) { $0 + $1.0 * $1.1 }
    }

    /// Adds a measured run (same pixels+batch replaces the older one) and refits.
    public func adding(_ p: MemoryPoint) -> MemoryModel {
        var pts = points.filter { !($0.outputPixels == p.outputPixels && $0.batch == p.batch) }
        pts.append(p)
        return MemoryModel(points: Array(pts.suffix(300)), family: p.family)
    }

    /// Orange above this many GB: 85 of 96.
    public static func warnThresholdGB(ramGB: Double) -> Double { ramGB * 85.0 / 96.0 }
    public static let warnHint = "may not fit in memory; macOS will swap or kill the engine"

    public static var physicalMemoryGB: Double { Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824 }
}

/// One memory curve per precision family ("mlx-q8", "mlx-q6"), each seeded with measured points
/// and refined by that family's finished runs.
public struct MemoryModelSet: Equatable, Sendable {
    public static let families = ["mlx-q8", "mlx-q6"]
    public private(set) var models: [String: MemoryModel]

    public static let seeded = MemoryModelSet(userPoints: [])

    public init(userPoints: [MemoryPoint]) {
        var m: [String: MemoryModel] = [:]
        for f in Self.families {
            var model = MemoryModel(points: MemoryModel.seedPoints(family: f), family: f)
            for p in userPoints where p.family == f && p.seed != true { model = model.adding(p) }
            m[f] = model
        }
        models = m
    }

    public func model(_ family: String) -> MemoryModel { models[family] ?? models["mlx-q8"]! }
    public func model(for e: EffectiveRuntime) -> MemoryModel { model(e.family) }

    public func adding(_ p: MemoryPoint) -> MemoryModelSet {
        guard Self.families.contains(p.family) else { return self }     // only the known precision families have a curve
        var copy = self
        copy.models[p.family] = model(p.family).adding(p)
        return copy
    }
    public var points: [MemoryPoint] { Self.families.flatMap { model($0).points } }
}

/// `<QVU home>/calibration.json`
public enum Calibration {
    struct File: Codable { var points: [MemoryPoint] }

    public static func load(from url: URL) -> MemoryModelSet {
        guard let d = try? Data(contentsOf: url), let f = try? JSONDecoder().decode(File.self, from: d), !f.points.isEmpty else { return .seeded }
        // The shipped points are always part of the model, even if the file lost them.
        return MemoryModelSet(userPoints: f.points)
    }

    public static func save(_ models: MemoryModelSet, to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try JobStore.atomicWrite(JobStore.encoder().encode(File(points: models.points)), to: url)
    }
}

/// How to label an engine process that did not finish.
public enum FailureLabel {
    public static func signalName(_ n: Int32) -> String {
        let names: [Int32: String] = [1: "HUP", 2: "INT", 3: "QUIT", 4: "ILL", 6: "ABRT", 7: "EMT", 8: "FPE", 9: "KILL", 10: "BUS", 11: "SEGV", 13: "PIPE", 15: "TERM"]
        return names[n] ?? "\(n)"
    }

    /// Signal death the app did not send: never claims out-of-memory on its own. " - possibly out of memory" only when the
    /// peak memory seen was within 10 GB of the physical RAM, or the system log has a jetsam/memorystatus kill for that pid.
    public static func describe(exitCode: Int32, signal: Int32?, lastError: String?, logTail: String, peakGB: Double, ramGB: Double, jetsamEntry: Bool) -> String {
        if let sig = signal {
            var s = "Engine stopped by signal \(signalName(sig)) (not sent by QVU)"
            if peakGB >= ramGB - 10 || jetsamEntry { s += " - possibly out of memory" }
            if peakGB > 0 { s += String(format: " (peak memory seen %.1f GB)", peakGB) }
            return s
        }
        return (lastError ?? "Engine exited with code \(exitCode)") + (lastError == nil && !logTail.isEmpty ? "\n" + logTail : "")
    }
}

public enum PreviewJob {
    /// The single-frame preview of `parent` at source frame `frame`: same stages (fresh ids), same output settings, first in the queue.
    public static func make(parent: Job, frame: Int, order: Int) -> Job {
        let f = max(0, min(frame, parent.info.frames - 1))
        var p = Job(shotPath: parent.shotPath, info: parent.info, pipeline: parent.pipeline.map { var s = $0; s.id = UUID(); return s },
                    output: parent.output, order: order, previewRange: PreviewRange(start: f, count: 1), previewOf: parent.id)
        p.name = parent.name + " (preview)"
        return p
    }
    public static func outputURL(jobDir: URL) -> URL { jobDir.appendingPathComponent(Job.previewFileName) }
}
