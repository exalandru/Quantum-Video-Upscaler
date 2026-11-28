import Foundation

/// What can be installed: a SeedVR2 model at one precision (plus the shared VAE the first time), or Hone.
public enum InstallTarget: Equatable, Hashable, Sendable {
    case seedvr2(SeedModel, SeedPrecision)
    case hone

    public var id: String {
        switch self { case .seedvr2(let m, let p): "\(InstalledModels.folderName(m))-\(p.rawValue)"; case .hone: "hone" }
    }
    public var title: String {
        switch self { case .seedvr2(let m, let p): "SeedVR2 \(m.label) \(p.label)"; case .hone: "Hone 1.0 (Real-ESRGAN)" }
    }
    public var licence: Licence { self == .hone ? ModelCatalogue.honeLicence : ModelCatalogue.seedvr2Licence }
    public var source: HFSource { self == .hone ? ModelCatalogue.honeSource : ModelCatalogue.seedvr2Source }

    public func isInstalled(_ models: InstalledModels) -> Bool {
        switch self {
        case .seedvr2(let m, let p): models.vaeInstalled && models.ditInstalled(m, p)
        case .hone: models.honeInstalled
        }
    }

    /// Files to download for this install on this disk (the VAE only when it is not installed yet).
    public func downloads(_ models: InstalledModels) -> [HFFile] {
        switch self {
        case .seedvr2(let m, _): [ModelCatalogue.ditFile(m)] + (models.vaeInstalled ? [] : [ModelCatalogue.vaeFile])
        case .hone: ModelCatalogue.honeFiles
        }
    }
    /// Bytes left in the models folder once installed.
    public func resultBytes(_ models: InstalledModels) -> Int64 {
        switch self {
        case .seedvr2(let m, let p): ModelCatalogue.convertedBytes(m, p) + (models.vaeInstalled ? 0 : ModelCatalogue.vaeFile.bytes)
        case .hone: ModelCatalogue.honeFiles.reduce(0) { $0 + $1.bytes }
        }
    }
}

// MARK: - Precision recommendation from the Mac's RAM

/// Which precision fits this Mac. Precision changes the size of the DiT weights, so it changes the memory of the DiT phase
/// of a job; the VAE phases (and with them the peak of larger jobs) are the same for q8 and q6. The rule: the highest precision
/// whose measured DiT-phase peak (reference job: SeedVR2 ×2 of a 480p shot, 21 frames, 1708x960) plus the memory gate's
/// headroom (8 GB) fits in this Mac's RAM. The sheet also shows the whole-job peak of the reference job from the memory model
/// (`MemoryModelSet`, measured seeds refined by every finished run). When nothing fits it says which Mac size q6 needs.
public struct InstallRecommendation: Equatable, Sendable {
    public static let referencePixels = 1708 * 960
    public static let referenceBatch = 21
    public static let headroomGB = 8.0
    public static let macMemoryTiersGB = [16, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512]

    public struct Option: Equatable, Sendable, Identifiable {
        public var id: SeedPrecision { precision }
        public var precision: SeedPrecision
        /// Measured DiT-phase peak footprint of the reference job.
        public var ditPeakGB: Double
        /// Whole reference job (memory model).
        public var jobPeakGB: Double
        public var fits: Bool
        public var recommended: Bool
        public var diskBytes: Int64
    }
    public var model: SeedModel
    public var ramGB: Double
    public var options: [Option]
    public var recommended: SeedPrecision
    /// Smallest standard Mac whose RAM holds q6's DiT phase plus the headroom, when nothing fits this one.
    public var minimumMacGB: Int?

    public var fits: Bool { options.contains { $0.fits } }

    public static func evaluate(model: SeedModel, ramGB: Double, memory: MemoryModelSet = .seeded) -> InstallRecommendation {
        var opts: [Option] = SeedPrecision.allCases.map { p in
            let dit = ModelCatalogue.ditPhasePeakGB(model, p)
            let job = memory.model("mlx-\(p.rawValue)").estimate(outputPixels: referencePixels, batch: referenceBatch)
            return Option(precision: p, ditPeakGB: dit, jobPeakGB: job, fits: dit + headroomGB <= ramGB + 1e-9, recommended: false,
                          diskBytes: ModelCatalogue.convertedBytes(model, p))
        }
        let best = opts.first(where: \.fits)?.precision ?? .q6
        for i in opts.indices { opts[i].recommended = opts[i].precision == best }
        var minimum: Int? = nil
        if !opts.contains(where: \.fits) {
            let need = ModelCatalogue.ditPhasePeakGB(model, .q6) + headroomGB
            minimum = macMemoryTiersGB.first { Double($0) >= need } ?? Int(need.rounded(.up))
        }
        return InstallRecommendation(model: model, ramGB: ramGB, options: opts, recommended: best, minimumMacGB: minimum)
    }
}

// MARK: - Disk check

public struct InstallDiskCheck: Equatable, Sendable {
    public var volumeName: String
    public var freeBytes: Int64
    /// Still to download (a resumed `.part` counts as downloaded).
    public var downloadBytes: Int64
    /// What stays in the models folder.
    public var resultBytes: Int64
    /// Download + result: the originals are deleted only after the converted files are verified.
    public var neededBytes: Int64 { downloadBytes + resultBytes }
    public var hasEnoughSpace: Bool { freeBytes >= neededBytes }
    public var shortfallBytes: Int64 { max(0, neededBytes - freeBytes) }

    public static func evaluate(_ target: InstallTarget, models: InstalledModels, freeBytes: Int64? = nil) -> InstallDiskCheck {
        let files = target.downloads(models)
        let total = files.reduce(0) { $0 + $1.bytes }
        let present = HFDownloader.bytesPresent(files: files, in: models.downloadsDir.appendingPathComponent(target.id))
        return InstallDiskCheck(volumeName: volumeName(models.root), freeBytes: freeBytes ?? Self.freeBytes(models.root),
                                downloadBytes: max(0, total - present), resultBytes: target.resultBytes(models))
    }

    static func existing(_ u: URL) -> URL {
        var c = u
        while !FileManager.default.fileExists(atPath: c.path), c.pathComponents.count > 1 { c.deleteLastPathComponent() }
        return c
    }
    public static func freeBytes(_ u: URL) -> Int64 {
        (try? existing(u).resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]).volumeAvailableCapacityForImportantUsage) ?? 0
    }
    public static func volumeName(_ u: URL) -> String {
        (try? existing(u).resourceValues(forKeys: [.volumeNameKey]).volumeName) ?? "disk"
    }
}

// MARK: - Progress, errors

public enum InstallPhase: String, Equatable, Sendable {
    case checkingDisk, downloading, converting, verifying, cleaningUp, completed, cancelled, failed
}

public struct InstallProgress: Equatable, Sendable {
    public var target: InstallTarget
    public var phase: InstallPhase
    public var downloadedBytes: Int64 = 0
    public var downloadTotalBytes: Int64 = 0
    public var currentFile: String = ""
    public var bytesPerSecond: Double = 0
    public var convertDone: Int = 0
    public var convertTotal: Int = 0
    public var verifyFraction: Double = 0

    public init(target: InstallTarget, phase: InstallPhase) { self.target = target; self.phase = phase }

    /// 0...1 for one bar: download 60 %, convert 25 %, verify 15 % (Hone: download 85 %, verify 15 %).
    public var overallFraction: Double {
        let converts = target != .hone
        let dl = downloadTotalBytes > 0 ? min(1, Double(downloadedBytes) / Double(downloadTotalBytes)) : 1
        let cv = convertTotal > 0 ? min(1, Double(convertDone) / Double(convertTotal)) : 0
        let (wd, wc) = converts ? (0.60, 0.25) : (0.85, 0.0)
        switch phase {
        case .checkingDisk: return 0
        case .downloading: return wd * dl
        case .converting: return wd + wc * cv
        case .verifying: return wd + wc + 0.15 * verifyFraction
        case .cleaningUp, .completed: return 1
        case .cancelled, .failed: return 0
        }
    }
}

public enum InstallError: Error, LocalizedError, Equatable {
    case alreadyInstalling(String)
    case insufficientDiskSpace(needed: Int64, free: Int64, volume: String)
    case conversionFailed(String)
    case verificationFailed(String)
    case noEngine
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .alreadyInstalling(let t): return "\(t) is being installed; one install runs at a time"
        case .insufficientDiskSpace(let n, let f, let v):
            return String(format: "Not enough space on %@: %.1f GB needed, %.1f GB free", v, Double(n) / 1e9, Double(f) / 1e9)
        case .conversionFailed(let m): return "Conversion failed: \(m)"
        case .verificationFailed(let m): return "Verification failed: \(m)"
        case .noEngine: return "MLX engine (qvu-engine) not found: it converts the weights"
        case .cancelled: return "Installation cancelled (the download resumes next time)"
        }
    }
}

// MARK: - Installer

/// On-device model installation (the design of Quantum Image Studio's ModelInstaller):
/// disk check -> download the pinned official files to `<models>/.downloads/<id>/` (resumable `.part`, SHA-256 checked) ->
/// SeedVR2: `qvu-engine convert` (fp16 DiT -> MLX affine q8/q6, group 64) into `<models>/seedvr2-<model>/<q>/`; the VAE is
/// moved unchanged into `<models>/seedvr2-vae/`; Hone: the two files are moved unchanged into `<models>/hone/` ->
/// verify every file against its `qvu-model.json` (SHA-256) -> delete the downloaded originals.
/// One install at a time. Cancel stops the download (the `.part` stays for the resume) or the conversion (its partial output is removed).
public final class ModelInstaller: @unchecked Sendable {      // mutable state behind `lock`
    public let models: InstalledModels
    public let engine: URL
    public let downloader: FileDownloading
    private let verifier: WeightVerifier
    private let lock = NSLock()
    private var activeTarget: InstallTarget?
    private var cancelRequested = false
    private var convertProcess: Process?
    /// The files of an install (the pinned catalogue); tests substitute small files.
    var downloads: (InstallTarget, InstalledModels) -> [HFFile] = { $0.downloads($1) }

    public init(paths: Paths, downloader: FileDownloading = HFDownloader(), verifier: WeightVerifier? = nil) {
        models = paths.models; engine = paths.mlxEngine; self.downloader = downloader
        self.verifier = verifier ?? WeightVerifier(cacheFile: paths.weightsVerifiedFile)
    }

    public var current: InstallTarget? { lock.withLock { activeTarget } }

    public func cancel() {
        let p: Process? = lock.withLock { cancelRequested = true; return convertProcess }
        downloader.cancel()
        if let p, p.isRunning { p.terminate() }
    }

    private var isCancelled: Bool { lock.withLock { cancelRequested } }

    /// Installs Hone when it is missing (the first Hone step does this; 5 MB). Waits for another install to finish first.
    public func ensureHone(onProgress: (@Sendable (InstallProgress) -> Void)? = nil) async throws {
        while current != nil && !models.honeInstalled { try await Task.sleep(nanoseconds: 1_000_000_000) }
        if !models.honeInstalled { try await install(.hone, onProgress: onProgress) }
    }

    public func install(_ target: InstallTarget, freeBytes: Int64? = nil, onProgress: (@Sendable (InstallProgress) -> Void)? = nil) async throws {
        try lock.withLock {
            if let a = activeTarget { throw InstallError.alreadyInstalling(a.title) }
            activeTarget = target; cancelRequested = false
        }
        defer { lock.withLock { activeTarget = nil; cancelRequested = false; convertProcess = nil } }
        var prog = InstallProgress(target: target, phase: .checkingDisk)
        func report(_ p: InstallPhase) { prog.phase = p; onProgress?(prog) }
        report(.checkingDisk)
        if target.isInstalled(models) { report(.completed); return }

        let check = InstallDiskCheck.evaluate(target, models: models, freeBytes: freeBytes)
        guard check.hasEnoughSpace else {
            report(.failed)
            throw InstallError.insufficientDiskSpace(needed: check.neededBytes, free: check.freeBytes, volume: check.volumeName)
        }
        if case .seedvr2 = target, !FileManager.default.isExecutableFile(atPath: engine.path) { report(.failed); throw InstallError.noEngine }

        let work = models.downloadsDir.appendingPathComponent(target.id)
        let files = downloads(target, models)
        do {
            // 1. download
            prog.downloadTotalBytes = files.reduce(0) { $0 + $1.bytes }
            report(.downloading)
            let sizes = files.map(\.bytes)
            let base = prog
            try await downloader.download(source: target.source, files: files, into: work) { d in
                var p = base
                p.downloadedBytes = sizes.prefix(d.fileIndex).reduce(0, +) + d.fileBytes
                p.currentFile = d.file; p.bytesPerSecond = d.bytesPerSecond
                onProgress?(p)
            }
            prog.downloadedBytes = prog.downloadTotalBytes
            if isCancelled { throw InstallError.cancelled }

            // 2. place / convert
            let fm = FileManager.default
            switch target {
            case .hone:
                let dest = models.honeFolder
                try? fm.removeItem(at: dest)
                try fm.createDirectory(at: dest, withIntermediateDirectories: true)
                for f in files { try fm.moveItem(at: work.appendingPathComponent(f.path), to: dest.appendingPathComponent(f.path)) }
                try manifest(kind: "hone", files: files, source: target.source).write(folder: dest)
            case .seedvr2(let m, let p):
                if let vae = files.first(where: { $0.path == ModelCatalogue.vaeFile.path }) {
                    let dest = models.vaeFolder
                    try? fm.removeItem(at: dest)
                    try fm.createDirectory(at: dest, withIntermediateDirectories: true)
                    try fm.moveItem(at: work.appendingPathComponent(vae.path), to: models.vae)
                    var man = manifest(kind: "seedvr2-vae", files: [vae], source: target.source)
                    man.files[0].path = InstalledModels.vaeName
                    try man.write(folder: dest)
                }
                prog.convertDone = 0; prog.convertTotal = 1
                report(.converting)
                let convBase = prog
                let dit = files.first { $0.path == ModelCatalogue.ditFile(m).path } ?? ModelCatalogue.ditFile(m)
                try await convert(model: m, precision: p, source: work.appendingPathComponent(dit.path), sourceSHA: dit.sha256) { done, total in
                    var q = convBase; q.convertDone = done; q.convertTotal = total; onProgress?(q)
                }
                prog.convertDone = 1; prog.convertTotal = 1
            }
            if isCancelled { throw InstallError.cancelled }

            // 3. verify every installed file against its manifest (SHA-256), before the originals go
            report(.verifying)
            var folders: [URL] = []
            switch target {
            case .hone: folders = [models.honeFolder]
            case .seedvr2(let m, let p):
                folders = [models.ditFolder(m, p), models.vaeFolder]
                let man = try ModelManifest.load(folder: models.ditFolder(m, p))
                guard man.kind == "seedvr2-dit", man.bits == p.bits, man.model == m.rawValue, man.groupSize == 64 else {
                    throw InstallError.verificationFailed("the converted manifest says \(man.model ?? "?") \(man.bits.map { "\($0)-bit" } ?? "?"), expected \(m.rawValue) \(p.bits)-bit")
                }
            }
            for (i, f) in folders.enumerated() {
                do {
                    try verifier.verifyAll(folder: f) { x in var q = prog; q.verifyFraction = (Double(i) + x) / Double(folders.count); onProgress?(q) }
                } catch { throw InstallError.verificationFailed(error.localizedDescription) }
            }
            prog.verifyFraction = 1

            // 4. delete the downloaded originals
            report(.cleaningUp)
            try? fm.removeItem(at: work)
            if (try? fm.contentsOfDirectory(atPath: models.downloadsDir.path))?.isEmpty == true { try? fm.removeItem(at: models.downloadsDir) }
            report(.completed)
        } catch {
            let cancelled = isCancelled || (error as? DownloadError) == .cancelled || (error as? InstallError) == .cancelled
            // A conversion that did not finish and verify never counts as installed; the downloads stay for a resume.
            if case .seedvr2(let m, let p) = target, prog.phase == .converting || prog.phase == .verifying {
                let out = models.ditFolder(m, p)
                try? FileManager.default.removeItem(at: URL(fileURLWithPath: out.path + ".partial"))
                try? FileManager.default.removeItem(at: out)
            }
            if target == .hone, prog.phase == .verifying { try? FileManager.default.removeItem(at: models.honeFolder) }
            report(cancelled ? .cancelled : .failed)
            if cancelled { throw InstallError.cancelled }
            throw error
        }
    }

    func manifest(kind: String, files: [HFFile], source: HFSource) -> ModelManifest {
        ModelManifest(formatVersion: 1, kind: kind, model: nil, bits: nil, groupSize: nil,
                      source: .init(repo: source.repo, revision: source.revision, file: nil, sha256: nil),
                      files: files.map { .init(path: $0.path, bytes: $0.bytes, sha256: $0.sha256) },
                      totalBytes: files.reduce(0) { $0 + $1.bytes }, licence: kind == "hone" ? "BSD-3-Clause" : "Apache-2.0")
    }

    /// `qvu-engine convert`: JSON-line events on stdout (progress phase "convert", then done | error).
    func convert(model: SeedModel, precision: SeedPrecision, source: URL, sourceSHA: String, progress: @escaping @Sendable (Int, Int) -> Void) async throws {
        let p = Process()
        p.executableURL = engine
        p.arguments = ["convert", "--model", model.rawValue, "--bits", String(precision.bits), "--dit", source.path,
                       "--out", models.ditFolder(model, precision).path, "--source-repo", ModelCatalogue.seedvr2Source.repo,
                       "--source-revision", ModelCatalogue.seedvr2Source.revision, "--source-sha256", sourceSHA]
        var env = ProcessInfo.processInfo.environment
        env["MLX_CONV_WINOGRAD"] = "0"
        p.environment = env
        let out = Pipe(), err = Pipe()
        p.standardOutput = out; p.standardError = err
        let lines = LineCollector()
        out.fileHandleForReading.readabilityHandler = { h in
            for line in lines.feed(h.availableData) {
                guard let o = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else { continue }
                if o["event"] as? String == "progress", let d = (o["done"] as? NSNumber)?.intValue, let t = (o["total"] as? NSNumber)?.intValue { progress(d, t) }
                if o["event"] as? String == "error" { lines.setError(o["message"] as? String ?? "engine error") }
            }
        }
        err.fileHandleForReading.readabilityHandler = { h in _ = h.availableData }
        let status: Int32 = try await withCheckedThrowingContinuation { c in
            p.terminationHandler = { c.resume(returning: $0.terminationStatus) }
            do {
                try lock.withLock {
                    if cancelRequested { throw InstallError.cancelled }
                    try p.run()
                    convertProcess = p
                }
            } catch { p.terminationHandler = nil; c.resume(throwing: error) }
        }
        out.fileHandleForReading.readabilityHandler = nil; err.fileHandleForReading.readabilityHandler = nil
        lock.withLock { convertProcess = nil }
        if isCancelled { throw InstallError.cancelled }
        guard status == 0 else { throw InstallError.conversionFailed(lines.error ?? "qvu-engine convert exited with code \(status)") }
    }
}

/// Splits a byte stream into lines (stdout of the engine arrives in arbitrary chunks).
final class LineCollector: @unchecked Sendable {     // state behind `lock`
    private let lock = NSLock()
    private var buffer = Data()
    private var lastError: String?
    var error: String? { lock.withLock { lastError } }
    func setError(_ s: String) { lock.withLock { lastError = s } }
    func feed(_ d: Data) -> [String] {
        lock.withLock {
            buffer.append(d)
            var out: [String] = []
            while let i = buffer.firstIndex(of: 0x0A) {
                out.append(String(decoding: buffer[buffer.startIndex ..< i], as: UTF8.self))
                buffer.removeSubrange(buffer.startIndex ... i)
            }
            return out
        }
    }
}
