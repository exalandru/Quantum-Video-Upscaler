import Foundation
import Observation

public protocol JobNotifier: AnyObject {
    func notify(title: String, body: String)
}

public struct StepFailure: Error, LocalizedError {
    public let message: String
    public var errorDescription: String? { message }
}

/// Live progress of the running step, for the cards and the inspector.
public struct RunProgress: Equatable, Sendable {
    public var jobID: String
    public var stepID: String
    public var stepNumber: Int          // 1-based
    public var stepCount: Int
    public var kind: StageKind?         // nil = final encode
    public var phase: String
    public var done: Int
    public var total: Int
    public var fraction: Double         // 0..1 of the current step
    public var stepStarted: Date
    public var waitingForMemory: Bool
    /// Free memory the SeedVR2 step waits for (estimated peak + headroom).
    public var neededMemoryGB: Double = 0
}

/// Sequential queue. One job at a time (the GPU and the 96 GB cannot hold two SeedVR2 runs). The jobs directory is the
/// source of truth: after a restart `loadFromDisk()` brings everything back and a run resumes at the first unfinished step.
@MainActor
@Observable
public final class QueueController {
    public private(set) var jobs: [Job] = []
    public private(set) var running = false
    public private(set) var progress: RunProgress?
    public private(set) var history = TimingHistory()
    public var keepAwake = true { didSet { if running { if keepAwake { beginAwake() } else { endAwake() } } } }
    public var pauseAfterCurrent = false
    /// A SeedVR2 step starts when free memory >= its estimated peak + this headroom (capped at 90 % of the RAM).
    public var memoryHeadroomGB = 8.0
    public private(set) var memoryModels = MemoryModelSet.seeded
    /// Memory estimate model for what a stage will really run on (the requested precision's curve when it cannot run at all).
    public func memoryModel(for stage: Stage) -> MemoryModel { memoryModels.model(effectiveRuntime(of: stage)?.family ?? "mlx-\(stage.seedvr2.precision.rawValue)") }
    /// nil when the stage cannot run: `runtimeProblem(of:)` says why.
    public func effectiveRuntime(of stage: Stage) -> EffectiveRuntime? { try? resolveRuntime(of: stage) }
    public func runtimeProblem(of stage: Stage) -> String? {
        do { _ = try resolveRuntime(of: stage); return nil } catch { return error.localizedDescription }
    }
    private func resolveRuntime(of stage: Stage) throws -> EffectiveRuntime {
        try RuntimeSelection.resolve(stage.seedvr2, models: paths.models, engineAvailable: paths.mlxEngineAvailable)
    }
    /// Called when the queue is about to use the GPU (start, and before each SeedVR2 step): the app stops the warm preview server here.
    @ObservationIgnored public var willUseGPU: (() -> Void)?
    @ObservationIgnored public private(set) lazy var weightVerifier = WeightVerifier(cacheFile: paths.weightsVerifiedFile)
    /// Model installs (the install sheet, `qvu-cli install`, and Hone's automatic first install).
    @ObservationIgnored public lazy var installer = ModelInstaller(paths: paths, verifier: weightVerifier)
    /// settings.json (default output folder).
    public var settings: AppSettings { didSet { try? settings.save(to: paths.settingsFile) } }
    public var lastMessage: String?

    @ObservationIgnored public let paths: Paths
    @ObservationIgnored public let store: JobStore
    @ObservationIgnored public weak var notifier: JobNotifier?
    @ObservationIgnored public var freeMemoryGB: () -> Double = SystemInfo.availableMemoryGB
    @ObservationIgnored private var runningEngine: EngineProcess?
    @ObservationIgnored private var cancelRequested = false
    @ObservationIgnored private var loop: Task<Void, Never>?
    @ObservationIgnored private var activity: NSObjectProtocol?
    @ObservationIgnored public var physicalMemoryGB: Double = MemoryModel.physicalMemoryGB
    @ObservationIgnored public var seedGenerator: () -> Int = { Int.random(in: 1...999_999) }
    @ObservationIgnored public var jetsamLookup: @Sendable (Int32, Date) -> Bool = { SystemInfo.jetsamLogMentions(pid: $0, since: $1) }
    @ObservationIgnored private var peakSeenGB = 0.0

    public init(paths: Paths = .standard()) {
        self.paths = paths
        self.store = JobStore(root: paths.jobsDir)
        if let d = try? Data(contentsOf: paths.timingsFile), let h = try? JSONDecoder().decode(TimingHistory.self, from: d) { history = h }
        memoryModels = Calibration.load(from: paths.calibrationFile)
        settings = AppSettings.load(from: paths.settingsFile)
    }

    // MARK: - persistence

    /// Writes `<home>/calibration.json` with the shipped measured points if it does not exist yet.
    public func ensureCalibrationFile() {
        if !FileManager.default.fileExists(atPath: paths.calibrationFile.path) { try? Calibration.save(memoryModels, to: paths.calibrationFile) }
    }

    public func loadFromDisk() {
        jobs = store.loadAll()
        for j in jobs where j.state == .ready { try? store.save(j) }   // persist the running -> ready demotion
    }

    private func persist(_ job: Job) {
        do { try store.save(job) } catch { lastMessage = "Cannot write job.json: \(error.localizedDescription)" }
    }

    private func index(_ id: String) -> Int? { jobs.firstIndex { $0.id == id } }
    public func job(_ id: String) -> Job? { index(id).map { jobs[$0] } }

    func mutate(_ id: String, _ body: (inout Job) -> Void) {
        guard let i = index(id) else { return }
        body(&jobs[i])
        persist(jobs[i])
    }

    // MARK: - queue editing

    /// Queue-visible jobs (previews are internal and shown through their parent).
    public var visibleJobs: [Job] { jobs.filter { !$0.isPreview } }

    public func addShot(url: URL, preset: Preset? = nil, output: OutputSettings = .init()) throws -> Job {
        let info = try MediaProbe.probe(url, paths: paths)
        let chosen = preset ?? Presets.defaultPreset(for: info)
        var job = Job(shotPath: url.path, info: info, pipeline: Presets.adapt(Presets.instantiate(chosen), to: Size(info.width, info.height)), output: output, order: (visibleJobs.map(\.order).max() ?? 0) + 1)
        job.presetName = chosen.name
        job.outputName = frozenName(for: job)
        try? makeThumbnail(job: job)
        jobs.append(job)
        persist(job)
        return job
    }

    /// Add a frozen snapshot of a tab's settings to the queue (at the end). The thumbnail is copied from `thumbnail` when given.
    @discardableResult
    public func enqueue(_ job: Job, thumbnail: URL? = nil) -> Job {
        var j = job
        j.order = (visibleJobs.map(\.order).max() ?? 0) + 1
        j.state = .ready; j.createdAt = Date()
        if !j.isPreview { j.outputName = frozenName(for: j) }
        jobs.append(j)
        persist(j)
        if let t = thumbnail, FileManager.default.fileExists(atPath: t.path) {
            try? FileManager.default.copyItem(at: t, to: thumbnailURL(j.id))
        } else { try? makeThumbnail(job: j) }
        return j
    }

    private func makeThumbnail(job: Job) throws {
        try MediaProbe.thumbnail(of: URL(fileURLWithPath: job.shotPath), info: job.info, to: store.dir(job.id).appendingPathComponent("thumb.jpg"), paths: paths)
    }

    public func thumbnailURL(_ id: String) -> URL { store.dir(id).appendingPathComponent("thumb.jpg") }

    public func remove(_ id: String) {
        guard let j = job(id), j.state != .running else { return }
        let children = jobs.filter { $0.previewOf == id }.map(\.id)
        for c in children { store.delete(c) }
        jobs.removeAll { $0.id == id || $0.previewOf == id }
        store.delete(id)
    }

    /// Jobs 'Clear finished' removes: the finished ones (their previews go with them).
    public var finishedJobIDs: [String] { visibleJobs.filter { $0.state == .done }.map(\.id) }

    /// Empties the Done section of the render queue; waiting, running, failed and cancelled jobs stay. Returns how many were removed.
    @discardableResult
    public func clearFinished() -> Int {
        let ids = finishedJobIDs
        for id in ids { remove(id) }
        return ids.count
    }

    /// Drag-and-drop reorder: put `id` right before `targetID` among the visible jobs.
    public func moveJob(_ id: String, before targetID: String) {
        var vis = visibleJobs
        guard id != targetID, let from = vis.firstIndex(where: { $0.id == id }) else { return }
        let item = vis.remove(at: from)
        guard let to = vis.firstIndex(where: { $0.id == targetID }) else { return }
        vis.insert(item, at: to)
        for (n, v) in vis.enumerated() { mutate(v.id) { $0.order = n + 1 } }
        jobs.sort { ($0.order, $0.createdAt) < ($1.order, $1.createdAt) }
    }

    /// Edits are allowed only while a job is ready/failed; any change invalidates finished steps.
    public func updatePipeline(_ id: String, _ stages: [Stage]) {
        guard let j = job(id), j.state != .running, j.state != .done else { return }
        mutate(id) { $0.pipeline = stages; $0.records = []; $0.error = nil; $0.failedStep = nil; if $0.state == .failed || $0.state == .cancelled { $0.state = .ready } }
    }

    /// Choose the frames the real render processes (nil or the whole shot = Full shot). Allowed while the job is not running/done;
    /// finished steps no longer match, so they are dropped.
    public func setRange(_ id: String, _ range: FrameRange?) {
        guard let j = job(id), j.state != .running, j.state != .done, !j.isPreview else { return }
        let n = range.flatMap { RangeEdit.normalized($0, total: j.info.frames) }
        guard n != j.range else { return }
        mutate(id) { $0.range = n; $0.records = []; $0.error = nil; $0.failedStep = nil; if $0.state == .failed || $0.state == .cancelled { $0.state = .ready } }
    }

    public func updateOutput(_ id: String, _ output: OutputSettings) {
        guard let j = job(id), j.state != .running, j.state != .done else { return }
        mutate(id) { $0.output = output; if let r = $0.records.first(where: { $0.stepID == "final" }) { $0.records.removeAll { $0.stepID == r.stepID } } }
    }

    public func applyPipeline(_ stages: [Stage], to ids: Set<String>) {
        var copy = jobs
        let changed = Presets.apply(stages: stages, to: &copy, ids: ids)
        for id in changed { if let c = copy.first(where: { $0.id == id }) { updatePipeline(id, c.pipeline) } }
    }

    public func duplicate(_ id: String) {
        guard var j = job(id) else { return }
        j.id = Job.makeID(); j.state = .ready; j.records = []; j.error = nil; j.failedStep = nil; j.outputPath = nil; j.outputBytes = nil
        j.startedAt = nil; j.finishedAt = nil; j.createdAt = Date(); j.previewRange = nil; j.previewOf = nil
        j.reservedPath = nil; j.outputName = nil
        j.pipeline = j.pipeline.map { var s = $0; s.id = UUID(); return s }
        j.order = (visibleJobs.map(\.order).max() ?? 0) + 1
        j.outputName = frozenName(for: j)
        jobs.append(j); persist(j)
        try? FileManager.default.copyItem(at: thumbnailURL(id), to: thumbnailURL(j.id).deletingLastPathComponent().appendingPathComponent("thumb.jpg"))
    }

    /// Re-queue a finished/failed job. Failed jobs keep finished steps (resume); done jobs start over.
    public func retry(_ id: String) {
        guard let j = job(id), j.state == .failed || j.state == .cancelled || j.state == .done else { return }
        mutate(id) {
            if $0.state == .done { $0.records = []; $0.reservedPath = nil; $0.outputPath = nil }
            $0.state = .ready; $0.error = nil; $0.failedStep = nil
        }
    }

    // MARK: - estimates

    public func estimate(_ job: Job) -> Estimate.StageEstimate {
        Estimate.job(source: Size(job.info.width, job.info.height), stages: job.pipeline, output: job.output, frames: job.frameCount, preview: job.isPreview, history: history)
    }

    public var waitingJobs: [Job] { visibleJobs.filter { $0.state == .ready } }

    /// Seconds still to run: waiting jobs plus the unfinished share of the running one.
    public var queueRemainingSeconds: Double {
        var t = waitingJobs.reduce(0.0) { $0 + estimate($1).seconds }
        if let p = progress, let j = job(p.jobID) {
            t += max(0, estimate(j).seconds * (1 - overallFraction(j, p)))
        }
        return t
    }

    public func overallFraction(_ job: Job, _ p: RunProgress) -> Double {
        guard p.stepCount > 0 else { return 0 }
        return (Double(p.stepNumber - 1) + p.fraction) / Double(p.stepCount)
    }

    // MARK: - run control

    /// Start running the ready jobs, in queue order.
    public func start() {
        guard !running else { return }
        running = true
        pauseAfterCurrent = false
        willUseGPU?()
        beginAwake()
        loop = Task { [weak self] in await self?.runLoop() }
    }

    /// Put a ready job at the top of the visible queue.
    public func moveToFront(_ id: String) {
        guard let first = visibleJobs.first(where: { $0.state == .ready && $0.id != id }) else { return }
        moveJob(id, before: first.id)
    }

    public func requestPauseAfterCurrent() { pauseAfterCurrent = true }

    /// Cancel the running job: SIGTERM to the engine's process group, SIGKILL after 10 s. The job becomes `cancelled`
    /// and keeps its finished steps, so Retry resumes.
    public func cancelCurrent() {
        cancelRequested = true
        runningEngine?.cancel()
    }

    public func waitUntilIdle() async { await loop?.value }

    /// Headless drivers (qvu-cli) run only the jobs they created: the other ready jobs on disk are the user's and must not be started.
    @ObservationIgnored public var onlyJobIDs: Set<String>?

    func nextJob() -> Job? {
        jobs.filter { $0.state == .ready && (onlyJobIDs?.contains($0.id) ?? true) }.sorted { ($0.order, $0.createdAt) < ($1.order, $1.createdAt) }.first
    }

    private func runLoop() async {
        while let next = nextJob() {
            await execute(next.id)
            if pauseAfterCurrent { break }
        }
        running = false
        progress = nil
        pauseAfterCurrent = false
        endAwake()
    }

    func beginAwake() {
        if keepAwake && activity == nil {
            activity = ProcessInfo.processInfo.beginActivity(options: [.idleSystemSleepDisabled, .userInitiated], reason: "QVU queue is rendering")
        }
    }
    func endAwake() {
        if let a = activity { ProcessInfo.processInfo.endActivity(a); activity = nil }
    }
    public var isHoldingAwakeAssertion: Bool { activity != nil }

    // MARK: - execution

    /// Default folder of finished renders: the settings' choice, else `paths.rendersDir` (~/Movies/QVU).
    public var outputFolderURL: URL { settings.outputFolder.map { URL(fileURLWithPath: $0, isDirectory: true) } ?? paths.rendersDir }

    /// Output folder of a job: its own (Output box), else `outputFolderURL`.
    public func outputFolder(for job: Job) -> URL {
        job.output.folder.map { URL(fileURLWithPath: $0) } ?? outputFolderURL
    }

    /// Paths (lower case) that other jobs of the queue will write or wrote: a name taken by one of them is never reused while it is queued.
    private func claimedPaths(excluding id: String?) -> Set<String> {
        var s = Set<String>()
        for o in jobs where o.id != id && !o.isPreview {
            if let p = o.reservedPath ?? o.outputPath { s.insert(p.lowercased()) }
            else if o.state != .done { s.insert(outputFolder(for: o).appendingPathComponent(OutputNaming.fileName(base: o.outputName ?? "\(o.name)_QVU", colour: o.output.colour)).path.lowercased()) }
        }
        return s
    }

    /// The name resolved from the job's template at 'Add to render queue' time: no collision with an existing file or another queued job.
    func frozenName(for j: Job) -> String {
        let ctx = OutputNaming.Context(name: j.name, preset: j.presetName, stages: j.pipeline,
                                       size: Resolution.finalSize(source: Size(j.info.width, j.info.height), stages: j.pipeline, output: j.output))
        let folder = outputFolder(for: j), claimed = claimedPaths(excluding: j.id), colour = j.output.colour
        return OutputNaming.unique(template: j.output.fileTemplate, ctx) { base in
            let path = folder.appendingPathComponent(OutputNaming.fileName(base: base, colour: colour)).path
            return claimed.contains(path.lowercased()) || FileManager.default.fileExists(atPath: path)
        }
    }

    /// Live name for the Output box: what 'Add to render queue' would freeze right now.
    public func previewName(for tab: DocTab) -> String {
        var j = tab.snapshot()
        j.presetName = tab.presetName
        return OutputNaming.fileName(base: frozenName(for: j), colour: j.output.colour)
    }

    /// The file this job writes (or wrote): the reserved path once the final step started, otherwise the frozen name.
    public func finalURL(for job: Job) -> URL {
        if let p = job.reservedPath { return URL(fileURLWithPath: p) }
        return outputFolder(for: job).appendingPathComponent(OutputNaming.fileName(base: job.outputName ?? "\(job.name)_QVU", colour: job.output.colour))
    }

    /// Start of the final step: the path is fixed here; a file that exists (not this job's own earlier partial attempt) is never overwritten.
    func reserveOutput(_ id: String) -> URL {
        let j = job(id)!
        if let p = j.reservedPath { return URL(fileURLWithPath: p) }
        let folder = outputFolder(for: j), colour = j.output.colour, claimed = claimedPaths(excluding: id)
        let base = OutputNaming.unique(base: j.outputName ?? "\(j.name)_QVU") { b in
            let path = folder.appendingPathComponent(OutputNaming.fileName(base: b, colour: colour)).path
            return claimed.contains(path.lowercased()) || FileManager.default.fileExists(atPath: path)
        }
        let url = folder.appendingPathComponent(OutputNaming.fileName(base: base, colour: colour))
        mutate(id) { $0.reservedPath = url.path }
        return url
    }

    private func execute(_ id: String) async {
        guard var j = job(id) else { return }
        cancelRequested = false
        let steps = Steps.steps(for: j)
        let resume = Steps.resumeIndex(for: j)
        mutate(id) {
            $0.state = .running; $0.error = nil; $0.failedStep = nil; $0.startedAt = Date()
            let valid = Set(steps.prefix(resume).map(\.id))
            $0.records = $0.records.filter { valid.contains($0.stepID) }
        }
        j = job(id)!
        do {
            if SystemInfo.freeDiskGB(at: paths.jobsDir) < 3 { throw StepFailure(message: "Scratch volume full (\(paths.home.path): \(String(format: "%.1f", SystemInfo.freeDiskGB(at: paths.jobsDir))) GB free)") }
            for (n, step) in steps.enumerated() where n >= resume {
                try await runStep(job: job(id)!, step: step, number: n + 1, count: steps.count)
            }
            try finish(id)
        } catch {
            let cancelled = cancelRequested
            let msg = cancelled ? "Cancelled" : error.localizedDescription
            let failedStep = progress?.stepID
            mutate(id) { $0.state = cancelled ? .cancelled : .failed; $0.error = msg; $0.failedStep = failedStep; $0.finishedAt = Date() }
            if !cancelled { notifier?.notify(title: "QVU: \(j.name) failed", body: msg) }
        }
        progress = nil
    }

    private func finish(_ id: String) throws {
        var j = job(id)!
        let out = URL(fileURLWithPath: j.record(for: "final")!.file)
        j.outputPath = out.path
        j.outputBytes = (try? FileManager.default.attributesOfItem(atPath: out.path)[.size] as? Int64) ?? nil
        if !j.isPreview {
            if j.output.colour == .flat {
                let cube = out.deletingLastPathComponent().appendingPathComponent(OutputNaming.lutName(forFinal: out))
                try FlatTransform.writeCube(to: cube)
            }
        }
        j.state = .done; j.finishedAt = Date()
        let finished = j
        mutate(id) { $0 = finished }
        if !j.isPreview {
            let secs = j.records.reduce(0) { $0 + $1.seconds }
            notifier?.notify(title: "QVU: \(j.name) done", body: "\(Estimate.format(secs)) · \(j.outputPath.map { URL(fileURLWithPath: $0).lastPathComponent } ?? "")")
        }
    }

    /// Input file and size feeding a step.
    private func stepInput(job: Job, step: JobStep) -> (path: String, size: Size) {
        let steps = Steps.steps(for: job)
        let idx = steps.firstIndex(of: step) ?? 0
        if idx > 0, let r = job.record(for: steps[idx - 1].id) { return (r.file, Size(r.width, r.height)) }
        return (job.shotPath, Size(job.info.width, job.info.height))
    }

    private func runStep(job: Job, step: JobStep, number: Int, count: Int) async throws {
        let engine = try StepRouting.engine(paths: paths)          // every step runs in the engine; none without it
        let dir = store.dir(job.id)
        let input = stepInput(job: job, step: step)
        var spec: [String: Any] = ["input": input.path]
        let outPath: String
        var kind: StageKind?
        var seedUsed: Int?
        var needGB = 0.0
        var effective: EffectiveRuntime?
        switch step {
        case .stage(let n, let st):
            kind = st.kind
            outPath = dir.appendingPathComponent("stage-\(n).mov").path
            spec["stage"] = st.kind.rawValue
            if st.kind == .seedvr2 {
                seedUsed = st.seedvr2.seedAuto ? seedGenerator() : st.seedvr2.seed
                // A single-frame preview is batch 1 (numz treats T=1 as an image).
                let eff: EffectiveRuntime
                do { eff = try resolveRuntime(of: st) } catch { throw StepFailure(message: error.localizedDescription) }
                effective = eff
                spec["params"] = Self.seedParams(st, seed: seedUsed, batchOverride: job.isPreview ? 1 : nil, effective: eff, paths: paths)
                let peak = Estimate.seedvr2PeakGB(st, input: input.size, frames: job.frameCount, model: memoryModels.model(for: eff), batchOverride: job.isPreview ? 1 : nil)
                needGB = min(peak + memoryHeadroomGB, physicalMemoryGB * 0.9)
            } else {
                spec["params"] = Self.honeParams(st, paths: paths)
            }
            // The frame range applies where the source file is read: the first step only.
            if number == 1, let r = job.sourceRange { spec["range"] = ["start": r.start, "count": r.count] }
        case .final:
            let size = Resolution.finalSize(source: Size(job.info.width, job.info.height), stages: job.pipeline, output: job.output, lastStageSize: input.size)
            let url: URL
            if job.isPreview {
                url = PreviewJob.outputURL(jobDir: dir)
            } else {
                url = reserveOutput(job.id)
                try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            }
            outPath = url.path
            spec["stage"] = "final"
            spec["audio_from"] = job.shotPath
            // Audio starts and ends with the processed frames (accurate seek on the audio input).
            let ar = job.audioRange
            spec["params"] = ["width": size.w, "height": size.h, "audio": !job.isPreview && job.output.copyAudio && job.info.hasAudio,
                              "colour": job.output.colour.rawValue, "still": job.isPreview,
                              "audio_start": ar.start, "audio_count": ar.count]
            if number == 1, let r = job.sourceRange { spec["range"] = ["start": r.start, "count": r.count] }
        }
        // Temporal stabilisation: the engine writes the raw stage output, the `stabilise` step turns it into stage-N.mov.
        var stabParams: [String: Any]?
        var rawPath: String?
        if case .stage(let n, let st) = step, st.kind == .seedvr2, st.seedvr2.stilises(for: job) {
            stabParams = ["strength": st.seedvr2.stabiliseStrength, "radius": st.seedvr2.stabiliseRadius, "band": st.seedvr2.stabiliseBand.rawValue]
            rawPath = dir.appendingPathComponent("stage-\(n)-raw.mov").path
        }
        spec["output"] = rawPath ?? outPath
        let specURL = dir.appendingPathComponent("step-\(number).json")
        try JobStore.atomicWrite(JSONSerialization.data(withJSONObject: spec, options: [.prettyPrinted, .sortedKeys]), to: specURL)

        let started = Date()
        peakSeenGB = 0
        progress = RunProgress(jobID: job.id, stepID: step.id, stepNumber: number, stepCount: count, kind: kind, phase: "start", done: 0, total: 1,
                               fraction: 0, stepStarted: started, waitingForMemory: false, neededMemoryGB: needGB)

        if kind == .hone, !paths.models.honeInstalled {
            // Hone's weights (5 MB) are installed the first time a Hone step needs them.
            try await installHone(jobID: job.id, stepID: step.id)
        }
        if kind == .seedvr2 {
            if let eff = effective, case .stage(_, let st) = step { try await verifyWeights(model: st.seedvr2.model, precision: eff.precision) }
            willUseGPU?()
            try await waitForMemory(needGB: needGB)
        }
        if cancelRequested { throw StepFailure(message: "Cancelled") }

        let w = EngineProcess()
        runningEngine = w
        defer { runningEngine = nil }
        let jobID = job.id, stepID = step.id
        let result = try await w.run(paths: paths, engine: engine, jobJSON: specURL, logURL: dir.appendingPathComponent("engine.log")) { [weak self, kind] ev in
            Task { @MainActor in self?.apply(ev, jobID: jobID, stepID: stepID, kind: kind) }
        }
        if cancelRequested { throw StepFailure(message: "Cancelled") }
        guard case .done(let frames, let wpx, let hpx, let secs, let peak, let est)? = result.done, result.exitCode == 0 else {
            // A signal the app did not send (cancel is handled above): say what happened, claim out-of-memory only with evidence.
            var jetsam = false
            if result.signal != nil { let pid = result.pid; let lookup = jetsamLookup; jetsam = await Task.detached { lookup(pid, started) }.value }
            throw StepFailure(message: FailureLabel.describe(exitCode: result.exitCode, signal: result.signal, lastError: result.lastError,
                                                             logTail: Self.logTail(dir.appendingPathComponent("engine.log")),
                                                             peakGB: peakSeenGB, ramGB: physicalMemoryGB, jetsamEntry: jetsam))
        }
        var totalSecs = secs
        if let sp = stabParams, let raw = rawPath {
            try await runStabilise(job: job, step: step, number: number, input: raw, output: outPath, params: sp, dir: dir, kind: kind) { s2 in totalSecs += s2 }
            try? FileManager.default.removeItem(atPath: raw)
        }
        let outURL = URL(fileURLWithPath: outPath)
        if job.isPreview, case .final = step {
            guard FileManager.default.fileExists(atPath: outPath) else { throw StepFailure(message: "Preview image was not written") }
        } else {
            // Independent check of the engine's claim: the frame count of the file on disk.
            let actual = try MediaProbe.countFrames(outURL, paths: paths)
            try FrameCountAssertion.check(expected: job.frameCount, actual: actual, file: outURL.lastPathComponent)
        }
        let rec = StepRecord(stepID: step.id, file: outPath, frames: frames, width: wpx, height: hpx, seconds: totalSecs, peakGB: max(peak, peakSeenGB), estimates: est, seed: seedUsed, runtime: effective?.label)
        mutate(job.id) {
            $0.records.removeAll { $0.stepID == step.id }; $0.records.append(rec)
            if case .stage(let n, let st) = step, st.kind == .hone, let e = est { var m = $0.autoEstimates ?? [:]; m["\(n)"] = e; $0.autoEstimates = m }
        }
        if let k = kind {
            let pixels = k == .seedvr2 ? wpx * hpx : input.size.pixels
            history.record(kind: k, seconds: totalSecs, frames: frames, pixels: pixels)
            if let d = try? JSONEncoder().encode(history) { try? JobStore.atomicWrite(d, to: paths.timingsFile) }
            if k == .seedvr2, case .stage(_, let st) = step, rec.peakGB > 0, let family = effective?.family {
                // Calibration: every finished SeedVR2 stage refines the memory model.
                let short = Resolution.seedvr2ShortOut(st.seedvr2.output, input: input.size)
                let b = job.isPreview ? 1 : BatchRule.resolve(st.seedvr2.batch, frames: frames, shortOut: short).batch
                memoryModels = memoryModels.adding(MemoryPoint(outputPixels: wpx * hpx, batch: BatchRule.effectiveBatch(b, frames: frames), peakGB: rec.peakGB, family: family))
                try? Calibration.save(memoryModels, to: paths.calibrationFile)
            }
        }
    }

    /// The `stabilise` step (engine; StepRouting): reads the SeedVR2 stage's raw output, writes the stage file; same frame count.
    private func runStabilise(job: Job, step: JobStep, number: Int, input: String, output: String, params: [String: Any], dir: URL, kind: StageKind?,
                              addSeconds: (Double) -> Void) async throws {
        if cancelRequested { throw StepFailure(message: "Cancelled") }
        let spec: [String: Any] = ["stage": "stabilise", "input": input, "output": output, "params": params]
        let specURL = dir.appendingPathComponent("step-\(number)-stabilise.json")
        try JobStore.atomicWrite(JSONSerialization.data(withJSONObject: spec, options: [.prettyPrinted, .sortedKeys]), to: specURL)
        let w = EngineProcess()
        runningEngine = w
        defer { runningEngine = nil }
        let jobID = job.id, stepID = step.id
        let result = try await w.run(paths: paths, engine: try StepRouting.engine(paths: paths), jobJSON: specURL,
                                     logURL: dir.appendingPathComponent("engine.log")) { [weak self] ev in
            Task { @MainActor in self?.apply(ev, jobID: jobID, stepID: stepID, kind: kind) }
        }
        if cancelRequested { throw StepFailure(message: "Cancelled") }
        guard case .done(_, _, _, let secs, _, _)? = result.done, result.exitCode == 0 else {
            throw StepFailure(message: "Temporal stabilisation failed: " + (result.lastError ?? "exit \(result.exitCode)") + "\n" + Self.logTail(dir.appendingPathComponent("engine.log")))
        }
        addSeconds(secs)
    }

    private func apply(_ ev: EngineEvent, jobID: String, stepID: String, kind: StageKind?) {
        guard var p = progress, p.jobID == jobID, p.stepID == stepID else { return }
        if case .progress(let phase, let done, let total, _) = ev {
            p.phase = phase; p.done = done; p.total = total
            p.fraction = kind.map { ProgressParser.stageFraction(kind: $0, phase: phase, done: done, total: total) }
                ?? (total > 0 ? Double(done) / Double(total) : 0)
            if phase == "verify" { p.fraction = 0 }
            p.waitingForMemory = false
            progress = p
        }
        if case .memory(let g) = ev { peakSeenGB = max(peakSeenGB, g) }
    }

    /// Engine params of a SeedVR2 step: the stage's own plus the weight files (installed DiT at the effective precision, shared VAE,
    /// bundled text embedding).
    nonisolated static func seedParams(_ st: Stage, seed: Int?, batchOverride: Int?, effective: EffectiveRuntime, paths: Paths) -> [String: Any] {
        var p = st.engineParams(seed: seed, batchOverride: batchOverride)
        p["precision"] = effective.precision.rawValue
        p["dit"] = paths.models.dit(st.seedvr2.model, effective.precision).path
        p["vae"] = paths.models.vae.path
        p["text_pos"] = paths.textPos.path
        return p
    }

    /// Engine params of a Hone step: the stage's own plus the installed weights folder.
    nonisolated static func honeParams(_ st: Stage, paths: Paths) -> [String: Any] {
        var p = st.engineParams()
        if st.kind == .hone { p["weights"] = paths.models.honeFolder.path }
        return p
    }

    /// SHA-256 of the weight files against their folders' manifests, once per new file (cached). A mismatch fails the step.
    private func verifyWeights(model: SeedModel, precision: SeedPrecision) async throws {
        let checks = [(paths.models.ditFolder(model, precision), [InstalledModels.ditName]), (paths.models.vaeFolder, [InstalledModels.vaeName])]
        let verifier = weightVerifier
        let jobID = progress?.jobID, stepID = progress?.stepID
        let result: Result<Void, Error> = await Task.detached {
            do {
                for (i, c) in checks.enumerated() {
                    try verifier.verify(folder: c.0, files: c.1) { f in
                        if let j = jobID, let s = stepID { Task { @MainActor in self.weightsProgress((Double(i) + f) / Double(checks.count), jobID: j, stepID: s) } }
                    }
                }
                return .success(())
            } catch { return .failure(error) }
        }.value
        if case .failure(let e) = result { throw StepFailure(message: e.localizedDescription) }
    }

    /// First Hone step on this Mac: download and verify the Hone weights (progress shows as phase "install").
    private func installHone(jobID: String, stepID: String) async throws {
        do {
            try await installer.ensureHone { p in
                Task { @MainActor in
                    guard var r = self.progress, r.jobID == jobID, r.stepID == stepID else { return }
                    r.phase = "install"; r.done = Int(p.overallFraction * 100); r.total = 100; r.fraction = 0
                    self.progress = r
                }
            }
        } catch { throw StepFailure(message: "Hone weights could not be installed: \(error.localizedDescription)") }
    }

    private func weightsProgress(_ f: Double, jobID: String, stepID: String) {
        guard var p = progress, p.jobID == jobID, p.stepID == stepID, p.phase == "verify" || p.phase == "start" else { return }
        p.phase = "verify"; p.done = Int(f * 100); p.total = 100; p.fraction = 0
        progress = p
    }

    private func waitForMemory(needGB: Double) async throws {
        while freeMemoryGB() < needGB {
            if cancelRequested { throw StepFailure(message: "Cancelled") }
            if var p = progress { p.waitingForMemory = true; progress = p }
            try? await Task.sleep(nanoseconds: 5_000_000_000)
        }
        if var p = progress { p.waitingForMemory = false; progress = p }
    }

    nonisolated static func logTail(_ url: URL, lines: Int = 6) -> String {
        guard let s = try? String(contentsOf: url, encoding: .utf8) else { return "" }
        return s.split(separator: "\n").suffix(lines).joined(separator: "\n")
    }

    // MARK: - seed reuse

    /// Seeds the SeedVR2 stages of `jobID` actually used (by pipeline position), from their step records.
    public func usedSeeds(of jobID: String) -> [Int: Int] {
        guard let j = job(jobID) else { return [:] }
        var out: [Int: Int] = [:]
        for (i, st) in j.pipeline.enumerated() where st.kind == .seedvr2 && st.enabled {
            if let s = j.record(for: st.id.uuidString)?.seed { out[i] = s }
        }
        return out
    }
}
