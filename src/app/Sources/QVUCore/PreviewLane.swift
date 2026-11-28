import Foundation
import Observation
import os

// MARK: - Request + scheduler (pure)

/// One single-frame preview: the frame of a tab rendered through the tab's pipeline and output colour.
public struct PreviewRequest: Sendable {
    public var tab: DocTab
    public var frame: Int
    /// Everything that changes the picture: file, frame, stage parameters (not identities), output size and colour.
    public var signature: String
    public var tabID: UUID { tab.id }

    public init(tab: DocTab, frame: Int) {
        self.tab = tab
        self.frame = max(0, min(frame, tab.info.frames - 1))
        var stages = tab.pipeline
        for i in stages.indices { stages[i].id = UUID(uuidString: "00000000-0000-0000-0000-000000000000")! }
        let enc = JSONEncoder(); enc.outputFormatting = [.sortedKeys]
        let parts: [Data] = [(try? enc.encode(stages)) ?? Data(), (try? enc.encode([tab.output.size.rawValue, tab.output.colour.rawValue])) ?? Data(),
                             (try? enc.encode([tab.output.customWidth, tab.output.customHeight])) ?? Data()]
        signature = tab.shotPath + "|" + parts.map { String(decoding: $0, as: UTF8.self) }.joined(separator: "|")
    }
}
extension PreviewRequest: Equatable {
    public static func == (a: PreviewRequest, b: PreviewRequest) -> Bool { a.tabID == b.tabID && a.frame == b.frame && a.signature == b.signature }
}

/// Debounce / replace / wait logic of the preview lane. Pure: the clock and the GPU state are passed in, nothing runs here.
///  - a request becomes due `debounce` seconds after the latest submit (every submit restarts the wait);
///  - a newer request cancels the running one and replaces a pending one;
///  - nothing starts while a queue job holds the GPU, and a running preview is cancelled when one starts (it is re-queued);
///  - a request equal to what is already shown (or running) is dropped.
public struct PreviewScheduler: Sendable {
    public enum Action: Equatable, Sendable { case start(PreviewRequest), cancelRunning }
    public enum Status: Equatable, Sendable { case idle, debouncing, waitingForJob, rendering }

    public var debounce: TimeInterval
    public private(set) var pending: PreviewRequest?
    public private(set) var due: Date?
    public private(set) var running: PreviewRequest?
    public private(set) var runningCancelled = false
    /// What is currently shown, per tab.
    public private(set) var lastDone: [UUID: PreviewRequest] = [:]

    public init(debounce: TimeInterval = 0.6) { self.debounce = debounce }

    public mutating func submit(_ r: PreviewRequest, now: Date) -> [Action] {
        if let run = running, !runningCancelled, run == r { pending = nil; due = nil; return [] }     // already rendering exactly this
        if lastDone[r.tabID] == r {                                                                     // already shown (maybe changed back)
            if pending?.tabID == r.tabID { pending = nil; due = nil }
            if let run = running, run.tabID == r.tabID, !runningCancelled { runningCancelled = true; return [.cancelRunning] }
            return []
        }
        if let p = pending, p == r, due != nil { return [] }                                           // same request, keep the running wait
        pending = r; due = now.addingTimeInterval(debounce)
        if running != nil, !runningCancelled { runningCancelled = true; return [.cancelRunning] }
        return []
    }

    public mutating func poll(now: Date, gpuBusy: Bool) -> [Action] {
        if gpuBusy, let run = running, !runningCancelled {
            runningCancelled = true
            if pending == nil { pending = run; due = now }
            return [.cancelRunning]
        }
        if let p = pending, let d = due, d <= now, !gpuBusy, running == nil {
            running = p; runningCancelled = false; pending = nil; due = nil
            return [.start(p)]
        }
        return []
    }

    /// The render task ended. Returns true when its result is still wanted (not cancelled, not replaced).
    @discardableResult
    public mutating func finished(_ r: PreviewRequest, success: Bool) -> Bool {
        guard running == r else { return false }
        let wanted = !runningCancelled
        running = nil; runningCancelled = false
        if success && wanted { lastDone[r.tabID] = r }
        return success && wanted
    }

    /// Drop everything for a tab (Preview frame switched off, tab closed).
    public mutating func cancel(tab: UUID) -> [Action] {
        if pending?.tabID == tab { pending = nil; due = nil }
        lastDone[tab] = nil
        if let run = running, run.tabID == tab, !runningCancelled { runningCancelled = true; return [.cancelRunning] }
        return []
    }

    public func status(gpuBusy: Bool, now: Date) -> Status {
        if running != nil { return runningCancelled ? .debouncing : .rendering }
        guard pending != nil else { return .idle }
        if gpuBusy, let d = due, d <= now { return .waitingForJob }
        return .debouncing
    }

    public var nextDue: Date? { due }
    public var isBusy: Bool { pending != nil || running != nil }
}

// MARK: - Result + renderer

public struct PreviewResult: Equatable, Sendable {
    public var tabID: UUID
    public var frame: Int
    public var file: URL
    public var width: Int
    public var height: Int
    public var seconds: Double
    public var autoEstimates: [String: [String: Double]]
}

/// Runs the engine steps of one preview in its own folder: every active stage on the one frame (SeedVR2 with batch 1), then the
/// final step writes a 16-bit PNG (output size + colour). Independent of the queue; `cancel()` kills the engine's process group.
public final class PreviewRenderer: @unchecked Sendable {
    private let paths: Paths
    private let lock = NSLock()
    private var runningEngine: EngineProcess?
    private var serving = false
    private var cancelled = false
    private static let counter = OSAllocatedUnfairLock(initialState: 0)   // shared by every renderer, bumped from async render()
    public var seedGenerator: @Sendable () -> Int = { Int.random(in: 1...999_999) }
    /// Persistent MLX engine: SeedVR2 previews on MLX run here, so the weights stay loaded between previews.
    public let server: MLXServer?
    private let verifier: WeightVerifier
    /// Installs Hone the first time a preview needs it (the app passes the queue's installer: one install at a time).
    public let installer: ModelInstaller?

    public init(paths: Paths, server: MLXServer? = nil, verifier: WeightVerifier? = nil, installer: ModelInstaller? = nil) {
        self.paths = paths; self.server = server; self.installer = installer
        self.verifier = verifier ?? WeightVerifier(cacheFile: paths.weightsVerifiedFile)
    }

    public func cancel() {
        lock.lock(); cancelled = true; let w = runningEngine; let srv = serving; lock.unlock()
        w?.cancel()
        if srv { server?.cancel() }
    }
    private var isCancelled: Bool { lock.lock(); defer { lock.unlock() }; return cancelled }
    private func resetCancel() { lock.lock(); cancelled = false; lock.unlock() }
    private func setRunningEngine(_ w: EngineProcess?) { lock.lock(); runningEngine = w; lock.unlock() }
    private func setServing(_ v: Bool) { lock.lock(); serving = v; lock.unlock() }

    public func render(_ req: PreviewRequest) async throws -> PreviewResult {
        resetCancel()
        let tab = req.tab
        let dir = paths.previewsDir.appendingPathComponent(tab.id.uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let seq = Self.counter.withLock { $0 += 1; return $0 }
        let outPNG = dir.appendingPathComponent("preview-\(Int(Date().timeIntervalSince1970))-\(seq).png")
        let job = PreviewJob.make(parent: tab.snapshot(), frame: req.frame, order: 0)
        let steps = Steps.steps(for: job)
        var input: (path: String, size: Size) = (job.shotPath, Size(job.info.width, job.info.height))
        var total = 0.0
        var estimates: [String: [String: Double]] = [:]
        var last: (Int, Int) = (0, 0)
        defer { for n in 1..<max(steps.count, 1) { try? FileManager.default.removeItem(at: dir.appendingPathComponent("pstage-\(n).mov")) } }
        for (idx, step) in steps.enumerated() {
            if isCancelled { throw CancellationError() }
            let number = idx + 1
            var spec: [String: Any] = ["input": input.path]
            let out: String
            var useServer = false
            switch step {
            case .stage(let n, let st):
                out = dir.appendingPathComponent("pstage-\(n).mov").path
                spec["stage"] = st.kind.rawValue
                if st.kind == .seedvr2 {
                    let eff: EffectiveRuntime
                    do { eff = try RuntimeSelection.resolve(st.seedvr2, models: paths.models, engineAvailable: paths.mlxEngineAvailable) }
                    catch { throw StepFailure(message: error.localizedDescription) }
                    spec["params"] = QueueController.seedParams(st, seed: st.seedvr2.seedAuto ? seedGenerator() : st.seedvr2.seed, batchOverride: 1,
                                                                effective: eff, paths: paths)
                    let models = paths.models, v = verifier, m = st.seedvr2.model, prec = eff.precision
                    do {
                        try await Task.detached {
                            try v.verify(folder: models.ditFolder(m, prec), files: [InstalledModels.ditName])
                            try v.verify(folder: models.vaeFolder, files: [InstalledModels.vaeName])
                        }.value
                    } catch { throw StepFailure(message: error.localizedDescription) }
                    useServer = server != nil
                } else {
                    if !paths.models.honeInstalled {
                        guard let installer else { throw StepFailure(message: "Hone 1.0 is not installed (Settings → Models installs it, 5 MB)") }
                        do { try await installer.ensureHone() } catch { throw StepFailure(message: "Hone weights could not be installed: \(error.localizedDescription)") }
                    }
                    spec["params"] = QueueController.honeParams(st, paths: paths)
                }
            case .final:
                out = outPNG.path
                let size = Resolution.finalSize(source: Size(job.info.width, job.info.height), stages: job.pipeline, output: job.output, lastStageSize: input.size)
                spec["stage"] = "final"
                spec["params"] = ["width": size.w, "height": size.h, "audio": false, "colour": job.output.colour.rawValue, "still": true,
                                  "audio_start": req.frame, "audio_count": 1]
            }
            if number == 1, let r = job.sourceRange { spec["range"] = ["start": r.start, "count": r.count] }
            spec["output"] = out
            let specURL = dir.appendingPathComponent("pstep-\(number).json")
            try JobStore.atomicWrite(JSONSerialization.data(withJSONObject: spec, options: [.sortedKeys]), to: specURL)
            let result: EngineResult
            if useServer, let server {
                setServing(true)
                defer { setServing(false) }
                result = try await server.run(jobJSON: specURL) { _ in }
                if result.cancelled { throw CancellationError() }
            } else {
                // SeedVR2 without a server (not wired) still runs the engine once; Hone and the final run the engine too.
                let eng = try StepRouting.engine(paths: paths)
                let w = EngineProcess()
                setRunningEngine(w)
                result = try await w.run(paths: paths, engine: eng, jobJSON: specURL, logURL: dir.appendingPathComponent("engine.log")) { _ in }
                setRunningEngine(nil)
            }
            if isCancelled { throw CancellationError() }
            guard case .done(_, let wpx, let hpx, let secs, _, let est)? = result.done, result.exitCode == 0 else {
                throw StepFailure(message: FailureLabel.describe(exitCode: result.exitCode, signal: result.signal, lastError: result.lastError,
                                                                 logTail: QueueController.logTail(dir.appendingPathComponent("engine.log")),
                                                                 peakGB: 0, ramGB: MemoryModel.physicalMemoryGB, jetsamEntry: false))
            }
            total += secs
            if case .stage(let n, let st) = step, st.kind == .hone, let e = est { estimates["\(n)"] = e }
            input = (out, Size(wpx, hpx)); last = (wpx, hpx)
        }
        guard FileManager.default.fileExists(atPath: outPNG.path) else { throw StepFailure(message: "Preview image was not written") }
        // keep only the newest still of the tab
        for f in (try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? [] where f.pathExtension == "png" && f != outPNG { try? FileManager.default.removeItem(at: f) }
        return PreviewResult(tabID: tab.id, frame: req.frame, file: outPNG, width: last.0, height: last.1, seconds: total, autoEstimates: estimates)
    }
}

// MARK: - Lane (observable)

public enum PreviewState: Equatable {
    case off
    case rendering(frame: Int)
    case waitingForJob(frame: Int)
    case done(frame: Int, seconds: Double)
    case failed(String)
    case idle
}

/// The preview lane: separate from the render queue. Waits while a queue job holds the GPU.
@MainActor
@Observable
public final class PreviewLane {
    public private(set) var scheduler = PreviewScheduler()
    public private(set) var results: [UUID: PreviewResult] = [:]
    public private(set) var failures: [UUID: String] = [:]
    /// Bumped on every change so views refresh.
    public private(set) var revision = 0

    @ObservationIgnored public var gpuBusy: () -> Bool = { false }
    @ObservationIgnored public var clock: () -> Date = Date.init
    @ObservationIgnored public var render: (PreviewRequest) async throws -> PreviewResult = { _ in throw StepFailure(message: "no renderer") }
    @ObservationIgnored public var cancelRender: () -> Void = {}
    @ObservationIgnored public var onResult: ((PreviewResult) -> Void)?
    @ObservationIgnored private var ticker: Task<Void, Never>?
    @ObservationIgnored public var autoTick = true
    @ObservationIgnored public var tickInterval: UInt64 = 100_000_000

    public init(debounce: TimeInterval = 0.6) { scheduler = PreviewScheduler(debounce: debounce) }

    /// Wire to a real renderer.
    public func use(_ renderer: PreviewRenderer) {
        render = { try await renderer.render($0) }
        cancelRender = { renderer.cancel() }
    }

    public func request(tab: DocTab) {
        let acts = scheduler.submit(PreviewRequest(tab: tab, frame: tab.frame), now: clock())
        failures[tab.id] = nil
        perform(acts); startTicking(); revision += 1
    }

    /// Preview frame switched off or tab closed.
    public func cancel(tab id: UUID, forget: Bool = false) {
        perform(scheduler.cancel(tab: id))
        if forget, let r = results.removeValue(forKey: id) { try? FileManager.default.removeItem(at: r.file) }
        revision += 1
    }

    public func tick() {
        perform(scheduler.poll(now: clock(), gpuBusy: gpuBusy()))
        revision += 1
        if !scheduler.isBusy { ticker?.cancel(); ticker = nil }
    }

    private func startTicking() {
        guard autoTick, ticker == nil else { return }
        let ns = tickInterval
        ticker = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: ns)
                guard let self else { return }
                self.tick()
            }
        }
    }

    private func perform(_ actions: [PreviewScheduler.Action]) {
        for a in actions {
            switch a {
            case .cancelRunning: cancelRender()
            case .start(let req):
                let render = self.render
                Task { [weak self] in
                    do {
                        let res = try await render(req)
                        self?.complete(req, result: res, error: nil)
                    } catch {
                        self?.complete(req, result: nil, error: error)
                    }
                }
            }
        }
    }

    private func complete(_ req: PreviewRequest, result: PreviewResult?, error: Error?) {
        let wanted = scheduler.finished(req, success: result != nil)
        if let r = result {
            if wanted {
                if let old = results[req.tabID], old.file != r.file { try? FileManager.default.removeItem(at: old.file) }
                results[req.tabID] = r; onResult?(r)
            } else { try? FileManager.default.removeItem(at: r.file) }
        } else if let e = error, !(e is CancellationError), wanted || scheduler.running == nil, !scheduler.isBusy {
            failures[req.tabID] = e.localizedDescription
        }
        // A cancelled render frees the lane for the pending request on the next tick.
        revision += 1
        if scheduler.isBusy { startTicking() }
    }

    public func state(tab: DocTab) -> PreviewState {
        guard tab.previewOn else { return .off }
        let st = scheduler.status(gpuBusy: gpuBusy(), now: clock())
        let frame = tab.frame
        switch st {
        case .rendering, .debouncing: if scheduler.running?.tabID == tab.id || scheduler.pending?.tabID == tab.id { return .rendering(frame: scheduler.pending?.frame ?? scheduler.running?.frame ?? frame) }
        case .waitingForJob: if scheduler.pending?.tabID == tab.id { return .waitingForJob(frame: scheduler.pending?.frame ?? frame) }
        case .idle: break
        }
        if let f = failures[tab.id] { return .failed(f) }
        if let r = results[tab.id] { return .done(frame: r.frame, seconds: r.seconds) }
        return .idle
    }
}
