import Foundation

/// The persistent `qvu-engine --serve` process of the preview lane: weights stay loaded between previews, so the
/// second preview skips model loading. One request at a time (JSON lines on stdin, tagged events on stdout).
///
/// Lifetime rules (no orphan):
///  - stopped when a queue job needs the GPU (`stop()`, wired through `QueueController.willUseGPU`),
///  - stopped after `idleSeconds` without a request (default 5 min),
///  - stopped on app quit (`stop()`); if the app dies without that, stdin closes and the engine exits by itself
///    (it also polls its parent pid), and it runs in its own process group so a kill takes ffmpeg children with it.
public final class MLXServer: @unchecked Sendable {
    public struct Config: Sendable {
        public var executable: URL
        public var arguments: [String] = ["--serve"]
        public var idleSeconds: Double = 300
        /// How often the idle timer looks.
        public var checkInterval: Double = 5
        public var logURL: URL?
        public var environment: [String: String] = [:]
        public init(executable: URL, logURL: URL? = nil) { self.executable = executable; self.logURL = logURL }
    }

    public enum StopReason: String, Sendable { case requested, idle, died }

    private let config: Config
    private let lock = NSLock()
    private var pid: pid_t = 0
    private var stdinFD: Int32 = -1
    private var running = false
    private var pending: [String: Pending] = [:]
    private var busyCount = 0
    private var lastUse = Date()
    private var idleTimer: DispatchSourceTimer?
    private var spawnCount = 0
    public var clock: @Sendable () -> Date = { Date() }
    /// Called (on a background thread) whenever the process ends, with the reason.
    public var onStop: (@Sendable (StopReason) -> Void)?

    private struct Pending {
        var onEvent: @Sendable (EngineEvent) -> Void
        var finish: (EngineResult) -> Void
        var result: EngineResult
    }

    public init(config: Config) { self.config = config }

    deinit { stop() }

    // MARK: state

    public var isRunning: Bool { lock.lock(); defer { lock.unlock() }; return running }
    public var processID: Int32? { lock.lock(); defer { lock.unlock() }; return running ? pid : nil }
    public var isBusy: Bool { lock.lock(); defer { lock.unlock() }; return busyCount > 0 }
    /// How many times the process was started (tests: reuse means this stays 1).
    public var starts: Int { lock.lock(); defer { lock.unlock() }; return spawnCount }

    // MARK: run

    /// Runs one stage job on the persistent engine, starting it when needed. Returns like `EngineProcess.run`.
    public func run(jobJSON: URL, id: String = UUID().uuidString, onEvent: @escaping @Sendable (EngineEvent) -> Void) async throws -> EngineResult {
        try ensureRunning()
        return await withCheckedContinuation { (cont: CheckedContinuation<EngineResult, Never>) in
            lock.lock()
            busyCount += 1
            lastUse = clock()
            let p = pid
            pending[id] = Pending(onEvent: onEvent, finish: { cont.resume(returning: $0) },
                                  result: EngineResult(exitCode: -1, terminatedBySignal: false, signal: nil, pid: p, done: nil, lastError: nil))
            lock.unlock()
            let req: [String: Any] = ["cmd": "run", "id": id, "job": jobJSON.path]
            if !send(req) { fail(id: id, message: "MLX server is not accepting requests") }
        }
    }

    /// Cooperative cancel of the running request (between slices / tiles / blocks); the models stay loaded.
    public func cancel() { _ = send(["cmd": "cancel"]) }

    /// Ends the process: a quit request, then SIGTERM/SIGKILL to its process group if it lingers.
    public func stop(reason: StopReason = .requested) {
        lock.lock()
        guard running else { lock.unlock(); return }
        let p = pid, fd = stdinFD
        running = false
        idleTimer?.cancel(); idleTimer = nil
        lock.unlock()
        let quit = Data("{\"cmd\":\"quit\"}\n".utf8)
        _ = quit.withUnsafeBytes { write(fd, $0.baseAddress, quit.count) }
        close(fd)
        // give it a moment to leave on its own, then take the whole group
        DispatchQueue.global().async {
            for _ in 0..<30 { if kill(p, 0) != 0 { break }; Thread.sleep(forTimeInterval: 0.1) }
            if kill(p, 0) == 0 { killpg(p, SIGTERM); Thread.sleep(forTimeInterval: 1); if kill(p, 0) == 0 { killpg(p, SIGKILL) } }
        }
        failAll(message: "MLX server stopped")
        onStop?(reason)
    }

    /// Idle policy, called by the timer (and directly by tests with a fake clock).
    public func checkIdle() {
        lock.lock()
        let stale = running && busyCount == 0 && clock().timeIntervalSince(lastUse) >= config.idleSeconds
        lock.unlock()
        if stale { stop(reason: .idle) }
    }

    // MARK: process

    private func ensureRunning() throws {
        lock.lock()
        if running { lock.unlock(); return }
        lock.unlock()

        var inPipe: [Int32] = [0, 0], outPipe: [Int32] = [0, 0]
        guard pipe(&inPipe) == 0, pipe(&outPipe) == 0 else { throw StepFailure(message: "pipe() failed") }
        var fa: posix_spawn_file_actions_t? = nil
        posix_spawn_file_actions_init(&fa)
        defer { posix_spawn_file_actions_destroy(&fa) }
        posix_spawn_file_actions_adddup2(&fa, inPipe[0], 0)
        posix_spawn_file_actions_adddup2(&fa, outPipe[1], 1)
        for fd in inPipe + outPipe { posix_spawn_file_actions_addclose(&fa, fd) }
        if let log = config.logURL {
            try? FileManager.default.createDirectory(at: log.deletingLastPathComponent(), withIntermediateDirectories: true)
            posix_spawn_file_actions_addopen(&fa, 2, log.path, O_WRONLY | O_CREAT | O_APPEND, 0o644)
        }
        var attr: posix_spawnattr_t? = nil
        posix_spawnattr_init(&attr)
        defer { posix_spawnattr_destroy(&attr) }
        posix_spawnattr_setflags(&attr, Int16(POSIX_SPAWN_SETPGROUP))
        posix_spawnattr_setpgroup(&attr, 0)

        var env = ProcessInfo.processInfo.environment
        env["MLX_CONV_WINOGRAD"] = "0"
        for (k, v) in config.environment { env[k] = v }
        let args = [config.executable.path] + config.arguments
        let cArgs = args.map { strdup($0) } + [nil]
        let cEnv = env.map { strdup("\($0.key)=\($0.value)") } + [nil]
        defer { cArgs.forEach { free($0) }; cEnv.forEach { free($0) } }
        var child: pid_t = 0
        let rc = posix_spawn(&child, config.executable.path, &fa, &attr, cArgs, cEnv)
        close(inPipe[0]); close(outPipe[1])
        guard rc == 0 else {
            close(inPipe[1]); close(outPipe[0])
            throw StepFailure(message: "Cannot start the MLX engine (\(String(cString: strerror(rc)))): \(config.executable.path)")
        }
        lock.lock()
        pid = child; stdinFD = inPipe[1]; running = true; spawnCount += 1; lastUse = clock()
        let timer = DispatchSource.makeTimerSource(queue: .global())
        timer.schedule(deadline: .now() + config.checkInterval, repeating: config.checkInterval)
        timer.setEventHandler { [weak self] in self?.checkIdle() }
        idleTimer = timer
        lock.unlock()
        timer.resume()

        let readFD = outPipe[0]
        Thread.detachNewThread { [self, child] in
            var buffer = Data()
            let chunk = UnsafeMutablePointer<UInt8>.allocate(capacity: 65536)
            defer { chunk.deallocate() }
            while true {
                let n = read(readFD, chunk, 65536)
                if n <= 0 { break }
                buffer.append(chunk, count: n)
                while let nl = buffer.firstIndex(of: 0x0A) {
                    let line = String(decoding: buffer[buffer.startIndex..<nl], as: UTF8.self)
                    buffer.removeSubrange(buffer.startIndex...nl)
                    handle(line: line)
                }
            }
            close(readFD)
            var status: Int32 = 0
            waitpid(child, &status, 0)
            processEnded(pid: child, status: status)
        }
    }

    private func send(_ obj: [String: Any]) -> Bool {
        lock.lock(); let fd = stdinFD, ok = running; lock.unlock()
        guard ok, var d = try? JSONSerialization.data(withJSONObject: obj) else { return false }
        d.append(0x0A)
        return d.withUnsafeBytes { write(fd, $0.baseAddress, d.count) } == d.count
    }

    private func handle(line: String) {
        guard line.hasPrefix("{"), let data = line.data(using: .utf8), let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let kind = obj["event"] as? String else { return }
        guard let id = obj["id"] as? String else { return }       // "ready" and untagged lines
        lock.lock(); let p = pending[id]; lock.unlock()
        guard var pend = p else { return }                         // a stale request (cancelled earlier)
        let ev = ProgressParser.parse(line)
        if let ev { pend.onEvent(ev) }
        switch kind {
        case "done":
            if let ev { pend.result.done = ev }
            pend.result.exitCode = 0
            complete(id: id, pend)
        case "error":
            pend.result.lastError = (obj["message"] as? String) ?? "unknown error"
            pend.result.exitCode = 1
            complete(id: id, pend)
        case "cancelled":
            pend.result.exitCode = 1; pend.result.cancelled = true
            complete(id: id, pend)
        default: break
        }
    }

    private func complete(id: String, _ p: Pending) {
        lock.lock()
        let removed = pending.removeValue(forKey: id)
        if removed != nil { busyCount = max(0, busyCount - 1); lastUse = clock() }
        lock.unlock()
        if removed != nil { p.finish(p.result) }
    }

    private func fail(id: String, message: String) {
        lock.lock(); let p = pending[id]; lock.unlock()
        guard var pend = p else { return }
        pend.result.lastError = message; pend.result.exitCode = 1
        complete(id: id, pend)
    }

    private func failAll(message: String) {
        lock.lock(); let ids = Array(pending.keys); lock.unlock()
        for id in ids { fail(id: id, message: message) }
    }

    private func processEnded(pid ended: pid_t, status: Int32) {
        lock.lock()
        let wasRunning = running && pid == ended
        if wasRunning { running = false; idleTimer?.cancel(); idleTimer = nil; close(stdinFD) }
        let ids = Array(pending.keys)
        lock.unlock()
        for id in ids {
            lock.lock(); let p = pending[id]; lock.unlock()
            guard var pend = p else { continue }
            if status & 0x7f == 0 { pend.result.exitCode = (status >> 8) & 0xff } else { pend.result.exitCode = 128 + (status & 0x7f); pend.result.terminatedBySignal = true; pend.result.signal = status & 0x7f }
            if pend.result.lastError == nil { pend.result.lastError = "The MLX engine stopped unexpectedly (exit \(pend.result.exitCode))" }
            complete(id: id, pend)
        }
        if wasRunning { onStop?(.died) }
    }
}
