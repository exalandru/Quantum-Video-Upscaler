import Foundation
import os

public struct EngineResult: Sendable {
    public var exitCode: Int32
    public var terminatedBySignal: Bool
    /// The signal that ended the engine (when `terminatedBySignal`).
    public var signal: Int32?
    public var pid: Int32 = 0
    public var done: EngineEvent?
    public var lastError: String?
    /// The MLX server acknowledged a cancel request (the process lives on).
    public var cancelled = false
}

/// One engine process (`qvu-engine <stage_job.json>`), spawned with posix_spawn in its own process group so cancel reaches every child
/// (ffmpeg included): SIGTERM to the group, SIGKILL after 10 s.
public final class EngineProcess: Sendable {
    private struct State: Sendable {
        var pid: pid_t = 0
        var finished = false
    }
    /// pid/finished are written by `run`'s reader thread and read by `cancel` (any thread/task); OSAllocatedUnfairLock is async-safe.
    private let state = OSAllocatedUnfairLock(initialState: State())
    public static let killGraceSeconds = 10.0

    public init() {}

    /// Spawns `<engine> <jobJSON>` and returns when it exits. Events are delivered on a background thread.
    public func run(paths: Paths, engine: URL, jobJSON: URL, logURL: URL, onEvent: @escaping @Sendable (EngineEvent) -> Void) async throws -> EngineResult {
        var fds: [Int32] = [0, 0]
        guard pipe(&fds) == 0 else { throw MediaProbe.ProbeError(message: "pipe() failed") }
        let readFD = fds[0], writeFD = fds[1]

        var fa: posix_spawn_file_actions_t? = nil
        posix_spawn_file_actions_init(&fa)
        defer { posix_spawn_file_actions_destroy(&fa) }
        posix_spawn_file_actions_adddup2(&fa, writeFD, 1)
        posix_spawn_file_actions_addclose(&fa, readFD)
        posix_spawn_file_actions_addclose(&fa, writeFD)
        try? FileManager.default.createDirectory(at: logURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        posix_spawn_file_actions_addopen(&fa, 2, logURL.path, O_WRONLY | O_CREAT | O_APPEND, 0o644)

        var attr: posix_spawnattr_t? = nil
        posix_spawnattr_init(&attr)
        defer { posix_spawnattr_destroy(&attr) }
        posix_spawnattr_setflags(&attr, Int16(POSIX_SPAWN_SETPGROUP))
        posix_spawnattr_setpgroup(&attr, 0)

        var env = ProcessInfo.processInfo.environment
        env["QVU_FFMPEG"] = paths.ffmpeg
        env["QVU_FFPROBE"] = paths.ffprobe
        env["MLX_CONV_WINOGRAD"] = "0"
        env["TMPDIR"] = paths.tmpDir.path + "/"
        try? FileManager.default.createDirectory(at: paths.tmpDir, withIntermediateDirectories: true)

        let exe = engine
        let args = [exe.path, jobJSON.path]
        let cArgs = args.map { strdup($0) } + [nil]
        let cEnv = env.map { strdup("\($0.key)=\($0.value)") } + [nil]
        defer { cArgs.forEach { free($0) }; cEnv.forEach { free($0) } }

        var child: pid_t = 0
        let rc = posix_spawn(&child, exe.path, &fa, &attr, cArgs, cEnv)
        close(writeFD)
        guard rc == 0 else {
            close(readFD)
            throw MediaProbe.ProbeError(message: "Cannot start the engine (\(String(cString: strerror(rc)))): \(exe.path)")
        }
        let child0 = child                  // immutable copy for the reader thread's closure
        state.withLock { $0.pid = child0 }

        return await withCheckedContinuation { cont in
            Thread.detachNewThread { [self] in
                var result = EngineResult(exitCode: -1, terminatedBySignal: false, signal: nil, pid: child0, done: nil, lastError: nil)
                var buffer = Data()
                let chunk = UnsafeMutablePointer<UInt8>.allocate(capacity: 65536)
                defer { chunk.deallocate() }
                func flushLines(final: Bool) {
                    while let nl = buffer.firstIndex(of: 0x0A) {
                        let line = String(decoding: buffer[buffer.startIndex..<nl], as: UTF8.self)
                        buffer.removeSubrange(buffer.startIndex...nl)
                        handle(line)
                    }
                    if final, !buffer.isEmpty { handle(String(decoding: buffer, as: UTF8.self)); buffer.removeAll() }
                }
                func handle(_ line: String) {
                    guard let ev = ProgressParser.parse(line) else { return }
                    switch ev {
                    case .done: result.done = ev
                    case .error(let m): result.lastError = m
                    default: break
                    }
                    onEvent(ev)
                }
                while true {
                    let n = read(readFD, chunk, 65536)
                    if n <= 0 { break }
                    buffer.append(chunk, count: n)
                    flushLines(final: false)
                }
                flushLines(final: true)
                close(readFD)
                var status: Int32 = 0
                waitpid(child0, &status, 0)
                self.state.withLock { $0.finished = true }
                if status & 0x7f == 0 { result.exitCode = (status >> 8) & 0xff } else { result.exitCode = 128 + (status & 0x7f); result.terminatedBySignal = true; result.signal = status & 0x7f }
                cont.resume(returning: result)
            }
        }
    }

    /// SIGTERM to the whole group, SIGKILL if it is still alive after 10 s.
    public func cancel() {
        let (p, fin) = state.withLock { ($0.pid, $0.finished) }
        guard p > 0, !fin else { return }
        killpg(p, SIGTERM)
        DispatchQueue.global().asyncAfter(deadline: .now() + Self.killGraceSeconds) { [self] in
            let fin2 = state.withLock { $0.finished }
            if !fin2 { killpg(p, SIGKILL) }
        }
    }
}
