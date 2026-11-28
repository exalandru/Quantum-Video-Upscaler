import Foundation
import Darwin

/// JSON-lines event channel (the app's event protocol, ProgressParser). fd 1 is duplicated for events at `setUp()` and fd 1
/// itself is redirected to stderr, so library output can never corrupt the stream.
public final class EventSink: @unchecked Sendable {
    private let lock = NSLock()
    private let out: FileHandle
    /// Added to every event (serve mode: the request id).
    public var tag: [String: Any] = [:]
    private var capture: ((String) -> Void)?
    private var lastProgress = ""

    /// Redirects stdout to stderr and keeps the original stdout for events.
    public static func standard() -> EventSink {
        let fd = dup(1)
        dup2(2, 1)
        return EventSink(out: FileHandle(fileDescriptor: fd, closeOnDealloc: false))
    }

    public init(out: FileHandle) { self.out = out }

    /// Test helper: collects the lines instead of writing them.
    public static func capturing(_ sink: @escaping (String) -> Void) -> EventSink {
        let s = EventSink(out: FileHandle.nullDevice)
        s.capture = sink
        return s
    }

    public func emit(_ fields: [String: Any]) {
        var f = fields
        for (k, v) in tag { f[k] = v }
        guard let data = try? JSONSerialization.data(withJSONObject: f, options: [.sortedKeys, .withoutEscapingSlashes]),
              var line = String(data: data, encoding: .utf8) else { return }
        line += "\n"
        lock.lock(); defer { lock.unlock() }
        if f["event"] as? String == "progress" {            // identical consecutive progress lines (per-block callbacks) are dropped
            if line == lastProgress { return }
            lastProgress = line
        }
        if let c = capture { c(line); return }
        try? out.write(contentsOf: Data(line.utf8))
    }

    public func progress(_ phase: String, _ done: Int, _ total: Int) { emit(["event": "progress", "phase": phase, "done": done, "total": total]) }
    public func error(_ message: String) { emit(["event": "error", "message": message]) }
    public func memory(peakGB: Double) { emit(["event": "memory", "peak_gb": (peakGB * 10).rounded() / 10]) }
    public func done(frames: Int, width: Int, height: Int, seconds: Double, peakGB: Double, extra: [String: Any] = [:]) {
        var f: [String: Any] = ["event": "done", "frames": frames, "width": width, "height": height,
                                "seconds": (seconds * 10).rounded() / 10, "peak_gb": (peakGB * 10).rounded() / 10]
        for (k, v) in extra { f[k] = v }
        emit(f)
    }
}

/// Process memory the way the OS accounts it (`phys_footprint`), which is what counts for jetsam and for the user's 96 GB.
public enum Footprint {
    public static func read() -> (current: Double, peak: Double) {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) { p in
            p.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
        }
        guard kr == KERN_SUCCESS else { return (0, 0) }
        return (Double(info.phys_footprint) / 1e9, Double(info.ledger_phys_footprint_peak) / 1e9)
    }
}

/// Samples the footprint and reports growth (>= 0.5 GB steps) as `memory` events, so the app knows the peak even if the engine is killed.
public final class FootprintMonitor: @unchecked Sendable {
    private let events: EventSink
    private var stop = false
    private let lock = NSLock()
    private var peak = 0.0
    private var phasePeak = 0.0

    public init(events: EventSink) { self.events = events }

    public func start() {
        let t = Thread { [self] in
            var reported = 0.0
            while true {
                lock.lock(); let s = stop; lock.unlock()
                if s { break }
                let now = Footprint.read().current
                lock.lock(); peak = max(peak, now); phasePeak = max(phasePeak, now); let p = peak; lock.unlock()
                if p - reported >= 0.5 { reported = p; events.memory(peakGB: p) }
                Thread.sleep(forTimeInterval: 0.5)
            }
        }
        t.qualityOfService = .utility
        t.start()
    }

    /// Returns the highest footprint sampled since the previous call (per-phase peaks for the report) and starts a new phase.
    public func takePhasePeak() -> Double {
        lock.lock(); defer { lock.unlock() }
        let p = max(phasePeak, Footprint.read().current)
        phasePeak = Footprint.read().current
        return p
    }

    /// Stops sampling; the peak is the larger of the kernel's lifetime peak and what was sampled.
    public func finish() -> Double {
        lock.lock(); stop = true; let p = peak; lock.unlock()
        return max(p, Footprint.read().peak)
    }
}

/// Cooperative cancellation: checked from the progress callbacks (between slices, tiles and blocks).
public final class CancelToken: @unchecked Sendable {
    private let lock = NSLock()
    private var flag = false
    public init() {}
    public func cancel() { lock.lock(); flag = true; lock.unlock() }
    public func reset() { lock.lock(); flag = false; lock.unlock() }
    public var isCancelled: Bool { lock.lock(); defer { lock.unlock() }; return flag }
    public func check() throws { if isCancelled { throw EngineError.cancelled } }
}
