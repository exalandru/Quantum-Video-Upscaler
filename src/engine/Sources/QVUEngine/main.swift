// qvu-engine: the native QVU stage engine (SeedVR2 on MLX, plus the Hone, stabilise and final stages on MLX / CPU),
// a separate process (a crash cannot take the UI down). The job's "stage" picks the runner:
// seedvr2 | hone | stabilise | final.
//
//   qvu-engine <stage_job.json>            run one stage job (the app's stage_job.json contract), JSON-line events on stdout
//   qvu-engine --serve [--idle-exit SEC]   persistent: one JSON request per stdin line, models stay loaded between requests
//        {"cmd":"run","id":"...","job":"<path to stage_job.json>"}   -> events tagged with "id", then done | error | cancelled
//        {"cmd":"cancel"}   cooperative, between slices / tiles / blocks (the models stay loaded)
//        {"cmd":"quit"}     exit; EOF on stdin or a vanished parent also ends the process (never an orphan)
import Foundation
import SeedVR2MLX
import QVUStages

SeedVR2Engine.configureMLX()          // before any MLX call
signal(SIGPIPE, SIG_IGN)
setvbuf(stderr, nil, _IOLBF, 0)
let events = EventSink.standard()
let args = Array(CommandLine.arguments.dropFirst())

/// `--serve` request state, shared by the stdin reader, the idle watchdog and the worker loop.
final class ServeState: @unchecked Sendable {   // sound: every var below is read/written only while holding `cond`
    let cond = NSCondition()
    var queue: [(id: String, job: String)] = []
    var quit = false
    var busy = false
    var lastActivity = Date()
}

func message(_ error: Error) -> String { (error as? EngineError)?.message ?? "\(type(of: error)): \(error)" }

if args.first == "--serve" {
    let idleExit: Double = {
        if let i = args.firstIndex(of: "--idle-exit"), i + 1 < args.count, let v = Double(args[i + 1]) { return v }
        return 900.0
    }()
    let cancel = CancelToken()
    let engine = SeedVR2Engine(events: events, cancel: cancel)
    engine.keepModelsLoaded = true
    let st = ServeState()
    let lock = st.cond
    let parent = getppid()

    Thread.detachNewThread {
        while let line = readLine(strippingNewline: true) {
            guard let d = line.data(using: .utf8), let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any], let cmd = o["cmd"] as? String else { continue }
            lock.lock()
            switch cmd {
            case "run": st.queue.append((id: (o["id"] as? String) ?? "", job: (o["job"] as? String) ?? "")); st.lastActivity = Date()
            case "cancel":
                // requests that never started are answered as cancelled (the client waits for one reply per request)
                let dropped = st.queue; st.queue.removeAll()
                if st.busy { cancel.cancel() }
                lock.unlock()
                for r in dropped { events.emit(["event": "cancelled", "id": r.id]) }
                lock.lock()
            case "quit": st.quit = true
            default: break
            }
            lock.broadcast(); lock.unlock()
        }
        lock.lock(); st.quit = true; lock.broadcast(); lock.unlock()      // stdin closed: the app is gone
    }
    Thread.detachNewThread {
        while true {
            Thread.sleep(forTimeInterval: 1)
            lock.lock(); let idle = !st.busy && st.queue.isEmpty && Date().timeIntervalSince(st.lastActivity) > idleExit; lock.unlock()
            if getppid() != parent || idle { exit(0) }
        }
    }
    events.emit(["event": "ready", "pid": Int(getpid())])
    while true {
        lock.lock()
        while st.queue.isEmpty && !st.quit { lock.wait() }
        if st.quit { lock.unlock(); break }
        let req = st.queue.removeFirst()
        cancel.reset()          // a cancel that arrives after this point must not be lost, so the reset happens here, not in run()
        st.busy = true
        lock.unlock()
        events.tag = ["id": req.id]
        do {
            if let stage = NativeStages.stageName(ofJobAt: req.job), stage != "seedvr2" {
                try NativeStages.run(try StageSpec.load(req.job), events: events, cancel: cancel)
            } else {
                let job = try StageJob.load(req.job)
                try engine.run(job)
            }
        } catch let e as EngineError where e.isCancelled {
            try? FileManager.default.removeItem(atPath: ((try? StageJob.load(req.job))?.output ?? "") + ".part.mov")
            events.emit(["event": "cancelled"])
        } catch {
            events.error(message(error))
        }
        events.tag = [:]
        lock.lock(); st.busy = false; st.lastActivity = Date(); lock.unlock()
    }
    exit(0)
}

if args.first == "convert" {
    // Model conversion (tools/publish-seedvr2-weights.sh, which builds the weight repositories the app installs from):
    // bf16 / fp16 DiT safetensors -> MLX affine q8 / q6 + qvu-model.json.
    func flag(_ n: String) -> String? { args.firstIndex(of: n).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } }
    guard let model = flag("--model"), let bits = flag("--bits").flatMap(Int.init), let dit = flag("--dit"), let out = flag("--out") else {
        events.error("usage: qvu-engine convert --model 3b|7b|7b_sharp --bits 8|6 --dit <bf16|fp16 safetensors> --out <dir> [--source-repo R --source-revision V --source-file F --source-sha256 S]")
        exit(2)
    }
    let started = Date()
    let monitor = FootprintMonitor(events: events)
    monitor.start()
    do {
        let source = SeedVR2Converter.Source(repo: flag("--source-repo") ?? "", revision: flag("--source-revision") ?? "",
                                             file: flag("--source-file") ?? (dit as NSString).lastPathComponent, sha256: flag("--source-sha256"))
        events.progress("convert", 0, 1)
        let r = try SeedVR2Converter.convertDiT(sourceURL: URL(fileURLWithPath: dit), model: model, bits: bits,
                                                out: URL(fileURLWithPath: out), source: source) { i, n in
            if i == n || i % max(1, n / 200) == 0 { events.progress("convert", i, n) }          // about 200 lines per conversion
        }
        let peak = monitor.finish()
        events.emit(["event": "done", "seconds": (Date().timeIntervalSince(started) * 10).rounded() / 10, "peak_gb": (peak * 10).rounded() / 10,
                     "bytes": r.bytes, "sha256": r.sha256, "quantized_tensors": r.quantised, "tensors": r.tensors, "out": r.directory.path])
        exit(0)
    } catch {
        _ = monitor.finish()
        events.error(message(error))
        exit(1)
    }
}

guard args.count == 1, !args[0].hasPrefix("-") else {
    events.error("usage: qvu-engine <stage_job.json> | --serve | convert ...")
    exit(2)
}
do {
    if let stage = NativeStages.stageName(ofJobAt: args[0]), stage != "seedvr2" {
        try NativeStages.run(try StageSpec.load(args[0]), events: events)
    } else {
        let job = try StageJob.load(args[0])
        let engine = SeedVR2Engine(events: events)
        try engine.run(job)
    }
    exit(0)
} catch {
    FileHandle.standardError.write(Data("error: \(error)\n".utf8))
    events.error(message(error))
    exit(1)
}
