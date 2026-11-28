import Foundation
import QVUCore

// Headless driver of the real queue (same QueueController the app uses). Used for end-to-end verification:
//   qvu-cli run <preset name | key> <input.mov> [--frames N] [--start N] [--precision q8|q6] [--seed N] ...
//   qvu-cli preview <preset> <input.mov> --frame N [--runs 2]   (the preview lane with its warm MLX server; prints cold/warm times)
//   qvu-cli install <3b|7b|7b_sharp|hone> [--precision q8|q6]     (download the official weights, convert, verify; the install sheet's work)
//   qvu-cli models                                                (installed models, the recommended precision for this Mac, folders)
// Presets: <fast|balanced|detail>@<720|1080|2160|3456|4320> (e.g. fast@1080), a full preset name ("1080p FHD · Balanced"), or hone (= fast@2160)
@MainActor
func runCLI() async -> Int32 {
    var args = Array(CommandLine.arguments.dropFirst())
    if args.first == "install" { return await runInstall(Array(args.dropFirst())) }
    if args.first == "models" { return runModels() }
    guard args.count >= 3, args[0] == "run" || args[0] == "preview" else {
        print("usage: qvu-cli install <3b|7b|7b_sharp|hone> [--precision q8|q6] | qvu-cli models\n       qvu-cli run|preview <fast@1080|balanced@2160|detail@2160|hone|preset name> <input> [--frames N] [--start N] [--rec709] [--out-folder DIR] [--hone-scale 1x|2x|4x|WxH] [--out-size last|WxH] [--colour rec709|flat|log] [--precision q8|q6] [--seed N] [--softness X] [--model 3b|7b|7b_sharp] [--seedvr2-output x1..x6] [--batch auto|whole|N] [--stabilise on|off] [--stab-strength 0..1] [--stab-radius 1..6] [--stab-band fine|medium] [--hone-stabilise on|off] [--file-name TEMPLATE] [--frame N --runs N]")
        return 2
    }
    let isPreview = args[0] == "preview"
    args.removeFirst()
    let key = args.removeFirst(), input = args.removeFirst()
    func opt(_ name: String) -> String? { args.firstIndex(of: name).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } }
    let srcInfo: ShotInfo
    do { srcInfo = try MediaProbe.probe(URL(fileURLWithPath: input), paths: QueueController().paths) } catch { print("error: \(error.localizedDescription)"); return 1 }
    let srcSize = Size(srcInfo.width, srcInfo.height)
    let catalog = PresetPlanner.catalog(for: srcSize)
    func entry(_ key: String) -> PresetEntry? {
        let k = key == "hone" ? "fast@2160" : key
        let parts = k.split(separator: "@")
        if parts.count == 2, let tier = PresetTier.allCases.first(where: { $0.rawValue.lowercased() == parts[0].lowercased() }), let n = Int(parts[1]) {
            return catalog.first { $0.tier == tier && ($0.target.shortSide == n || (n == 6144 && $0.target.shortSide == 3456)) }
        }
        return catalog.first { $0.preset.name == key }
    }
    guard let chosenEntry = entry(key) else { print("unknown preset \(key)"); return 2 }
    let preset = chosenEntry.preset
    if let why = chosenEntry.disabledReason { print("note: \(why)") }

    var stagesOverride: Preset? = nil
    if let sc = opt("--hone-scale"), let scale = HoneScale(stored: sc) {
        var p = preset; for i in p.stages.indices where p.stages[i].kind == .hone { p.stages[i].hone.scale = scale }
        stagesOverride = p
    }
    // SeedVR2 overrides (verification runs)
    func edit(_ p: Preset?) -> Preset {
        var p = p ?? preset
        for i in p.stages.indices where p.stages[i].kind == .seedvr2 {
            if let r = opt("--precision").flatMap(SeedPrecision.init(rawValue:)) { p.stages[i].seedvr2.precision = r }
            if let n = opt("--seed").flatMap(Int.init) { p.stages[i].seedvr2.seedAuto = false; p.stages[i].seedvr2.seed = n }
            if let x = opt("--softness").flatMap(Double.init) { p.stages[i].seedvr2.softness = x }
            if let m = opt("--model").flatMap(SeedModel.init(rawValue:)) { p.stages[i].seedvr2.model = m }
            if let o = opt("--seedvr2-output") { p.stages[i].seedvr2.output = Int(o.drop(while: { $0 == "x" })).map { .factor($0) } ?? .x4 }
            if let v = opt("--stabilise") { p.stages[i].seedvr2.stabilise = (v == "on" || v == "1" || v == "true") }
            if let x = opt("--stab-strength").flatMap(Double.init) { p.stages[i].seedvr2.stabiliseStrength = x }
            if let r = opt("--stab-radius").flatMap(Int.init) { p.stages[i].seedvr2.stabiliseRadius = min(6, max(1, r)) }
            if let b = opt("--stab-band").flatMap(StabBand.init(rawValue:)) { p.stages[i].seedvr2.stabiliseBand = b }
            if let b = opt("--batch") { p.stages[i].seedvr2.batch = BatchChoice(spec: b) }
        }
        for i in p.stages.indices where p.stages[i].kind == .hone {
            if let v = opt("--hone-stabilise") { p.stages[i].hone.stabilise = (v == "on" || v == "1" || v == "true") }
        }
        if args.contains("--no-hone") { p.stages.removeAll { $0.kind == .hone } }     // SeedVR2-only run
        return p
    }
    stagesOverride = edit(stagesOverride)
    let q = QueueController()
    q.loadFromDisk()
    if isPreview { return await runPreview(q, preset: stagesOverride!, input: input, frame: Int(opt("--frame") ?? "0") ?? 0, runs: Int(opt("--runs") ?? "2") ?? 2) }
    var out = OutputSettings()
    out.size = .lastStage          // built-in presets end at the exact target size
    if args.contains("--rec709") { out.colour = .rec709 }
    if let c = opt("--colour"), let m = ColourMode(rawValue: c) { out.colour = m }
    if let f = opt("--out-folder") { out.folder = f }
    if let t = opt("--file-name") { out.fileTemplate = t }
    if let sz = opt("--out-size") {
        if sz == "last" { out.size = .lastStage }
        else if case .size(let w, let h)? = HoneScale(stored: sz) { out.size = .custom; out.customWidth = w; out.customHeight = h }
    }
    do {
        let created = try q.addShot(url: URL(fileURLWithPath: input), preset: stagesOverride ?? preset, output: out)
        var job = created
        if let n = opt("--frames").flatMap(Int.init) {
            // A normal (non-preview) job over a frame range: stage files plus the final encode.
            q.setRange(created.id, FrameRange(start: Int(opt("--start") ?? "0") ?? 0, count: n))
            job = q.job(created.id)!
        }
        let runID = job.id
        q.onlyJobIDs = [runID]          // never start the user's other ready jobs found in the jobs folder
        q.start()
        // Poll progress to stdout while the queue runs.
        var last = ""
        while q.running {
            if let p = q.progress {
                let line = "step \(p.stepNumber)/\(p.stepCount) \(p.kind?.rawValue ?? "final") \(p.phase) \(p.done)/\(p.total)"
                if line != last { print(line); fflush(stdout); last = line }
            }
            try? await Task.sleep(nanoseconds: 2_000_000_000)
        }
        let j = q.job(runID)!
        print("state=\(j.state.rawValue) error=\(j.error ?? "-")")
        for r in j.records { print("record \(r.stepID.prefix(8)) frames=\(r.frames) \(r.width)x\(r.height) seconds=\(r.seconds) peak_gb=\(r.peakGB) file=\(r.file)") }
        if let o = j.outputPath { print("output=\(o)") }
        print("job=\(runID)")
        return j.state == .done ? 0 : 1
    } catch {
        print("error: \(error.localizedDescription)")
        return 1
    }
}

/// The preview lane's renderer with its warm MLX server, N times in a row: cold then warm timings.
@MainActor
func runPreview(_ q: QueueController, preset: Preset, input: String, frame: Int, runs: Int) async -> Int32 {
    do {
        let info = try MediaProbe.probe(URL(fileURLWithPath: input), paths: q.paths)
        var tab = DocTab.fresh(path: input, info: info)
        tab.pipeline = Presets.instantiate(preset)
        var cfg = MLXServer.Config(executable: q.paths.mlxEngine, logURL: q.paths.previewsDir.appendingPathComponent("mlx-server.log"))
        cfg.environment = ["QVU_FFMPEG": q.paths.ffmpeg, "QVU_FFPROBE": q.paths.ffprobe]
        let server = MLXServer(config: cfg)
        let renderer = PreviewRenderer(paths: q.paths, server: server, installer: q.installer)
        for n in 1...max(1, runs) {
            tab.frame = frame + (n - 1) * 0       // same frame; the seed is Auto, so each run draws new noise
            let t0 = Date()
            let r = try await renderer.render(PreviewRequest(tab: tab, frame: tab.frame))
            print(String(format: "preview %d: wall %.1f s (stages %.1f s) %dx%d server pid %@ starts %d -> %@", n, Date().timeIntervalSince(t0), r.seconds, r.width, r.height,
                         server.processID.map(String.init) ?? "-", server.starts, r.file.path))
            fflush(stdout)
        }
        server.stop()
        return 0
    } catch {
        print("error: \(error.localizedDescription)")
        return 1
    }
}

/// `qvu-cli install`: the same installer as the app's install sheet, progress on stdout.
@MainActor
func runInstall(_ args: [String]) async -> Int32 {
    func opt(_ name: String) -> String? { args.firstIndex(of: name).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } }
    let q = QueueController()
    let rec: (SeedModel) -> InstallRecommendation = { InstallRecommendation.evaluate(model: $0, ramGB: MemoryModel.physicalMemoryGB, memory: q.memoryModels) }
    let target: InstallTarget
    switch args.first {
    case "hone": target = .hone
    case let m? where SeedModel(rawValue: m) != nil:
        let model = SeedModel(rawValue: m)!
        guard let p = opt("--precision").map({ SeedPrecision(rawValue: $0) }) ?? rec(model).recommended else { print("--precision is q8 or q6"); return 2 }
        target = .seedvr2(model, p)
    default:
        print("usage: qvu-cli install <3b|7b|7b_sharp|hone> [--precision q8|q6]"); return 2
    }
    let check = InstallDiskCheck.evaluate(target, models: q.paths.models)
    print("install \(target.title) from \(target.source.repo)@\(target.source.revision.prefix(12)) (\(target.licence.name), \(target.licence.holder))")
    print("disk: \(SystemInfo.formatBytes(check.downloadBytes)) to download, \(SystemInfo.formatBytes(check.resultBytes)) installed, \(SystemInfo.formatBytes(check.freeBytes)) free on \(check.volumeName)")
    let started = Date()
    let printer = ProgressPrinter()
    signal(SIGINT, SIG_IGN)
    let sigint = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
    sigint.setEventHandler { print("\ncancelling…"); q.installer.cancel() }
    sigint.resume()
    do {
        try await q.installer.install(target) { p in printer.show(p) }
        print(String(format: "\ninstalled %@ in %.1f s -> %@", target.title, Date().timeIntervalSince(started), q.paths.modelsDir.path))
        printer.summary()
        return 0
    } catch {
        print("\nerror: \(error.localizedDescription)")
        return 1
    }
}

/// Progress lines of `qvu-cli install` (one per phase change, downloads every 5 %), with the time each phase took.
final class ProgressPrinter: @unchecked Sendable {     // state behind `lock`
    private let lock = NSLock()
    private var lastPhase: InstallPhase?
    private var lastPct = -1
    private var phaseStart = Date()
    private var times: [(InstallPhase, Double)] = []
    func show(_ p: InstallProgress) {
        lock.withLock {
            if p.phase != lastPhase {
                if let l = lastPhase { times.append((l, Date().timeIntervalSince(phaseStart))) }
                phaseStart = Date(); lastPhase = p.phase; lastPct = -1
                print("phase \(p.phase.rawValue)"); fflush(stdout)
            }
            let pct: Int
            switch p.phase {
            case .downloading: pct = p.downloadTotalBytes > 0 ? Int(100 * Double(p.downloadedBytes) / Double(p.downloadTotalBytes)) : 0
            case .converting: pct = p.convertTotal > 0 ? 100 * p.convertDone / p.convertTotal : 0
            case .verifying: pct = Int(100 * p.verifyFraction)
            default: return
            }
            if pct / 5 != lastPct / 5 {
                lastPct = pct
                if p.phase == .downloading {
                    print(String(format: "  %3d %%  %.0f / %.0f MB  %.1f MB/s  %@", pct, Double(p.downloadedBytes) / 1e6, Double(p.downloadTotalBytes) / 1e6, p.bytesPerSecond / 1e6, p.currentFile))
                } else { print("  \(pct) %") }
                fflush(stdout)
            }
        }
    }
    func summary() {
        lock.withLock {
            if let l = lastPhase { times.append((l, Date().timeIntervalSince(phaseStart))) }
            for (ph, t) in times where t >= 0.05 { print(String(format: "  %@: %.1f s", ph.rawValue, t)) }
        }
    }
}

/// `qvu-cli models`: what is installed, what this Mac should install, where the data lives.
@MainActor
func runModels() -> Int32 {
    let q = QueueController()
    let m = q.paths.models
    print("QVU home: \(q.paths.home.path)")
    print("renders:  \(q.outputFolderURL.path) (default output folder)")
    print(String(format: "RAM: %.0f GB", MemoryModel.physicalMemoryGB))
    for model in SeedModel.allCases {
        let r = InstallRecommendation.evaluate(model: model, ramGB: MemoryModel.physicalMemoryGB, memory: q.memoryModels)
        let opts = r.options.map { o in
            String(format: "%@%@ (DiT phase %.1f GB, 480p x2 job %.1f GB, %.2f GB disk)%@", o.precision.label, m.ditInstalled(model, o.precision) ? " [installed]" : "",
                   o.ditPeakGB, o.jobPeakGB, Double(o.diskBytes) / 1e9, o.recommended ? " recommended" : "")
        }.joined(separator: "; ")
        print("SeedVR2 \(model.label): \(opts)")
    }
    print("SeedVR2 VAE: \(m.vaeInstalled ? "installed" : "not installed")")
    print("Hone: \(m.honeInstalled ? "installed" : "not installed (installs with the first Hone step)")")
    print(String(format: "models on disk: %.2f GB", Double(m.totalBytes) / 1e9))
    return 0
}

let code = await MainActor.run { Task { @MainActor in await runCLI() } }
exit(await code.value)
