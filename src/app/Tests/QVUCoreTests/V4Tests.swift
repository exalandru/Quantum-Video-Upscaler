import XCTest
import os
@testable import QVUCore

private func tmp() -> URL { FileManager.default.temporaryDirectory.appendingPathComponent("qvu-v4-\(UUID().uuidString)") }

final class RuntimeSelectionTests: XCTestCase {
    func testQ8IsTheDefaultPrecisionAndOnlyQ8AndQ6Exist() throws {
        XCTAssertEqual(SeedVR2Params().precision, .q8)
        XCTAssertEqual(SeedPrecision.allCases, [.q8, .q6])
        XCTAssertEqual(SeedPrecision.q6.bits, 6); XCTAssertEqual(SeedPrecision(bits: 8), .q8); XCTAssertNil(SeedPrecision(bits: 16))
        var d = SeedVR2Params(); d.precision = .q6
        XCTAssertEqual(try JSONDecoder().decode(SeedVR2Params.self, from: JSONEncoder().encode(d)), d)
        XCTAssertThrowsError(try JSONDecoder().decode(SeedPrecision.self, from: Data(#""int8""#.utf8)))      // no compatibility with the old names
        XCTAssertThrowsError(try JSONDecoder().decode(SeedPrecision.self, from: Data(#""bf16""#.utf8)))
    }

    func testInstalledModelRunsInTheRequestedPrecision() throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let models = InstalledModels(root: root)
        try makeWeights(models: models, model: .b7sharp, precisions: [.q8, .q6])
        XCTAssertEqual(models.precisions(for: .b7sharp), [.q8, .q6])
        var p = SeedVR2Params(model: .b7sharp)
        var e = try RuntimeSelection.resolve(p, models: models)
        XCTAssertEqual(e, EffectiveRuntime(precision: .q8, note: nil)); XCTAssertEqual(e.family, "mlx-q8")
        p.precision = .q6
        e = try RuntimeSelection.resolve(p, models: models)
        XCTAssertEqual(e.family, "mlx-q6"); XCTAssertNil(e.note)
    }

    func testMissingWeightsOrEngineRefuseAndPointToTheInstallSheet() throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let models = InstalledModels(root: root)
        try makeWeights(models: models, model: .b7sharp, precisions: [.q8])
        for m in [SeedModel.b3, .b7] {
            XCTAssertThrowsError(try RuntimeSelection.resolve(SeedVR2Params(model: m), models: models), m.label) {
                XCTAssertEqual($0 as? RuntimeSelection.Unavailable, .notInstalled(model: m.label))
                XCTAssertTrue($0.localizedDescription.contains("SeedVR2 \(m.label) is not installed"), $0.localizedDescription)
                XCTAssertTrue($0.localizedDescription.contains("Models…"), $0.localizedDescription)
                XCTAssertFalse($0.localizedDescription.contains("tools/"), $0.localizedDescription)
            }
        }
        // q6 requested but only q8 installed: q8 and a note
        var p = SeedVR2Params(model: .b7sharp); p.precision = .q6
        let e = try RuntimeSelection.resolve(p, models: models)
        XCTAssertEqual(e.precision, .q8); XCTAssertEqual(e.note, "q6 is not installed: using q8")
        XCTAssertThrowsError(try RuntimeSelection.resolve(SeedVR2Params(model: .b7sharp), models: models, engineAvailable: false)) {
            XCTAssertEqual($0 as? RuntimeSelection.Unavailable, .noEngine)
        }
        // a DiT without its manifest, or without the shared VAE, does not count as installed
        let half = tmp(); defer { try? FileManager.default.removeItem(at: half) }
        let hm = InstalledModels(root: half)
        try makeWeights(models: hm, model: .b7, precisions: [.q8])
        try FileManager.default.removeItem(at: hm.ditFolder(.b7, .q8).appendingPathComponent("qvu-model.json"))
        XCTAssertEqual(hm.precisions(for: .b7), [])
        try makeWeights(models: hm, model: .b3, precisions: [.q6])
        try FileManager.default.removeItem(at: hm.vaeFolder)
        XCTAssertEqual(hm.precisions(for: .b3), [])
    }

    func testEngineParamsNameTheWeightFiles() {
        var paths = Paths.testing(home: tmp())
        let st = Stage.seedvr2(.init(model: .b7sharp, output: .x4))
        let p = QueueController.seedParams(st, seed: 7, batchOverride: nil, effective: EffectiveRuntime(precision: .q6, note: nil), paths: paths)
        XCTAssertEqual(p["precision"] as? String, "q6"); XCTAssertNil(p["runtime"]); XCTAssertNil(p["mlx_dir"])
        XCTAssertEqual(p["dit"] as? String, paths.home.appendingPathComponent("models/seedvr2-7b-sharp/q6/dit.safetensors").path)
        XCTAssertEqual(p["vae"] as? String, paths.home.appendingPathComponent("models/seedvr2-vae/vae.safetensors").path)
        XCTAssertEqual(p["text_pos"] as? String, paths.textPos.path)
        XCTAssertTrue(FileManager.default.fileExists(atPath: paths.textPos.path), "the text embedding is bundled: \(paths.textPos.path)")
        XCTAssertEqual(p["seed"] as? Int, 7); XCTAssertEqual(p["batch"] as? String, "auto")
        let one = QueueController.seedParams(st, seed: 7, batchOverride: 1, effective: EffectiveRuntime(precision: .q8, note: nil), paths: paths)
        XCTAssertEqual(one["batch"] as? String, "1")
        XCTAssertEqual(QueueController.honeParams(.hone(), paths: paths)["weights"] as? String, paths.home.appendingPathComponent("models/hone").path)
    }

    func testStatusBarListsInstalledModelsAndPointsToTheSheet() throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        var paths = Paths.testing(home: root)
        let none = SystemInfo.modelStatus(paths: paths)
        XCTAssertEqual(none.count, 1); XCTAssertFalse(none[0].present); XCTAssertTrue(none[0].detail?.contains("Models…") == true)
        try makeWeights(models: paths.models, model: .b7sharp, precisions: [.q8, .q6])
        try makeWeights(models: paths.models, model: .b3, precisions: [.q6])
        let s = SystemInfo.modelStatus(paths: paths)[0]
        XCTAssertTrue(s.present); XCTAssertEqual(s.detail, "3B q6, 7B sharp q8+q6")
        XCTAssertGreaterThan(s.bytes, 0)
    }
}

final class MemoryFamilyTests: XCTestCase {
    func testEachPrecisionHasItsOwnCurve() {
        let set = MemoryModelSet.seeded
        XCTAssertEqual(MemoryModelSet.families, ["mlx-q8", "mlx-q6"])
        // seeded points are reproduced
        for f in MemoryModelSet.families {
            XCTAssertFalse(MemoryModel.seedPoints(family: f).isEmpty, f)
            for p in MemoryModel.seedPoints(family: f) {
                XCTAssertEqual(set.model(f).estimate(outputPixels: p.outputPixels, batch: p.batch), p.peakGB, accuracy: 3.0, f)
            }
        }
        // q6 is never estimated noticeably above q8 at the measured sizes (the measured footprints are equal there; the q8 fit is up to 1.1 GB under its own point at 4K batch 5)
        for (px, b) in [(1708 * 960, 21), (3416 * 1920, 21), (3416 * 1920, 5)] {
            XCTAssertLessThanOrEqual(set.model("mlx-q6").estimate(outputPixels: px, batch: b), set.model("mlx-q8").estimate(outputPixels: px, batch: b) + 1.5)
        }
    }

    func testAMeasuredRunOnlyMovesItsOwnFamily() {
        let set = MemoryModelSet.seeded
        let b8 = set.model("mlx-q8").estimate(outputPixels: 2560 * 1440, batch: 33)
        let after = set.adding(MemoryPoint(outputPixels: 2560 * 1440, batch: 33, peakGB: b8 + 10, family: "mlx-q8"))
        XCTAssertGreaterThan(after.model("mlx-q8").estimate(outputPixels: 2560 * 1440, batch: 33), b8 + 1)
        XCTAssertEqual(after.model("mlx-q6"), set.model("mlx-q6"))
    }

    func testCalibrationFileKeepsFamilies() throws {
        let url = tmp().appendingPathComponent("calibration.json"); defer { try? FileManager.default.removeItem(at: url.deletingLastPathComponent()) }
        let set = MemoryModelSet.seeded.adding(MemoryPoint(outputPixels: 1920 * 1080, batch: 33, peakGB: 40, family: "mlx-q8"))
            .adding(MemoryPoint(outputPixels: 1920 * 1080, batch: 33, peakGB: 70, family: "mlx-int8"))   // no curve for it: ignored
        XCTAssertEqual(set, MemoryModelSet.seeded.adding(MemoryPoint(outputPixels: 1920 * 1080, batch: 33, peakGB: 40, family: "mlx-q8")))
        try Calibration.save(set, to: url)
        let back = Calibration.load(from: url)
        for f in MemoryModelSet.families {
            XCTAssertEqual(back.model(f).estimate(outputPixels: 1920 * 1080, batch: 33), set.model(f).estimate(outputPixels: 1920 * 1080, batch: 33), accuracy: 1e-6, f)
        }
    }

    func testFewPointsStillGiveAnEstimate() {
        let m = MemoryModel(points: [MemoryPoint(outputPixels: 2_000_000, batch: 21, peakGB: 20, family: "mlx-q8")], family: "mlx-q8")
        XCTAssertEqual(m.estimate(outputPixels: 4_000_000, batch: 21), 40, accuracy: 0.01)
    }
}

final class WeightVerifierTests: XCTestCase {
    func testVerifiesOncePerNewFileAndCaches() throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let models = InstalledModels(root: root)
        try makeWeights(models: models, model: .b7sharp, precisions: [.q8])
        let dir = models.ditFolder(.b7sharp, .q8)
        let cache = root.appendingPathComponent("verified.json")
        let v = WeightVerifier(cacheFile: cache)
        try v.verify(folder: dir, files: ["dit.safetensors"])
        try v.verifyAll(folder: models.vaeFolder)
        XCTAssertEqual(v.hashedFiles, 2)
        try v.verify(folder: dir, files: ["dit.safetensors"])
        XCTAssertEqual(v.hashedFiles, 2, "second verify is served from the cache")
        let v2 = WeightVerifier(cacheFile: cache)                     // a new process: the cache file is read
        try v2.verifyAll(folder: dir)
        XCTAssertEqual(v2.hashedFiles, 0)
    }

    func testRefusesAChangedFileWithAClearMessage() throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let models = InstalledModels(root: root)
        try makeWeights(models: models, model: .b7sharp, precisions: [.q6])
        let dir = models.ditFolder(.b7sharp, .q6)
        let v = WeightVerifier(cacheFile: root.appendingPathComponent("verified.json"))
        try v.verifyAll(folder: dir)
        // same size, different content, newer mtime: the cache entry no longer applies and the hash differs
        let target = dir.appendingPathComponent("dit.safetensors")
        var bytes = try Data(contentsOf: target); bytes[10] ^= 0xFF
        Thread.sleep(forTimeInterval: 0.05)
        try bytes.write(to: target)
        XCTAssertThrowsError(try v.verifyAll(folder: dir)) { e in
            let m = (e as? WeightIntegrityError)?.message ?? ""
            XCTAssertTrue(m.contains("dit.safetensors"), m); XCTAssertTrue(m.contains("does not match qvu-model.json"), m)
            XCTAssertTrue(m.contains("will not run"), m); XCTAssertTrue(m.contains("Models…"), m)
        }
        // and keeps refusing (the bad result is not cached)
        XCTAssertThrowsError(try v.verifyAll(folder: dir))
    }

    func testRefusesWrongSizeMissingFileAndMissingManifest() throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let models = InstalledModels(root: root)
        try makeWeights(models: models, model: .b7sharp, precisions: [.q8])
        let v = WeightVerifier(cacheFile: root.appendingPathComponent("verified.json"))
        try Data("short".utf8).write(to: models.vae)
        XCTAssertThrowsError(try v.verifyAll(folder: models.vaeFolder)) { XCTAssertTrue(($0 as? WeightIntegrityError)?.message.contains("incomplete or damaged") == true) }
        XCTAssertThrowsError(try v.verify(folder: models.vaeFolder, files: ["dit_bf16.safetensors"])) { XCTAssertTrue(($0 as? WeightIntegrityError)?.message.contains("not listed") == true) }
        try FileManager.default.removeItem(at: models.vaeFolder.appendingPathComponent("qvu-model.json"))
        XCTAssertThrowsError(try v.verifyAll(folder: models.vaeFolder)) { XCTAssertTrue(($0 as? WeightIntegrityError)?.message.contains("qvu-model.json is missing") == true, "\($0)") }
    }
}

@MainActor
final class HeadlessQueueTests: XCTestCase {
    func testCLIStyleRunOnlyPicksItsOwnJob() throws {
        var paths = Paths.testing(home: tmp()); defer { try? FileManager.default.removeItem(at: paths.home) }
        let q = QueueController(paths: paths)
        try? makeHone(models: paths.models)          // offline: Hone counts as installed
        let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 145, duration: 6, codec: "prores")
        let theirs = q.enqueue(Job(shotPath: "/v/user.mov", info: info, pipeline: [.hone()]))
        let mine = q.enqueue(Job(shotPath: "/v/mine.mov", info: info, pipeline: [.hone()]))
        XCTAssertEqual(q.nextJob()?.id, theirs.id)
        q.onlyJobIDs = [mine.id]
        XCTAssertEqual(q.nextJob()?.id, mine.id)
        q.onlyJobIDs = []
        XCTAssertNil(q.nextJob())
    }
}

final class ProgressParserV4Tests: XCTestCase {
    func testEngineEventsParse() {
        XCTAssertEqual(ProgressParser.parse(#"{"done":12,"event":"progress","phase":"vae_decode","total":145}"#), .progress(phase: "vae_decode", done: 12, total: 145, file: nil))
        XCTAssertEqual(ProgressParser.parse(#"{"event":"memory","peak_gb":31.2}"#), .memory(peakGB: 31.2))
        let d = ProgressParser.parse(#"{"batch":33,"decode_s":290.1,"event":"done","frames":145,"height":2160,"overlap":4,"peak_gb":38.4,"runtime":"mlx","seconds":1500.2,"width":3842}"#)
        XCTAssertEqual(d, .done(frames: 145, width: 3842, height: 2160, seconds: 1500.2, peakGB: 38.4, estimates: nil))
        XCTAssertNil(ProgressParser.parse(#"{"event":"ready","pid":12}"#))
    }
}

// MARK: - the warm preview server

/// A fake `qvu-engine --serve` speaking the real protocol (POSIX sh). A "hang" job is a background `sleep` with its output
/// detached (a killed engine never leaves a process holding the stdout pipe open), so a cancel is observable: the reader
/// kills it (SIGKILL: the test runner may hand down an ignored SIGTERM) and answers "cancelled".
private func makeFakeEngine(in dir: URL) throws -> URL {
    let script = #"""
    #!/bin/sh
    emit() { printf '%s\n' "$1"; }
    emit "{\"event\":\"ready\",\"pid\":$$}"
    n=0; hang=""; hangid=""
    while IFS= read -r line; do
      id=$(printf '%s' "$line" | sed -n 's/.*"id" *: *"\([^"]*\)".*/\1/p')
      job=$(printf '%s' "$line" | sed -n 's/.*"job" *: *"\([^"]*\)".*/\1/p')
      case "$line" in
        *'"quit"'*) [ -n "$hang" ] && kill -9 "$hang" 2>/dev/null; exit 0 ;;
        *'"cancel"'*)
          if [ -n "$hang" ] && kill -9 "$hang" 2>/dev/null; then wait "$hang" 2>/dev/null; emit "{\"event\":\"cancelled\",\"id\":\"$hangid\"}"; fi
          hang="" ;;
        *'"run"'*)
          n=$((n + 1))
          case "$job" in
            *hang*) sleep 8 >/dev/null 2>&1 & hang=$!; hangid=$id ;;      # never finishes on its own: cancelled or killed
            *)
              emit "{\"event\":\"progress\",\"phase\":\"dit\",\"done\":1,\"total\":2,\"id\":\"$id\"}"
              emit "{\"event\":\"done\",\"frames\":1,\"width\":8,\"height\":8,\"seconds\":0.1,\"peak_gb\":1.5,\"runs\":$n,\"id\":\"$id\"}" ;;
          esac ;;
      esac
    done
    [ -n "$hang" ] && kill -9 "$hang" 2>/dev/null
    exit 0      # stdin closed: the app is gone
    """#
    let url = dir.appendingPathComponent("fake-engine.sh")
    try script.write(to: url, atomically: true, encoding: .utf8)
    try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
    return url
}

private func alive(_ pid: Int32) -> Bool { kill(pid, 0) == 0 }
private func waitUntil(_ timeout: Double = 5, _ cond: () -> Bool) -> Bool {
    let end = Date().addingTimeInterval(timeout)
    while Date() < end { if cond() { return true }; Thread.sleep(forTimeInterval: 0.02) }
    return cond()
}

final class MLXServerTests: XCTestCase {
    var dir: URL!
    var engine: URL!
    override func setUpWithError() throws {
        dir = tmp(); try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        engine = try makeFakeEngine(in: dir)
    }
    override func tearDown() { try? FileManager.default.removeItem(at: dir) }

    func server(idle: Double = 300, interval: Double = 0.1) -> MLXServer {
        var c = MLXServer.Config(executable: engine, logURL: dir.appendingPathComponent("server.log"))
        c.idleSeconds = idle; c.checkInterval = interval
        return MLXServer(config: c)
    }
    func job(_ name: String = "job") -> URL { dir.appendingPathComponent("\(name).json") }

    func testSpawnsOnFirstRequestAndReusesTheProcess() async throws {
        let s = server()
        XCTAssertFalse(s.isRunning)
        let events = OSAllocatedUnfairLock(initialState: [EngineEvent]())
        let r1 = try await s.run(jobJSON: job()) { e in events.withLock { $0.append(e) } }
        XCTAssertEqual(r1.exitCode, 0)
        guard case .done(let frames, _, _, _, let peak, _)? = r1.done else { return XCTFail("no done event") }
        XCTAssertEqual(frames, 1); XCTAssertEqual(peak, 1.5)
        XCTAssertTrue(events.withLock { $0 }.contains(.progress(phase: "dit", done: 1, total: 2, file: nil)))
        let pid = try XCTUnwrap(s.processID)
        let r2 = try await s.run(jobJSON: job("second")) { _ in }
        XCTAssertEqual(r2.exitCode, 0)
        XCTAssertEqual(s.processID, pid, "the second preview reuses the warm process")
        XCTAssertEqual(s.starts, 1)
        s.stop()
        XCTAssertFalse(s.isRunning)
        XCTAssertTrue(waitUntil { !alive(pid) }, "stop() leaves no process behind")
    }

    func testCancelIsCooperativeAndTheProcessStaysWarm() async throws {
        let s = server()
        let hangJob = job("hang")      // resolved here: the task must not capture the test case
        let task = Task { try await s.run(jobJSON: hangJob) { _ in } }
        XCTAssertTrue(waitUntil { s.isBusy })
        try await Task.sleep(for: .seconds(0.2))
        let pid = try XCTUnwrap(s.processID)
        s.cancel()
        let r = try await task.value
        XCTAssertTrue(r.cancelled)
        XCTAssertEqual(s.processID, pid)
        let r2 = try await s.run(jobJSON: job()) { _ in }
        XCTAssertEqual(r2.exitCode, 0); XCTAssertEqual(s.starts, 1)
        s.stop()
    }

    func testStopsAfterIdleTimeButNotWhileBusy() async throws {
        let s = server(idle: 0.4, interval: 0.1)
        let reason = OSAllocatedUnfairLock<MLXServer.StopReason?>(initialState: nil)
        s.onStop = { r in reason.withLock { $0 = r } }
        _ = try await s.run(jobJSON: job()) { _ in }
        let pid = try XCTUnwrap(s.processID)
        XCTAssertTrue(waitUntil(3) { !s.isRunning }, "idle for longer than the limit")
        XCTAssertEqual(reason.withLock { $0 }, .idle)
        XCTAssertTrue(waitUntil { !alive(pid) })
        // a request longer than the idle limit is never cut off
        let hangJob = job("hang")
        let long = Task { try await s.run(jobJSON: hangJob) { _ in } }
        XCTAssertTrue(waitUntil { s.isBusy })
        try await Task.sleep(for: .seconds(0.9))
        XCTAssertTrue(s.isRunning, "busy: not stopped by the idle timer")
        s.cancel(); _ = try await long.value
        s.stop()
    }

    func testIdlePolicyWithAFakeClock() async throws {
        let s = server(idle: 300, interval: 3600)               // the timer never fires; checkIdle is driven by hand
        nonisolated(unsafe) var now = Date()
        s.clock = { now }
        _ = try await s.run(jobJSON: job()) { _ in }
        now = now.addingTimeInterval(299); s.checkIdle(); XCTAssertTrue(s.isRunning)
        now = now.addingTimeInterval(2); s.checkIdle(); XCTAssertFalse(s.isRunning, "5 min idle")
    }

    func testRestartsAfterTheProcessDiesAndReportsTheFailure() async throws {
        let s = server()
        _ = try await s.run(jobJSON: job()) { _ in }
        let pid = try XCTUnwrap(s.processID)
        kill(pid, SIGKILL)
        XCTAssertTrue(waitUntil { !s.isRunning })
        let r = try await s.run(jobJSON: job()) { _ in }
        XCTAssertEqual(r.exitCode, 0)
        XCTAssertEqual(s.starts, 2); XCTAssertNotEqual(s.processID, pid)
        // killed mid-request: the request fails with a message instead of hanging
        let hangJob = job("hang")
        let hang = Task { try await s.run(jobJSON: hangJob) { _ in } }
        XCTAssertTrue(waitUntil { s.isBusy })
        try await Task.sleep(for: .seconds(0.1))
        kill(try XCTUnwrap(s.processID), SIGKILL)
        let failed = try await hang.value
        XCTAssertNotEqual(failed.exitCode, 0); XCTAssertNotNil(failed.lastError)
        s.stop()
    }

    func testEngineExitsWhenItsParentSideOfStdinCloses() throws {
        // what happens if the app dies without calling stop(): the kernel closes the pipe, the engine must leave
        let p = Process(); p.executableURL = engine
        let stdin = Pipe(); p.standardInput = stdin; p.standardOutput = Pipe()
        try p.run()
        XCTAssertTrue(p.isRunning)
        try stdin.fileHandleForWriting.close()
        XCTAssertTrue(waitUntil { !p.isRunning }, "no orphan after stdin EOF")
    }

    @MainActor
    func testStartingTheQueueStopsTheWarmServer() async throws {
        var paths = Paths.testing(home: dir.appendingPathComponent("root"))
        let s = server()
        _ = try await s.run(jobJSON: job()) { _ in }
        XCTAssertTrue(s.isRunning)
        let q = QueueController(paths: paths)
        try? makeHone(models: paths.models)          // offline: Hone counts as installed
        q.willUseGPU = { s.stop() }
        q.start()
        XCTAssertFalse(s.isRunning, "the queue needs the GPU: the preview engine is stopped first")
        await q.waitUntilIdle()
    }
}
