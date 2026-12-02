import XCTest
@testable import QVUCore

final class ProgressParserTests: XCTestCase {
    // Captured from a real engine run (stdout JSON lines) plus the noise a library might add.
    let captured = """
    {"event":"progress","phase":"analyze","done":0,"total":1}
    some stray library line
    {"event":"estimates","auto":{"noise":-0.66,"details":0.097,"sharpen":0.19},"raw":{"sigma":0.0042},"values":{"noise":-0.66}}
    {"event":"progress","phase":"download","done":4,"total":4,"file":"realesr-general-x4v3.pth"}
    {"event":"progress","phase":"enhance","done":2,"total":21}
    {"event":"done","frames":21,"width":3840,"height":2160,"seconds":5.6,"peak_gb":1.1,"estimates":{"noise":-0.66,"details":0.097,"sharpen":0.19}}
    {"event":"error","message":"RuntimeError: boom"}
    """

    func testParsesEveryEventKindAndIgnoresNoise() {
        let evs = captured.split(separator: "\n").map(String.init).map(ProgressParser.parse)
        XCTAssertEqual(evs.compactMap { $0 }.count, 6)
        XCTAssertNil(evs[1])
        XCTAssertEqual(evs[0], .progress(phase: "analyze", done: 0, total: 1, file: nil))
        XCTAssertEqual(evs[3], .progress(phase: "download", done: 4, total: 4, file: "realesr-general-x4v3.pth"))
        guard case .done(let f, let w, let h, let s, let p, let est)? = evs[5] else { return XCTFail("no done") }
        XCTAssertEqual([f, w, h], [21, 3840, 2160]); XCTAssertEqual(s, 5.6, accuracy: 1e-9); XCTAssertEqual(p, 1.1, accuracy: 1e-9)
        XCTAssertEqual(est?["sharpen"] ?? 0, 0.19, accuracy: 1e-9)
        XCTAssertEqual(evs[6], .error(message: "RuntimeError: boom"))
        XCTAssertEqual(ProgressParser.parse(#"{"event":"unknown"}"#), nil)
        XCTAssertNil(ProgressParser.parse(#"{"event":"progress","phase":"dit"}"#))
    }

    func testStageFractionIsMonotonicAndEndsAtOne() {
        var last = -1.0
        for (ph, tot) in [("decode", 1), ("vae_encode", 1), ("dit", 1), ("vae_decode", 3), ("encode", 21), ("stabilise", 21), ("stab_encode", 1)] {
            let f0 = ProgressParser.stageFraction(kind: .seedvr2, phase: ph, done: 0, total: tot)
            let f1 = ProgressParser.stageFraction(kind: .seedvr2, phase: ph, done: tot, total: tot)
            XCTAssertGreaterThanOrEqual(f0, last); XCTAssertGreaterThanOrEqual(f1, f0); last = f1
        }
        XCTAssertEqual(last, 1.0, accuracy: 1e-9)
        XCTAssertEqual(ProgressParser.stageFraction(kind: .hone, phase: "encode", done: 1, total: 1), 1.0, accuracy: 1e-9)
    }
}

final class JobStoreTests: XCTestCase {
    func tmp() -> URL { let u = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-test-\(UUID().uuidString)"); try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true); return u }
    let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 145, duration: 6.04, colorSpace: "smpte170m", codec: "prores", hasAudio: true)

    func testRoundTripPreservesEverything() throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let store = JobStore(root: root)
        var job = Job(shotPath: "/x/face closeup 480p.mov", info: info, pipeline: Presets.instantiate(TP.detail480))
        job.pipeline[0].seedvr2.output = .x3; job.pipeline[0].seedvr2.softness = 0.3
        job.records = [StepRecord(stepID: job.pipeline[0].id.uuidString, file: "/x/stage-1.mov", frames: 145, width: 3842, height: 2160, seconds: 1219, peakGB: 79, estimates: ["noise": 0.1])]
        job.previewRange = PreviewRange(start: 56, count: 1); job.previewOf = "parent"; job.range = FrameRange(start: 10, count: 50)
        try store.save(job)
        let back = try store.load(job.id)
        XCTAssertEqual(back, job)
        XCTAssertEqual(back.pipeline[0].seedvr2.output, .x3)
        XCTAssertEqual(back.range, FrameRange(start: 10, count: 50))
    }

    func testAtomicWriteLeavesNoTempFileAndReplacesContent() throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let store = JobStore(root: root)
        var job = Job(shotPath: "/x/a.mov", info: info, pipeline: [])
        try store.save(job)
        job.name = "renamed"; try store.save(job)
        let files = try FileManager.default.contentsOfDirectory(atPath: store.dir(job.id).path)
        XCTAssertEqual(files, ["job.json"])
        XCTAssertEqual(try store.load(job.id).name, "renamed")
    }

    func testRunningJobComesBackReadyAfterRestart() throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let store = JobStore(root: root)
        var job = Job(shotPath: "/x/a.mov", info: info, pipeline: []); job.state = .running
        try store.save(job)
        XCTAssertEqual(JobStore(root: root).loadAll().first?.state, .ready)
    }
}

final class ResumeTests: XCTestCase {
    let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 145, duration: 6)
    func job() -> Job { Job(shotPath: "/x/a.mov", info: info, pipeline: Presets.instantiate(TP.detail480)) }
    func rec(_ id: String, _ file: String) -> StepRecord { StepRecord(stepID: id, file: file, frames: 145, width: 1, height: 1, seconds: 1, peakGB: 0) }

    func testStepsAreStagesThenFinal_previewsEndInTheStill() {
        var j = job()
        XCTAssertEqual(Steps.steps(for: j).count, 3)
        XCTAssertEqual(Steps.steps(for: j).last, .final)
        j.previewRange = PreviewRange(start: 0, count: 1); j.previewOf = "p"
        XCTAssertEqual(Steps.steps(for: j).count, 3)       // a preview also ends in the (PNG) final step
        j.pipeline[1].enabled = false
        XCTAssertEqual(Steps.steps(for: j).count, 2)
    }

    func testResumeAtFirstUnfinishedStep() {
        var j = job()
        XCTAssertEqual(Steps.resumeIndex(for: j, fileExists: { _ in true }), 0)
        j.records = [rec(j.pipeline[0].id.uuidString, "/a/stage-1.mov")]
        XCTAssertEqual(Steps.resumeIndex(for: j, fileExists: { _ in true }), 1)
        j.records.append(rec(j.pipeline[1].id.uuidString, "/a/stage-2.mov"))
        XCTAssertEqual(Steps.resumeIndex(for: j, fileExists: { _ in true }), 2)
        j.records.append(rec("final", "/a/final.mov"))
        XCTAssertEqual(Steps.resumeIndex(for: j, fileExists: { _ in true }), 3)
    }

    func testMissingFileInvalidatesThatStepAndEverythingAfter() {
        var j = job()
        j.records = [rec(j.pipeline[0].id.uuidString, "/a/stage-1.mov"), rec(j.pipeline[1].id.uuidString, "/a/stage-2.mov")]
        XCTAssertEqual(Steps.resumeIndex(for: j, fileExists: { $0 != "/a/stage-1.mov" }), 0)
        XCTAssertEqual(Steps.validRecords(for: j, fileExists: { $0 != "/a/stage-2.mov" }).count, 1)
    }

    func testBypassedStageIsNotAStep() {
        var j = job(); j.pipeline[0].enabled = false
        XCTAssertEqual(Steps.steps(for: j).count, 2)
    }
}

enum TP {
    static let detail480 = PresetPlanner.catalog(for: Size(854, 480)).first { $0.tier == .detail && $0.target.shortSide == 2160 }!.preset
    static let fast480 = PresetPlanner.catalog(for: Size(854, 480)).first { $0.tier == .fast && $0.target.shortSide == 2160 }!.preset
}

final class ResolutionTests: XCTestCase {
    func testSeedance480PresetChain() {
        let stages = TP.detail480.stages
        let chain = Resolution.chain(source: Size(854, 480), stages: stages)
        XCTAssertEqual(chain[0].size, Size(3416, 1920))       // x4 of 480 = 1920 short side (Starlight's 3416x1920)
        XCTAssertEqual(chain[1].size, Size(3840, 2160))
        XCTAssertFalse(chain.contains { $0.downscales })
    }

    func testNumzRoundingMatchesMeasuredSizes() {
        XCTAssertEqual(Resolution.seedvr2Output(Size(854, 480), shortOut: 2160), Size(3842, 2160))
        XCTAssertEqual(Resolution.seedvr2Output(Size(854, 480), shortOut: 1080), Size(1920, 1080))
        XCTAssertEqual(Resolution.seedvr2Output(Size(1080, 1920), shortOut: 2160), Size(2160, 3840))
    }

    func testDownscaleWarning() {
        let stages = [Stage.seedvr2(.init(output: .x4)), Stage.hone(.init(scale: .x1)), Stage.seedvr2(.init(output: .x1))]
        let chain = Resolution.chain(source: Size(854, 480), stages: stages)
        XCTAssertEqual(chain.map(\.downscales), [false, false, false])      // x1 keeps the size
        let down = Resolution.chain(source: Size(854, 480), stages: [.seedvr2(.init(output: .x4)), .hone(.init(scale: .size(1920, 1080)))])
        XCTAssertEqual(down.map(\.downscales), [false, true])
        XCTAssertEqual(down[1].size, Size(1920, 1080))
    }

    func testBypassedStageKeepsSizeAndNeverWarns() {
        var s = Stage.seedvr2(.init(output: .x2)); s.enabled = false
        let chain = Resolution.chain(source: Size(3840, 2160), stages: [s])
        XCTAssertEqual(chain[0].size, Size(3840, 2160)); XCTAssertFalse(chain[0].downscales); XCTAssertTrue(chain[0].bypassed)
    }

    func testHoneScalesAndFit() {
        XCTAssertEqual(Resolution.output(of: .hone(.init(scale: .x2)), input: Size(1920, 1080)), Size(3840, 2160))
        XCTAssertEqual(Resolution.output(of: .hone(.init(scale: .uhd)), input: Size(1920, 1080)), Size(3840, 2160))
        XCTAssertEqual(Resolution.fit(Size(3843, 2160)), Resolution.uhd)
        XCTAssertEqual(Resolution.fit(Size(1080, 1920)), Size(1214, 2160))
    }

    func testFinalSizeModes() {
        var o = OutputSettings()
        let stages = TP.detail480.stages
        XCTAssertEqual(Resolution.finalSize(source: Size(854, 480), stages: stages, output: o), Resolution.uhd)
        o.size = .lastStage
        XCTAssertEqual(Resolution.finalSize(source: Size(854, 480), stages: [stages[0]], output: o, lastStageSize: Size(3843, 2160)), Size(3842, 2160))
        o.size = .custom; o.customWidth = 2560; o.customHeight = 1440
        XCTAssertEqual(Resolution.finalSize(source: Size(854, 480), stages: stages, output: o), Size(2560, 1440))
    }
}

final class EstimateTests: XCTestCase {
    func testBatchRule() {
        XCTAssertEqual(BatchRule.batch(frames: 145, shortOut: 1080).batch, 145)
        XCTAssertEqual(BatchRule.batch(frames: 145, shortOut: 1080).overlap, 0)
        XCTAssertEqual(BatchRule.batch(frames: 97, shortOut: 1080).batch, 97)
        XCTAssertEqual(BatchRule.batch(frames: 146, shortOut: 1080).batch, 33)
        XCTAssertEqual(BatchRule.batch(frames: 146, shortOut: 1080).overlap, 4)
        XCTAssertEqual(BatchRule.batch(frames: 33, shortOut: 2160).batch, 33)
        XCTAssertEqual(BatchRule.batch(frames: 21, shortOut: 1440).overlap, 4)
    }

    func testSeedVR2EstimateMatchesMeasuredPoints() {
        let st = Stage.seedvr2(.init(output: .x1))
        let e = Estimate.stage(st, input: Size(1920, 1080), frames: 145)
        XCTAssertFalse(e.measured)
        XCTAssertEqual(e.seconds / 145, 8.9, accuracy: 0.5)       // measured 8.9 s/frame at 1920x1080
        let e4k = Estimate.stage(Stage.seedvr2(.init(output: .x2)), input: Size(1921, 1080), frames: 33)
        XCTAssertEqual(e4k.seconds / 33, 36.9, accuracy: 2.0)     // measured 36.9 s/frame at 3842x2160
    }

    func testHistoryRefinesEstimate() {
        var h = TimingHistory()
        let st = Stage.seedvr2(.init(output: .x1))
        h.record(kind: .seedvr2, seconds: 100, frames: 10, pixels: 1920 * 1080)   // 10 s/frame on this machine
        let e = Estimate.stage(st, input: Size(1920, 1080), frames: 20, history: h)
        XCTAssertTrue(e.measured)
        XCTAssertEqual(e.seconds, 200, accuracy: 1)
    }

    func testFormat() {
        XCTAssertEqual(Estimate.format(45), "45 s"); XCTAssertEqual(Estimate.format(34 * 60), "34 min")
        XCTAssertEqual(Estimate.format(2 * 3600 + 20 * 60), "2 h 20")
    }

    func testJobEstimateIncludesFinal() {
        let src = Size(854, 480)
        let with = Estimate.job(source: src, stages: TP.detail480.stages, output: .init(), frames: 145, preview: false)
        let without = Estimate.job(source: src, stages: TP.detail480.stages, output: .init(), frames: 145, preview: true)
        XCTAssertGreaterThan(with.seconds, without.seconds)
    }
}

final class PresetTests: XCTestCase {
    let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 145, duration: 6)

    func testBuiltInPresetsAreOutputResolutionTiers() {
        let p = Presets.builtIn(for: Size(854, 480))
        XCTAssertEqual(p.count, 20)
        XCTAssertFalse(p.contains { $0.name.lowercased().contains("seedance") })
        XCTAssertEqual(p.map(\.name).prefix(4), ["720p HD · Fast", "720p HD · Balanced", "720p HD · Detail", "720p HD · Detail Stable"])
        let b = p.first { $0.name == "2160p 4K UHD · Balanced" }!, d = p.first { $0.name == "2160p 4K UHD · Detail" }!, f = p.first { $0.name == "2160p 4K UHD · Fast" }!
        XCTAssertEqual(b.stages[0].seedvr2, SeedVR2Params(model: .b3, output: .x4, precision: .q8))
        XCTAssertEqual(d.stages[0].seedvr2, SeedVR2Params(model: .b7sharp, output: .x4, precision: .q8))
        XCTAssertEqual(f.stages.count, 1); XCTAssertEqual(f.stages[0].kind, .hone)
        for x in [b, d] { XCTAssertEqual(x.stages[1].hone.mode, .auto); XCTAssertEqual(x.stages[1].hone.scale, .size(3840, 2160)); XCTAssertEqual(x.stages.count, 2) }
        XCTAssertTrue(p.allSatisfy(\.builtIn))
        for x in p { for s in x.stages where s.kind == .seedvr2 { XCTAssertTrue(s.seedvr2.seedAuto) } }
    }

    func testApplyOnlyChangesReadyJobsAndGivesFreshStageIDs() {
        var a = Job(shotPath: "/a.mov", info: info, pipeline: []); var b = Job(shotPath: "/b.mov", info: info, pipeline: []); b.state = .running
        var jobs = [a, b]
        let preset = TP.fast480
        let changed = Presets.apply(stages: preset.stages, to: &jobs, ids: [a.id, b.id])
        XCTAssertEqual(changed, [a.id])
        XCTAssertEqual(jobs[0].pipeline.count, 1); XCTAssertEqual(jobs[1].pipeline.count, 0)
        XCTAssertNotEqual(jobs[0].pipeline[0].id, preset.stages[0].id)
        a = jobs[0]; XCTAssertEqual(Presets.matching(a.pipeline, in: Presets.builtIn(for: Size(854, 480)))?.name, "2160p 4K UHD · Fast")
    }

    func testDefaultPresetBySourceSize() {
        XCTAssertEqual(Presets.defaultPreset(for: info).name, "2160p 4K UHD · Detail")
        XCTAssertEqual(Presets.defaultPreset(for: ShotInfo(width: 1920, height: 1080, fps: "24/1", frames: 97, duration: 4)).name, "2160p 4K UHD · Detail")
        XCTAssertEqual(Presets.defaultPreset(for: ShotInfo(width: 3840, height: 2160, fps: "24/1", frames: 97, duration: 4)).name, "2160p 4K UHD · Detail")
        XCTAssertEqual(Presets.defaultPreset(for: ShotInfo(width: 5120, height: 2880, fps: "24/1", frames: 97, duration: 4)).name, "6K · Detail")
    }

    func testUserPresetSaveLoad() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-presets-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let p = Preset(name: "My soft/pass", stages: [.hone(.init(mode: .manual, noise: -0.3, sharpen: 0.2, grain: 0.03))])
        try Presets.saveUser(p, to: dir)
        let loaded = Presets.loadUser(from: dir)
        XCTAssertEqual(loaded.count, 1); XCTAssertEqual(loaded[0].stages, p.stages); XCTAssertEqual(loaded[0].name, "My soft/pass")
    }
}

final class FlatTests: XCTestCase {
    func testConstantsMatchMeasuredTopazSqueeze() {
        XCTAssertEqual(FlatTransform.yScale, 0.8563, accuracy: 1e-4)
        XCTAssertEqual(FlatTransform.cScale, 0.8759, accuracy: 1e-4)
        let f = FlatTransform.forward(y: 940, cb: 512, cr: 960)
        XCTAssertEqual(f.0, 0.8563 * 940 + 64, accuracy: 0.1); XCTAssertEqual(f.2, 0.8759 * 448 + 512, accuracy: 0.1)
    }

    func testRoundTripWithinOneCodeValue() {
        var worst = 0.0
        for y in stride(from: 64.0, through: 940, by: 7) { for cb in stride(from: 64.0, through: 960, by: 31) { for cr in stride(from: 64.0, through: 960, by: 37) {
            let f = FlatTransform.forward(y: y, cb: cb, cr: cr)
            let q = (f.0.rounded(), f.1.rounded(), f.2.rounded())        // 10-bit quantisation of the flat file
            let b = FlatTransform.inverse(y: q.0, cb: q.1, cr: q.2)
            worst = max(worst, abs(b.0 - y), abs(b.1 - cb), abs(b.2 - cr))
            let exact = FlatTransform.inverse(y: f.0, cb: f.1, cr: f.2)
            XCTAssertEqual(exact.0, y, accuracy: 1e-9)
        } } }
        XCTAssertLessThanOrEqual(worst, 1.0 + 1e-9)
    }

    func testCubeIsWellFormedAndInvertsFlat() {
        let text = FlatTransform.cubeText(size: 33)
        let lines = text.split(separator: "\n").filter { !$0.hasPrefix("#") }
        XCTAssertTrue(lines.contains("LUT_3D_SIZE 33"))
        let data = lines.filter { $0.split(separator: " ").count == 3 && Double($0.split(separator: " ")[0]) != nil }
        XCTAssertEqual(data.count, 33 * 33 * 33)
        // lattice point (r=16/32, g=16/32, b=16/32) is mid grey: index = r + 33 g + 33^2 b
        let mid = 16 + 33 * 16 + 33 * 33 * 16
        let v = data[mid].split(separator: " ").map { Double($0)! }
        let expected = FlatTransform.unflatRGB(r: 0.5, g: 0.5, b: 0.5)
        XCTAssertEqual(v[0], expected.0, accuracy: 1e-6)
        // flat -> LUT (exact function) -> original, for in-gamut colours
        for c in [(0.2, 0.5, 0.8), (0.9, 0.1, 0.3), (0.5, 0.5, 0.5), (0.05, 0.9, 0.4)] {
            let k = FlatTransform.rgbToCodes(r: c.0, g: c.1, b: c.2)
            let f = FlatTransform.forward(y: k.0, cb: k.1, cr: k.2)
            let rgb = FlatTransform.codesToRGB(y: f.0, cb: f.1, cr: f.2)
            let o = FlatTransform.unflatRGB(r: rgb.0, g: rgb.1, b: rgb.2)
            XCTAssertEqual(o.0, c.0, accuracy: 1e-9); XCTAssertEqual(o.1, c.1, accuracy: 1e-9); XCTAssertEqual(o.2, c.2, accuracy: 1e-9)
        }
    }
}

final class FrameCountTests: XCTestCase {
    func testMatchPassesMismatchThrows() throws {
        try FrameCountAssertion.check(expected: 145, actual: 145, file: "a.mov")
        XCTAssertThrowsError(try FrameCountAssertion.check(expected: 145, actual: 142, file: "a.mov")) {
            XCTAssertEqual($0 as? FrameCountMismatch, FrameCountMismatch(expected: 145, actual: 142, file: "a.mov"))
            XCTAssertTrue($0.localizedDescription.contains("expected 145, found 142"))
        }
    }
}

@MainActor
final class QueueTests: XCTestCase {
    func testFailedEngineFailsJobAndQueueContinues() async throws {
        // An engine that fails at once: the first job fails, the second job still gets its turn.
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-q-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        var paths = Paths.testing(home: root)
        paths.mlxEngine = URL(fileURLWithPath: "/usr/bin/false")
        let q = QueueController(paths: paths)
        try? makeHone(models: paths.models)          // offline: Hone counts as installed
        q.freeMemoryGB = { 999 }
        let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 21, duration: 1)
        for n in 1...2 {
            let j = Job(shotPath: "/nonexistent\(n).mov", info: info, pipeline: [.hone()], order: n)
            try q.store.save(j)
        }
        q.loadFromDisk()
        q.start()
        await q.waitUntilIdle()
        XCTAssertEqual(q.jobs.map(\.state), [.failed, .failed])
        XCTAssertFalse(q.running)
        XCTAssertNotNil(q.jobs[1].error)
    }

    func testMoveJobReorders() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-q-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        var paths = Paths.testing(home: root)
        let q = QueueController(paths: paths)
        try? makeHone(models: paths.models)          // offline: Hone counts as installed
        let info = ShotInfo(width: 10, height: 10, fps: "24/1", frames: 5, duration: 1)
        var ids: [String] = []
        for n in 1...3 { let j = Job(id: "j\(n)", shotPath: "/\(n).mov", info: info, pipeline: [], order: n); try q.store.save(j); ids.append(j.id) }
        q.loadFromDisk()
        q.moveJob("j3", before: "j1")
        XCTAssertEqual(q.visibleJobs.map(\.id), ["j3", "j1", "j2"])
        XCTAssertEqual(JobStore(root: q.store.root).loadAll().map(\.id), ["j3", "j1", "j2"])   // order persisted
    }

    func testPausedQueueStopsAfterCurrentAndMemoryGateWaits() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-q-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        var paths = Paths.testing(home: root)
        try installFakeSeedVR2(into: &paths)
        let q = QueueController(paths: paths)
        try? makeHone(models: paths.models)          // offline: Hone counts as installed
        q.freeMemoryGB = { 10 }                       // below the gate (estimated peak + 8 GB): a SeedVR2 step must wait, not start
        let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 21, duration: 1)
        try q.store.save(Job(id: "m1", shotPath: "/x.mov", info: info, pipeline: [.seedvr2()], order: 1))
        q.loadFromDisk()
        q.start()
        try await Task.sleep(nanoseconds: 700_000_000)
        XCTAssertEqual(q.progress?.waitingForMemory, true)
        XCTAssertEqual(q.job("m1")?.state, .running)
        q.cancelCurrent()
        await q.waitUntilIdle()
        XCTAssertEqual(q.job("m1")?.error, "Cancelled")
        XCTAssertEqual(q.job("m1")?.state, .cancelled)
    }
}


// MARK: - v2

@MainActor
final class RangeTests: XCTestCase {
    let total = 145
    func testClampAndHandlesCannotCross() {
        XCTAssertEqual(RangeEdit.clamp(FrameRange(start: -5, count: 9999), total: total), FrameRange(start: 0, count: 145))
        XCTAssertEqual(RangeEdit.clamp(FrameRange(start: 500, count: 3), total: total), FrameRange(start: 144, count: 1))
        let r = FrameRange(start: 40, count: 21)                                   // frames 40...60
        XCTAssertEqual(RangeEdit.setStart(r, to: 100, total: total), FrameRange(start: 60, count: 1))   // In stops at Out
        XCTAssertEqual(RangeEdit.setEnd(r, to: 10, total: total), FrameRange(start: 40, count: 1))      // Out stops at In
        XCTAssertEqual(RangeEdit.setEnd(r, to: 9999, total: total), FrameRange(start: 40, count: 105))  // clamps to the shot
        XCTAssertEqual(RangeEdit.setStart(r, to: -3, total: total), FrameRange(start: 0, count: 61))
        XCTAssertEqual(r.end, 60)
    }
    func testFullShotIsNilAndDefault() {
        XCTAssertNil(RangeEdit.normalized(RangeEdit.full(total: total), total: total))
        XCTAssertEqual(RangeEdit.normalized(FrameRange(start: 0, count: 144), total: total), FrameRange(start: 0, count: 144))
        let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: total, duration: 6)
        let j = Job(shotPath: "/a.mov", info: info, pipeline: [])
        XCTAssertTrue(j.isFullShot); XCTAssertEqual(j.frameCount, 145); XCTAssertEqual(j.audioRange, FrameRange(start: 0, count: 145))
    }
    func testPersistenceAndSpecThroughQueue() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-r-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        var paths = Paths.testing(home: root)
        let q = QueueController(paths: paths)
        try? makeHone(models: paths.models)          // offline: Hone counts as installed
        let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: total, duration: 6, hasAudio: true)
        try q.store.save(Job(id: "r1", shotPath: "/x.mov", info: info, pipeline: [.hone()], order: 1))
        q.loadFromDisk()
        q.setRange("r1", FrameRange(start: 40, count: 21))
        XCTAssertEqual(JobStore(root: root.appendingPathComponent("jobs")).loadAll().first?.range, FrameRange(start: 40, count: 21))   // job.json
        var j = q.job("r1")!
        XCTAssertEqual(j.frameCount, 21); XCTAssertEqual(j.sourceRange, FrameRange(start: 40, count: 21))
        XCTAssertEqual(j.audioRange, FrameRange(start: 40, count: 21))          // audio window = the processed frames
        q.setRange("r1", FrameRange(start: 0, count: 145))                       // the whole shot = Full shot again
        j = q.job("r1")!; XCTAssertNil(j.range); XCTAssertTrue(j.isFullShot)
        q.setRange("r1", FrameRange(start: 500, count: 9))                       // clamps to the shot
        XCTAssertEqual(q.job("r1")?.range, FrameRange(start: 144, count: 1))
    }
}

final class StripTests: XCTestCase {
    func testThumbnailCountFollowsWidth() {
        let a = 16.0 / 9
        XCTAssertEqual(StripPlan.thumbnailCount(width: 1000, height: 56, aspect: a), 11)     // 99.6 pt per frame, rounded up so the cells cover the width
        XCTAssertEqual(StripPlan.thumbnailCount(width: 2000, height: 56, aspect: a), 21)
        XCTAssertGreaterThan(StripPlan.thumbnailCount(width: 2400, height: 56, aspect: a), StripPlan.thumbnailCount(width: 1200, height: 56, aspect: a))
        XCTAssertEqual(StripPlan.thumbnailCount(width: 0, height: 56, aspect: a), 1)
        // the cells always cover the whole width: count * natural width >= width
        for w in stride(from: 300.0, through: 3000.0, by: 137.0) {
            XCTAssertGreaterThanOrEqual(Double(StripPlan.thumbnailCount(width: w, height: 56, aspect: a)) * 56 * a, w)
        }
    }
    func testDistinctEvenFramesAndSeamlessEdges() {
        let idx = StripPlan.frameIndices(count: 12, frames: 145)
        XCTAssertEqual(Set(idx).count, 12); XCTAssertEqual(idx, idx.sorted()); XCTAssertEqual(idx.first, 6); XCTAssertEqual(idx.last, 138)
        XCTAssertEqual(StripPlan.frameIndices(count: 30, frames: 20).max(), 19)
        let e = StripPlan.cellEdges(count: 7, width: 1000.4)
        XCTAssertEqual(e.first, 0); XCTAssertEqual(e.last, 1000); XCTAssertTrue(zip(e, e.dropFirst()).allSatisfy { $0 < $1 })
        XCTAssertEqual(StripPlan.frame(forX: 0, width: 1000, total: 145), 0); XCTAssertEqual(StripPlan.frame(forX: 1000, width: 1000, total: 145), 144)
    }
}

final class StandardSizeTests: XCTestCase {
    func testSD480IsSixteenNine() {
        let sizes = StandardSizes.sizes(for: Size(854, 480))                      // 1.7792 vs 1.7778
        XCTAssertEqual(sizes, [Size(1280, 720), Size(1920, 1080), Size(2560, 1440), Size(3840, 2160), Size(5120, 2880), Size(6144, 3456), Size(6720, 3780), Size(7680, 4320)])
        XCTAssertEqual(sizes.compactMap { StandardSizes.name(of: $0) }, ["720p", "1080p", "1440p", "4K", "5K", "6K", "7K", "8K"])
        XCTAssertEqual(StandardSizes.sizes(for: Size(480, 854)).first, Size(720, 1280))
    }
    func testNonStandardAspectOffersNoSizes() {
        XCTAssertTrue(StandardSizes.sizes(for: Size(1000, 700)).isEmpty)
        XCTAssertNil(StandardSizes.aspect(of: Size(1000, 700)))
    }
    func testOtherAspects() {
        XCTAssertEqual(StandardSizes.sizes(for: Size(1440, 1080)), [Size(960, 720), Size(1440, 1080), Size(1920, 1440), Size(2880, 2160), Size(3840, 2880), Size(4608, 3456), Size(5040, 3780), Size(5760, 4320)])
        XCTAssertEqual(StandardSizes.name(of: Size(2880, 2160)), "4K")
        XCTAssertEqual(StandardSizes.sizes(for: Size(1080, 1440)).last, Size(4320, 5760))
        XCTAssertEqual(StandardSizes.sizes(for: Size(1000, 1000)).map(\.h), StandardSizes.heights)
        XCTAssertEqual(StandardSizes.sizes(for: Size(1998, 1080))[1], Size(1998, 1080))
        XCTAssertEqual(StandardSizes.sizes(for: Size(2560, 1080))[1], Size(2560, 1080))        // 64:27
        XCTAssertEqual(StandardSizes.outputSizes(for: Size(1000, 700)).map(\.h), StandardSizes.heights)       // non-standard aspect: same heights at its own aspect
        XCTAssertEqual(StandardSizes.outputSizes(for: Size(1000, 700))[0], Size(1028, 720))
        XCTAssertEqual(StandardSizes.aspect(of: Size(2390, 1000))?.name, "2.39:1")
        XCTAssertTrue(StandardSizes.sizes(for: Size(2560, 1080)).allSatisfy { $0.w % 2 == 0 && $0.h % 2 == 0 })
    }
    func testHoneTargetsAndChain() {
        XCTAssertEqual(Resolution.honeTarget(input: Size(854, 480), scale: .size(1920, 1080)), Size(1920, 1080))    // exact, 1-2 px cropped by the engine
        XCTAssertEqual(Resolution.honeTarget(input: Size(1000, 700), scale: .uhd), Size(3086, 2160))                // non-standard: fitted, not stretched
        XCTAssertEqual(Resolution.honeTarget(input: Size(1000, 700), scale: .x4), Size(4000, 2800))
        XCTAssertEqual(Resolution.honeTarget(input: Size(1920, 1080), scale: .custom(2560, 1440)), Size(2560, 1440))
        // the downscale warning follows the sizes
        let st = [Stage.seedvr2(.init(output: .x4)), Stage.hone(.init(scale: .size(1920, 1080)))]
        XCTAssertEqual(Resolution.chain(source: Size(854, 480), stages: st).map(\.downscales), [false, true])
    }
    func testScaleCodable() throws {
        for v in [HoneScale.x1, .x2, .x4, .size(2560, 1440), .custom(1000, 500)] {
            let d = try JSONEncoder().encode([v]); XCTAssertEqual(try JSONDecoder().decode([HoneScale].self, from: d), [v])
        }
        XCTAssertThrowsError(try JSONDecoder().decode([HoneScale].self, from: Data("[\"fit4k\"]".utf8)))   // v1 value, no data left
        XCTAssertEqual(HoneScale.size(1280, 720).spec, "1280x720")
    }
    func testPresetsAdaptToTheShotAspect() {
        let stages = [Stage.hone(.init(scale: .uhd))]
        XCTAssertEqual(Presets.adapt(stages, to: Size(854, 480))[0].hone.scale, .size(3840, 2160))
        XCTAssertEqual(Presets.adapt(stages, to: Size(1440, 1080))[0].hone.scale, .size(2880, 2160))
        XCTAssertEqual(Presets.adapt(stages, to: Size(1000, 700))[0].hone.scale, .uhd)
        XCTAssertEqual(Presets.matching(PresetPlanner.stages(tier: .fast, target: PresetTarget.all[2], source: Size(1440, 1080)), in: Presets.builtIn(for: Size(1440, 1080)), source: Size(1440, 1080))?.name, "2160p 4K UHD · Fast")
    }
}

@MainActor
final class SeedTests: XCTestCase {
    func testAutoIsDefaultAndOldJobsDecodeAsAuto() throws {
        XCTAssertTrue(SeedVR2Params().seedAuto)
        let old = Data(#"{"model":"7b_sharp","output":"x4","softness":0,"colour":"lab","seed":42}"#.utf8)   // a v1 job.json
        let p = try JSONDecoder().decode(SeedVR2Params.self, from: old)
        XCTAssertTrue(p.seedAuto); XCTAssertEqual(p.batch, .auto)
    }
    func testAutoSeedUsedIsStoredAndReusable() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-s-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        var paths = Paths.testing(home: root)
        let q = QueueController(paths: paths)
        try? makeHone(models: paths.models)          // offline: Hone counts as installed
        let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 21, duration: 1)
        var j = Job(id: "s1", shotPath: "/x.mov", info: info, pipeline: [.seedvr2()], order: 1)
        j.state = .done
        j.records = [StepRecord(stepID: j.pipeline[0].id.uuidString, file: "/x", frames: 21, width: 1, height: 1, seconds: 1, peakGB: 1, seed: 31337)]
        try q.store.save(j); q.loadFromDisk()
        XCTAssertEqual(q.usedSeeds(of: "s1"), [0: 31337])
        // 'Load these settings' of a finished job can pin the seed it used
        var tab = DocTab.fresh(path: "/x.mov", info: info)
        tab.load(settingsOf: q.job("s1")!, fixedSeeds: q.usedSeeds(of: "s1"))
        XCTAssertFalse(tab.pipeline[0].seedvr2.seedAuto); XCTAssertEqual(tab.pipeline[0].seedvr2.seed, 31337)
        // engine params: Auto -> the resolved seed; fixed -> its own
        XCTAssertEqual(Stage.seedvr2().engineParams(seed: 99)["seed"] as? Int, 99)
    }
}

final class BatchAndMemoryTests: XCTestCase {
    func testBatchOptions() {
        XCTAssertEqual(BatchRule.customOptions(frames: 21), [5, 9, 13, 17, 21])
        XCTAssertEqual(BatchRule.customOptions(frames: 22), [5, 9, 13, 17, 21])
        XCTAssertEqual(BatchRule.customOptions(frames: 3), [])
        XCTAssertEqual(BatchRule.wholeShotBatch(frames: 145), 145)
        XCTAssertEqual(BatchRule.wholeShotBatch(frames: 146), 149)
        XCTAssertEqual(BatchRule.wholeShotBatch(frames: 1), 1)
        XCTAssertTrue(BatchRule.resolve(.auto, frames: 145, shortOut: 1080) == (145, 0))
        XCTAssertTrue(BatchRule.resolve(.auto, frames: 146, shortOut: 1080) == (33, 4))
        XCTAssertTrue(BatchRule.resolve(.whole, frames: 146, shortOut: 2160) == (149, 0))
        XCTAssertTrue(BatchRule.resolve(.custom(13), frames: 145, shortOut: 1080) == (13, 4))     // overlap 4 when batches < frames
        XCTAssertTrue(BatchRule.resolve(.custom(145), frames: 145, shortOut: 1080) == (145, 0))   // 0 otherwise
        XCTAssertTrue(BatchRule.resolve(.custom(33), frames: 1, shortOut: 2160) == (1, 0))        // a single frame is batch 1
        XCTAssertEqual(BatchChoice(spec: "17"), .custom(17)); XCTAssertEqual(BatchChoice.whole.spec, "whole")
    }

    func testEstimateReproducesTheSeededPoints() {
        let m = MemoryModel.seededQ8
        for p in MemoryModel.seedPoints(family: "mlx-q8") {
            XCTAssertEqual(m.estimate(outputPixels: p.outputPixels, batch: p.batch), p.peakGB, accuracy: 3.0, "\(p)")
        }
        XCTAssertGreaterThan(m.estimate(outputPixels: 3416 * 1920, batch: 33), m.estimate(outputPixels: 3416 * 1920, batch: 5))
        XCTAssertGreaterThan(m.estimate(outputPixels: 3416 * 1920, batch: 21), m.estimate(outputPixels: 1708 * 960, batch: 21))
        // the stage-level helper: 854x480 x4 (3416x1920), 21 frames, Auto -> whole shot 21
        let e = Estimate.seedvr2PeakGB(.seedvr2(.init(output: .x4)), input: Size(854, 480), frames: 21)
        XCTAssertEqual(e, 25, accuracy: 3.0)
        XCTAssertEqual(MemoryModel.warnThresholdGB(ramGB: 96), 85, accuracy: 0.001)
    }

    func testCalibrationFileRefinesTheModel() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-cal-\(UUID().uuidString)/calibration.json")
        defer { try? FileManager.default.removeItem(at: url.deletingLastPathComponent()) }
        XCTAssertEqual(Calibration.load(from: url), MemoryModelSet.seeded)                // no file: seeded
        let before = MemoryModel.seededQ8.estimate(outputPixels: 2560 * 1440, batch: 33)
        let refined = MemoryModelSet.seeded.adding(MemoryPoint(outputPixels: 2560 * 1440, batch: 33, peakGB: before + 8, family: "mlx-q8"))
        try Calibration.save(refined, to: url)
        let back = Calibration.load(from: url).model("mlx-q8")
        XCTAssertEqual(back.points.count, MemoryModel.seedPoints(family: "mlx-q8").count + 1)
        XCTAssertGreaterThan(back.estimate(outputPixels: 2560 * 1440, batch: 33), before + 1)
        // same pixels+batch replaces the older point instead of piling up
        XCTAssertEqual(refined.adding(MemoryPoint(outputPixels: 2560 * 1440, batch: 33, peakGB: before, family: "mlx-q8")).model("mlx-q8").points.count, back.points.count)
    }

    @MainActor func testMemoryGateFollowsTheEstimate() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-g-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        var paths = Paths.testing(home: root)
        try installFakeSeedVR2(into: &paths)
        let q = QueueController(paths: paths)
        try? makeHone(models: paths.models)          // offline: Hone counts as installed
        q.physicalMemoryGB = 96
        q.freeMemoryGB = { 30 }                          // a 3842x2160 batch 33 MLX int8 run needs ~35 + 8 GB: free 30 is not enough
        let info = ShotInfo(width: 1921, height: 1080, fps: "24/1", frames: 145, duration: 6)
        try q.store.save(Job(id: "g1", shotPath: "/x.mov", info: info, pipeline: [.seedvr2(.init(output: .x2))], order: 1))
        q.loadFromDisk(); q.start()
        try await Task.sleep(nanoseconds: 700_000_000)
        let need = q.progress?.neededMemoryGB ?? 0
        XCTAssertEqual(q.progress?.waitingForMemory, true)
        XCTAssertGreaterThan(need, 30); XCTAssertLessThanOrEqual(need, 96 * 0.9 + 0.001)       // estimate + 8, capped
        q.cancelCurrent(); await q.waitUntilIdle()
    }
}

final class FailureLabelTests: XCTestCase {
    func testSignalWithoutEvidenceDoesNotClaimOOM() {
        let m = FailureLabel.describe(exitCode: 137, signal: 9, lastError: nil, logTail: "", peakGB: 48, ramGB: 96, jetsamEntry: false)
        XCTAssertEqual(m, "Engine stopped by signal KILL (not sent by QVU) (peak memory seen 48.0 GB)")
        XCTAssertFalse(m.contains("out of memory"))
    }
    func testOOMOnlyWithPeakNearRAMOrJetsamEntry() {
        let near = FailureLabel.describe(exitCode: 137, signal: 9, lastError: nil, logTail: "", peakGB: 87, ramGB: 96, jetsamEntry: false)
        XCTAssertTrue(near.hasPrefix("Engine stopped by signal KILL (not sent by QVU) - possibly out of memory"))
        let edge = FailureLabel.describe(exitCode: 137, signal: 9, lastError: nil, logTail: "", peakGB: 86, ramGB: 96, jetsamEntry: false)
        XCTAssertTrue(edge.contains("possibly out of memory"))
        let jet = FailureLabel.describe(exitCode: 137, signal: 9, lastError: nil, logTail: "", peakGB: 0, ramGB: 96, jetsamEntry: true)
        XCTAssertEqual(jet, "Engine stopped by signal KILL (not sent by QVU) - possibly out of memory")
    }
    func testPlainExitAndEngineErrors() {
        XCTAssertEqual(FailureLabel.describe(exitCode: 1, signal: nil, lastError: "ValueError: x", logTail: "t", peakGB: 0, ramGB: 96, jetsamEntry: false), "ValueError: x")
        XCTAssertEqual(FailureLabel.describe(exitCode: 3, signal: nil, lastError: nil, logTail: "tail", peakGB: 0, ramGB: 96, jetsamEntry: false), "Engine exited with code 3\ntail")
        XCTAssertEqual(FailureLabel.signalName(11), "SEGV"); XCTAssertEqual(FailureLabel.signalName(42), "42")
    }
}

/// An engine that the app does not stop dies by a signal; a user cancel is recorded as Cancelled. Real processes, fake engine.
@MainActor
final class CancelVsKilledTests: XCTestCase {
    func fakeEngine(_ dir: URL, body: String) throws -> URL {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let u = dir.appendingPathComponent("fake-engine.sh")
        try ("#!/bin/sh\n" + body + "\n").write(to: u, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: u.path)
        return u
    }
    func queue(_ root: URL, script: String) throws -> QueueController {
        var paths = Paths.testing(home: root); paths.mlxEngine = try fakeEngine(root, body: script)
        let q = QueueController(paths: paths)
        try? makeHone(models: paths.models)          // offline: Hone counts as installed
        q.freeMemoryGB = { 999 }; q.jetsamLookup = { _, _ in false }
        let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 21, duration: 1)
        try q.store.save(Job(id: "k1", shotPath: "/x.mov", info: info, pipeline: [.hone()], order: 1))
        q.loadFromDisk()
        return q
    }
    func testSignalNotSentByTheAppIsLabelledHonestly() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-k-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let q = try queue(root, script: #"echo '{"event":"memory","peak_gb":12.5}'; kill -9 $$"#)
        q.start(); await q.waitUntilIdle()
        let j = q.job("k1")!
        XCTAssertEqual(j.state, .failed)
        XCTAssertEqual(j.error, "Engine stopped by signal KILL (not sent by QVU) (peak memory seen 12.5 GB)")
    }
    func testUserCancelIsCancelledNotFailed() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-k-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let q = try queue(root, script: "sleep 30")
        q.start()
        try await Task.sleep(nanoseconds: 800_000_000)
        q.cancelCurrent(); await q.waitUntilIdle()
        let j = q.job("k1")!
        XCTAssertEqual(j.state, .cancelled); XCTAssertEqual(j.error, "Cancelled")
        q.retry("k1"); XCTAssertEqual(q.job("k1")?.state, .ready)                        // cancelled jobs can be retried
    }
}

final class PreviewJobTests: XCTestCase {
    func testSingleFramePreviewConstruction() {
        let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 145, duration: 6, hasAudio: true)
        var parent = Job(id: "parent", shotPath: "/a/shot.mov", info: info, pipeline: Presets.instantiate(TP.detail480), order: 3)
        parent.range = FrameRange(start: 40, count: 21)
        parent.output.colour = .rec709
        let p = PreviewJob.make(parent: parent, frame: 57, order: -1000)
        XCTAssertEqual(p.previewOf, "parent"); XCTAssertEqual(p.previewRange, FrameRange(start: 57, count: 1))
        XCTAssertEqual(p.frameCount, 1); XCTAssertEqual(p.sourceRange, FrameRange(start: 57, count: 1))
        XCTAssertEqual(p.pipeline.map(\.kind), parent.pipeline.map(\.kind))                    // same stages, fresh identities
        XCTAssertTrue(zip(p.pipeline, parent.pipeline).allSatisfy { $0.id != $1.id && $0.seedvr2 == $1.seedvr2 && $0.hone == $1.hone })
        XCTAssertEqual(p.output, parent.output)                                                  // Output size + colour mode apply
        XCTAssertEqual(p.order, -1000); XCTAssertTrue(p.isPreview)
        let steps = Steps.steps(for: p)
        XCTAssertEqual(steps.count, 3); XCTAssertEqual(steps.last, .final)                       // two stages, then the still
        XCTAssertEqual(PreviewJob.outputURL(jobDir: URL(fileURLWithPath: "/jobs/\(p.id)")).path, "/jobs/\(p.id)/preview.png")
        XCTAssertEqual(PreviewJob.make(parent: parent, frame: 9999, order: 0).previewRange?.start, 144)    // clamps to the shot
        XCTAssertNil(p.range)
    }

    func testSeedVR2PreviewIsBatchOne() {
        let st = Stage.seedvr2()
        XCTAssertEqual(st.engineParams(seed: 5, batchOverride: 1)["batch"] as? String, "1")
        XCTAssertEqual(st.engineParams(seed: 5)["batch"] as? String, "auto")
        XCTAssertTrue(BatchRule.resolve(.custom(1), frames: 1, shortOut: 2160) == (1, 0))
    }
}
