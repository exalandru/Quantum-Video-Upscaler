import XCTest
@testable import QVUCore

private let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 145, duration: 6.04, colorSpace: "smpte170m", codec: "prores", hasAudio: true)
private func tmpRoot() -> URL { FileManager.default.temporaryDirectory.appendingPathComponent("qvu-v3-\(UUID().uuidString)") }

@MainActor
final class TabsAndJobsTests: XCTestCase {
    func makeTabs(file: URL? = nil) -> TabsModel {
        let t = TabsModel(file: file, probe: { _ in info })
        return t
    }

    func testSnapshotIsIndependentOfLaterTabEdits() {
        let tabs = makeTabs()
        let tab = tabs.add(DocTab.fresh(path: "/v/a.mov", info: info))
        tabs.update(tab.id) { $0.range = FrameRange(start: 10, count: 20); $0.output.colour = .log }
        let job = tabs.tab(tab.id)!.snapshot()
        let frozen = job
        tabs.update(tab.id) { t in
            t.pipeline[0].seedvr2.model = .b3; t.pipeline.append(.hone(.init(scale: .x2)))
            t.range = nil; t.output.colour = .rec709; t.output.size = .lastStage
        }
        XCTAssertEqual(job, frozen)                                                         // a value copy, nothing shared
        XCTAssertEqual(job.range, FrameRange(start: 10, count: 20)); XCTAssertEqual(job.output.colour, .log)
        XCTAssertEqual(job.pipeline.count, 2); XCTAssertEqual(job.pipeline[0].seedvr2.model, .b7sharp)
        XCTAssertNotEqual(job.pipeline.map(\.id), tabs.tab(tab.id)!.pipeline.prefix(2).map(\.id))   // fresh stage identities
    }

    func testSnapshotInTheQueueSurvivesTabEditsAndSeveralJobsShareAFile() throws {
        var paths = Paths.testing(home: tmpRoot())
        defer { try? FileManager.default.removeItem(at: paths.home) }
        let q = QueueController(paths: paths)
        try? makeHone(models: paths.models)          // offline: Hone counts as installed
        let tabs = makeTabs()
        let tab = tabs.add(DocTab.fresh(path: "/v/a.mov", info: info))
        tabs.update(tab.id) { $0.pipeline = [.seedvr2(.init(model: .b7sharp, output: .x4))] }
        let j1 = q.enqueue(tabs.tab(tab.id)!.snapshot())
        tabs.update(tab.id) { $0.pipeline = [.hone(.init(scale: .uhd))] }
        let j2 = q.enqueue(tabs.tab(tab.id)!.snapshot())
        tabs.update(tab.id) { $0.pipeline = [] ; $0.output.colour = .log }
        XCTAssertEqual(q.visibleJobs.map(\.id), [j1.id, j2.id])
        XCTAssertEqual(q.visibleJobs.filter { $0.shotPath == "/v/a.mov" }.count, 2)           // two jobs, one file
        XCTAssertEqual(q.job(j1.id)?.pipeline.map(\.kind), [.seedvr2])
        XCTAssertEqual(q.job(j2.id)?.pipeline.map(\.kind), [.hone])
        XCTAssertEqual(q.job(j2.id)?.output.colour, .flat)
        XCTAssertEqual(ChainSummary.text(q.job(j1.id)!.pipeline), "SeedVR2 7B sharp ×4 only")
        // persisted as separate job folders
        XCTAssertEqual(JobStore(root: paths.jobsDir).loadAll().count, 2)
        // closing the tab never touches the jobs
        tabs.close(tab.id)
        XCTAssertEqual(q.visibleJobs.count, 2); XCTAssertNil(tabs.active)
    }

    func testLoadSettingsIntoTabReplacesSettingsAndOpensTheTabWhenClosed() {
        let tabs = makeTabs()
        let a = tabs.add(DocTab.fresh(path: "/v/a.mov", info: info))
        _ = tabs.add(DocTab.fresh(path: "/v/b.mov", info: info))
        XCTAssertEqual(tabs.active?.shotPath, "/v/b.mov")
        var job = tabs.tab(a.id)!.snapshot()
        job.pipeline = [.hone(.init(scale: .x2))]; job.range = FrameRange(start: 40, count: 21); job.output.colour = .log
        let loaded = tabs.loadSettings(of: job)
        XCTAssertEqual(loaded.id, a.id); XCTAssertEqual(tabs.activeID, a.id)                   // existing tab, now active
        XCTAssertEqual(tabs.tab(a.id)?.pipeline.map(\.kind), [.hone]); XCTAssertEqual(tabs.tab(a.id)?.pipeline[0].hone.scale, .x2)
        XCTAssertEqual(tabs.tab(a.id)?.range, FrameRange(start: 40, count: 21)); XCTAssertEqual(tabs.tab(a.id)?.output.colour, .log)
        XCTAssertNotEqual(tabs.tab(a.id)?.pipeline[0].id, job.pipeline[0].id)                  // the tab's stages are its own
        XCTAssertEqual(tabs.tabs.count, 2)
        // a job of a file whose tab was closed reopens a tab with those settings
        tabs.close(a.id)
        XCTAssertEqual(tabs.tabs.count, 1)
        let reopened = tabs.loadSettings(of: job)
        XCTAssertEqual(tabs.tabs.count, 2); XCTAssertEqual(tabs.activeID, reopened.id); XCTAssertEqual(reopened.range, job.range)
    }

    func testTabsPersistenceRoundTrip() throws {
        let file = tmpRoot().appendingPathComponent("tabs.json")
        defer { try? FileManager.default.removeItem(at: file.deletingLastPathComponent()) }
        let t1 = makeTabs(file: file)
        let a = t1.add(DocTab.fresh(path: "/v/a.mov", info: info))
        let b = t1.add(DocTab.fresh(path: "/v/b.mov", info: info))
        t1.update(a.id) { $0.pipeline = [.seedvr2(.init(model: .b3, output: .x3, softness: 0.25)), .hone(.init(mode: .manual, scale: .custom(1000, 500), noise: 0.3))]
            $0.range = FrameRange(start: 5, count: 30); $0.output.colour = .log; $0.output.copyAudio = false; $0.frame = 17; $0.previewOn = true }
        t1.activate(a.id)
        XCTAssertLessThan(try Data(contentsOf: file).count, 20_000)                              // small JSON
        let t2 = makeTabs(file: file)
        t2.load(fileExists: { _ in true })
        XCTAssertEqual(t2.tabs, t1.tabs); XCTAssertEqual(t2.activeID, a.id)
        XCTAssertEqual(t2.tab(a.id)?.output.colour, .log); XCTAssertEqual(t2.tab(a.id)?.pipeline[1].hone.scale, .custom(1000, 500))
        XCTAssertEqual(t2.tab(a.id)?.frame, 17); XCTAssertTrue(t2.tab(a.id)!.previewOn)
        let t3 = makeTabs(file: file)
        t3.load(fileExists: { $0 != "/v/b.mov" })                                                // a vanished file drops its tab
        XCTAssertEqual(t3.tabs.map(\.id), [a.id]); _ = b
        // opening an already open file activates its tab instead of adding one
        XCTAssertEqual(try t1.open(URL(fileURLWithPath: "/v/b.mov")).id, b.id); XCTAssertEqual(t1.activeID, b.id); XCTAssertEqual(t1.tabs.count, 2)
    }

    func testClosingActiveTabActivatesNeighbour() {
        let tabs = makeTabs()
        let a = tabs.add(DocTab.fresh(path: "/a.mov", info: info)), b = tabs.add(DocTab.fresh(path: "/b.mov", info: info)), c = tabs.add(DocTab.fresh(path: "/c.mov", info: info))
        tabs.activate(b.id); tabs.close(b.id)
        XCTAssertEqual(tabs.activeID, c.id)
        tabs.close(c.id); XCTAssertEqual(tabs.activeID, a.id)
    }

    func testOutputNameForLog() throws {
        var paths = Paths.testing(home: tmpRoot())
        defer { try? FileManager.default.removeItem(at: paths.home) }
        let q = QueueController(paths: paths)
        try? makeHone(models: paths.models)          // offline: Hone counts as installed
        try q.store.save(Job(id: "keep", shotPath: "/x/clip.mov", info: info, pipeline: [.hone()], order: 1))
        q.loadFromDisk()
        XCTAssertEqual(q.jobs.map(\.id), ["keep"])
        var j = q.job("keep")!
        XCTAssertEqual(q.finalURL(for: j).lastPathComponent, "clip_QVU.mov")
        j.output.colour = .log
        XCTAssertEqual(q.finalURL(for: j).lastPathComponent, "clip_QVU_DWG-DI.mov")
        XCTAssertEqual(ColourMode.allCases.map(\.label), ["Rec.709", "Flat", "Log"])
        XCTAssertEqual(OutputSettings().colour, .flat)                                          // default stays Flat
    }
}

final class ChainSummaryTests: XCTestCase {
    func testChainAndRangeText() {
        let st = [Stage.seedvr2(.init(model: .b7sharp, output: .x4)), Stage.hone(.init(scale: .uhd))]
        XCTAssertEqual(ChainSummary.text(st), "SeedVR2 7B sharp ×4 → Hone 4K")
        XCTAssertEqual(ChainSummary.text([.hone(.init(scale: .size(2560, 1440)))]), "Hone 2560×1440 only")
        var off = st; off[0].enabled = false
        XCTAssertEqual(ChainSummary.text(off), "Hone 4K only")
        XCTAssertEqual(ChainSummary.rangeText(FrameRange(start: 0, count: 145), fps: 24), "0–144 · 6.0 s")
    }
}

// MARK: - Preview scheduler (pure; clock injected)

final class PreviewSchedulerTests: XCTestCase {
    let t0 = Date(timeIntervalSince1970: 1_000_000)
    func at(_ s: Double) -> Date { t0.addingTimeInterval(s) }
    let base = DocTab.fresh(path: "/v/a.mov", info: info)
    func req(frame: Int = 72, model: SeedModel = .b7sharp, tab: DocTab? = nil) -> PreviewRequest {
        var t = tab ?? base
        t.pipeline = [.hone(.init(scale: .x2, noise: model == .b3 ? 0.5 : 0))]
        return PreviewRequest(tab: t, frame: frame)
    }

    func testStartsOnlyAfter600msOfQuiet() {
        var s = PreviewScheduler()
        let a = req()
        XCTAssertEqual(s.submit(a, now: at(0)), [])
        XCTAssertEqual(s.poll(now: at(0.59), gpuBusy: false), [])
        XCTAssertEqual(s.status(gpuBusy: false, now: at(0.3)), .debouncing)
        XCTAssertEqual(s.poll(now: at(0.6), gpuBusy: false), [.start(a)])
        XCTAssertEqual(s.status(gpuBusy: false, now: at(1)), .rendering)
    }

    func testEveryChangeRestartsTheWaitAndOnlyTheLastRequestRuns() {
        var s = PreviewScheduler()
        let a = req(frame: 10), b = req(frame: 11), c = req(frame: 12)
        _ = s.submit(a, now: at(0)); _ = s.submit(b, now: at(0.4)); _ = s.submit(c, now: at(0.8))   // playhead moving
        XCTAssertEqual(s.poll(now: at(1.0), gpuBusy: false), [])                                  // 0.2 s after the last change
        XCTAssertEqual(s.poll(now: at(1.4), gpuBusy: false), [.start(c)])                          // a and b never ran
        XCTAssertNil(s.pending)
    }

    func testNewerRequestCancelsTheRunningOneAndStartsOnlyAfterItEnded() {
        var s = PreviewScheduler()
        let a = req(frame: 1), b = req(frame: 2)
        _ = s.submit(a, now: at(0)); _ = s.poll(now: at(0.6), gpuBusy: false)
        XCTAssertEqual(s.submit(b, now: at(2)), [.cancelRunning])
        XCTAssertEqual(s.poll(now: at(3), gpuBusy: false), [])                                    // the old engine process is still dying
        XCTAssertFalse(s.finished(a, success: true))                                              // its result is not wanted
        XCTAssertEqual(s.poll(now: at(3), gpuBusy: false), [.start(b)])
        XCTAssertTrue(s.finished(b, success: true)); XCTAssertEqual(s.lastDone[b.tabID], b)
    }

    func testIdenticalRequestsAreDropped() {
        var s = PreviewScheduler()
        let a = req()
        _ = s.submit(a, now: at(0)); _ = s.poll(now: at(0.6), gpuBusy: false)
        XCTAssertEqual(s.submit(req(), now: at(1)), [])                                           // same frame, same settings: keep rendering
        _ = s.finished(a, success: true)
        XCTAssertEqual(s.submit(req(), now: at(2)), []); XCTAssertNil(s.pending)                  // already shown
        XCTAssertEqual(s.submit(req(model: .b3), now: at(3)), []); XCTAssertNotNil(s.pending)     // a changed setting is new work
        XCTAssertEqual(s.submit(req(), now: at(3.2)), []); XCTAssertNil(s.pending)                // changed back before it ran: nothing to do
    }

    func testPreviewWaitsWhileAQueueJobHoldsTheGPU() {
        var s = PreviewScheduler()
        let a = req()
        _ = s.submit(a, now: at(0))
        XCTAssertEqual(s.poll(now: at(5), gpuBusy: true), [])
        XCTAssertEqual(s.status(gpuBusy: true, now: at(5)), .waitingForJob)
        XCTAssertEqual(s.poll(now: at(60), gpuBusy: true), [])
        XCTAssertEqual(s.poll(now: at(61), gpuBusy: false), [.start(a)])                          // job finished: runs without a new debounce
        // a queue job that starts while a preview renders cancels it; the request is kept and runs afterwards
        XCTAssertEqual(s.poll(now: at(62), gpuBusy: true), [.cancelRunning])
        _ = s.finished(a, success: false)
        XCTAssertEqual(s.pending, a)
        XCTAssertEqual(s.poll(now: at(63), gpuBusy: true), [])
        XCTAssertEqual(s.poll(now: at(64), gpuBusy: false), [.start(a)])
    }
}

@MainActor
final class PreviewLaneTests: XCTestCase {
    func testLaneWaitsForTheRunningJobThenRendersAndReportsState() async throws {
        let lane = PreviewLane()
        lane.autoTick = false
        var now = Date(timeIntervalSince1970: 5_000_000)
        var busy = true
        var rendered: [PreviewRequest] = []
        lane.clock = { now }
        lane.gpuBusy = { busy }
        lane.render = { r in
            rendered.append(r)
            return PreviewResult(tabID: r.tabID, frame: r.frame, file: URL(fileURLWithPath: "/tmp/none.png"), width: 3840, height: 2160, seconds: 3.5, autoEstimates: [:])
        }
        var tab = DocTab.fresh(path: "/v/a.mov", info: info); tab.previewOn = true; tab.frame = 40
        lane.request(tab: tab)
        XCTAssertEqual(lane.state(tab: tab), .rendering(frame: 40))                                // still debouncing: shown as rendering
        now += 1; lane.tick()
        XCTAssertEqual(lane.state(tab: tab), .waitingForJob(frame: 40))                            // 'Preview waits for the running job'
        XCTAssertTrue(rendered.isEmpty)
        busy = false; lane.tick()
        try await Task.sleep(nanoseconds: 100_000_000)
        XCTAssertEqual(rendered.count, 1); XCTAssertEqual(rendered[0].frame, 40)
        XCTAssertEqual(lane.state(tab: tab), .done(frame: 40, seconds: 3.5))
        tab.previewOn = false
        XCTAssertEqual(lane.state(tab: tab), .off)
    }
}

// MARK: - Output colour

final class LogColourTests: XCTestCase {
    func testLogIsAnOutputColourAndFlatIsUnchanged() throws {
        var o = OutputSettings(); o.colour = .log
        let back = try JSONDecoder().decode(OutputSettings.self, from: JSONEncoder().encode(o))
        XCTAssertEqual(back.colour, .log); XCTAssertEqual(ColourMode.log.fileSuffix, "_DWG-DI"); XCTAssertEqual(ColourMode.flat.fileSuffix, "")
    }
}
