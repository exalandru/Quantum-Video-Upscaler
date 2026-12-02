import XCTest
@testable import QVUCore

final class PresetFactorTableTests: XCTestCase {
    // short side of the source -> target short side -> expected SeedVR2 output
    func testFactorSelectionTable() {
        let targets = [720, 1080, 2160, 3456, 4320]    // 720p, 1080p, 2160p, 6K, 8K
        // largest integer factor 2...6 with short*f <= target; x2 when even x2 overshoots (never x1)
        let table: [Int: [SeedOutput]] = [
            480:  [.x2, .x2, .x4, .x6, .x6],
            720:  [.x2, .x2, .x3, .x4, .x6],
            1080: [.x2, .x2, .x2, .x3, .x4],
            2160: [.x2, .x2, .x2, .x2, .x2],
        ]
        for (src, row) in table {
            for (i, t) in targets.enumerated() {
                XCTAssertEqual(PresetPlanner.seedvr2Output(inputShort: src, targetShort: t), row[i], "\(src)p -> \(t)")
            }
        }
    }

    func testGreyingOnlyBelowTheInput() {
        func disabled(_ src: Size) -> [Int] { PresetPlanner.catalog(for: src).filter { !$0.isEnabled }.map(\.target.shortSide).reduce(into: [Int]()) { if !$0.contains($1) { $0.append($1) } } }
        XCTAssertEqual(disabled(Size(854, 480)), [])
        XCTAssertEqual(disabled(Size(1280, 720)), [])                 // equal size is allowed
        XCTAssertEqual(disabled(Size(1920, 1080)), [720])
        XCTAssertEqual(disabled(Size(3840, 2160)), [720, 1080])
        XCTAssertEqual(disabled(Size(5120, 2880)), [720, 1080, 2160])
        XCTAssertEqual(disabled(Size(1080, 1920)), [720], "portrait: by short side")
        // all the tiers of a target share the verdict, with a reason that names both sizes
        let e = PresetPlanner.catalog(for: Size(1920, 1080)).filter { $0.target.shortSide == 720 }
        XCTAssertEqual(e.count, PresetTier.allCases.count); XCTAssertTrue(e.allSatisfy { !$0.isEnabled })
        XCTAssertEqual(e[0].disabledReason, "Output 1280×720 is smaller than the 1920×1080 input")
    }

    func testEveryEnabledPresetEndsExactlyAtTheTargetWithoutDownscaling() {
        for src in [Size(854, 480), Size(1280, 720), Size(1920, 1080), Size(3840, 2160), Size(480, 854), Size(1440, 1080), Size(1000, 700)] {
            for e in PresetPlanner.catalog(for: src) where e.isEnabled {
                let chain = Resolution.chain(source: src, stages: e.preset.stages)
                XCTAssertEqual(chain.last?.size, e.size, "\(src.label) \(e.preset.name)")
                // only when even x2 overshoots (target < 2 x input short side) does Hone downscale the SeedVR2 output
                let overshoot = min(src.w, src.h) * 2 > e.target.shortSide && e.tier != .fast
                XCTAssertEqual(chain.contains { $0.downscales }, overshoot, "\(src.label) \(e.preset.name) \(chain.map(\.size.label))")
            }
        }
    }

    func testTargetSizesAndTiers() {
        let t = PresetTarget.all
        XCTAssertEqual(t.map { PresetPlanner.targetSize($0, for: Size(854, 480)) }, [Size(1280, 720), Size(1920, 1080), Size(3840, 2160), Size(6144, 3456), Size(7680, 4320)])
        XCTAssertEqual(PresetPlanner.targetSize(t[2], for: Size(1440, 1080)), Size(2880, 2160))        // 4:3 equivalent
        XCTAssertEqual(PresetPlanner.targetSize(t[2], for: Size(480, 854)), Size(2160, 3840))
        XCTAssertEqual(PresetPlanner.targetSize(t[2], for: Size(1000, 700)), Size(3086, 2160))
        // 480p -> 4K UHD: x4 (1920) then Hone finishes to 3840x2160; 3B for Balanced, 7B sharp for Detail, none for Fast
        let s = { (tier: PresetTier) in PresetPlanner.stages(tier: tier, target: t[2], source: Size(854, 480)) }
        XCTAssertEqual(s(.fast).map(\.kind), [.hone])
        XCTAssertEqual(s(.balanced).map(\.kind), [.seedvr2, .hone]); XCTAssertEqual(s(.balanced)[0].seedvr2.model, .b3)
        XCTAssertEqual(s(.detail)[0].seedvr2.model, .b7sharp); XCTAssertEqual(s(.detail)[0].seedvr2.output, .x4)
        XCTAssertEqual(s(.detail)[1].hone.scale, .size(3840, 2160))
        // x2 overshoots: x2 anyway, Hone brings it down to the exact target
        XCTAssertEqual(PresetPlanner.stages(tier: .balanced, target: t[1], source: Size(1280, 720))[0].seedvr2.output, .x2)
    }

    func testBuiltInPresetAppliesItsOutputSize() {
        let info = ShotInfo(width: 1920, height: 1080, fps: "24/1", frames: 48, duration: 2)
        let tab = DocTab.fresh(path: "/x/a.mov", info: info)
        XCTAssertEqual(tab.output.size, .lastStage)            // 1080p source: default 2160p Detail ends at its exact size, not stretched by a 4K box
        XCTAssertEqual(Resolution.finalSize(source: Size(1920, 1080), stages: tab.pipeline, output: tab.output), Size(3840, 2160))
    }
}

final class RangeSlideTests: XCTestCase {
    func testSlideKeepsLengthAndClamps() {
        let r = FrameRange(start: 40, count: 24)
        XCTAssertEqual(RangeEdit.slide(r, by: 10, total: 145), FrameRange(start: 50, count: 24))
        XCTAssertEqual(RangeEdit.slide(r, by: -1, total: 145), FrameRange(start: 39, count: 24))
        XCTAssertEqual(RangeEdit.slide(r, by: -100, total: 145), FrameRange(start: 0, count: 24))
        XCTAssertEqual(RangeEdit.slide(r, by: 500, total: 145), FrameRange(start: 121, count: 24))      // last frame 144 is the shot's end
        XCTAssertEqual(RangeEdit.slide(FrameRange(start: 0, count: 145), by: 5, total: 145), FrameRange(start: 0, count: 145))
    }
    @MainActor func testTabRangeSlideStaysSet() {
        let tabs = TabsModel(file: nil, probe: { _ in ShotInfo(width: 1920, height: 1080, fps: "24/1", frames: 145, duration: 6) })
        let t = try! tabs.open(URL(fileURLWithPath: "/x/a.mov"))
        tabs.setRange(t.id, FrameRange(start: 40, count: 24))
        let r = RangeEdit.slide(tabs.tab(t.id)!.range!, by: 3, total: 145)
        tabs.setRange(t.id, r)
        XCTAssertEqual(tabs.tab(t.id)!.range, FrameRange(start: 43, count: 24))
    }
}

/// Regression tests for the A/B desync (see `ViewerSync` for the cause).
final class ViewerSyncTests: XCTestCase {
    let fps = 24.0
    let source = ViewerSync.Side(url: "/x/a.mov", startFrame: 0, frames: 145)

    private func sourceFrame(_ seconds: Double, _ side: ViewerSync.Side) -> Int { side.startFrame + Int((seconds * fps).rounded(.down)) }

    func testLaunchSeeksBothSidesToThePlayheadNotToTheirOwnFrameZero() {
        // app launch: playhead restored to 40, A = source, B = a job rendered over frames 40-63 (its file starts at source frame 40)
        let job = ViewerSync.Side(url: "/x/job.mov", startFrame: 40, frames: 24)
        let p = ViewerSync.plan(frame: 57, fps: fps, oldA: nil, newA: source, oldB: nil, newB: job)
        XCTAssertTrue(p.replaceA); XCTAssertTrue(p.replaceB)
        XCTAssertNotNil(p.seekA, "a replaced item must be seeked (it used to stay at time 0 = source frame 0)")
        XCTAssertEqual(sourceFrame(p.seekA!, source), 57)
        XCTAssertEqual(sourceFrame(p.seekB!, job), 57)
    }
    func testPlayheadOutsideTheRenderRangeStillShowsTheSameFrameOnA() {
        // the range (and a job over it) is 40-63; the playhead rests at 10
        let job = ViewerSync.Side(url: "/x/job.mov", startFrame: 40, frames: 24)
        XCTAssertEqual(ViewerSync.domain(a: source, b: job), 40...63)
        XCTAssertEqual(ViewerSync.clamp(frame: 10, to: ViewerSync.domain(a: source, b: job)), 40, "a movie on B limits the playhead to frames both have")
        // with the preview (a still) on B the domain is the whole shot: the playhead may sit anywhere, outside the range included
        let still = ViewerSync.Side(url: "/x/preview.png", startFrame: 10, frames: 1, isStill: true)
        XCTAssertEqual(ViewerSync.domain(a: source, b: still), 0...144)
        let p = ViewerSync.plan(frame: 10, fps: fps, oldA: nil, newA: source, oldB: nil, newB: still)
        XCTAssertEqual(sourceFrame(p.seekA!, source), 10); XCTAssertNil(p.seekB)
    }
    func testUnchangedTracksAreNotTouched() {
        let p = ViewerSync.plan(frame: 30, fps: fps, oldA: source, newA: source, oldB: nil, newB: nil)
        XCTAssertFalse(p.replaceA); XCTAssertNil(p.seekA)
    }
    func testStaleStillIsNotShown() {
        XCTAssertTrue(ViewerSync.stillIsCurrent(stillFrame: 40, playhead: 40))
        XCTAssertFalse(ViewerSync.stillIsCurrent(stillFrame: 40, playhead: 41))
    }
    func testSeekIsInsideTheFrameAndClamped() {
        XCTAssertEqual(ViewerSync.seekSeconds(frame: 0, side: source, fps: 24), 0.01 / 24, accuracy: 1e-9)
        XCTAssertEqual(ViewerSync.seekSeconds(frame: 999, side: source, fps: 24), 144.01 / 24, accuracy: 1e-9)
    }

    func testPreviewRendersThePlayheadFrameOutsideTheRenderRange() {
        let info = ShotInfo(width: 1920, height: 1080, fps: "24/1", frames: 145, duration: 6)
        var tab = DocTab.fresh(path: "/x/a.mov", info: info)
        tab.range = FrameRange(start: 40, count: 24)
        tab.frame = 10
        let outside = PreviewRequest(tab: tab, frame: tab.frame)
        XCTAssertEqual(outside.frame, 10)
        tab.range = nil
        XCTAssertEqual(PreviewRequest(tab: tab, frame: 10).signature, outside.signature, "the range is not part of what a preview shows")
        XCTAssertEqual(PreviewRequest(tab: tab, frame: 10), outside)
    }
}

final class StabiliseSettingsTests: XCTestCase {
    func testOffByDefaultSince_v7() throws {
        let p = SeedVR2Params()
        XCTAssertFalse(p.stabilise); XCTAssertEqual(p.stabiliseStrength, 1.0); XCTAssertEqual(p.stabiliseRadius, 4)  // v6 default
        let old = Data(#"{"model":"7b_sharp","output":"x4","softness":0,"colour":"lab","seed":42}"#.utf8)
        let d = try JSONDecoder().decode(SeedVR2Params.self, from: old)
        XCTAssertFalse(d.stabilise); XCTAssertEqual(d.stabiliseRadius, 4)
        for e in PresetPlanner.catalog(for: Size(854, 480)) { for s in e.preset.stages where s.kind == .seedvr2 { XCTAssertEqual(s.seedvr2.stabilises, e.tier == .detailStable) } }
    }
    func testRoundTripAndClamping() throws {
        var p = SeedVR2Params(); p.stabilise = false; p.stabiliseStrength = 0.4; p.stabiliseRadius = 1
        let r = try JSONDecoder().decode(SeedVR2Params.self, from: JSONEncoder().encode(p))
        XCTAssertEqual(r, p); XCTAssertFalse(r.stabilises)
        let bad = Data(#"{"stabiliseRadius":9}"#.utf8)
        XCTAssertEqual(try JSONDecoder().decode(SeedVR2Params.self, from: bad).stabiliseRadius, 6)   // clamped to 1...6
        var z = SeedVR2Params(); z.stabiliseStrength = 0; XCTAssertFalse(z.stabilises)
    }
    func testPreviewJobsSkipIt() {
        let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 48, duration: 2)
        let p = SeedVR2Params(stabilise: true)
        var j = Job(shotPath: "/x/a.mov", info: info, pipeline: [])
        XCTAssertTrue(p.stilises(for: j))
        j.previewOf = "parent"; j.previewRange = PreviewRange(start: 3, count: 1)
        XCTAssertFalse(p.stilises(for: j))
    }
    func testProgressWeightsStillSumToOne() {
        let sum = ProgressParser.seedWeights.map(\.1).reduce(0, +)
        XCTAssertEqual(sum, 1.0, accuracy: 1e-9)
        XCTAssertEqual(ProgressParser.stageFraction(kind: .seedvr2, phase: "stabilise", done: 1, total: 1), 1.0, accuracy: 1e-9)
    }
}
