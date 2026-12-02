import XCTest
@testable import QVUCore

/// The Hone stage's pre-v7 name, only to assert that it is gone from the code paths and from the migrated files.
private let oldHoneName = "proteus"

final class V7Tests: XCTestCase {
    // MARK: factors
    func testFactorList() {
        XCTAssertEqual(SeedOutput.all, [.x1, .x2, .x3, .x4, .x5, .x6])
        XCTAssertEqual(SeedOutput.all.map(\.label), ["×1", "×2", "×3", "×4", "×5", "×6"])
        XCTAssertEqual(SeedOutput.all.map(\.spec), ["x1", "x2", "x3", "x4", "x5", "x6"])
        XCTAssertEqual(SeedOutput.all.map(\.factor), [1, 2, 3, 4, 5, 6])
        XCTAssertThrowsError(try JSONDecoder().decode([SeedOutput].self, from: Data(#"["1080"]"#.utf8)))   // only factors are stored
        // short side = input short side x factor (even-rounded long side)
        XCTAssertEqual(Resolution.output(of: .seedvr2(.init(output: .x5)), input: Size(854, 480)), Size(4270, 2400))
        XCTAssertEqual(Resolution.output(of: .seedvr2(.init(output: .x6)), input: Size(854, 480)), Size(5124, 2880))
        XCTAssertEqual(Resolution.output(of: .seedvr2(.init(output: .x1)), input: Size(854, 480)), Size(854, 480))
        XCTAssertEqual(Resolution.seedvr2ShortOut(.x3, input: Size(1080, 1920)), 3240)
    }

    func testPresetsNeverPickX1AndAlwaysAFactorOf2To6() {
        for s in [240, 360, 480, 540, 720, 1080, 1440, 2160, 4320] {
            for t in [720, 1080, 2160, 3456, 4320] {
                let o = PresetPlanner.seedvr2Output(inputShort: s, targetShort: t)
                XCTAssertGreaterThanOrEqual(o.factor, 2); XCTAssertLessThanOrEqual(o.factor, 6)
                if s * 2 <= t { XCTAssertLessThanOrEqual(s * o.factor, t); if o.factor < 6 { XCTAssertGreaterThan(s * (o.factor + 1), t) } }
            }
        }
    }

    // MARK: Hone naming (on-disk data was migrated once; no alias in code)
    func testHoneStageRoundTripsAndTheOldNameIsGone() throws {
        let st = Stage.hone(.init(mode: .manual, scale: .size(2560, 1440), details: 0.2, stabilise: true))
        let out = String(data: try JSONEncoder().encode(st), encoding: .utf8)!
        XCTAssertTrue(out.contains(#""kind":"hone""#)); XCTAssertTrue(out.contains(#""hone":{"#))
        XCTAssertEqual(try JSONDecoder().decode(Stage.self, from: Data(out.utf8)), st)
        // the pre-v7 name has no decoder alias any more (the data on disk was migrated)
        XCTAssertNil(StageKind(rawValue: oldHoneName))
        XCTAssertThrowsError(try JSONDecoder().decode([StageKind].self, from: Data("[\"\(oldHoneName)\"]".utf8)))
        let h = try JSONDecoder().decode(TimingHistory.self, from: Data(#"{"samples":{"hone":[1e-7],"seedvr2":[2e-6]}}"#.utf8))
        XCTAssertNotNil(h.coefficient(.hone)); XCTAssertNotNil(h.coefficient(.seedvr2))
    }

    /// The real files of this machine, migrated once instead of being read by compat code: every job.json, tabs.json,
    /// timings.json and calibration.json decodes with the current types; none carries the old Hone name, a stored SeedVR2
    /// `runtime` key, a pre-v7 fixed output height or the v1 `fit4k` scale; every calibration point has a known family;
    /// job logs are named engine.log. Skipped on a machine without QVU data.
    func testMigratedOnDiskDataDecodes() throws {
        let paths = Paths.standard()
        let fm = FileManager.default
        let old = "\"\(oldHoneName)\""
        var checked = 0
        func stages(_ d: Data, file: String) throws -> [[String: Any]] {
            let obj = try JSONSerialization.jsonObject(with: d)
            var out: [[String: Any]] = []
            func walk(_ o: Any) {
                if let m = o as? [String: Any] {
                    if m["kind"] is String, m["seedvr2"] != nil { out.append(m) }
                    m.values.forEach(walk)
                } else if let a = o as? [Any] { a.forEach(walk) }
            }
            walk(obj)
            return out
        }
        func checkStages(_ d: Data, _ file: String) throws {
            XCTAssertFalse(String(decoding: d, as: UTF8.self).contains(old), file)
            XCTAssertFalse(String(decoding: d, as: UTF8.self).contains("fit4k"), file)
            for st in try stages(d, file: file) {
                let p = try XCTUnwrap(st["seedvr2"] as? [String: Any], file)
                XCTAssertNil(p["runtime"], file)
                XCTAssertTrue(SeedOutput.all.map(\.spec).contains(p["output"] as? String ?? ""), "\(file): \(p["output"] ?? "nil")")
            }
        }
        for id in ((try? fm.contentsOfDirectory(atPath: paths.jobsDir.path)) ?? []).sorted() {
            let dir = paths.jobDir(id)
            let f = dir.appendingPathComponent("job.json")
            guard let d = try? Data(contentsOf: f) else { continue }
            try checkStages(d, f.path)
            XCTAssertNoThrow(try JobStore.decoder().decode(Job.self, from: d), f.path)
            XCTAssertFalse(fm.fileExists(atPath: dir.appendingPathComponent("worker.log").path), dir.path)
            checked += 1
        }
        if let d = try? Data(contentsOf: paths.tabsFile) {
            try checkStages(d, paths.tabsFile.path)
            XCTAssertNoThrow(try JobStore.decoder().decode(TabsFile.self, from: d)); checked += 1
        }
        if let d = try? Data(contentsOf: paths.timingsFile) {
            XCTAssertFalse(String(decoding: d, as: UTF8.self).contains(old))
            let h = try JSONDecoder().decode(TimingHistory.self, from: d)
            XCTAssertNil(h.samples[oldHoneName]); checked += 1
        }
        if let d = try? Data(contentsOf: paths.calibrationFile) {
            let f = try JSONDecoder().decode(Calibration.File.self, from: d)      // `family` is required
            XCTAssertFalse(f.points.isEmpty)
            for p in f.points { XCTAssertTrue(MemoryModelSet.families.contains(p.family), p.family) }
            checked += 1
        }
        if checked == 0 { throw XCTSkip("no QVU data on this machine") }
    }

    // MARK: stabilisation defaults
    func testStabilisationDefaultsOffNewAndPresets() {
        XCTAssertFalse(SeedVR2Params().stabilise); XCTAssertFalse(HoneParams().stabilise)
        for e in PresetPlanner.catalog(for: Size(854, 480)) {
            for st in e.preset.stages {
                // only Detail Stable turns on SeedVR2's stabiliser; no preset turns on Hone's
                XCTAssertEqual(st.seedvr2.stabilise, st.kind == .seedvr2 && e.tier == .detailStable, e.preset.name)
                XCTAssertFalse(st.hone.stabilise, e.preset.name)
            }
        }
        // Detail Stable = Detail + the stabiliser at its defaults, nothing else
        let t4k = PresetTarget.all[2], src = Size(854, 480)
        var detail = PresetPlanner.stages(tier: .detail, target: t4k, source: src)
        detail[0].seedvr2.stabilise = true
        let stable = PresetPlanner.stages(tier: .detailStable, target: t4k, source: src)
        XCTAssertEqual(stable.map(\.seedvr2), detail.map(\.seedvr2)); XCTAssertEqual(stable.map(\.hone), detail.map(\.hone))
        XCTAssertEqual(OutputNaming.chain(stable), "7Bs-x4_stab_H4K")
        XCTAssertEqual(PresetTier.detailStable.token, "detail-stable")
        let t = DocTab.fresh(path: "/x.mov", info: ShotInfo(width: 854, height: 480, fps: "24/1", frames: 10, duration: 1))
        XCTAssertFalse(t.pipeline.contains { $0.seedvr2.stabilise || $0.hone.stabilise })
        // existing stored values stay: "stabilise": true is still true; a missing key = never set = the new default (off)
        let on = try! JSONDecoder().decode(SeedVR2Params.self, from: Data(#"{"stabilise":true}"#.utf8))
        XCTAssertTrue(on.stabilise)
        let off = try! JSONDecoder().decode(SeedVR2Params.self, from: Data(#"{"stabilise":false}"#.utf8))
        XCTAssertFalse(off.stabilise)
    }

    func testChainTokensAfterRename() {
        XCTAssertEqual(OutputNaming.chain([.seedvr2(.init(model: .b7sharp, output: .x4, stabilise: true)), .hone(.init(scale: .uhd))]), "7Bs-x4_stab_H4K")
        XCTAssertEqual(OutputNaming.chain([.seedvr2(.init(model: .b7sharp, output: .x5)), .hone(.init(scale: .uhd))]), "7Bs-x5_H4K")
        XCTAssertEqual(OutputNaming.chain([.hone(.init(scale: .uhd))]), "H4K")
        XCTAssertEqual(StageKind.hone.title, "Hone 1.0")
        XCTAssertEqual(ChainSummary.text([.hone(.init(scale: .size(2560, 1440)))]), "Hone 2560×1440 only")
    }

    // MARK: memory estimate follows the factor
    func testEstimateMonotonicInFactor() {
        // same batch: more output pixels never need less memory. Batches below 5 are outside the measured MLX range
        // (the fitted pixel term is slightly negative there: x2 -> x6 at batch 1 estimates 20.7 -> 18.3 GB), so they are not asserted.
        for (frames, batch) in [(21, 21), (145, 33), (145, 145)] {
            var last = 0.0
            for f in SeedOutput.all {
                let g = Estimate.seedvr2PeakGB(.seedvr2(.init(output: f)), input: Size(854, 480), frames: frames, batchOverride: batch)
                XCTAssertGreaterThan(g, last, "x\(f.factor) \(frames) f batch \(batch)"); last = g
            }
        }
        // Auto batch: a short shot is monotonic too (batch = the shot at every factor)
        var last = 0.0
        for f in SeedOutput.all {
            let g = Estimate.seedvr2PeakGB(.seedvr2(.init(output: f)), input: Size(854, 480), frames: 21); XCTAssertGreaterThan(g, last); last = g
        }
        // x5 / x6 on 480p are estimated (4270x2400, 5124x2880) and the warning range (> 85 GB) is reached for a whole-shot batch
        let x6 = Estimate.seedvr2PeakGB(.seedvr2(.init(output: .x6)), input: Size(854, 480), frames: 145, batchOverride: 145)
        XCTAssertGreaterThan(x6, 85)
        XCTAssertGreaterThan(Estimate.seedvr2PeakGB(.seedvr2(.init(output: .x5)), input: Size(854, 480), frames: 21), 0)
    }

    // MARK: queue card title
    func testCardTitle() {
        let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 10, duration: 1)
        var j = Job(id: "a", shotPath: "/v/face closeup 480p.mov", info: info, pipeline: [], order: 0)
        XCTAssertEqual(j.displayTitle, "face closeup 480p")
        j.outputPath = "/o/face closeup 480p_QVU.mov"; XCTAssertEqual(j.displayTitle, "face closeup 480p_QVU")
        j.outputName = "face closeup 480p_7Bs-x4_H4K_3840x2160_20261112-124356"
        XCTAssertEqual(j.displayTitle, "face closeup 480p_7Bs-x4_H4K_3840x2160_20261112-124356")
    }

    // MARK: tab bar layout
    func testTabLayout() {
        let nat = Array(repeating: 200.0, count: 4)
        let fit = TabLayout.widths(natural: nat, available: 1000)
        XCTAssertEqual(fit.widths, nat); XCTAssertFalse(fit.compact); XCTAssertFalse(fit.scrolls)
        let c = TabLayout.widths(natural: nat, available: 600)          // 4 x 200 + 6 > 600: compact, not scrolling
        XCTAssertTrue(c.compact); XCTAssertFalse(c.scrolls)
        XCTAssertEqual(c.total, 600, accuracy: 0.01)
        XCTAssertTrue(c.widths.allSatisfy { $0 >= 120 && $0 < 200 })
        let many = TabLayout.widths(natural: Array(repeating: 200.0, count: 15), available: 1300)
        XCTAssertTrue(many.scrolls); XCTAssertTrue(many.compact)
        XCTAssertTrue(many.widths.allSatisfy { $0 == 120 }); XCTAssertGreaterThan(many.total, 1300)
        // short names stay short while long ones shrink to the water level
        let mixed = TabLayout.widths(natural: [130, 130, 250, 250], available: 600)
        XCTAssertEqual(mixed.widths[0], 130); XCTAssertEqual(mixed.widths[2], mixed.widths[3])
        XCTAssertEqual(mixed.total, 600, accuracy: 0.01)
        XCTAssertEqual(TabLayout.widths(natural: [], available: 100).widths, [])
        // a single tab never goes below the minimum, never grows past natural
        XCTAssertEqual(TabLayout.widths(natural: [170], available: 80).widths, [120])
    }

    func testTabScrollReveal() {
        let w = Array(repeating: 120.0, count: 15)          // total 15*120 + 14*2 = 1828
        let vp = 1000.0
        XCTAssertEqual(TabLayout.offset(toReveal: 0, widths: w, viewport: vp, current: 500), 0)
        XCTAssertEqual(TabLayout.offset(toReveal: 3, widths: w, viewport: vp, current: 0), 0, "already visible")
        let o = TabLayout.offset(toReveal: 14, widths: w, viewport: vp, current: 0)
        XCTAssertEqual(o, 1828 - 1000)                      // clamped to the end
        let mid = TabLayout.offset(toReveal: 9, widths: w, viewport: vp, current: 0)
        XCTAssertEqual(mid, 9 * 122 + 120 - 1000)            // right edge of tab 9 at the right edge of the viewport
        XCTAssertEqual(TabLayout.clamp(-50, widths: w, viewport: vp), 0)
        XCTAssertEqual(TabLayout.clamp(5000, widths: w, viewport: vp), 828)
    }
}
