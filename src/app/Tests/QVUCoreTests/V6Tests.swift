import XCTest
@testable import QVUCore

private let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 145, duration: 6.04, colorSpace: "smpte170m", codec: "prores", hasAudio: true)
private func tmpDir() -> URL {
    let u = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-v6-\(UUID().uuidString)")
    try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
    return u
}
private let fixedDate = Date(timeIntervalSince1970: 1_794_000_000)

final class OutputNamingTemplateTests: XCTestCase {
    let stages = [Stage.seedvr2(.init(model: .b7sharp, output: .x4, stabilise: true)), Stage.hone(.init(scale: .uhd))]
    func ctx(_ st: [Stage]? = nil, preset: String? = "2160p 4K UHD · Detail") -> OutputNaming.Context {
        OutputNaming.Context(name: "face closeup 480p", preset: preset, stages: st ?? stages, size: Size(3840, 2160), date: fixedDate)
    }

    func testChainToken() {
        XCTAssertEqual(OutputNaming.chain(stages), "7Bs-x4_stab_H4K")
        var s = stages; s[0].seedvr2.stabilise = false
        XCTAssertEqual(OutputNaming.chain(s), "7Bs-x4_H4K")
        XCTAssertEqual(OutputNaming.chain([.seedvr2(.init(model: .b3, output: .x2, stabilise: true)), .hone(.init(scale: .size(2560, 1440)))]), "3B-x2_stab_H1440p")
        XCTAssertEqual(OutputNaming.chain([.hone(.init(scale: .x2))]), "Hx2")
        var off = stages; off[0].enabled = false
        XCTAssertEqual(OutputNaming.chain(off), "H4K")
        XCTAssertEqual(OutputNaming.chain([]), "none")
    }

    func testDefaultTemplateAndAllTokens() {
        let d = OutputNaming.dateString(fixedDate)
        XCTAssertEqual(d.count, 15)
        XCTAssertEqual(OutputNaming.resolve(OutputNaming.defaultTemplate, ctx()), "face closeup 480p_7Bs-x4_stab_H4K_3840x2160_\(d)")
        XCTAssertEqual(OutputNaming.resolve("{name}|{chain}|{size}|{seed}|{n}", ctx(), n: 3), "face closeup 480p|7Bs-x4_stab_H4K|3840x2160|auto|3")
        var fixed = stages; fixed[0].seedvr2.seedAuto = false; fixed[0].seedvr2.seed = 1234
        XCTAssertEqual(OutputNaming.resolve("{seed}", ctx(fixed)), "1234")
        XCTAssertEqual(OutputNaming.resolve("{preset}", ctx()), "2160p-4K-UHD-·-Detail")
        XCTAssertEqual(OutputNaming.resolve("{preset}", ctx(preset: nil)), "custom")
        XCTAssertEqual(OutputNaming.resolve("x_{unknown}", ctx()), "x_{unknown}")
    }

    func testIllegalCharactersAndEmptyTemplate() {
        XCTAssertEqual(OutputNaming.resolve("a/b:c", ctx()), "a-b-c")
        XCTAssertEqual(OutputNaming.resolve("..hidden", ctx()), "hidden")
        XCTAssertEqual(OutputNaming.resolve("   ", ctx()), OutputNaming.resolve(OutputNaming.defaultTemplate, ctx()))
        XCTAssertEqual(OutputNaming.fileName(base: "x", colour: .log), "x_DWG-DI.mov")
        XCTAssertEqual(OutputNaming.fileName(base: "x", colour: .flat), "x.mov")
        XCTAssertEqual(OutputNaming.lutName(forFinal: URL(fileURLWithPath: "/o/x_2.mov")), "x_2_flat_to_709.cube")
    }

    func testCollisionSuffixAndCounterToken() {
        var taken: Set<String> = ["a"]
        XCTAssertEqual(OutputNaming.unique(base: "a") { taken.contains($0) }, "a_2")
        taken.insert("a_2")
        XCTAssertEqual(OutputNaming.unique(base: "a") { taken.contains($0) }, "a_3")
        XCTAssertEqual(OutputNaming.unique(base: "b") { taken.contains($0) }, "b")
        let t2: Set<String> = ["face closeup 480p_1", "face closeup 480p_2"]
        XCTAssertEqual(OutputNaming.unique(template: "{name}_{n}", ctx()) { t2.contains($0) }, "face closeup 480p_3")
    }
}

@MainActor
final class OutputNamingQueueTests: XCTestCase {
    func makeQueue() -> (QueueController, Paths, URL) {
        let root = tmpDir(); var paths = Paths.testing(home: root)
        try? makeHone(models: paths.models)          // offline: Hone counts as installed
        return (QueueController(paths: paths), paths, root)
    }
    func tab(folder: URL, template: String = "{name}_fixed") -> DocTab {
        var t = DocTab.fresh(path: "/v/clip.mov", info: info)
        t.output.folder = folder.path; t.output.fileTemplate = template
        return t
    }

    func testTwoQueuedJobsWithTheSameNameGetSuffixes() {
        let (q, _, root) = makeQueue(); defer { try? FileManager.default.removeItem(at: root) }
        let out = tmpDir(); defer { try? FileManager.default.removeItem(at: out) }
        let t = tab(folder: out)
        let a = q.enqueue(t.snapshot()), b = q.enqueue(t.snapshot()), c = q.enqueue(t.snapshot())
        XCTAssertEqual([a, b, c].map(\.outputName), ["clip_fixed", "clip_fixed_2", "clip_fixed_3"])
        XCTAssertEqual(Set([a, b, c].map { q.finalURL(for: q.job($0.id)!).path }).count, 3)
        XCTAssertEqual(q.finalURL(for: q.job(b.id)!).lastPathComponent, "clip_fixed_2.mov")
    }

    func testExistingFileIsNeverOverwritten() throws {
        let (q, _, root) = makeQueue(); defer { try? FileManager.default.removeItem(at: root) }
        let out = tmpDir(); defer { try? FileManager.default.removeItem(at: out) }
        try Data("old".utf8).write(to: out.appendingPathComponent("clip_fixed.mov"))
        let j = q.enqueue(tab(folder: out).snapshot())
        XCTAssertEqual(j.outputName, "clip_fixed_2")                                       // at queue time
        // the file appears AFTER the job was queued (another program, another run): the final step moves on
        try Data("new".utf8).write(to: out.appendingPathComponent("clip_fixed_2.mov"))
        let url = q.reserveOutput(j.id)
        XCTAssertEqual(url.lastPathComponent, "clip_fixed_2_2.mov")
        XCTAssertEqual(q.reserveOutput(j.id), url, "reserved once, stable for resume")
        XCTAssertEqual(q.job(j.id)!.reservedPath, url.path)
        XCTAssertEqual(try String(contentsOf: out.appendingPathComponent("clip_fixed.mov")), "old")
        // the same job, retried after it finished, never claims the finished file again
        XCTAssertEqual(q.finalURL(for: q.job(j.id)!), url)
    }

    func testFinalStepAvoidsAnotherQueuedJobsName() {
        let (q, _, root) = makeQueue(); defer { try? FileManager.default.removeItem(at: root) }
        let out = tmpDir(); defer { try? FileManager.default.removeItem(at: out) }
        let a = q.enqueue(tab(folder: out).snapshot())
        // a legacy job (no frozen name) of the same file would write clip_QVU.mov; an earlier run left that file
        var legacy = tab(folder: out, template: "{name}").snapshot(); legacy.id = "legacy"
        try? Data("x".utf8).write(to: out.appendingPathComponent("clip_QVU.mov"))
        try? q.store.save(legacy); q.loadFromDisk()
        XCTAssertEqual(q.reserveOutput("legacy").lastPathComponent, "clip_QVU_2.mov")
        XCTAssertEqual(q.job(a.id)!.outputName, "clip_fixed")
    }

    func testFrozenNameIsIndependentOfLaterTabEdits() {
        let (q, _, root) = makeQueue(); defer { try? FileManager.default.removeItem(at: root) }
        let out = tmpDir(); defer { try? FileManager.default.removeItem(at: out) }
        var t = tab(folder: out, template: "{name}_{chain}_{size}")
        let j = q.enqueue(t.snapshot())
        let name = j.outputName
        XCTAssertEqual(name, "clip_7Bs-x4_H4K_3840x2160")
        t.output.fileTemplate = "other"; t.pipeline[0].seedvr2.model = .b3; t.output.size = .custom; t.output.customWidth = 1920; t.output.customHeight = 1080
        t.presetName = "x"
        XCTAssertEqual(q.job(j.id)!.outputName, name)
        XCTAssertEqual(q.job(j.id)!.output.fileTemplate, "{name}_{chain}_{size}")            // the job carries its own copy of the template
        XCTAssertEqual(q.finalURL(for: q.job(j.id)!).lastPathComponent, "clip_7Bs-x4_H4K_3840x2160.mov")
        // and it survives a restart (job.json)
        q.loadFromDisk()
        XCTAssertEqual(q.job(j.id)!.outputName, name)
    }

    func testLiveNameMatchesWhatTheQueueFreezes() {
        let (q, _, root) = makeQueue(); defer { try? FileManager.default.removeItem(at: root) }
        let out = tmpDir(); defer { try? FileManager.default.removeItem(at: out) }
        let t = tab(folder: out)
        XCTAssertEqual(q.previewName(for: t), "clip_fixed.mov")
        _ = q.enqueue(t.snapshot())
        XCTAssertEqual(q.previewName(for: t), "clip_fixed_2.mov", "the live name already accounts for the queued job")
        var log = t; log.output.colour = .log
        XCTAssertEqual(q.previewName(for: log), "clip_fixed_DWG-DI.mov")
    }

    func testDefaultTemplateAndOldSettingsDecode() throws {
        XCTAssertEqual(OutputSettings().fileTemplate, "{name}_{chain}_{size}_{date}")
        let old = Data(#"{"size":"lastStage","customWidth":3840,"customHeight":2160,"copyAudio":true,"colour":"flat"}"#.utf8)
        XCTAssertEqual(try JSONDecoder().decode(OutputSettings.self, from: old).fileTemplate, OutputNaming.defaultTemplate)
        var o = OutputSettings(); o.fileTemplate = "{name}-{n}"
        XCTAssertEqual(try JSONDecoder().decode(OutputSettings.self, from: JSONEncoder().encode(o)), o)
    }
}

final class V6StabilisationSettingsTests: XCTestCase {
    func testDefaultsAndClamps() throws {
        let p = SeedVR2Params()
        XCTAssertEqual(p.stabiliseBand, .medium); XCTAssertEqual(p.stabiliseRadius, 4)
        XCTAssertEqual(StabBand.allCases.map(\.label), ["Fine", "Fine + medium"])
        var q = SeedVR2Params(); q.stabiliseBand = .fine; q.stabiliseRadius = 6
        XCTAssertEqual(try JSONDecoder().decode(SeedVR2Params.self, from: JSONEncoder().encode(q)), q)
        XCTAssertEqual(try JSONDecoder().decode(SeedVR2Params.self, from: Data(#"{"stabiliseBand":"fine","stabiliseRadius":9}"#.utf8)).stabiliseRadius, 6)
        XCTAssertEqual(try JSONDecoder().decode(SeedVR2Params.self, from: Data(#"{"stabiliseBand":"fine","stabiliseRadius":0}"#.utf8)).stabiliseRadius, 1)
        // missing keys = the defaults
        let bare = try JSONDecoder().decode(SeedVR2Params.self, from: Data(#"{"stabilise":true}"#.utf8))
        XCTAssertEqual(bare.stabiliseBand, .medium); XCTAssertEqual(bare.stabiliseRadius, 4)
    }

    func testHoneStabiliseDefaultsOffAndReachesTheEngine() throws {
        XCTAssertFalse(HoneParams().stabilise)
        let old = try JSONDecoder().decode(HoneParams.self, from: Data(#"{"mode":"auto","scale":"3840x2160","noise":0,"details":0,"sharpen":0,"grain":0,"grainSize":1,"recover":0.2}"#.utf8))
        XCTAssertFalse(old.stabilise)
        var off = HoneParams(); off.stabilise = false
        XCTAssertEqual(try JSONDecoder().decode(HoneParams.self, from: JSONEncoder().encode(off)).stabilise, false)
        let w = Stage.hone(off).engineParams()
        XCTAssertEqual(w["stabilise"] as? Bool, false); XCTAssertEqual(w["stab_band"] as? String, "fine"); XCTAssertEqual(w["stab_radius"] as? Int, 4)
        XCTAssertEqual(Stage.hone(HoneParams(stabilise: true)).engineParams()["stabilise"] as? Bool, true)
    }
}
