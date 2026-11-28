import XCTest
@testable import QVUCore

/// Every step runs in the engine (`qvu-engine`): SeedVR2, its `stabilise` sub-step, Hone with or without the stabiliser,
/// final. Without the engine executable there is no other runner: the step fails with "MLX engine (qvu-engine) not found".
final class StepRoutingTests: XCTestCase {
    func hone(stabilise: Bool) -> Stage {
        var p = HoneParams(); p.stabilise = stabilise
        return .hone(p)
    }

    func testEngineURLFollowsThePaths() throws {
        var paths = Paths.standard()
        paths.mlxEngine = URL(fileURLWithPath: "/usr/bin/true")          // executable: available
        XCTAssertEqual(try StepRouting.engine(paths: paths), paths.mlxEngine)
        paths.mlxEngine = URL(fileURLWithPath: "/nonexistent/qvu-engine")
        XCTAssertThrowsError(try StepRouting.engine(paths: paths)) {
            XCTAssertEqual($0 as? RuntimeSelection.Unavailable, .noEngine)
            XCTAssertEqual($0.localizedDescription, "MLX engine (qvu-engine) not found")
        }
    }

    func testDefaultEngineIsTheRenamedProduct() {
        XCTAssertEqual(Paths.engineName, "qvu-engine")
        XCTAssertTrue(Paths.devEngine.path.hasSuffix("src/engine/.build/release/qvu-engine"), Paths.devEngine.path)
    }

    /// Without the engine executable every step fails before anything is spawned, with the engine error (Hone, final).
    @MainActor func testMissingEngineFailsEveryStepClearly() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-r-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        var paths = Paths.testing(home: root)
        paths.mlxEngine = root.appendingPathComponent("missing/qvu-engine")
        let q = QueueController(paths: paths)
        try? makeHone(models: paths.models)          // offline: Hone counts as installed
        q.freeMemoryGB = { 999 }; q.jetsamLookup = { _, _ in false }
        let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 21, duration: 1)
        try q.store.save(Job(id: "n1", shotPath: "/x.mov", info: info, pipeline: [hone(stabilise: false)], order: 1))
        try q.store.save(Job(id: "n2", shotPath: "/x.mov", info: info, pipeline: [], order: 2))          // final only
        q.loadFromDisk(); q.start(); await q.waitUntilIdle()
        for id in ["n1", "n2"] {
            XCTAssertEqual(q.job(id)?.state, .failed, id)
            XCTAssertEqual(q.job(id)?.error, "MLX engine (qvu-engine) not found", id)
        }
    }

    /// End to end through the queue: a Hone + final job spawns the engine for both steps.
    @MainActor func testQueueRunsHoneAndFinalInTheEngine() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-r-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let log = root.appendingPathComponent("engine-calls.txt")
        let engine = root.appendingPathComponent("fake-engine.sh")
        // records the job's stage, writes a real 21-frame file (the queue counts the frames) and answers with a done event
        let template = root.appendingPathComponent("template.mov")
        try TestClips.write(template.path, width: 64, height: 36, frames: 21)
        let script = """
        #!/bin/sh
        stage=$(/usr/bin/plutil -extract stage raw -o - "$1")
        out=$(/usr/bin/plutil -extract output raw -o - "$1")
        echo "$stage" >> '\(log.path)'
        cp '\(template.path)' "$out" || exit 4
        echo '{"event":"done","frames":21,"width":64,"height":36,"seconds":0.1,"peak_gb":0.0}'
        """
        try script.write(to: engine, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: engine.path)
        var paths = Paths.testing(home: root)
        paths.mlxEngine = engine
        let q = QueueController(paths: paths)
        try? makeHone(models: paths.models)          // offline: Hone counts as installed
        q.freeMemoryGB = { 999 }; q.jetsamLookup = { _, _ in false }
        let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 21, duration: 1)
        var j = Job(id: "r1", shotPath: root.appendingPathComponent("x.mov").path, info: info, pipeline: [hone(stabilise: false)], order: 1)
        j.output.copyAudio = false
        try q.store.save(j)
        q.loadFromDisk(); q.start(); await q.waitUntilIdle()
        let calls = (try? String(contentsOf: log, encoding: .utf8)) ?? ""
        XCTAssertEqual(calls.split(separator: "\n").map(String.init), ["hone", "final"], "job error: \(q.job("r1")?.error ?? "-")")
    }

    /// Hone with the stabiliser on runs in the engine too (the fake engine fails: the job fails after exactly one call).
    @MainActor func testQueueRunsStabilisingHoneInTheEngine() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-r-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let log = root.appendingPathComponent("calls.txt")
        func fake(_ name: String) throws -> URL {
            let u = root.appendingPathComponent(name)
            try "#!/bin/sh\necho \(name) >> '\(log.path)'\nexit 3\n".write(to: u, atomically: true, encoding: .utf8)
            try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: u.path)
            return u
        }
        var paths = Paths.testing(home: root)
        paths.mlxEngine = try fake("engine")
        let q = QueueController(paths: paths)
        try? makeHone(models: paths.models)          // offline: Hone counts as installed
        q.freeMemoryGB = { 999 }; q.jetsamLookup = { _, _ in false }
        let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 21, duration: 1)
        try q.store.save(Job(id: "r2", shotPath: "/x.mov", info: info, pipeline: [hone(stabilise: true)], order: 1))
        q.loadFromDisk(); q.start(); await q.waitUntilIdle()
        XCTAssertEqual(((try? String(contentsOf: log, encoding: .utf8)) ?? "").split(separator: "\n").map(String.init), ["engine"])
        XCTAssertEqual(q.job("r2")?.state, .failed)
    }
}
