import XCTest
@testable import QVUCore

private func tmp() -> URL { FileManager.default.temporaryDirectory.appendingPathComponent("qvu-rel-\(UUID().uuidString)") }

/// Writes the files it is asked for (content = file name repeated), optionally stopping half-way through one of them like a
/// cancelled download (the `.part` stays). No network.
final class FakeDownloader: FileDownloading, @unchecked Sendable {
    var stopAt: String?
    var requested: [[String]] = []
    static func content(_ f: String, _ n: Int64) -> Data { Data((0 ..< Int(n)).map { UInt8(truncatingIfNeeded: $0 &+ f.utf8.count) }) }
    static func file(_ path: String, bytes: Int64) throws -> HFFile {
        let d = content(path, bytes)
        let u = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-fake-\(UUID().uuidString)")
        try d.write(to: u); defer { try? FileManager.default.removeItem(at: u) }
        return HFFile(path, bytes: bytes, sha256: try WeightVerifier.sha256(of: u))
    }
    func download(source: HFSource, files: [HFFile], into dir: URL, onProgress: (@Sendable (DownloadProgress) -> Void)?) async throws {
        requested.append(files.map(\.path))
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        for (i, f) in files.enumerated() {
            let final = dir.appendingPathComponent(f.path)
            if FileManager.default.fileExists(atPath: final.path) { continue }
            let part = HFDownloader.partURL(final)
            var have = (try? Data(contentsOf: part)) ?? Data()
            let all = Self.content(f.path, f.bytes)
            if f.path == stopAt {
                stopAt = nil
                try all.prefix(Int(f.bytes / 2)).write(to: part)
                onProgress?(DownloadProgress(file: f.path, fileIndex: i, fileCount: files.count, fileBytes: f.bytes / 2, fileTotal: f.bytes, bytesPerSecond: 1))
                throw DownloadError.cancelled
            }
            have.append(all.suffix(from: have.count))                // resume: append the rest
            try have.write(to: part)
            onProgress?(DownloadProgress(file: f.path, fileIndex: i, fileCount: files.count, fileBytes: f.bytes, fileTotal: f.bytes, bytesPerSecond: 1))
            try FileManager.default.moveItem(at: part, to: final)
        }
    }
    func cancel() {}
}

/// A stand-in for `qvu-engine convert`: writes `<out>/dit.safetensors` and a manifest with its real SHA-256 (POSIX sh).
func fakeConvertEngine(_ dir: URL, fail: Bool = false) throws -> URL {
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    let u = dir.appendingPathComponent("fake-qvu-engine.sh")
    let body = fail ? #"echo '{"event":"error","message":"checkpoint keys differ from the 3b key table"}'; exit 1"# : #"""
    while [ $# -gt 0 ]; do case "$1" in --out) OUT="$2"; shift;; --bits) BITS="$2"; shift;; --model) MODEL="$2"; shift;; esac; shift; done
    mkdir -p "$OUT"; printf 'converted %s q%s' "$MODEL" "$BITS" > "$OUT/dit.safetensors"
    SHA=$(shasum -a 256 "$OUT/dit.safetensors" | cut -d' ' -f1); N=$(wc -c < "$OUT/dit.safetensors" | tr -d ' ')
    echo '{"event":"progress","phase":"convert","done":1,"total":2}'
    printf '{"bits":%s,"formatVersion":1,"groupSize":64,"kind":"seedvr2-dit","model":"%s","files":[{"path":"dit.safetensors","bytes":%s,"sha256":"%s"}]}' "$BITS" "$MODEL" "$N" "$SHA" > "$OUT/qvu-model.json"
    echo '{"event":"progress","phase":"convert","done":2,"total":2}'
    echo '{"event":"done"}'
    """#
    try ("#!/bin/sh\n" + body + "\n").write(to: u, atomically: true, encoding: .utf8)
    try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: u.path)
    return u
}

final class PortablePathsTests: XCTestCase {
    func testDataLivesInApplicationSupportOrQVUHome() {
        let home = Paths.defaultHome(env: [:])
        XCTAssertTrue(home.path.hasSuffix("Library/Application Support/com.exalandru.qvu"), home.path)
        XCTAssertEqual(Paths.defaultHome(env: ["QVU_HOME": "/tmp/qvu-x"]).path, "/tmp/qvu-x")
        let p = Paths(home: URL(fileURLWithPath: "/tmp/h"))
        for u in [p.jobsDir, p.modelsDir, p.previewsDir, p.thumbsDir, p.tmpDir, p.presetsDir, p.calibrationFile, p.tabsFile, p.timingsFile,
                  p.weightsVerifiedFile, p.settingsFile, p.models.downloadsDir] {
            XCTAssertTrue(u.path.hasPrefix("/tmp/h/"), u.path)
        }
        XCTAssertEqual(Paths.bundleIdentifier, "com.exalandru.qvu")
    }

    func testBundledResourcesExist() throws {
        for (n, e) in [("text_pos", "safetensors"), ("text_neg", "safetensors"), ("THIRD-PARTY-NOTICES", "md")] {
            XCTAssertTrue(FileManager.default.fileExists(atPath: BundledResources.url(n, e).path), n)
        }
        let notice = try String(contentsOf: BundledResources.thirdPartyNotices, encoding: .utf8)
        for s in ["Apache License", "BSD 3-Clause", "numz/SeedVR2_comfyUI", "mlx-community/Real-ESRGAN-general-x4v3", "ByteDance",
                  "AVFoundation", "MLX Swift", "Apache License 2.0 (full text", "TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION"] {
            XCTAssertTrue(notice.contains(s), s)
        }
        XCTAssertFalse(notice.lowercased().contains("ff" + "mpeg"), "no third-party media tool is bundled any more")
    }

    @MainActor
    func testRendersDefaultToMoviesQVUAndAJobFolderWins() throws {
        XCTAssertEqual(Paths.standard().rendersDir.path, FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Movies/QVU").path)
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        // a Paths around another home never renders outside it (tests must not write to ~/Movies)
        XCTAssertEqual(Paths(home: root).rendersDir.path, root.appendingPathComponent("renders").path)
        var paths = Paths.testing(home: root)
        let q = QueueController(paths: paths)
        let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 21, duration: 1)
        var j = Job(shotPath: "/Volumes/Card/clip.mov", info: info, pipeline: [.hone()])
        XCTAssertEqual(q.outputFolder(for: j).path, paths.rendersDir.path, "not next to the source any more")
        q.settings.outputFolder = "/tmp/renders"
        XCTAssertEqual(q.outputFolder(for: j).path, "/tmp/renders")
        XCTAssertEqual(AppSettings.load(from: paths.settingsFile).outputFolder, "/tmp/renders", "saved on change")
        j.output.folder = "/tmp/this-job"
        XCTAssertEqual(q.outputFolder(for: j).path, "/tmp/this-job")
        XCTAssertEqual(QueueController(paths: paths).settings.outputFolder, "/tmp/renders", "read back by a new queue")
    }
}

final class CatalogueAndRecommendationTests: XCTestCase {
    func testCatalogueIsPinned() {
        XCTAssertEqual(ModelCatalogue.seedvr2Source, HFSource(repo: "numz/SeedVR2_comfyUI", revision: "09ced71023636e9bc8cdf9cdecfb2625d1e691e8"))
        XCTAssertEqual(ModelCatalogue.honeSource, HFSource(repo: "mlx-community/Real-ESRGAN-general-x4v3", revision: "e9a382fa779f227abf65ad49d4e5b90c1202d683"))
        XCTAssertEqual(ModelCatalogue.ditFile(.b7sharp).path, "seedvr2_ema_7b_sharp_fp16.safetensors")
        for m in SeedModel.allCases { XCTAssertEqual(ModelCatalogue.ditFile(m).sha256.count, 64) }
        XCTAssertEqual(ModelCatalogue.honeFiles.map(\.path), ["model.safetensors", "model_wdn.safetensors"])
        XCTAssertLessThan(ModelCatalogue.convertedBytes(.b7, .q6), ModelCatalogue.convertedBytes(.b7, .q8))
        XCTAssertEqual(InstalledModels.folderName(.b7sharp), "seedvr2-7b-sharp")
        XCTAssertEqual(InstallTarget.seedvr2(.b3, .q6).id, "seedvr2-3b-q6")
        XCTAssertEqual(InstallTarget.hone.licence.name, "BSD-3-Clause"); XCTAssertEqual(InstallTarget.seedvr2(.b3, .q8).licence.name, "Apache-2.0")
    }

    func testRecommendationFollowsTheRAM() {
        let r96 = InstallRecommendation.evaluate(model: .b7sharp, ramGB: 96)
        XCTAssertEqual(r96.recommended, .q8); XCTAssertTrue(r96.options.allSatisfy(\.fits)); XCTAssertNil(r96.minimumMacGB)
        // 24 GB: 7B q8's DiT phase (16.4 GB) + 8 GB headroom does not fit, q6's (13.8 GB) does; the 3B q8 (11.3 GB) does
        XCTAssertEqual(InstallRecommendation.evaluate(model: .b7, ramGB: 24).recommended, .q6)
        XCTAssertEqual(InstallRecommendation.evaluate(model: .b3, ramGB: 24).recommended, .q8)
        XCTAssertEqual(InstallRecommendation.evaluate(model: .b3, ramGB: 18).recommended, .q6)
        let r16 = InstallRecommendation.evaluate(model: .b7sharp, ramGB: 16)
        XCTAssertFalse(r16.fits); XCTAssertEqual(r16.recommended, .q6); XCTAssertEqual(r16.minimumMacGB, 24)
        XCTAssertEqual(r16.options.filter(\.recommended).map(\.precision), [.q6])
        // q6 is lighter in the DiT phase for both architectures and never estimated heavier overall
        for m in SeedModel.allCases { XCTAssertLessThan(ModelCatalogue.ditPhasePeakGB(m, .q6), ModelCatalogue.ditPhasePeakGB(m, .q8)) }
        let o = r96.options
        XCTAssertLessThanOrEqual(o[1].jobPeakGB, o[0].jobPeakGB + 0.5)
    }

    func testDiskCheckCountsTheSharedVAEOnceAndAResumedPart() throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let models = InstalledModels(root: root)
        let t = InstallTarget.seedvr2(.b3, .q6)
        var c = InstallDiskCheck.evaluate(t, models: models, freeBytes: 100_000_000_000)
        XCTAssertEqual(c.downloadBytes, ModelCatalogue.ditFile(.b3).bytes + ModelCatalogue.vaeFile.bytes)
        XCTAssertEqual(c.resultBytes, ModelCatalogue.convertedBytes(.b3, .q6) + ModelCatalogue.vaeFile.bytes)
        XCTAssertTrue(c.hasEnoughSpace)
        XCTAssertFalse(InstallDiskCheck.evaluate(t, models: models, freeBytes: 1_000_000_000).hasEnoughSpace)
        // a .part on disk counts as downloaded
        let work = models.downloadsDir.appendingPathComponent(t.id)
        try FileManager.default.createDirectory(at: work, withIntermediateDirectories: true)
        try Data(count: 1000).write(to: HFDownloader.partURL(work.appendingPathComponent(ModelCatalogue.ditFile(.b3).path)))
        XCTAssertEqual(InstallDiskCheck.evaluate(t, models: models, freeBytes: 0).downloadBytes, c.downloadBytes - 1000)
        // with the VAE installed it is neither downloaded nor counted again
        try makeWeights(models: models, model: .b7, precisions: [.q8])
        c = InstallDiskCheck.evaluate(t, models: models, freeBytes: 0)
        XCTAssertEqual(c.downloadBytes, ModelCatalogue.ditFile(.b3).bytes - 1000)
        XCTAssertEqual(c.resultBytes, ModelCatalogue.convertedBytes(.b3, .q6))
        XCTAssertEqual(t.downloads(models).map(\.path), [ModelCatalogue.ditFile(.b3).path])
    }
}

final class ModelInstallerTests: XCTestCase {
    func installer(_ root: URL, fail: Bool = false) throws -> (ModelInstaller, FakeDownloader, Paths) {
        var paths = Paths.testing(home: root); paths.mlxEngine = try fakeConvertEngine(root.appendingPathComponent("bin"), fail: fail)
        let d = FakeDownloader()
        let inst = ModelInstaller(paths: paths, downloader: d)
        let dit = try FakeDownloader.file(ModelCatalogue.ditFile(.b3).path, bytes: 3000)
        let vae = try FakeDownloader.file(ModelCatalogue.vaeFile.path, bytes: 2000)
        let hone = try ModelCatalogue.honeFiles.map { try FakeDownloader.file($0.path, bytes: 500) }
        inst.downloads = { t, m in
            switch t { case .seedvr2: [dit] + (m.vaeInstalled ? [] : [vae]); case .hone: hone }
        }
        return (inst, d, paths)
    }

    func testInstallsConvertsVerifiesAndDeletesTheOriginals() async throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let (inst, d, paths) = try installer(root)
        let phases = PhaseLog()
        try await inst.install(.seedvr2(.b3, .q6), freeBytes: 1 << 40) { phases.add($0) }
        let m = paths.models
        XCTAssertTrue(m.ditInstalled(.b3, .q6)); XCTAssertTrue(m.vaeInstalled); XCTAssertEqual(m.precisions(for: .b3), [.q6])
        XCTAssertFalse(FileManager.default.fileExists(atPath: m.downloadsDir.path), "originals deleted")
        XCTAssertEqual(phases.distinct, [.checkingDisk, .downloading, .converting, .verifying, .cleaningUp, .completed])
        XCTAssertEqual(try ModelManifest.load(folder: m.vaeFolder).files.map(\.path), ["vae.safetensors"])
        XCTAssertEqual(try ModelManifest.load(folder: m.vaeFolder).source?.revision, ModelCatalogue.seedvr2Source.revision)
        XCTAssertEqual(try ModelManifest.load(folder: m.ditFolder(.b3, .q6)).bits, 6)
        // a second precision reuses the shared VAE: only the DiT is downloaded
        try await inst.install(.seedvr2(.b3, .q8), freeBytes: 1 << 40)
        XCTAssertEqual(d.requested.last, [ModelCatalogue.ditFile(.b3).path])
        XCTAssertEqual(m.precisions(for: .b3), [.q8, .q6])
        // removing both precisions removes the shared VAE with the last model
        try m.remove(.b3, .q8); XCTAssertTrue(m.vaeInstalled)
        try m.remove(.b3, .q6); XCTAssertFalse(m.vaeInstalled)
    }

    func testCancelledDownloadKeepsThePartAndTheNextInstallResumes() async throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let (inst, d, paths) = try installer(root)
        d.stopAt = ModelCatalogue.ditFile(.b3).path
        do { try await inst.install(.seedvr2(.b3, .q8), freeBytes: 1 << 40); XCTFail("expected cancel") } catch {
            XCTAssertEqual(error as? InstallError, .cancelled)
        }
        let part = HFDownloader.partURL(paths.models.downloadsDir.appendingPathComponent("seedvr2-3b-q8/\(ModelCatalogue.ditFile(.b3).path)"))
        XCTAssertEqual((try? Data(contentsOf: part))?.count, 1500, "the .part stays")
        XCTAssertFalse(paths.models.ditInstalled(.b3, .q8))
        try await inst.install(.seedvr2(.b3, .q8), freeBytes: 1 << 40)
        XCTAssertTrue(paths.models.ditInstalled(.b3, .q8))
        XCTAssertFalse(FileManager.default.fileExists(atPath: part.path))
    }

    func testFailedConversionInstallsNothingAndKeepsTheDownload() async throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let (inst, _, paths) = try installer(root, fail: true)
        do { try await inst.install(.seedvr2(.b3, .q6), freeBytes: 1 << 40); XCTFail("expected failure") } catch {
            XCTAssertTrue(error.localizedDescription.contains("Conversion failed: checkpoint keys differ"), error.localizedDescription)
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: paths.models.ditFolder(.b3, .q6).path))
        XCTAssertEqual(paths.models.precisions(for: .b3), [])
        XCTAssertTrue(FileManager.default.fileExists(atPath: paths.models.downloadsDir.appendingPathComponent("seedvr2-3b-q6").path), "kept for a retry")
    }

    func testNotEnoughDiskRefusesBeforeDownloading() async throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let (inst, d, _) = try installer(root)
        do { try await inst.install(.seedvr2(.b7, .q8), freeBytes: 1_000_000); XCTFail("expected refusal") } catch {
            guard case .insufficientDiskSpace? = error as? InstallError else { return XCTFail("\(error)") }
            XCTAssertTrue(error.localizedDescription.contains("GB needed"))
        }
        XCTAssertTrue(d.requested.isEmpty)
    }

    func testHoneInstallsAndAWrongChecksumIsRefused() async throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let (inst, _, paths) = try installer(root)
        try await inst.ensureHone()
        XCTAssertTrue(paths.models.honeInstalled)
        XCTAssertEqual(try ModelManifest.load(folder: paths.models.honeFolder).licence, "BSD-3-Clause")
        try await inst.ensureHone()                       // already installed: nothing to do
        // a file whose bytes do not match the pinned SHA-256 never counts as installed
        try FileManager.default.removeItem(at: paths.models.honeFolder)
        let bad = ModelCatalogue.honeFiles.map { HFFile($0.path, bytes: 500, sha256: String(repeating: "0", count: 64)) }
        inst.downloads = { _, _ in bad }
        do { try await inst.ensureHone(); XCTFail("expected verification failure") } catch {
            guard case .verificationFailed? = error as? InstallError else { return XCTFail("\(error)") }
        }
        XCTAssertFalse(paths.models.honeInstalled)
    }

    func testProgressFractionIsMonotonicAcrossPhases() {
        var p = InstallProgress(target: .seedvr2(.b3, .q6), phase: .downloading)
        p.downloadTotalBytes = 100; p.downloadedBytes = 50
        let a = p.overallFraction
        p.phase = .converting; p.convertTotal = 10; p.convertDone = 5
        let b = p.overallFraction
        p.phase = .verifying; p.verifyFraction = 0.5
        let c = p.overallFraction
        p.phase = .completed
        XCTAssertLessThan(a, b); XCTAssertLessThan(b, c); XCTAssertEqual(p.overallFraction, 1)
    }
}

@MainActor
final class HoneAutoInstallTests: XCTestCase {
    /// The first Hone step installs Hone (here with a fake downloader) before the engine runs.
    func testFirstHoneStepInstallsTheWeights() async throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        var paths = Paths.testing(home: root)
        let script = """
        #!/bin/sh
        tr -d '\\\\' < "$1" | grep -q '"weights" : "\(root.path)/models/hone"' || { echo '{"event":"error","message":"no hone weights param"}'; exit 1; }
        echo '{"event":"error","message":"stop after the check"}'; exit 1
        """
        let eng = root.appendingPathComponent("eng.sh")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try script.write(to: eng, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: eng.path)
        paths.mlxEngine = eng
        let q = QueueController(paths: paths)
        q.freeMemoryGB = { 999 }; q.jetsamLookup = { _, _ in false }
        let inst = ModelInstaller(paths: paths, downloader: FakeDownloader())
        let hone = try ModelCatalogue.honeFiles.map { try FakeDownloader.file($0.path, bytes: 400) }
        inst.downloads = { _, _ in hone }
        q.installer = inst
        XCTAssertFalse(paths.models.honeInstalled)
        let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 21, duration: 1)
        try q.store.save(Job(id: "h1", shotPath: "/x.mov", info: info, pipeline: [.hone()], order: 1))
        q.loadFromDisk()
        q.start(); await q.waitUntilIdle()
        XCTAssertTrue(paths.models.honeInstalled, "installed by the first Hone step")
        XCTAssertEqual(q.job("h1")?.error, "stop after the check", "the engine got the weights folder in its params")
    }
}

final class PhaseLog: @unchecked Sendable {
    private let lock = NSLock()
    private var phases: [InstallPhase] = []
    func add(_ p: InstallProgress) { lock.withLock { if phases.last != p.phase { phases.append(p.phase) } } }
    var distinct: [InstallPhase] { lock.withLock { phases } }
}
