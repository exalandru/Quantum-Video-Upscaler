import XCTest
@testable import QVUCore

private func tmp() -> URL { FileManager.default.temporaryDirectory.appendingPathComponent("qvu-rel-\(UUID().uuidString)") }

/// Writes the files it is asked for (content = `payload["<repo>/<path>"]`, else bytes derived from the file name), optionally stopping
/// half-way through one of them like a cancelled download (the `.part` stays). No network.
final class FakeDownloader: FileDownloading, @unchecked Sendable {
    var stopAt: String?
    var requested: [[String]] = []
    var repos: [String] = []
    var payload: [String: Data] = [:]
    static func content(_ f: String, _ n: Int64) -> Data { Data((0 ..< Int(n)).map { UInt8(truncatingIfNeeded: $0 &+ f.utf8.count) }) }
    static func file(_ path: String, bytes: Int64) throws -> HFFile { try file(path, data: content(path, bytes)) }
    static func file(_ path: String, data d: Data) throws -> HFFile {
        let u = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-fake-\(UUID().uuidString)")
        try d.write(to: u); defer { try? FileManager.default.removeItem(at: u) }
        return HFFile(path, bytes: Int64(d.count), sha256: try WeightVerifier.sha256(of: u))
    }
    /// A folder published in the repository of `p` (`<folder>/<weights>` + its `qvu-model.json`, as
    /// tools/publish-seedvr2-weights.sh writes them; `m == nil`: the VAE); `manifestBits` makes the manifest lie about the precision.
    func published(_ m: SeedModel?, _ p: SeedPrecision, manifestBits: Int? = nil, bytes: Int64 = 3000) throws -> [HFFile] {
        let folder = m.map(InstalledModels.folderName) ?? "seedvr2-vae"
        let name = m == nil ? InstalledModels.vaeName : InstalledModels.ditName
        let w = try Self.file("\(folder)/\(name)", bytes: bytes)
        let man = ModelManifest(formatVersion: 1, kind: m == nil ? "seedvr2-vae" : "seedvr2-dit", model: m?.rawValue,
                                bits: m == nil ? nil : (manifestBits ?? p.bits), groupSize: m == nil ? nil : 64,
                                source: .init(repo: "ByteDance-Seed/SeedVR2-3B", revision: "rev", file: "x.pth", sha256: nil),
                                files: [.init(path: name, bytes: w.bytes, sha256: w.sha256)], totalBytes: w.bytes, licence: "Apache-2.0")
        let e = JSONEncoder(); e.outputFormatting = [.sortedKeys]
        let mf = try Self.file("\(folder)/\(InstalledModels.manifestName)", data: try e.encode(man))
        payload["\(ModelCatalogue.seedvr2Source(p).repo)/\(mf.path)"] = try e.encode(man)
        return [w, mf]
    }
    func download(source: HFSource, files: [HFFile], into dir: URL, onProgress: (@Sendable (DownloadProgress) -> Void)?) async throws {
        requested.append(files.map(\.path)); repos.append(source.repo)
        for (i, f) in files.enumerated() {
            let final = dir.appendingPathComponent(f.path)
            try FileManager.default.createDirectory(at: final.deletingLastPathComponent(), withIntermediateDirectories: true)
            if FileManager.default.fileExists(atPath: final.path) { continue }
            let part = HFDownloader.partURL(final)
            var have = (try? Data(contentsOf: part)) ?? Data()
            let all = payload["\(source.repo)/\(f.path)"] ?? Self.content(f.path, f.bytes)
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
        for s in ["Apache License", "BSD 3-Clause", "exalandru/seedvr2-8bit-mlx", "ByteDance-Seed/SeedVR2-7B", "mlx-community/Real-ESRGAN-general-x4v3", "ByteDance",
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
        XCTAssertEqual(ModelCatalogue.seedvr2Source(.q8).repo, "exalandru/seedvr2-8bit-mlx")
        XCTAssertEqual(ModelCatalogue.seedvr2Source(.q6).repo, "exalandru/seedvr2-6bit-mlx")
        for p in SeedPrecision.allCases { XCTAssertEqual(ModelCatalogue.seedvr2Source(p).revision.count, 40, "pinned to a commit") }
        XCTAssertEqual(InstallTarget.seedvr2(.b7, .q6).source, ModelCatalogue.seedvr2Source(.q6))
        XCTAssertEqual(ModelCatalogue.honeSource, HFSource(repo: "mlx-community/Real-ESRGAN-general-x4v3", revision: "e9a382fa779f227abf65ad49d4e5b90c1202d683"))
        XCTAssertEqual(ModelCatalogue.ditFiles(.b7sharp, .q6).map(\.path), ["seedvr2-7b-sharp/dit.safetensors", "seedvr2-7b-sharp/qvu-model.json"])
        XCTAssertEqual(ModelCatalogue.vaeFiles.map(\.path), ["seedvr2-vae/vae.safetensors", "seedvr2-vae/qvu-model.json"])
        for m in SeedModel.allCases {
            for p in SeedPrecision.allCases { for f in ModelCatalogue.ditFiles(m, p) { XCTAssertEqual(f.sha256.count, 64); XCTAssertGreaterThan(f.bytes, 0) } }
            XCTAssertLessThan(ModelCatalogue.ditBytes(m, .q6), ModelCatalogue.ditBytes(m, .q8))
        }
        XCTAssertNotEqual(ModelCatalogue.ditFiles(.b7, .q8)[0].sha256, ModelCatalogue.ditFiles(.b7sharp, .q8)[0].sha256)
        XCTAssertEqual(ModelCatalogue.honeFiles.map(\.path), ["model.safetensors", "model_wdn.safetensors"])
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
        XCTAssertEqual(c.downloadBytes, ModelCatalogue.ditBytes(.b3, .q6) + ModelCatalogue.vaeBytes)
        XCTAssertEqual(c.resultBytes, c.downloadBytes, "the downloads are moved into place")
        XCTAssertEqual(c.neededBytes, c.downloadBytes)
        XCTAssertTrue(c.hasEnoughSpace)
        XCTAssertFalse(InstallDiskCheck.evaluate(t, models: models, freeBytes: 1_000_000_000).hasEnoughSpace)
        // a .part on disk counts as downloaded
        let work = models.downloadsDir.appendingPathComponent(t.id)
        let dit = work.appendingPathComponent(ModelCatalogue.ditFiles(.b3, .q6)[0].path)
        try FileManager.default.createDirectory(at: dit.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(count: 1000).write(to: HFDownloader.partURL(dit))
        XCTAssertEqual(InstallDiskCheck.evaluate(t, models: models, freeBytes: 0).downloadBytes, c.downloadBytes - 1000)
        // with the VAE installed it is neither downloaded nor counted again
        try makeWeights(models: models, model: .b7, precisions: [.q8])
        c = InstallDiskCheck.evaluate(t, models: models, freeBytes: 0)
        XCTAssertEqual(c.downloadBytes, ModelCatalogue.ditBytes(.b3, .q6) - 1000)
        XCTAssertEqual(c.resultBytes, ModelCatalogue.ditBytes(.b3, .q6))
        XCTAssertEqual(t.downloads(models), ModelCatalogue.ditFiles(.b3, .q6))
    }
}

final class ModelInstallerTests: XCTestCase {
    /// An installer whose downloads are small published folders: 3B at q8 and q6, the VAE, Hone. `lie` publishes a 3B q8
    /// folder whose manifest says 6-bit.
    func installer(_ root: URL, lie: Bool = false) throws -> (ModelInstaller, FakeDownloader, Paths) {
        let paths = Paths.testing(home: root)
        let d = FakeDownloader()
        let inst = ModelInstaller(paths: paths, downloader: d)
        let q8 = try d.published(.b3, .q8, manifestBits: lie ? 6 : nil), q6 = try d.published(.b3, .q6, bytes: 2500)
        let vae8 = try d.published(nil, .q8, bytes: 2000), vae6 = try d.published(nil, .q6, bytes: 2000)
        let hone = try ModelCatalogue.honeFiles.map { try FakeDownloader.file($0.path, bytes: 500) }
        inst.downloads = { t, m in
            switch t { case .seedvr2(_, let p): (p == .q8 ? q8 : q6) + (m.vaeInstalled ? [] : (p == .q8 ? vae8 : vae6)); case .hone: hone }
        }
        return (inst, d, paths)
    }

    func testInstallsVerifiesAndDeletesTheDownloads() async throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let (inst, d, paths) = try installer(root)
        let phases = PhaseLog()
        try await inst.install(.seedvr2(.b3, .q6), freeBytes: 1 << 40) { phases.add($0) }
        let m = paths.models
        XCTAssertTrue(m.ditInstalled(.b3, .q6)); XCTAssertTrue(m.vaeInstalled); XCTAssertEqual(m.precisions(for: .b3), [.q6])
        XCTAssertFalse(FileManager.default.fileExists(atPath: m.downloadsDir.path), "download folder deleted")
        XCTAssertEqual(phases.distinct, [.checkingDisk, .downloading, .verifying, .cleaningUp, .completed])
        XCTAssertEqual(d.repos, ["exalandru/seedvr2-6bit-mlx"])
        XCTAssertEqual(try ModelManifest.load(folder: m.vaeFolder).files.map(\.path), ["vae.safetensors"])
        XCTAssertEqual(try ModelManifest.load(folder: m.ditFolder(.b3, .q6)).bits, 6)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: m.ditFolder(.b3, .q6).path).sorted(), ["dit.safetensors", "qvu-model.json"])
        // a second precision comes from the other repository and reuses the shared VAE: only the DiT is downloaded
        try await inst.install(.seedvr2(.b3, .q8), freeBytes: 1 << 40)
        XCTAssertEqual(d.requested.last, ["seedvr2-3b/dit.safetensors", "seedvr2-3b/qvu-model.json"])
        XCTAssertEqual(d.repos.last, "exalandru/seedvr2-8bit-mlx")
        XCTAssertEqual(m.precisions(for: .b3), [.q8, .q6])
        // removing both precisions removes the shared VAE with the last model
        try m.remove(.b3, .q8); XCTAssertTrue(m.vaeInstalled)
        try m.remove(.b3, .q6); XCTAssertFalse(m.vaeInstalled)
    }

    func testRemoveFreesTheFolderAndTheSharedVAEWithTheLastModel() throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let m = InstalledModels(root: root)
        try makeWeights(models: m, model: .b3, precisions: [.q8, .q6]); try makeHone(models: m)
        let dit = InstalledModels.folderBytes(m.ditFolder(.b3, .q8)), vae = InstalledModels.folderBytes(m.vaeFolder)
        XCTAssertEqual(m.bytesFreed(by: .seedvr2(.b3, .q8)), dit, "another precision stays: the VAE stays")
        try m.remove(.seedvr2(.b3, .q8))
        XCTAssertEqual(m.precisions(for: .b3), [.q6]); XCTAssertTrue(m.vaeInstalled)
        XCTAssertEqual(m.bytesFreed(by: .seedvr2(.b3, .q6)), InstalledModels.folderBytes(m.ditFolder(.b3, .q6)) + vae, "the last one takes the VAE")
        try m.remove(.seedvr2(.b3, .q6))
        XCTAssertFalse(m.vaeInstalled); XCTAssertEqual(m.available.count, 0)
        XCTAssertGreaterThan(m.bytesFreed(by: .hone), 0)
        try m.remove(.hone); XCTAssertFalse(m.honeInstalled)
        XCTAssertEqual(m.bytesFreed(by: .hone), 0)
    }

    func testCancelledDownloadKeepsThePartAndTheNextInstallResumes() async throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let (inst, d, paths) = try installer(root)
        d.stopAt = "seedvr2-3b/dit.safetensors"
        do { try await inst.install(.seedvr2(.b3, .q8), freeBytes: 1 << 40); XCTFail("expected cancel") } catch {
            XCTAssertEqual(error as? InstallError, .cancelled)
        }
        let part = HFDownloader.partURL(paths.models.downloadsDir.appendingPathComponent("seedvr2-3b-q8/seedvr2-3b/dit.safetensors"))
        XCTAssertEqual((try? Data(contentsOf: part))?.count, 1500, "the .part stays")
        XCTAssertFalse(paths.models.ditInstalled(.b3, .q8))
        try await inst.install(.seedvr2(.b3, .q8), freeBytes: 1 << 40)
        XCTAssertTrue(paths.models.ditInstalled(.b3, .q8))
        XCTAssertFalse(FileManager.default.fileExists(atPath: part.path))
    }

    func testAManifestForAnotherPrecisionInstallsNothing() async throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let (inst, _, paths) = try installer(root, lie: true)
        do { try await inst.install(.seedvr2(.b3, .q8), freeBytes: 1 << 40); XCTFail("expected failure") } catch {
            guard case .verificationFailed? = error as? InstallError else { return XCTFail("\(error)") }
            XCTAssertTrue(error.localizedDescription.contains("expected 3b 8-bit"), error.localizedDescription)
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: paths.models.ditFolder(.b3, .q8).path))
        XCTAssertFalse(paths.models.vaeInstalled, "the VAE moved in by this install goes too")
        XCTAssertEqual(paths.models.precisions(for: .b3), [])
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
        p.downloadedBytes = 100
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
