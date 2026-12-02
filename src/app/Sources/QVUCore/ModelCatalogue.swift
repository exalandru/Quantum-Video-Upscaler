import Foundation

/// Weight precision of the SeedVR2 DiT: MLX affine quantisation of the block Linear weights, group size 64, converted from the
/// official ByteDance checkpoints by `tools/publish-seedvr2-weights.sh` (the VAE is always fp16).
public enum SeedPrecision: String, Codable, Sendable, CaseIterable {
    case q8, q6
    public var bits: Int { self == .q8 ? 8 : 6 }
    public var label: String { rawValue }
    public init?(bits: Int) { switch bits { case 8: self = .q8; case 6: self = .q6; default: return nil } }
}

// MARK: - Catalogue (what can be installed, pinned to a revision)

/// One file of a Hugging Face repository at a pinned revision, with its LFS SHA-256 and size.
public struct HFFile: Equatable, Sendable {
    public var path: String
    public var bytes: Int64
    public var sha256: String
    public init(_ path: String, bytes: Int64, sha256: String) { self.path = path; self.bytes = bytes; self.sha256 = sha256 }
}

public struct HFSource: Equatable, Sendable {
    public var repo: String
    public var revision: String
    public var url: URL { URL(string: "https://huggingface.co/\(repo)/tree/\(revision)")! }
}

public struct Licence: Equatable, Sendable {
    public var name: String
    public var holder: String
    public var url: URL
}

public enum ModelCatalogue {
    /// QVU's SeedVR2 repositories, one per precision: the official ByteDance checkpoints (ByteDance-Seed/SeedVR2-3B and -7B)
    /// converted by `tools/publish-seedvr2-weights.sh`. Each holds `seedvr2-3b/`, `seedvr2-7b/`, `seedvr2-7b-sharp/`
    /// (`dit.safetensors` + `qvu-model.json`) and `seedvr2-vae/` (`vae.safetensors` + `qvu-model.json`, the same in both); a
    /// folder is installed as is.
    public static func seedvr2Source(_ p: SeedPrecision) -> HFSource {
        switch p {
        case .q8: HFSource(repo: "exalandru/seedvr2-8bit-mlx", revision: "df361a971c9edf5da29e283cf3aa44c1d6b4fe71")
        case .q6: HFSource(repo: "exalandru/seedvr2-6bit-mlx", revision: "2cbb1b3c9eec40d78676d61bfbaba55299e841e1")
        }
    }
    public static let honeSource = HFSource(repo: "mlx-community/Real-ESRGAN-general-x4v3", revision: "e9a382fa779f227abf65ad49d4e5b90c1202d683")

    public static let seedvr2Licence = Licence(name: "Apache-2.0", holder: "ByteDance Seed (SeedVR2), MLX conversion by exalandru",
                                               url: URL(string: "https://github.com/ByteDance-Seed/SeedVR")!)
    public static let honeLicence = Licence(name: "BSD-3-Clause", holder: "Xintao Wang (Real-ESRGAN), MLX conversion by mlx-community",
                                            url: URL(string: "https://huggingface.co/mlx-community/Real-ESRGAN-general-x4v3")!)

    /// The DiT of a model at a precision: its folder in the precision's repository (weights, then the manifest).
    public static func ditFiles(_ m: SeedModel, _ p: SeedPrecision) -> [HFFile] {
        let f = InstalledModels.folderName(m)
        let (dit, manifest): ((Int64, String), (Int64, String)) = switch (m, p) {
        case (.b3, .q8): ((3_660_684_464, "2d0a358c119314715ddd078392f279d4a7c03a9ea42cfd921358a7c3f143c5f4"), (692, "ae16730377a0139c1e39c2e2f435dd53bdb73d902dbd8104287bc5b52f39f841"))
        case (.b3, .q6): ((2_828_049_392, "0b6192835206d652b6d6b2ae5c3b8389c1853eb14c4e1e111a498ec9a6f7bd06"), (692, "7ad3ccf70cff19e95034e46686c941fc6d9bf1a8f338ea232144a3a039f63167"))
        case (.b7, .q8): ((8_835_278_560, "6092ae44bb1fd513e20c5abd70dea88cd5bd0074aa6b611352ab701d40e9bd97"), (692, "370d384893892cdb239a661358033282e0c761c22de01b09252919c422639b2d"))
        case (.b7, .q6): ((6_796_846_688, "f0109b740515bcc70fed245efc2b9405eb4feab3892f84852752b5290aedf40d"), (692, "9095507c00c2e0cc5708cf5e8b255523b6415bba2aeaf480c7760e88bc93a297"))
        case (.b7sharp, .q8): ((8_835_278_568, "0a2d024cd5a3600f3602abdb4a2a99645dd2a00f697048726717111e04798913"), (704, "438f0e5c339647cfcecbbf30f1f67da26754a1f718b149e8afdfa8d92d33b15c"))
        case (.b7sharp, .q6): ((6_796_846_696, "3a6a09f4458412c8b8f44061b8ab06a419ad6b045f2b2fb30c61235746aec21f"), (704, "edbfeec734695362ab5e14c954631450117388e5075a701c6642c85b4e3c89fa"))
        }
        return [HFFile("\(f)/\(InstalledModels.ditName)", bytes: dit.0, sha256: dit.1),
                HFFile("\(f)/\(InstalledModels.manifestName)", bytes: manifest.0, sha256: manifest.1)]
    }
    /// The VAE all three models share (installed once, from the repository of the first precision installed).
    public static let vaeFiles = [
        HFFile("seedvr2-vae/vae.safetensors", bytes: 501_324_870, sha256: "fe73f001f4be80912577aa190fea88cce161787eff5ad08af27c4233c6d04a91"),
        HFFile("seedvr2-vae/qvu-model.json", bytes: 526, sha256: "f8e485623867ab18f845a8c81866cfb156657abd3ccbeeff49730a962f0d889f"),
    ]
    /// Hone (Real-ESRGAN general x4v3 + its denoise twin), MLX fp16, used unchanged.
    public static let honeFiles = [
        HFFile("model.safetensors", bytes: 2_434_666, sha256: "86f4714b7420203457f2b70a24ee52640098acb2b3fc4ceb5eab120de96b4265"),
        HFFile("model_wdn.safetensors", bytes: 2_434_666, sha256: "f321fe29403f2e424baff83fd7aa37c039a86289108902fbea3dea65cdbe89a8"),
    ]

    public static func ditBytes(_ m: SeedModel, _ p: SeedPrecision) -> Int64 { ditFiles(m, p).reduce(0) { $0 + $1.bytes } }
    public static var vaeBytes: Int64 { vaeFiles.reduce(0) { $0 + $1.bytes } }

    /// Peak footprint of the DiT phase (engine `dit_peak_gb`) of the reference job, SeedVR2 ×2 of face closeup 480p, 21 frames
    /// (1708x960), measured with the converted files. 7B is the 7B sharp measurement (same architecture and file sizes).
    public static func ditPhasePeakGB(_ m: SeedModel, _ p: SeedPrecision) -> Double {
        switch (m, p) {
        case (.b3, .q8): 11.3
        case (.b3, .q6): 9.7
        case (_, .q8): 16.4
        case (_, .q6): 13.8
        }
    }
}

// MARK: - Installed models on disk

/// `<models>/` layout (one `qvu-model.json` manifest per folder, SHA-256 + size of each file):
///
///     seedvr2-3b/q8/dit.safetensors, seedvr2-3b/q6/…, seedvr2-7b/…, seedvr2-7b-sharp/…   quantised DiT, one folder per precision
///     seedvr2-vae/vae.safetensors                                                            the shared VAE (fp16, unchanged)
///     hone/model.safetensors, hone/model_wdn.safetensors                                     Real-ESRGAN (MLX fp16, unchanged)
///     .downloads/<install id>/<file>[.part]                                                  resumable downloads (deleted after install)
public struct InstalledModels: Equatable, Sendable {
    public var root: URL
    public init(root: URL) { self.root = root }

    public static let manifestName = "qvu-model.json"
    public static let ditName = "dit.safetensors"
    public static let vaeName = "vae.safetensors"

    public static func folderName(_ m: SeedModel) -> String { "seedvr2-\(m.rawValue.replacingOccurrences(of: "_", with: "-"))" }
    public func ditFolder(_ m: SeedModel, _ p: SeedPrecision) -> URL { root.appendingPathComponent(Self.folderName(m)).appendingPathComponent(p.rawValue) }
    public func dit(_ m: SeedModel, _ p: SeedPrecision) -> URL { ditFolder(m, p).appendingPathComponent(Self.ditName) }
    public var vaeFolder: URL { root.appendingPathComponent("seedvr2-vae") }
    public var vae: URL { vaeFolder.appendingPathComponent(Self.vaeName) }
    public var honeFolder: URL { root.appendingPathComponent("hone") }
    public var downloadsDir: URL { root.appendingPathComponent(".downloads") }

    static func exists(_ u: URL) -> Bool { FileManager.default.fileExists(atPath: u.path) }
    static func hasManifest(_ folder: URL) -> Bool { exists(folder.appendingPathComponent(manifestName)) }

    public var vaeInstalled: Bool { Self.exists(vae) && Self.hasManifest(vaeFolder) }
    public func ditInstalled(_ m: SeedModel, _ p: SeedPrecision) -> Bool { Self.exists(dit(m, p)) && Self.hasManifest(ditFolder(m, p)) }
    public var honeInstalled: Bool {
        ModelCatalogue.honeFiles.allSatisfy { Self.exists(honeFolder.appendingPathComponent($0.path)) } && Self.hasManifest(honeFolder)
    }

    /// Precisions that can run (quantised DiT plus the shared VAE).
    public func precisions(for m: SeedModel) -> [SeedPrecision] {
        guard vaeInstalled else { return [] }
        return SeedPrecision.allCases.filter { ditInstalled(m, $0) }
    }

    /// Models that can run, in the order of `SeedModel.allCases`.
    public var available: [(model: SeedModel, precisions: [SeedPrecision])] {
        SeedModel.allCases.compactMap { let p = precisions(for: $0); return p.isEmpty ? nil : ($0, p) }
    }

    public static func folderBytes(_ u: URL) -> Int64 {
        let files = (try? FileManager.default.contentsOfDirectory(at: u, includingPropertiesForKeys: [.fileSizeKey])) ?? []
        return files.reduce(0) { $0 + Int64((try? $1.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0) }
    }
    public func bytes(for m: SeedModel) -> Int64 { SeedPrecision.allCases.reduce(0) { $0 + Self.folderBytes(ditFolder(m, $1)) } }
    public var totalBytes: Int64 {
        SeedModel.allCases.reduce(0) { $0 + bytes(for: $1) } + Self.folderBytes(vaeFolder) + Self.folderBytes(honeFolder)
    }

    /// Removes one installed precision; the shared VAE goes when no SeedVR2 model is left.
    public func remove(_ m: SeedModel, _ p: SeedPrecision) throws {
        let fm = FileManager.default
        if Self.exists(ditFolder(m, p)) { try fm.removeItem(at: ditFolder(m, p)) }
        let parent = ditFolder(m, p).deletingLastPathComponent()
        if (try? fm.contentsOfDirectory(atPath: parent.path))?.filter({ !$0.hasPrefix(".") }).isEmpty == true { try? fm.removeItem(at: parent) }
        if SeedModel.allCases.allSatisfy({ mm in SeedPrecision.allCases.allSatisfy { !ditInstalled(mm, $0) } }), Self.exists(vaeFolder) {
            try fm.removeItem(at: vaeFolder)
        }
    }

    /// Removes an installed target (a SeedVR2 precision, with the shared VAE when it is the last one; or Hone).
    public func remove(_ t: InstallTarget) throws {
        switch t {
        case .seedvr2(let m, let p): try remove(m, p)
        case .hone: if Self.exists(honeFolder) { try FileManager.default.removeItem(at: honeFolder) }
        }
    }

    /// Bytes that removing `t` frees: its folder, plus the shared VAE when no other SeedVR2 precision stays installed.
    public func bytesFreed(by t: InstallTarget) -> Int64 {
        switch t {
        case .hone: return Self.folderBytes(honeFolder)
        case .seedvr2(let m, let p):
            let others = SeedModel.allCases.contains { mm in SeedPrecision.allCases.contains { (mm, $0) != (m, p) && ditInstalled(mm, $0) } }
            return Self.folderBytes(ditFolder(m, p)) + (others ? 0 : Self.folderBytes(vaeFolder))
        }
    }
}

// MARK: - Manifest (qvu-model.json)

/// The manifest of an installed folder (downloaded with a SeedVR2 DiT or VAE, written by `qvu-engine convert` and
/// `tools/publish-seedvr2-weights.sh`; written by the installer for Hone).
public struct ModelManifest: Codable, Equatable, Sendable {
    public struct File: Codable, Equatable, Sendable { public var path: String; public var bytes: Int64; public var sha256: String }
    public struct Source: Codable, Equatable, Sendable { public var repo: String; public var revision: String; public var file: String?; public var sha256: String? }
    public var formatVersion: Int
    public var kind: String               // "seedvr2-dit" | "seedvr2-vae" | "hone"
    public var model: String?
    public var bits: Int?
    public var groupSize: Int?
    public var source: Source?
    public var files: [File]
    public var totalBytes: Int64?
    public var licence: String?

    public static func load(folder: URL) throws -> ModelManifest {
        let url = folder.appendingPathComponent(InstalledModels.manifestName)
        guard let d = try? Data(contentsOf: url) else {
            throw WeightIntegrityError(message: "\(InstalledModels.manifestName) is missing in \(folder.path); QVU will not run on unverified weights. Reinstall the model from Models…")
        }
        do { return try JSONDecoder().decode(ModelManifest.self, from: d) } catch {
            throw WeightIntegrityError(message: "\(url.path) is unreadable (\(error.localizedDescription)). Reinstall the model from Models…")
        }
    }

    public func write(folder: URL) throws {
        let e = JSONEncoder(); e.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        try JobStore.atomicWrite(e.encode(self), to: folder.appendingPathComponent(InstalledModels.manifestName))
    }
}

// MARK: - What a SeedVR2 stage runs on

/// What a SeedVR2 stage will really run on, after looking at the installed weights. SeedVR2 always runs on the MLX engine.
public struct EffectiveRuntime: Equatable, Sendable {
    public var precision: SeedPrecision
    /// Shown on the Precision control when the request could not be honoured.
    public var note: String?

    /// Key of the memory-calibration family: "mlx-q8" or "mlx-q6".
    public var family: String { "mlx-\(precision.rawValue)" }
    public var label: String { "MLX \(precision.label)" }
}

public enum RuntimeSelection {
    /// Why a SeedVR2 stage cannot run. There is no fallback engine: the step fails with this message.
    public enum Unavailable: Error, Equatable, LocalizedError {
        case notInstalled(model: String)
        case noEngine
        public var errorDescription: String? {
            switch self {
            case .notInstalled(let m): return "SeedVR2 \(m) is not installed. Install it from Models… in the toolbar (it downloads the weights from Hugging Face)."
            case .noEngine: return "MLX engine (qvu-engine) not found"
            }
        }
    }

    /// Resolve the requested precision against the installed weights. A precision that is not installed falls back to the other
    /// one (the note says so); a model with no weights at all, or a missing engine, throws.
    public static func resolve(_ p: SeedVR2Params, models: InstalledModels, engineAvailable: Bool = true) throws -> EffectiveRuntime {
        let have = models.precisions(for: p.model)
        if have.isEmpty { throw Unavailable.notInstalled(model: p.model.label) }
        if !engineAvailable { throw Unavailable.noEngine }
        if have.contains(p.precision) { return EffectiveRuntime(precision: p.precision, note: nil) }
        let other = have[0]
        return EffectiveRuntime(precision: other, note: "\(p.precision.label) is not installed: using \(other.label)")
    }
}
