import Foundation

/// Weight precision of the SeedVR2 DiT: MLX affine quantisation of the block Linear weights, group size 64, converted on this Mac
/// from the official fp16 checkpoint (the VAE is always fp16).
public enum SeedPrecision: String, Codable, Sendable, CaseIterable {
    case q8, q6
    public var bits: Int { self == .q8 ? 8 : 6 }
    public var label: String { rawValue }
    public init?(bits: Int) { switch bits { case 8: self = .q8; case 6: self = .q6; default: return nil } }
}

// MARK: - Catalogue (what can be installed, pinned to a revision; nothing is published by QVU)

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
    public static let seedvr2Source = HFSource(repo: "numz/SeedVR2_comfyUI", revision: "09ced71023636e9bc8cdf9cdecfb2625d1e691e8")
    public static let honeSource = HFSource(repo: "mlx-community/Real-ESRGAN-general-x4v3", revision: "e9a382fa779f227abf65ad49d4e5b90c1202d683")

    public static let seedvr2Licence = Licence(name: "Apache-2.0", holder: "ByteDance Seed (SeedVR2), fp16 repack by numz",
                                               url: URL(string: "https://huggingface.co/numz/SeedVR2_comfyUI")!)
    public static let honeLicence = Licence(name: "BSD-3-Clause", holder: "Xintao Wang (Real-ESRGAN), MLX conversion by mlx-community",
                                            url: URL(string: "https://huggingface.co/mlx-community/Real-ESRGAN-general-x4v3")!)

    /// The official fp16 DiT checkpoint of a model (numz/SeedVR2_comfyUI at the pinned revision).
    public static func ditFile(_ m: SeedModel) -> HFFile {
        switch m {
        case .b3: HFFile("seedvr2_ema_3b_fp16.safetensors", bytes: 6_783_018_808, sha256: "2fd0e03a3dad24e07086750360727ca437de4ecd456f769856e960ae93e2b304")
        case .b7: HFFile("seedvr2_ema_7b_fp16.safetensors", bytes: 16_479_334_424, sha256: "7b8241aa957606ab6cfb66edabc96d43234f9819c5392b44d2492d9f0b0bbe4a")
        case .b7sharp: HFFile("seedvr2_ema_7b_sharp_fp16.safetensors", bytes: 16_479_334_424, sha256: "20a93e01ff24beaeebc5de4e4e5be924359606c356c9c51509fba245bd2d77dd")
        }
    }
    /// The VAE all three models share (installed once, copied unchanged).
    public static let vaeFile = HFFile("ema_vae_fp16.safetensors", bytes: 501_324_814, sha256: "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1")
    /// Hone (Real-ESRGAN general x4v3 + its denoise twin), MLX fp16, used unchanged.
    public static let honeFiles = [
        HFFile("model.safetensors", bytes: 2_434_666, sha256: "86f4714b7420203457f2b70a24ee52640098acb2b3fc4ceb5eab120de96b4265"),
        HFFile("model_wdn.safetensors", bytes: 2_434_666, sha256: "f321fe29403f2e424baff83fd7aa37c039a86289108902fbea3dea65cdbe89a8"),
    ]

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

    /// Size of the converted DiT file (measured: `qvu-engine convert` on the pinned checkpoints).
    public static func convertedBytes(_ m: SeedModel, _ p: SeedPrecision) -> Int64 {
        switch (m, p) {
        case (.b3, .q8): 3_660_684_472
        case (.b3, .q6): 2_828_049_400
        case (_, .q8): 8_835_278_576
        case (_, .q6): 6_796_846_712
        }
    }
}

// MARK: - Installed models on disk

/// `<models>/` layout (one `qvu-model.json` manifest per folder, SHA-256 + size of each file):
///
///     seedvr2-3b/q8/dit.safetensors, seedvr2-3b/q6/…, seedvr2-7b/…, seedvr2-7b-sharp/…   converted DiT, one folder per precision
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

    /// Precisions that can run (converted DiT plus the shared VAE).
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
}

// MARK: - Manifest (qvu-model.json)

/// The manifest of an installed folder (written by `qvu-engine convert` for a DiT, by the installer for the VAE and Hone).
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
            case .notInstalled(let m): return "SeedVR2 \(m) is not installed. Install it from Models… in the toolbar (it downloads the official weights and converts them on this Mac)."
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
