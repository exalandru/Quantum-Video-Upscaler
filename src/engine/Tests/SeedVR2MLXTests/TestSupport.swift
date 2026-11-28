import Foundation
import MLX
import XCTest
@testable import SeedVR2MLX

enum Paths {
    /// Repository root (from this file's location).
    static let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().deletingLastPathComponent()
    /// Key tables derived from numz's model definition (commit 4490bd1): the contract of the loader and the converter.
    static func keyTable(_ arch: String) throws -> Set<String> {
        let f = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures/keys/\(arch).txt")
        return Set(try String(contentsOf: f, encoding: .utf8).split(separator: "\n").map(String.init))
    }
    /// The text embedding QVU bundles (src/app/Sources/QVUCore/Resources).
    static let textPos = repo.appendingPathComponent("src/app/Sources/QVUCore/Resources/text_pos.safetensors")
    /// Models installed by the app (`$QVU_HOME/models`, default ~/Library/Application Support/com.exalandru.qvu/models).
    static let installedModels: URL = {
        if let h = ProcessInfo.processInfo.environment["QVU_HOME"] { return URL(fileURLWithPath: h).appendingPathComponent("models") }
        return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/com.exalandru.qvu/models")
    }()
    /// An installed SeedVR2 model (smallest first) as engine params, or nil when none is installed.
    static func installedSeedParams() -> [String: String]? {
        let vae = installedModels.appendingPathComponent("seedvr2-vae/vae.safetensors")
        guard FileManager.default.fileExists(atPath: vae.path) else { return nil }
        for (model, folder) in [("3b", "seedvr2-3b"), ("7b_sharp", "seedvr2-7b-sharp"), ("7b", "seedvr2-7b")] {
            for q in ["q6", "q8"] {
                let dit = installedModels.appendingPathComponent("\(folder)/\(q)/dit.safetensors")
                if FileManager.default.fileExists(atPath: dit.path) {
                    return ["model": model, "precision": q, "dit": dit.path, "vae": vae.path, "text_pos": textPos.path]
                }
            }
        }
        return nil
    }

    static let vae = URL(fileURLWithPath: ProcessInfo.processInfo.environment["QVU_VAE"] ?? "/Volumes/Assets/QVU/models/SEEDVR2/ema_vae_fp16.safetensors")
    static let goldens = ProcessInfo.processInfo.environment["QVU_GOLDENS"] ?? "/Volumes/Assets/QVU/goldens"
    static func golden(_ case_: String, _ file: String) throws -> URL {
        let u = URL(fileURLWithPath: "\(goldens)/\(case_)/\(file)")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: u.path), "golden missing: \(u.path) (run tools/goldens/capture_all.sh)")
        return u
    }
}
