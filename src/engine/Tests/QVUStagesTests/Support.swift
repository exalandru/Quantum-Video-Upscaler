import Foundation
import XCTest
import MLX
@testable import QVUStages

enum Goldens {
    static let root = ProcessInfo.processInfo.environment["QVU_GOLDENS"] ?? "/Volumes/Assets/QVU/goldens"

    static func url(_ folder: String, _ file: String) throws -> URL {
        let u = URL(fileURLWithPath: "\(root)/\(folder)/\(file)")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: u.path), "golden missing: \(u.path) (the goldens are frozen and cannot be regenerated: restore /Volumes/Assets/QVU/goldens)")
        return u
    }

    static func npy(_ folder: String, _ file: String) throws -> NPYArray { try NPYArray.load(try url(folder, file)) }

    /// The reference's recorded stream summary of a golden case: the case's one dictionary with a `streams` array (found structurally,
    /// because the golden's key still carries the name of the retired tool the goldens were captured with).
    static func streamSummary(_ caseEntry: [String: Any]) -> [String: Any]? {
        caseEntry.values.compactMap { $0 as? [String: Any] }.first { $0["streams"] is [[String: Any]] }
    }

    static func meta(_ folder: String) throws -> [String: Any] {
        let d = try Data(contentsOf: try url(folder, "meta.json"))
        return try JSONSerialization.jsonObject(with: d) as! [String: Any]
    }
}

/// Hone weights for the tests: mlx-community/Real-ESRGAN-general-x4v3 at the revision the app pins, as the app installs them
/// (`$QVU_HONE_MODELS`, else `$QVU_HOME/models/hone`, else ~/Library/Application Support/com.exalandru.qvu/models/hone).
/// Skips with instructions when they are not installed.
enum HoneWeights {
    static let pinned = ["model.safetensors": "86f4714b7420203457f2b70a24ee52640098acb2b3fc4ceb5eab120de96b4265",
                         "model_wdn.safetensors": "f321fe29403f2e424baff83fd7aa37c039a86289108902fbea3dea65cdbe89a8"]
    static var dir: URL {
        let env = ProcessInfo.processInfo.environment
        if let d = env["QVU_HONE_MODELS"] { return URL(fileURLWithPath: d) }
        if let h = env["QVU_HOME"] { return URL(fileURLWithPath: h).appendingPathComponent("models/hone") }
        return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/com.exalandru.qvu/models/hone")
    }
    static func installed() throws -> URL {
        let d = dir
        try XCTSkipUnless(pinned.keys.allSatisfy { FileManager.default.fileExists(atPath: d.appendingPathComponent($0).path) },
                          "Hone weights not installed in \(d.path): run `qvu-cli install hone` (or Settings → Install Hone in the app), or set QVU_HONE_MODELS")
        return d
    }
}

/// PSNR (peak 1.0) and max abs error between two equally sized arrays of 0..1 values (uint16 is divided by 65535).
struct Metric: CustomStringConvertible {
    let psnr: Double, maxAbs: Double
    var description: String { String(format: "PSNR %.2f dB, max abs %.3g", psnr, maxAbs) }

    static func of(_ a: [Double], _ b: [Double]) -> Metric {
        precondition(a.count == b.count, "size mismatch \(a.count) vs \(b.count)")
        var se = 0.0, mx = 0.0
        for i in 0 ..< a.count { let d = a[i] - b[i]; se += d * d; mx = max(mx, abs(d)) }
        let mse = se / Double(max(a.count, 1))
        return Metric(psnr: mse == 0 ? .infinity : 10 * log10(1 / mse), maxAbs: mx)
    }

    /// On the GPU (float32 differences, mean of squares accumulated by MLX): for the large image goldens.
    static func of(_ a: MLXArray, _ b: MLXArray) -> Metric {
        precondition(a.shape == b.shape, "shape \(a.shape) vs \(b.shape)")
        let d = a.asType(.float32) - b.asType(.float32)
        let mse = (d * d).mean(), mx = abs(d).max()
        eval(mse, mx)
        let m = Double(mse.item(Float.self))
        return Metric(psnr: m == 0 ? .infinity : 10 * log10(1 / m), maxAbs: Double(mx.item(Float.self)))
    }
}

extension NPYArray {
    /// 0..1 float32 MLX array (uint16 divided by 65535).
    var unit: MLXArray { kind == .u16 ? mlx().asType(.float32) / Float(65535) : mlx().asType(.float32) }
}

/// rgb48le frames -> 0..1 float32 [T, H, W, 3].
func unitFrames(_ frames: [Data], height: Int, width: Int) -> MLXArray {
    var all = Data()
    for f in frames { all.append(f) }
    let u: MLXArray = all.withUnsafeBytes { MLXArray($0.bindMemory(to: UInt16.self), [frames.count, height, width, 3]) }
    return u.asType(.float32) / Float(65535)
}

extension Metric {
}

/// Parity table lines (grep "[parity]" in the test log for the report).
func report(_ name: String, _ m: Metric, _ threshold: String) {
    print("[parity] \(name): \(m) (threshold \(threshold))")
}
