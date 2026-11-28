import Foundation
import CryptoKit

public struct WeightIntegrityError: Error, LocalizedError, Equatable {
    public var message: String
    public var errorDescription: String? { message }
}

/// Verifies installed weight files against the SHA-256 values of the folder's `qvu-model.json` once per new file.
/// A passed file is remembered by (path, size, mtime) in `weights-verified.json`; a touched or replaced file is hashed again.
/// A mismatch refuses the run with a message that names the file.
public final class WeightVerifier: @unchecked Sendable {
    struct Entry: Codable, Equatable { var size: Int64; var mtime: Double; var sha256: String }
    private let cacheFile: URL
    private let lock = NSLock()
    private var cache: [String: Entry] = [:]
    /// Number of files hashed (not served from the cache) over the life of this object; tests assert on it.
    public private(set) var hashedFiles = 0

    public init(cacheFile: URL) {
        self.cacheFile = cacheFile
        if let d = try? Data(contentsOf: cacheFile), let c = try? JSONDecoder().decode([String: Entry].self, from: d) { cache = c }
    }

    static func attributes(_ url: URL) -> (size: Int64, mtime: Double)? {
        guard let a = try? FileManager.default.attributesOfItem(atPath: url.path), let s = (a[.size] as? NSNumber)?.int64Value,
              let m = a[.modificationDate] as? Date else { return nil }
        return (s, m.timeIntervalSince1970)
    }

    public static func sha256(of url: URL, progress: ((Int64) -> Void)? = nil) throws -> String {
        let h = try FileHandle(forReadingFrom: url)
        defer { try? h.close() }
        var hasher = SHA256()
        var done: Int64 = 0
        while let chunk = try h.read(upToCount: 16 << 20), !chunk.isEmpty {
            hasher.update(data: chunk)
            done += Int64(chunk.count)
            progress?(done)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    public func manifestHashes(folder: URL) throws -> [String: (bytes: Int64, sha256: String)] {
        let m = try ModelManifest.load(folder: folder)
        var out: [String: (Int64, String)] = [:]
        for f in m.files { out[f.path] = (f.bytes, f.sha256) }
        return out
    }

    /// Checks `files` (names inside `folder`). `progress` reports 0...1 over the bytes that really need hashing.
    public func verify(folder: URL, files: [String], progress: ((Double) -> Void)? = nil) throws {
        let manifest = try manifestHashes(folder: folder)
        var work: [(name: String, url: URL, expect: String, size: Int64)] = []
        for name in files {
            let url = folder.appendingPathComponent(name)
            guard let m = manifest[name] else {
                throw WeightIntegrityError(message: "Model weights: \(name) is not listed in qvu-model.json (\(folder.path)); QVU will not run on it. Reinstall the model from Models…")
            }
            guard let attr = Self.attributes(url) else {
                throw WeightIntegrityError(message: "Model weights: \(name) is missing in \(folder.path). Reinstall the model from Models…")
            }
            if m.bytes >= 0 && m.bytes != attr.size {
                throw WeightIntegrityError(message: "Model weights failed the integrity check: \(name) has \(attr.size) bytes, qvu-model.json says \(m.bytes). The file is incomplete or damaged; QVU will not run on it. Reinstall the model from Models…")
            }
            lock.lock(); let cached = cache[url.path]; lock.unlock()
            if let c = cached, c.size == attr.size, abs(c.mtime - attr.mtime) < 0.001, c.sha256 == m.sha256 { continue }
            work.append((name, url, m.sha256, attr.size))
        }
        let total = max(1, work.reduce(Int64(0)) { $0 + $1.size })
        var base: Int64 = 0
        for w in work {
            let got = try Self.sha256(of: w.url) { progress?(Double(base + $0) / Double(total)) }
            lock.lock(); hashedFiles += 1; lock.unlock()
            base += w.size
            if got != w.expect {
                lock.lock(); cache[w.url.path] = nil; lock.unlock()
                save()
                throw WeightIntegrityError(message: "Model weights failed the integrity check: \(w.name) does not match qvu-model.json (SHA-256 \(got.prefix(12))… instead of \(w.expect.prefix(12))…). The file is damaged or was changed; QVU will not run on it. Reinstall the model from Models…")
            }
            if let attr = Self.attributes(w.url) {
                lock.lock(); cache[w.url.path] = Entry(size: attr.size, mtime: attr.mtime, sha256: got); lock.unlock()
            }
        }
        if !work.isEmpty { save() }
        progress?(1)
    }

    private func save() {
        lock.lock(); let c = cache; lock.unlock()
        try? FileManager.default.createDirectory(at: cacheFile.deletingLastPathComponent(), withIntermediateDirectories: true)
        if let d = try? JSONEncoder().encode(c) { try? d.write(to: cacheFile, options: .atomic) }
    }

    /// Every file the folder's manifest lists (the installer's verify step).
    public func verifyAll(folder: URL, progress: ((Double) -> Void)? = nil) throws {
        try verify(folder: folder, files: try ModelManifest.load(folder: folder).files.map(\.path), progress: progress)
    }
}
