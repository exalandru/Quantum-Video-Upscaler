import Foundation

/// Jobs live in `<jobsDir>/<id>/job.json`; the folder is the source of truth for the queue.
public final class JobStore: @unchecked Sendable {
    public let root: URL
    public init(root: URL) { self.root = root; try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true) }

    public static func encoder() -> JSONEncoder {
        let e = JSONEncoder(); e.outputFormatting = [.prettyPrinted, .sortedKeys]; return e
    }
    public static func decoder() -> JSONDecoder { JSONDecoder() }

    public func dir(_ id: String) -> URL { root.appendingPathComponent(id) }
    public func jobFile(_ id: String) -> URL { dir(id).appendingPathComponent("job.json") }

    /// Atomic write: temp file in the same folder, then rename over job.json.
    public func save(_ job: Job) throws {
        try FileManager.default.createDirectory(at: dir(job.id), withIntermediateDirectories: true)
        try Self.atomicWrite(try Self.encoder().encode(job), to: jobFile(job.id))
    }

    public static func atomicWrite(_ data: Data, to url: URL) throws {
        let tmp = url.deletingLastPathComponent().appendingPathComponent(".\(url.lastPathComponent).\(UUID().uuidString.prefix(6)).tmp")
        try data.write(to: tmp)
        if rename(tmp.path, url.path) != 0 {
            let err = errno
            try? FileManager.default.removeItem(at: tmp)
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(err), userInfo: [NSLocalizedDescriptionKey: "rename failed: \(String(cString: strerror(err)))"])
        }
    }

    public func load(_ id: String) throws -> Job { try Self.decoder().decode(Job.self, from: Data(contentsOf: jobFile(id))) }

    /// All jobs on disk; a job that was `running` when the app died comes back as `ready` (resumes at its first unfinished step).
    public func loadAll() -> [Job] {
        let ids = (try? FileManager.default.contentsOfDirectory(atPath: root.path)) ?? []
        var out: [Job] = []
        for id in ids where !id.hasPrefix(".") {
            guard var job = try? load(id) else { continue }
            if job.state == .running { job.state = .ready }
            out.append(job)
        }
        return out.sorted { ($0.order, $0.createdAt) < ($1.order, $1.createdAt) }
    }

    public func delete(_ id: String) { try? FileManager.default.removeItem(at: dir(id)) }
}
