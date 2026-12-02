import CryptoKit
import Darwin
import Foundation

// Resumable Hugging Face downloader (adapted from Quantum Image Studio's WeightsDownloader, same author): one file at a time
// into a work folder (a file's repository path, folders included, under it) (`<dir>/<file>.part` while downloading, renamed to `<dir>/<file>` once complete and checked against
// the pinned SHA-256), `Range` resume of a `.part` left by a cancel or a crash, read-only token lookup (`HF_TOKEN`,
// `$HF_HOME/token`, `~/.cache/huggingface/token`; the pinned repos are public, a token is never required), cancellation.

public struct DownloadProgress: Equatable, Sendable {
    public var file: String
    public var fileIndex: Int
    public var fileCount: Int
    public var fileBytes: Int64
    public var fileTotal: Int64
    public var bytesPerSecond: Double
}

public enum DownloadError: Error, LocalizedError, Equatable {
    case alreadyDownloading
    case httpError(file: String, statusCode: Int)
    case restricted(repo: String, statusCode: Int)
    case checksumMismatch(file: String, expected: String, actual: String)
    case sizeMismatch(file: String, expected: Int64, actual: Int64)
    case cancelled
    case network(String)

    public var errorDescription: String? {
        switch self {
        case .alreadyDownloading: return "A download is already in progress"
        case .httpError(let f, let s): return "Download of \(f) failed (HTTP \(s) \(HTTPURLResponse.localizedString(forStatusCode: s)))"
        case .restricted(let r, let s): return "Hugging Face refused access to \(r) (HTTP \(s))"
        case .checksumMismatch(let f, let e, let a): return "\(f) is damaged: SHA-256 \(a.prefix(12))… instead of \(e.prefix(12))… (the file was deleted; try again)"
        case .sizeMismatch(let f, let e, let a): return "\(f) has \(a) bytes instead of \(e) (try again)"
        case .cancelled: return "Download cancelled"
        case .network(let m): return "Network error: \(m)"
        }
    }
}

public protocol FileDownloading: AnyObject, Sendable {
    /// Downloads every file of `files` that is not complete in `dir` yet.
    func download(source: HFSource, files: [HFFile], into dir: URL, onProgress: (@Sendable (DownloadProgress) -> Void)?) async throws
    func cancel()
}

public final class HFDownloader: FileDownloading, @unchecked Sendable {   // state behind `lock`
    public var baseURL: URL
    public var environment: [String: String]
    private let lock = NSLock()
    private var active = false
    private var cancelRequested = false
    private var activeTask: URLSessionTask?

    public init(baseURL: URL = URL(string: "https://huggingface.co")!, environment: [String: String] = ProcessInfo.processInfo.environment) {
        self.baseURL = baseURL; self.environment = environment
    }

    public static func partURL(_ final: URL) -> URL { URL(fileURLWithPath: final.path + ".part") }

    /// Bytes already on disk for `files` in `dir` (complete files plus `.part` files): what a resume does not download again.
    public static func bytesPresent(files: [HFFile], in dir: URL) -> Int64 {
        files.reduce(0) { sum, f in
            let u = dir.appendingPathComponent(f.path)
            if let s = fileSize(u), s == f.bytes { return sum + s }
            return sum + min(f.bytes, fileSize(partURL(u)) ?? 0)
        }
    }

    static func fileSize(_ u: URL) -> Int64? { (try? FileManager.default.attributesOfItem(atPath: u.path)[.size] as? NSNumber)?.int64Value }

    func resolveToken() -> String? {
        if let t = environment["HF_TOKEN"]?.trimmingCharacters(in: .whitespacesAndNewlines), !t.isEmpty { return t }
        let file = environment["HF_HOME"].map { URL(fileURLWithPath: $0).appendingPathComponent("token") }
            ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".cache/huggingface/token")
        let t = (try? String(contentsOf: file, encoding: .utf8))?.trimmingCharacters(in: .whitespacesAndNewlines)
        return (t?.isEmpty ?? true) ? nil : t
    }

    /// Leaves the `.part` file on disk so the next run resumes with `Range`.
    public func cancel() {
        let t: URLSessionTask? = lock.withLock { cancelRequested = true; return activeTask }
        t?.cancel()
    }

    private var isCancelled: Bool { lock.withLock { cancelRequested } }
    private func setTask(_ t: URLSessionTask?) {
        let c: Bool = lock.withLock { activeTask = t; return cancelRequested }
        if c { t?.cancel() }
    }

    public func download(source: HFSource, files: [HFFile], into dir: URL, onProgress: (@Sendable (DownloadProgress) -> Void)?) async throws {
        try lock.withLock {
            if active { throw DownloadError.alreadyDownloading }
            active = true; cancelRequested = false
        }
        defer { lock.withLock { active = false; cancelRequested = false; activeTask = nil } }

        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let token = resolveToken()
        for (i, f) in files.enumerated() {
            if isCancelled { throw DownloadError.cancelled }
            let final = dir.appendingPathComponent(f.path)
            try FileManager.default.createDirectory(at: final.deletingLastPathComponent(), withIntermediateDirectories: true)
            if Self.fileSize(final) == f.bytes {
                onProgress?(DownloadProgress(file: f.path, fileIndex: i, fileCount: files.count, fileBytes: f.bytes, fileTotal: f.bytes, bytesPerSecond: 0))
                continue
            }
            try? FileManager.default.removeItem(at: final)
            var url = baseURL
            for p in source.repo.split(separator: "/") { url.appendPathComponent(String(p)) }
            url.appendPathComponent("resolve"); url.appendPathComponent(source.revision)
            for p in f.path.split(separator: "/") { url.appendPathComponent(String(p)) }
            let part = Self.partURL(final)
            try await fetch(url: url, to: part, file: f, index: i, count: files.count, token: token, repo: source.repo, onProgress: onProgress)
            guard let got = Self.fileSize(part), got == f.bytes else {
                let got = Self.fileSize(part) ?? 0
                if got > f.bytes { try? FileManager.default.removeItem(at: part) }
                throw DownloadError.sizeMismatch(file: f.path, expected: f.bytes, actual: got)
            }
            let sha = try WeightVerifier.sha256(of: part)
            guard sha == f.sha256 else {
                try? FileManager.default.removeItem(at: part)
                throw DownloadError.checksumMismatch(file: f.path, expected: f.sha256, actual: sha)
            }
            if rename(part.path, final.path) != 0 { throw DownloadError.network("cannot rename \(part.lastPathComponent): \(String(cString: strerror(errno)))") }
        }
    }

    private func fetch(url: URL, to part: URL, file: HFFile, index: Int, count: Int, token: String?, repo: String,
                       onProgress: (@Sendable (DownloadProgress) -> Void)?) async throws {
        for _ in 0 ..< 2 {
            if isCancelled { throw DownloadError.cancelled }
            var have = Self.fileSize(part) ?? 0
            if have > file.bytes { try? FileManager.default.removeItem(at: part); have = 0 }
            if have == file.bytes { return }
            var req = URLRequest(url: url)
            if let token { req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization") }
            if have > 0 { req.setValue("bytes=\(have)-", forHTTPHeaderField: "Range") }
            let delegate = StreamingDelegate(part: part, offset: have, file: file, index: index, count: count, baseHost: baseURL.host, repo: repo, onProgress: onProgress)
            let session = URLSession(configuration: .ephemeral, delegate: delegate, delegateQueue: nil)
            defer { session.finishTasksAndInvalidate() }
            do {
                let outcome: StreamingDelegate.Outcome = try await withTaskCancellationHandler {
                    let task = session.dataTask(with: req)
                    self.setTask(task)
                    return try await withCheckedThrowingContinuation { (c: CheckedContinuation<StreamingDelegate.Outcome, Error>) in
                        delegate.completion = { c.resume(with: $0) }
                        task.resume()
                    }
                } onCancel: { self.cancel() }
                setTask(nil)
                if outcome == .finished { return }
                try? FileManager.default.removeItem(at: part)          // 416: the .part does not fit the file any more, start over
            } catch let e as DownloadError {
                setTask(nil); throw e
            } catch let e as URLError where e.code == .cancelled {
                setTask(nil); throw DownloadError.cancelled
            } catch {
                setTask(nil)
                if isCancelled { throw DownloadError.cancelled }
                throw DownloadError.network(error.localizedDescription)
            }
        }
    }
}

private final class StreamingDelegate: NSObject, URLSessionDataDelegate, @unchecked Sendable {   // used from the session's serial queue
    enum Outcome { case finished, restart }
    let part: URL, offset: Int64, file: HFFile, index: Int, count: Int, baseHost: String?, repo: String
    let onProgress: (@Sendable (DownloadProgress) -> Void)?
    var completion: ((Result<Outcome, Error>) -> Void)?
    private var handle: FileHandle?
    private var written: Int64
    private var sessionBytes: Int64 = 0
    private var lastReport = 0.0
    private let start = CFAbsoluteTimeGetCurrent()
    private var restart = false
    private var failure: Error?

    init(part: URL, offset: Int64, file: HFFile, index: Int, count: Int, baseHost: String?, repo: String, onProgress: (@Sendable (DownloadProgress) -> Void)?) {
        self.part = part; self.offset = offset; self.file = file; self.index = index; self.count = count
        self.baseHost = baseHost; self.repo = repo; self.onProgress = onProgress; self.written = offset
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
        var next = request
        if next.url?.host != baseHost { next.setValue(nil, forHTTPHeaderField: "Authorization") }     // never send the token to the CDN
        if let r = task.originalRequest?.value(forHTTPHeaderField: "Range") { next.setValue(r, forHTTPHeaderField: "Range") }
        completionHandler(next)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                    completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        guard let http = response as? HTTPURLResponse else { failure = DownloadError.network("not an HTTP response"); completionHandler(.cancel); return }
        switch http.statusCode {
        case 401, 403: failure = DownloadError.restricted(repo: repo, statusCode: http.statusCode); completionHandler(.cancel); return
        case 416: restart = true; completionHandler(.cancel); return
        case 200, 206: break
        default: failure = DownloadError.httpError(file: file.path, statusCode: http.statusCode); completionHandler(.cancel); return
        }
        do {
            if !FileManager.default.fileExists(atPath: part.path) { FileManager.default.createFile(atPath: part.path, contents: nil) }
            let h = try FileHandle(forWritingTo: part)
            if http.statusCode == 200 { try h.truncate(atOffset: 0); written = 0 } else { try h.seekToEnd() }   // 200: the server ignored Range
            handle = h
            completionHandler(.allow)
        } catch {
            failure = DownloadError.network("cannot write \(part.lastPathComponent): \(error.localizedDescription)")
            completionHandler(.cancel)
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        guard let h = handle else { return }
        do {
            try h.write(contentsOf: data)
            written += Int64(data.count); sessionBytes += Int64(data.count)
            let now = CFAbsoluteTimeGetCurrent()
            if now - lastReport > 0.2 || written == file.bytes {
                lastReport = now
                onProgress?(DownloadProgress(file: file.path, fileIndex: index, fileCount: count, fileBytes: written, fileTotal: file.bytes,
                                             bytesPerSecond: Double(sessionBytes) / max(0.001, now - start)))
            }
        } catch {
            failure = DownloadError.network("write failed: \(error.localizedDescription)")
            dataTask.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        try? handle?.close(); handle = nil
        let cb = completion; completion = nil
        if restart { cb?(.success(.restart)); return }
        if let failure { cb?(.failure(failure)); return }
        if let error { cb?(.failure((error as? URLError)?.code == .cancelled ? DownloadError.cancelled : error)); return }
        cb?(.success(.finished))
    }
}
