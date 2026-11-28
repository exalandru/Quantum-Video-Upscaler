import Foundation

public struct EngineError: Error, CustomStringConvertible {
    public let message: String
    public init(_ m: String) { message = m }
    public var description: String { message }
    public static let cancelled = EngineError("cancelled")
    public var isCancelled: Bool { message == "cancelled" }
}

public struct MediaInfo: Equatable, Sendable {
    public var width: Int, height: Int
    public var fps: String
    public var frames: Int
    public var colorSpace: String?, colorRange: String?
    public init(width: Int, height: Int, fps: String, frames: Int, colorSpace: String? = nil, colorRange: String? = nil) {
        self.width = width; self.height = height; self.fps = fps; self.frames = frames; self.colorSpace = colorSpace; self.colorRange = colorRange
    }
}

/// ffmpeg/ffprobe I/O with the same commands and colour handling as the former worker's media module (goldens/media).
/// Decode: source matrix/range honoured (SMPTE 170M / BT.470BG -> bt601, everything else bt709), 16-bit RGB.
/// Encode: rgb48 pipe -> ProRes 4444 XQ 12-bit (the stage intermediate), BT.709 tagged. No `-shortest`, ever.
public enum FFmpegIO {
    /// The LGPL FFmpeg built by tools/ffmpeg/build.sh. Resolution order: `$QVU_FFMPEG` / `$QVU_FFPROBE` (the app passes its
    /// bundled copies; tests and development may override), else next to this executable (QVU.app/Contents/MacOS, where
    /// qvu-engine is bundled), else the repo build of this checkout (`<repo>/build/ffmpeg/bin`, development and `swift test`).
    /// Never a system or Homebrew ffmpeg.
    public static var ffmpeg: String { locate("ffmpeg", env: "QVU_FFMPEG") }
    public static var ffprobe: String { locate("ffprobe", env: "QVU_FFPROBE") }

    /// `<repo>/build/ffmpeg/bin`, derived from this source file's location (src/engine/Sources/SeedVR2MLX/FFmpegIO.swift).
    public static var repoBuildDir: URL {
        var u = URL(fileURLWithPath: #filePath)
        for _ in 0..<5 { u.deleteLastPathComponent() }
        return u.appendingPathComponent("build/ffmpeg/bin", isDirectory: true)
    }

    public static func locate(_ name: String, env key: String) -> String {
        if let e = ProcessInfo.processInfo.environment[key], !e.isEmpty { return e }
        let fm = FileManager.default
        if let dir = Bundle.main.executableURL?.resolvingSymlinksInPath().deletingLastPathComponent() {
            let p = dir.appendingPathComponent(name).path
            // inside QVU.app the bundled copy is the only candidate (a missing one is reported, never replaced)
            if fm.isExecutableFile(atPath: p) || dir.path.hasSuffix(".app/Contents/MacOS") { return p }
        }
        return repoBuildDir.appendingPathComponent(name).path
    }

    /// A Process for `exe`, or a clear error when the binary is not there (instead of Foundation's generic launch error).
    public static func process(_ exe: String) throws -> Process {
        guard FileManager.default.isExecutableFile(atPath: exe) else {
            throw EngineError("\((exe as NSString).lastPathComponent) not found at \(exe): QVU uses only its bundled FFmpeg " +
                              "(QVU.app/Contents/MacOS); for development build it with tools/ffmpeg/build.sh or set QVU_FFMPEG / QVU_FFPROBE")
        }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: exe)
        return p
    }

    static func run(_ exe: String, _ args: [String]) throws -> (status: Int32, out: Data) {
        let p = try process(exe)
        p.arguments = args
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = FileHandle.standardError
        try p.run()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        return (p.terminationStatus, data)
    }

    public static func probe(_ path: String) throws -> MediaInfo {
        let r = try run(ffprobe, ["-v", "error", "-show_entries",
                                  "stream=index,codec_type,width,height,r_frame_rate,nb_frames,color_space,color_range", "-of", "json", path])
        guard r.status == 0, let obj = try? JSONSerialization.jsonObject(with: r.out) as? [String: Any],
              let streams = obj["streams"] as? [[String: Any]],
              let v = streams.first(where: { ($0["codec_type"] as? String) == "video" }),
              let w = v["width"] as? Int, let h = v["height"] as? Int else { throw EngineError("ffprobe failed for \(path)") }
        let frames: Int
        if let s = v["nb_frames"] as? String, let n = Int(s) { frames = n } else { frames = try countFrames(path) }
        return MediaInfo(width: w, height: h, fps: (v["r_frame_rate"] as? String) ?? "24/1", frames: frames,
                         colorSpace: v["color_space"] as? String, colorRange: v["color_range"] as? String)
    }

    public static func countFrames(_ path: String) throws -> Int {
        let r = try run(ffprobe, ["-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames", "-of", "default=nw=1:nk=1", path])
        guard r.status == 0, let n = Int(String(decoding: r.out, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)) else {
            throw EngineError("frame count failed for \(path)")
        }
        return n
    }

    public static func assertFrameCount(_ path: String, expected: Int) throws {
        let n = try countFrames(path)
        if n != expected { throw EngineError("frame count mismatch in \(path): expected \(expected), found \(n)") }
    }

    public static func matrix(for info: MediaInfo) -> String {
        ["smpte170m": "bt601", "bt470bg": "bt601"][info.colorSpace ?? ""] ?? "bt709"
    }

    /// The decode filter graph (identical to media.read_frames).
    public static func decodeFilter(info: MediaInfo, start: Int, count: Int) -> String {
        var vf: [String] = []
        if start > 0 || count > 0 {
            let end = count > 0 ? ":end_frame=\(start + count)" : ""
            vf.append("trim=start_frame=\(start)\(end),setpts=PTS-STARTPTS")
        }
        let rng = info.colorRange == "pc" ? "pc" : "tv"
        vf.append("scale=in_color_matrix=\(matrix(for: info)):in_range=\(rng):out_range=pc:flags=accurate_rnd+full_chroma_int")
        vf.append("format=rgb48le")
        return vf.joined(separator: ",")
    }

    /// Decodes `count` frames from `start` (0 = to the end) into rgb48le frames, calling `each` per frame.
    public static func readFrames(_ path: String, info: MediaInfo, start: Int, count: Int, each: (Data) throws -> Void) throws {
        let p = try process(ffmpeg)
        p.arguments = ["-v", "error", "-i", path, "-vf", decodeFilter(info: info, start: start, count: count), "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = FileHandle.standardError
        try p.run()
        let nbytes = info.width * info.height * 6
        let h = pipe.fileHandleForReading
        var buf = Data()
        var failure: Error?
        readLoop: while true {
            while buf.count < nbytes {
                guard let chunk = try? h.read(upToCount: max(1 << 20, nbytes - buf.count)), !chunk.isEmpty else { break readLoop }
                buf.append(chunk)
            }
            do { try each(buf.prefix(nbytes)) } catch { failure = error; break }
            buf = Data(buf.dropFirst(nbytes))
        }
        if failure != nil {
            // stop ffmpeg and close our end of the pipe: a decoder blocked writing to a full pipe never sees SIGTERM otherwise
            // (its handler only sets a flag) and waitUntilExit would wait forever
            p.terminate()
            try? h.close()
        }
        p.waitUntilExit()
        if let f = failure { throw f }
        if p.terminationStatus != 0 { throw EngineError("ffmpeg decode failed (\(p.terminationStatus))") }
    }

    /// rgb48le frames in -> ProRes 4444 XQ (12-bit) stage intermediate, written to `<path>.part.mov` and renamed on close.
    public final class Encoder {
        public let path: String
        let tmp: String
        let proc = Process()
        let stdin = Pipe()
        public private(set) var count = 0

        public init(path: String, width: Int, height: Int, fps: String) throws {
            self.path = path
            tmp = path + ".part.mov"
            try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
            proc.executableURL = try FFmpegIO.process(FFmpegIO.ffmpeg).executableURL
            proc.arguments = ["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", "\(width)x\(height)", "-r", fps, "-i", "-",
                              "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv444p12le,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
                              "-c:v", "prores_ks", "-profile:v", "5",
                              "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv", tmp]
            proc.standardInput = stdin
            proc.standardError = FileHandle.standardError
            try proc.run()
        }

        public func write(_ frame: Data) throws {
            do { try stdin.fileHandleForWriting.write(contentsOf: frame) } catch { throw EngineError("ffmpeg encoder closed its input: \(error.localizedDescription)") }
            count += 1
        }

        /// Closes the pipe, waits for ffmpeg, asserts the frame count on disk and moves the file into place.
        public func close() throws {
            try? stdin.fileHandleForWriting.close()
            proc.waitUntilExit()
            guard proc.terminationStatus == 0 else { throw EngineError("ffmpeg encode failed (\(proc.terminationStatus))") }
            try FFmpegIO.assertFrameCount(tmp, expected: count)
            if FileManager.default.fileExists(atPath: path) { try FileManager.default.removeItem(atPath: path) }
            try FileManager.default.moveItem(atPath: tmp, toPath: path)
        }

        public func abort() {
            try? stdin.fileHandleForWriting.close()
            if proc.isRunning { proc.terminate() }
            try? FileManager.default.removeItem(atPath: tmp)
        }
    }
}
