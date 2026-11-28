import Foundation

public enum MediaProbe {
    public struct ProbeError: Error, LocalizedError {
        public let message: String
        public var errorDescription: String? { message }
    }

    public static func run(_ exe: String, _ args: [String]) throws -> (Data, Int32) {
        guard FileManager.default.isExecutableFile(atPath: exe) else {
            throw ProbeError(message: "\((exe as NSString).lastPathComponent) is missing (expected at \(exe)). QVU uses only the FFmpeg bundled "
                             + "in QVU.app: reinstall the app. Development: build it with tools/ffmpeg/build.sh or set QVU_FFMPEG / QVU_FFPROBE.")
        }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: exe)
        p.arguments = args
        let out = Pipe(), err = Pipe()
        p.standardOutput = out; p.standardError = err
        try p.run()
        let data = out.fileHandleForReading.readDataToEndOfFile()
        _ = err.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        return (data, p.terminationStatus)
    }

    public static func probe(_ url: URL, paths: Paths) throws -> ShotInfo {
        let (data, rc) = try run(paths.ffprobe, ["-v", "error", "-show_entries",
            "stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames,duration,color_space,color_primaries,color_transfer,color_range,channels,sample_rate,bits_per_raw_sample",
            "-of", "json", url.path])
        guard rc == 0, let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any], let streams = obj["streams"] as? [[String: Any]],
              let v = streams.first(where: { $0["codec_type"] as? String == "video" }),
              let w = v["width"] as? Int, let h = v["height"] as? Int else {
            throw ProbeError(message: "Cannot read video from \(url.lastPathComponent)")
        }
        let a = streams.first { $0["codec_type"] as? String == "audio" }
        var frames = Int(v["nb_frames"] as? String ?? "") ?? 0
        if frames == 0 {
            let (d, _) = try run(paths.ffprobe, ["-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames", "-of", "default=nw=1:nk=1", url.path])
            frames = Int(String(decoding: d, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)) ?? 0
        }
        let fps = v["r_frame_rate"] as? String ?? "24/1"
        let info = ShotInfo(width: w, height: h, fps: fps, frames: frames, duration: 0,
                            colorSpace: v["color_space"] as? String, colorPrimaries: v["color_primaries"] as? String,
                            colorTransfer: v["color_transfer"] as? String, colorRange: v["color_range"] as? String,
                            codec: v["codec_name"] as? String ?? "", hasAudio: a != nil,
                            audioDescription: a.map { "\(($0["codec_name"] as? String) ?? "audio") \($0["channels"] as? Int ?? 0) ch" })
        var out = info
        out.duration = Double(frames) / max(info.fpsValue, 1)
        guard frames > 0 else { throw ProbeError(message: "No frames in \(url.lastPathComponent)") }
        return out
    }

    public static func countFrames(_ url: URL, paths: Paths) throws -> Int {
        let (d, rc) = try run(paths.ffprobe, ["-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames", "-of", "default=nw=1:nk=1", url.path])
        guard rc == 0, let n = Int(String(decoding: d, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)) else {
            throw ProbeError(message: "Cannot count frames in \(url.lastPathComponent)")
        }
        return n
    }

    /// Thumbnail from the middle frame (source matrix honoured), JPEG, 640 px wide.
    public static func thumbnail(of url: URL, info: ShotInfo, to dest: URL, paths: Paths) throws {
        try FileManager.default.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)
        let mid = info.frames / 2
        let matrix = info.isSDMatrix ? "bt601" : "bt709"
        let rng = info.colorRange == "pc" ? "pc" : "tv"
        let (_, rc) = try run(paths.ffmpeg, ["-v", "error", "-y", "-i", url.path, "-vf",
            "select=eq(n\\,\(mid)),scale=640:-2:in_color_matrix=\(matrix):in_range=\(rng):out_range=pc:out_color_matrix=bt709,format=yuvj420p",
            "-frames:v", "1", "-fps_mode", "passthrough", dest.path])
        guard rc == 0, FileManager.default.fileExists(atPath: dest.path) else { throw ProbeError(message: "thumbnail failed for \(url.lastPathComponent)") }
    }
}
