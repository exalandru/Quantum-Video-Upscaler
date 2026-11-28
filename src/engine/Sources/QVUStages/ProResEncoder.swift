import Foundation
import SeedVR2MLX

/// rgb48le frames in -> ProRes file out, with exactly the ffmpeg command of the reference media.Encoder (goldens/final records it):
/// kind `.intermediate` (4444 XQ 12-bit, the stage files) or `.final` (422 HQ 10-bit, `-vendor apl0`), optional audio cut to the
/// processed frames (`-ss/-t` before the audio input, never `-shortest`), colour "log" tagged unspecified + the DWG/DI comment.
/// Writes `<path>.part.mov`, asserts the frame count on disk and renames on close.
public final class ProResEncoder {
    public enum Kind { case intermediate, final }

    public let path: String
    let tmp: String
    let proc = Process()
    let stdin = Pipe()
    public private(set) var count = 0

    /// The ffmpeg arguments (without the executable) for these settings; `tmp` is the output file.
    public static func arguments(tmp: String, width: Int, height: Int, fps: String, kind: Kind, audioFrom: String? = nil,
                                 audioRange: (start: Int, count: Int)? = nil, colour: String = "flat") -> [String] {
        let (pix, prof, extra): (String, String, [String]) = kind == .intermediate ? ("yuv444p12le", "5", []) : ("yuv422p10le", "3", ["-vendor", "apl0"])
        var a = ["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", "\(width)x\(height)", "-r", fps, "-i", "-"]
        if let audio = audioFrom {
            let r = audioRange ?? (0, 0)
            a += MediaGeometry.audioTrimArgs(start: r.start, count: r.count, fps: fps) + ["-i", audio, "-map", "0:v", "-map", "1:a?"]
        }
        let (prim, trc) = colour == "log" ? ("unknown", "unknown") : ("bt709", "bt709")
        a += ["-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=\(pix),setparams=color_primaries=\(prim):color_trc=\(trc):colorspace=bt709:range=tv",
              "-c:v", "prores_ks", "-profile:v", prof] + extra +
             ["-color_primaries", prim, "-color_trc", trc, "-colorspace", "bt709", "-color_range", "tv"]
        if colour == "log" { a += ["-metadata", "comment=\(ColourOut.comment)"] }
        if audioFrom != nil { a += ["-c:a", "pcm_s24le"] }
        return a + [tmp]
    }

    public init(path: String, width: Int, height: Int, fps: String, kind: Kind, audioFrom: String? = nil,
                audioRange: (start: Int, count: Int)? = nil, colour: String = "flat") throws {
        self.path = path
        tmp = path + ".part.mov"
        try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        proc.executableURL = try FFmpegIO.process(FFmpegIO.ffmpeg).executableURL
        proc.arguments = ProResEncoder.arguments(tmp: tmp, width: width, height: height, fps: fps, kind: kind, audioFrom: audioFrom,
                                                 audioRange: audioRange, colour: colour)
        proc.standardInput = stdin
        proc.standardError = FileHandle.standardError
        try proc.run()
    }

    public func write(_ frame: Data) throws {
        do { try stdin.fileHandleForWriting.write(contentsOf: frame) } catch { throw EngineError("ffmpeg encoder closed its input: \(error.localizedDescription)") }
        count += 1
    }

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
        proc.waitUntilExit()
        try? FileManager.default.removeItem(atPath: tmp)
    }

    /// One rgb48le frame -> 16-bit RGB PNG (media.write_png16; lossless, so the pixels equal cv2.imwrite's), atomic via `.part.png`.
    public static func writePNG16(path: String, frame: Data, width: Int, height: Int) throws {
        try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        let tmp = path + ".part.png"
        let p = try FFmpegIO.process(FFmpegIO.ffmpeg)
        p.arguments = ["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", "\(width)x\(height)", "-i", "-",
                       "-frames:v", "1", "-update", "1", "-c:v", "png", "-pix_fmt", "rgb48be", "-f", "image2", tmp]
        let pipe = Pipe()
        p.standardInput = pipe
        p.standardError = FileHandle.standardError
        try p.run()
        try? pipe.fileHandleForWriting.write(contentsOf: frame)
        try? pipe.fileHandleForWriting.close()
        p.waitUntilExit()
        guard p.terminationStatus == 0, FileManager.default.fileExists(atPath: tmp) else { throw EngineError("cannot write \(path)") }
        if FileManager.default.fileExists(atPath: path) { try FileManager.default.removeItem(atPath: path) }
        try FileManager.default.moveItem(atPath: tmp, toPath: path)
    }
}
