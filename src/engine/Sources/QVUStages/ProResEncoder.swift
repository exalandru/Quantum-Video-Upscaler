import Foundation
import SeedVR2MLX

/// rgb48le frames in -> ProRes file out (AVAssetWriter, see `MediaIO.Encoder`): kind `.intermediate` (4444 XQ 12-bit, the stage files) or
/// `.final` (422 HQ 10-bit), optional audio carried over and cut to the processed frames, colour "log" tagged matrix-only + the DWG/DI comment.
/// Writes `<path>.part.mov`, asserts the frame count on disk and renames on close.
public final class ProResEncoder {
    public typealias Kind = MediaIO.Encoder.Kind

    let encoder: MediaIO.Encoder
    public var path: String { encoder.path }
    public var count: Int { encoder.count }

    public init(path: String, width: Int, height: Int, fps: String, kind: Kind, audioFrom: String? = nil,
                audioRange: (start: Int, count: Int)? = nil, colour: String = "flat") throws {
        encoder = try MediaIO.Encoder(path: path, width: width, height: height, fps: fps, kind: kind, audioFrom: audioFrom, audioRange: audioRange,
                                      matrixOnlyTags: colour == "log", comment: colour == "log" ? ColourOut.comment : nil)
    }

    public func write(_ frame: Data) throws { try encoder.write(frame) }
    public func close() throws { try encoder.close() }
    public func abort() { encoder.abort() }
}
