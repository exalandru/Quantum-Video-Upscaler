@preconcurrency import AVFoundation
import CoreVideo
import Foundation
import ImageIO
import MLX
import UniformTypeIdentifiers
import VideoToolbox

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

/// Where a stage gets its frames from. Production is `MediaIO.source` (AVFoundation); the parity tests inject the frozen golden
/// decoded frames instead, because the golden decode (swscale) is not reproducible with Apple's decoder (see `MediaIO`).
public protocol FrameSource: Sendable {
    func probe(_ path: String) throws -> MediaInfo
    /// `count` frames from `start` (0 = to the end) as rgb48le, in presentation order.
    func readFrames(_ path: String, info: MediaInfo, start: Int, count: Int, each: (Data) throws -> Void) throws
}

/// The production frame source: AVFoundation decode.
public struct AVFoundationSource: FrameSource {
    public init() {}
    public func probe(_ path: String) throws -> MediaInfo { try MediaIO.probe(path) }
    public func readFrames(_ path: String, info: MediaInfo, start: Int, count: Int, each: (Data) throws -> Void) throws {
        try MediaIO.readFrames(path, info: info, start: start, count: count, each: each)
    }
}

/// Every media operation of the engine on Apple frameworks only (AVFoundation, VideoToolbox, CoreVideo, ImageIO); nothing is spawned.
///
/// Decode: AVAssetReader delivers `y416` (16-bit 4:4:4 Y'CbCr, VideoToolbox upsamples the chroma and keeps the decoder's full
/// precision) for every source; our code converts it in float with the exact ITU-R matrix (source matrix and range honoured,
/// smpte170m / bt470bg -> BT.601, everything else BT.709) to full-range rgb48le. This is NOT swscale: against the frozen reference decode (the former swscale graph)
/// the result differs by ~52-55 dB (Apple's ProRes decoder returns more than 10 bit and a different chroma filter), which is why the
/// stage parity tests are fed the golden decoded frames and the decoder has its own regression bound (MediaIOTests).
/// Encode: rgb48 -> BT.709 limited-range Y'CbCr by our maths -> AVAssetWriter (ProRes 4444 XQ for the stage intermediates, 422 HQ for the final).
public enum MediaIO {
    public static let source: FrameSource = AVFoundationSource()

    // ------------------------------------------------------------------------------------------------------------ plumbing
    private final class Box<T>: @unchecked Sendable { var value: T? }

    /// Runs async AVFoundation loading from synchronous code (the engine is a plain blocking process).
    static func blocking<T: Sendable>(_ body: @escaping @Sendable () async throws -> T) throws -> T {
        let box = Box<Result<T, Error>>()
        let sem = DispatchSemaphore(value: 0)
        Task.detached {
            do { box.value = .success(try await body()) } catch { box.value = .failure(error) }
            sem.signal()
        }
        sem.wait()
        return try box.value!.get()
    }

    static func fourCC(_ v: FourCharCode) -> String {
        let b = [UInt8((v >> 24) & 255), UInt8((v >> 16) & 255), UInt8((v >> 8) & 255), UInt8(v & 255)]
        return String(decoding: b, as: UTF8.self).trimmingCharacters(in: .whitespaces)
    }

    /// The first decodable video track, or the user-facing refusal (sources AVFoundation cannot open are refused, no fallback).
    static func videoTrack(_ asset: AVURLAsset, path: String) async throws -> AVAssetTrack {
        let name = (path as NSString).lastPathComponent
        guard FileManager.default.fileExists(atPath: path) else { throw EngineError("\(name): file not found") }
        let tracks: [AVAssetTrack]
        do { tracks = try await asset.loadTracks(withMediaType: .video) }
        catch { throw EngineError("QVU cannot open \(name): macOS (AVFoundation) does not support this file (\(error.localizedDescription)). Convert it to ProRes, H.264 or HEVC in a .mov / .mp4 first.") }
        for t in tracks where (try? await t.load(.isDecodable)) == true { return t }
        throw EngineError("QVU cannot read \(name): it has no video track that macOS (AVFoundation) can decode. Convert it to ProRes, H.264 or HEVC in a .mov / .mp4 first.")
    }

    // ------------------------------------------------------------------------------------------------------------ probe
    /// Colour names in the vocabulary of the stored jobs from the track's format description (`smpte170m`, `bt709`, `tv` / `pc`, ...).
    static func colourNames(_ fd: CMFormatDescription?) -> (matrix: String?, primaries: String?, transfer: String?, range: String) {
        guard let fd else { return (nil, nil, nil, "tv") }
        func ext(_ k: CFString) -> String? { CMFormatDescriptionGetExtension(fd, extensionKey: k) as? String }
        let matrix = ext(kCMFormatDescriptionExtension_YCbCrMatrix).map { ["ITU_R_709_2": "bt709", "ITU_R_601_4": "smpte170m", "SMPTE_240M_1995": "smpte240m", "ITU_R_2020": "bt2020nc"][$0] ?? $0.lowercased() }
        let primaries = ext(kCMFormatDescriptionExtension_ColorPrimaries).map { ["ITU_R_709_2": "bt709", "SMPTE_C": "smpte170m", "EBU_3213": "bt470bg", "ITU_R_2020": "bt2020", "P3_D65": "smpte432"][$0] ?? $0.lowercased() }
        let transfer = ext(kCMFormatDescriptionExtension_TransferFunction).map { ["ITU_R_709_2": "bt709", "SMPTE_240M_1995": "smpte240m", "SMPTE_ST_2084_PQ": "smpte2084", "ITU_R_2100_HLG": "arib-std-b67", "ITU_R_2020": "bt2020-10", "sRGB": "iec61966-2-1", "Linear": "linear"][$0] ?? $0.lowercased() }
        let full = (CMFormatDescriptionGetExtension(fd, extensionKey: kCMFormatDescriptionExtension_FullRangeVideo) as? Bool) ?? false
        return (matrix, primaries, transfer, full ? "pc" : "tv")
    }

    /// `n/d` of the frame rate: the track's shortest frame duration, reduced; the NTSC family is snapped to its exact `x000/1001`.
    static func fpsString(minFrameDuration d: CMTime, nominal: Float) -> String {
        var num = 0, den = 1
        if d.isValid, d.isNumeric, d.value > 0 { num = Int(d.timescale); den = Int(d.value) }
        else if nominal > 0 { num = Int((Double(nominal) * 100000).rounded()); den = 100000 }
        else { return "24/1" }
        func gcd(_ a: Int, _ b: Int) -> Int { b == 0 ? a : gcd(b, a % b) }
        let v = Double(num) / Double(den)
        for n in [24000, 30000, 48000, 60000, 120000] where abs(v - Double(n) / 1001) / v < 0.0005 { return "\(n)/1001" }
        if abs(v - v.rounded()) / v < 0.0005 { return "\(Int(v.rounded()))/1" }
        let g = max(gcd(num, den), 1)
        return "\(num / g)/\(den / g)"
    }

    /// Codec name (`prores`, `h264`, `hevc`, ...) for the video track's FourCC.
    public static func codecName(_ subtype: FourCharCode) -> String {
        switch fourCC(subtype) {
        case "apch", "apcn", "apcs", "apco", "ap4h", "ap4x": return "prores"
        case "avc1", "avc3": return "h264"
        case "hvc1", "hev1": return "hevc"
        case "mp4v": return "mpeg4"
        case "jpeg", "mjpa", "mjpb": return "mjpeg"
        case let s: return s.lowercased()
        }
    }

    public static func probe(_ path: String) throws -> MediaInfo {
        try blocking {
            let asset = AVURLAsset(url: URL(fileURLWithPath: path))
            let track = try await videoTrack(asset, path: path)
            let fd = try await track.load(.formatDescriptions).first
            let dims = fd.map { CMVideoFormatDescriptionGetDimensions($0) } ?? CMVideoDimensions(width: 0, height: 0)
            var (w, h) = (Int(dims.width), Int(dims.height))
            if w == 0 || h == 0 { let s = try await track.load(.naturalSize); (w, h) = (Int(s.width), Int(s.height)) }
            let fps = fpsString(minFrameDuration: try await track.load(.minFrameDuration), nominal: try await track.load(.nominalFrameRate))
            let c = colourNames(fd)
            return MediaInfo(width: w, height: h, fps: fps, frames: try await sampleTimes(asset, track).count, colorSpace: c.matrix, colorRange: c.range)
        }
    }

    /// Presentation timestamps of every presented video frame on the track timeline (the one decoded output and `timeRange` use),
    /// sorted. No decode: the samples are read as stored, which gives MEDIA times (edit list not applied: long-GOP H.264 in .mp4
    /// starts at its composition offset, e.g. 2 frames), so each time is mapped through the track's edit segments and samples
    /// outside every segment (trimmed by the edit list, never presented) are dropped.
    static func sampleTimes(_ asset: AVURLAsset, _ track: AVAssetTrack) async throws -> [CMTime] {
        let media = try await mediaSampleTimes(asset, track)
        let segments = try await track.load(.segments).filter { !$0.isEmpty }
        guard !segments.isEmpty else { return media }
        var t: [CMTime] = []
        for m in media {
            for s in segments {
                let src = s.timeMapping.source, dst = s.timeMapping.target
                guard CMTimeCompare(m, src.start) >= 0, CMTimeCompare(m, src.end) < 0 else { continue }
                let offset = CMTimeSubtract(m, src.start)
                let scaled = CMTimeCompare(src.duration, dst.duration) == 0 ? offset
                    : CMTimeMultiplyByFloat64(offset, multiplier: dst.duration.seconds / src.duration.seconds)
                t.append(CMTimeAdd(dst.start, scaled))
                break
            }
        }
        return t.sorted { CMTimeCompare($0, $1) < 0 }
    }

    /// Presentation timestamps of every stored video sample on the media timeline, sorted.
    static func mediaSampleTimes(_ asset: AVURLAsset, _ track: AVAssetTrack) async throws -> [CMTime] {
        let r = try AVAssetReader(asset: asset)
        let out = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
        out.alwaysCopiesSampleData = false
        r.add(out)
        guard r.startReading() else { throw EngineError("cannot read \((asset.url.path as NSString).lastPathComponent): \(r.error?.localizedDescription ?? "unknown error")") }
        var t: [CMTime] = []
        while let sb = out.copyNextSampleBuffer() {
            guard CMSampleBufferGetNumSamples(sb) > 0 else { continue }
            t.append(CMSampleBufferGetPresentationTimeStamp(sb))
        }
        if r.status == .failed { throw EngineError("cannot read \((asset.url.path as NSString).lastPathComponent): \(r.error?.localizedDescription ?? "unknown error")") }
        return t.sorted { CMTimeCompare($0, $1) < 0 }
    }

    public static func countFrames(_ path: String) throws -> Int {
        try blocking {
            let asset = AVURLAsset(url: URL(fileURLWithPath: path))
            return try await sampleTimes(asset, try await videoTrack(asset, path: path)).count
        }
    }

    public static func assertFrameCount(_ path: String, expected: Int) throws {
        let n = try countFrames(path)
        if n != expected { throw EngineError("frame count mismatch in \(path): expected \(expected), found \(n)") }
    }

    public static func matrix(for info: MediaInfo) -> String {
        ["smpte170m": "bt601", "bt470bg": "bt601"][info.colorSpace ?? ""] ?? "bt709"
    }

    // ------------------------------------------------------------------------------------------------------------ conversion
    /// (Kr, Kb) of the matrix.
    static func coefficients(_ matrix: String) -> (kr: Float, kb: Float) { matrix == "bt601" ? (0.299, 0.114) : (0.2126, 0.0722) }

    /// Y'CbCr codes on the 16-bit scale (the `y416` / `v216` convention: the 8-bit code times 256, limited range Y' 4096...60160,
    /// Cb/Cr 4096...61440 around 32768; full range 0...65535 around 32768) -> R'G'B' in 0...1 (not clipped), exact float maths.
    /// `ycc`: [..., 3] float32 (Y', Cb, Cr).
    public static func rgb(fromYCbCr ycc: MLXArray, matrix: String, fullRange: Bool) -> MLXArray {
        let (kr, kb) = coefficients(matrix), kg = 1 - kr - kb
        let y = ycc[.ellipsis, 0], cb = ycc[.ellipsis, 1], cr = ycc[.ellipsis, 2]
        let yn: MLXArray, cbn: MLXArray, crn: MLXArray
        if fullRange {
            yn = y / Float(65535); cbn = (cb - Float(32768)) / Float(65535); crn = (cr - Float(32768)) / Float(65535)
        } else {
            yn = (y - Float(4096)) / Float(56064); cbn = (cb - Float(32768)) / Float(57344); crn = (cr - Float(32768)) / Float(57344)
        }
        let r = yn + Float(2 * (1 - kr)) * crn
        let b = yn + Float(2 * (1 - kb)) * cbn
        let g = (yn - kr * r - kb * b) / kg
        return stacked([r, g, b], axis: -1)
    }

    /// The inverse, always BT.709 limited range (the encoder's one conversion): rgb [..., 3] in 0...1 -> (Y', Cb, Cr) codes on the 16-bit scale, rounded.
    public static func yCbCr709(fromRGB rgb: MLXArray) -> MLXArray {
        let (kr, kb) = coefficients("bt709"), kg = 1 - kr - kb
        let r = rgb[.ellipsis, 0], g = rgb[.ellipsis, 1], b = rgb[.ellipsis, 2]
        let y = kr * r + kg * g + kb * b
        let cb = (b - y) / Float(2 * (1 - kb)), cr = (r - y) / Float(2 * (1 - kr))
        return stacked([Float(4096) + Float(56064) * y, Float(32768) + Float(57344) * cb, Float(32768) + Float(57344) * cr], axis: -1)
    }

    /// 0...1 float -> rgb48le bytes, quantised as media.Encoder.write did: clip, * 65535 + 0.5, truncated.
    static func rgb48Data(_ x: MLXArray) -> Data {
        let u = (clip(x.asType(.float32), min: 0, max: 1) * Float(65535) + Float(0.5)).asType(.uint16)
        eval(u)
        return u.asArray(UInt16.self).withUnsafeBufferPointer { Data(buffer: $0) }
    }

    /// One `y416` pixel buffer (per pixel A, Y', Cb, Cr as little-endian UInt16) -> full-range rgb48le.
    static func rgb48(from pb: CVPixelBuffer, matrix: String, fullRange: Bool) throws -> Data {
        guard CVPixelBufferGetPixelFormatType(pb) == kCVPixelFormatType_4444AYpCbCr16 else {
            throw EngineError("decoder returned pixel format \(fourCC(CVPixelBufferGetPixelFormatType(pb))), expected y416")
        }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
        let pixelsPerRow = CVPixelBufferGetBytesPerRow(pb) / 8
        let base = CVPixelBufferGetBaseAddress(pb)!.assumingMemoryBound(to: UInt16.self)
        let a = MLXArray(UnsafeBufferPointer(start: base, count: pixelsPerRow * h * 4), [h, pixelsPerRow, 4])
        let ycc = a[0..., 0 ..< w, 1 ..< 4].asType(.float32)
        return rgb48Data(rgb(fromYCbCr: ycc, matrix: matrix, fullRange: fullRange))
    }

    // ------------------------------------------------------------------------------------------------------------ decode
    /// Decodes `count` frames from `start` (0 = to the end) into full-range rgb48le frames, calling `each` per frame. Frame i is the i-th
    /// presentation-order frame of the first video track (edit lists honoured by AVAssetReader). Throwing from `each` stops the decode.
    public static func readFrames(_ path: String, info: MediaInfo, start: Int, count: Int, each: (Data) throws -> Void) throws {
        let (asset, track, range) = try blocking { () async throws -> (AVURLAsset, AVAssetTrack, CMTimeRange) in
            let asset = AVURLAsset(url: URL(fileURLWithPath: path))
            let track = try await videoTrack(asset, path: path)
            guard start > 0 || count > 0 else { return (asset, track, CMTimeRange(start: .zero, duration: .positiveInfinity)) }
            // a start inside the file: reader time range from the exact sample timestamps (the decoder still starts at the preceding keyframe)
            let times = try await sampleTimes(asset, track)
            guard start < times.count else { throw EngineError("start frame \(start) is past the end of \(path) (\(times.count) frames)") }
            let end = count > 0 && start + count < times.count ? times[start + count] : CMTime.positiveInfinity
            return (asset, track, CMTimeRange(start: times[start], end: end))
        }
        let expected = count > 0 ? count : max(info.frames - start, 0)
        let reader = try AVAssetReader(asset: asset)
        let out = AVAssetReaderTrackOutput(track: track, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_4444AYpCbCr16])
        out.alwaysCopiesSampleData = false
        reader.add(out)
        if start > 0 || count > 0 { reader.timeRange = range }
        guard reader.startReading() else { throw EngineError("cannot decode \((path as NSString).lastPathComponent): \(reader.error?.localizedDescription ?? "unknown error")") }
        // `info.colorRange` needs no handling here: for a full-range source VideoToolbox rescales into y416's video range itself
        // (measured: 0 / 255 codes arrive as 4096 / 60160), so the buffer is always limited range.
        let m = matrix(for: info)
        var n = 0
        while n < expected, let sb = out.copyNextSampleBuffer() {
            guard let pb = CMSampleBufferGetImageBuffer(sb) else { continue }
            // the reader trims decoded output to `timeRange` (measured); never hand out a frame before the window regardless
            if start > 0, CMTimeCompare(CMSampleBufferGetPresentationTimeStamp(sb), range.start) < 0 { continue }
            do { try each(try rgb48(from: pb, matrix: m, fullRange: false)) } catch { reader.cancelReading(); throw error }
            n += 1
        }
        if n < expected {
            throw EngineError("decoded \(n) frames of \((path as NSString).lastPathComponent), expected \(expected)" + (reader.error.map { ": \($0.localizedDescription)" } ?? ""))
        }
        reader.cancelReading()
    }

    // ------------------------------------------------------------------------------------------------------------ PNG
    /// One rgb48le frame -> 16-bit RGB PNG (lossless: the pixels equal the frame's), atomic via `.part.png`.
    public static func writePNG16(path: String, frame: Data, width: Int, height: Int) throws {
        guard frame.count == width * height * 6 else { throw EngineError("cannot write \(path): frame has \(frame.count) bytes, expected \(width * height * 6)") }
        try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        let tmp = path + ".part.png"
        guard let provider = CGDataProvider(data: frame as CFData),
              let image = CGImage(width: width, height: height, bitsPerComponent: 16, bitsPerPixel: 48, bytesPerRow: width * 6,
                                  space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue | CGBitmapInfo.byteOrder16Little.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
              let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: tmp) as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            throw EngineError("cannot write \(path)")
        }
        CGImageDestinationAddImage(dest, image, nil)
        guard CGImageDestinationFinalize(dest) else { throw EngineError("cannot write \(path)") }
        if FileManager.default.fileExists(atPath: path) { try FileManager.default.removeItem(atPath: path) }
        try FileManager.default.moveItem(atPath: tmp, toPath: path)
    }
}
