@preconcurrency import AVFoundation
import CoreMedia
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Source probing, frame counting and thumbnails on AVFoundation (nothing is spawned). Sources AVFoundation cannot open are refused
/// with a message naming the file: there is no fallback decoder. The vocabulary of `ShotInfo` is the one the stored jobs and the engine use (`smpte170m`, `bt709`,
/// `tv` / `pc`, `prores` / `h264` / `hevc`, fps as a reduced `n/d`), which the stored jobs and the engine's matrix rule rely on.
public enum MediaProbe {
    public struct ProbeError: Error, LocalizedError {
        public let message: String
        public var errorDescription: String? { message }
    }

    private final class Box<T>: @unchecked Sendable { var value: T? }

    /// Runs async AVFoundation calls from synchronous code (probing happens on worker threads / in the CLI).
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

    static func refusal(_ name: String, _ why: String? = nil) -> ProbeError {
        ProbeError(message: "QVU cannot read \(name): it has no video track that macOS (AVFoundation) can decode"
                   + (why.map { " (\($0))" } ?? "") + ". Convert it to ProRes, H.264 or HEVC in a .mov / .mp4 first.")
    }

    static func videoTrack(_ asset: AVURLAsset, _ url: URL) async throws -> AVAssetTrack {
        let name = url.lastPathComponent
        guard FileManager.default.fileExists(atPath: url.path) else { throw ProbeError(message: "\(name): file not found") }
        let tracks: [AVAssetTrack]
        do { tracks = try await asset.loadTracks(withMediaType: .video) } catch { throw refusal(name, error.localizedDescription) }
        for t in tracks where (try? await t.load(.isDecodable)) == true { return t }
        throw refusal(name)
    }

    /// Presentation timestamps of every presented video frame on the track timeline (what AVAssetImageGenerator and decoded output
    /// use), sorted. The samples are read as stored (nothing is decoded), which gives MEDIA times without the edit list (long-GOP
    /// H.264 in .mp4 starts at its composition offset), so each is mapped through the track's edit segments; samples outside every
    /// segment are never presented and not counted. Same rule as the engine's `MediaIO.sampleTimes`.
    static func sampleTimes(_ asset: AVURLAsset, _ track: AVAssetTrack, _ url: URL) async throws -> [CMTime] {
        let media = try await mediaSampleTimes(asset, track, url)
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
    static func mediaSampleTimes(_ asset: AVURLAsset, _ track: AVAssetTrack, _ url: URL) async throws -> [CMTime] {
        let r = try AVAssetReader(asset: asset)
        let out = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
        out.alwaysCopiesSampleData = false
        r.add(out)
        guard r.startReading() else { throw ProbeError(message: "Cannot read video from \(url.lastPathComponent): \(r.error?.localizedDescription ?? "unknown error")") }
        var t: [CMTime] = []
        while let sb = out.copyNextSampleBuffer() {
            if CMSampleBufferGetNumSamples(sb) > 0 { t.append(CMSampleBufferGetPresentationTimeStamp(sb)) }
        }
        if r.status == .failed { throw ProbeError(message: "Cannot read video from \(url.lastPathComponent): \(r.error?.localizedDescription ?? "unknown error")") }
        return t.sorted { CMTimeCompare($0, $1) < 0 }
    }

    static func fourCC(_ v: FourCharCode) -> String {
        String(String.UnicodeScalarView([UInt8((v >> 24) & 255), UInt8((v >> 16) & 255), UInt8((v >> 8) & 255), UInt8(v & 255)].map { Unicode.Scalar($0) }))
            .trimmingCharacters(in: .whitespaces)
    }

    static func codecName(_ subtype: FourCharCode) -> String {
        switch fourCC(subtype) {
        case "apch", "apcn", "apcs", "apco", "ap4h", "ap4x": return "prores"
        case "avc1", "avc3": return "h264"
        case "hvc1", "hev1": return "hevc"
        case "mp4v": return "mpeg4"
        case "jpeg", "mjpa", "mjpb": return "mjpeg"
        case let s: return s.lowercased()
        }
    }

    /// `pcm_s24le`, `aac`, ... from the audio stream description.
    static func audioCodecName(_ fd: CMAudioFormatDescription) -> String {
        guard let a = CMAudioFormatDescriptionGetStreamBasicDescription(fd)?.pointee else { return "audio" }
        if a.mFormatID == kAudioFormatLinearPCM {
            let isFloat = a.mFormatFlags & kAudioFormatFlagIsFloat != 0, big = a.mFormatFlags & kAudioFormatFlagIsBigEndian != 0
            let signed = a.mFormatFlags & kAudioFormatFlagIsSignedInteger != 0
            return "pcm_\(isFloat ? "f" : signed || a.mBitsPerChannel > 8 ? "s" : "u")\(a.mBitsPerChannel)\(a.mBitsPerChannel > 8 ? (big ? "be" : "le") : "")"
        }
        return fourCC(a.mFormatID).lowercased()
    }

    /// `n/d` of the frame rate: the shortest frame duration reduced, the NTSC family snapped to its exact `x000/1001`.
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

    static func ext(_ fd: CMFormatDescription, _ key: CFString) -> String? { CMFormatDescriptionGetExtension(fd, extensionKey: key) as? String }

    public static func probe(_ url: URL) throws -> ShotInfo {
        try blocking { () async throws -> ShotInfo in
            let asset = AVURLAsset(url: url)
            let track = try await videoTrack(asset, url)
            let fd = try await track.load(.formatDescriptions).first
            let dims = fd.map { CMVideoFormatDescriptionGetDimensions($0) } ?? CMVideoDimensions(width: 0, height: 0)
            var (w, h) = (Int(dims.width), Int(dims.height))
            if w == 0 || h == 0 { let s = try await track.load(.naturalSize); (w, h) = (Int(s.width), Int(s.height)) }
            let fps = fpsString(minFrameDuration: try await track.load(.minFrameDuration), nominal: try await track.load(.nominalFrameRate))
            let frames = try await sampleTimes(asset, track, url).count
            guard frames > 0 else { throw ProbeError(message: "No frames in \(url.lastPathComponent)") }
            var matrix: String?, primaries: String?, transfer: String?, range = "tv", codec = ""
            if let fd {
                matrix = ext(fd, kCMFormatDescriptionExtension_YCbCrMatrix).map { ["ITU_R_709_2": "bt709", "ITU_R_601_4": "smpte170m", "SMPTE_240M_1995": "smpte240m", "ITU_R_2020": "bt2020nc"][$0] ?? $0.lowercased() }
                primaries = ext(fd, kCMFormatDescriptionExtension_ColorPrimaries).map { ["ITU_R_709_2": "bt709", "SMPTE_C": "smpte170m", "EBU_3213": "bt470bg", "ITU_R_2020": "bt2020", "P3_D65": "smpte432"][$0] ?? $0.lowercased() }
                transfer = ext(fd, kCMFormatDescriptionExtension_TransferFunction).map { ["ITU_R_709_2": "bt709", "SMPTE_240M_1995": "smpte240m", "SMPTE_ST_2084_PQ": "smpte2084", "ITU_R_2100_HLG": "arib-std-b67", "ITU_R_2020": "bt2020-10", "sRGB": "iec61966-2-1", "Linear": "linear"][$0] ?? $0.lowercased() }
                if (CMFormatDescriptionGetExtension(fd, extensionKey: kCMFormatDescriptionExtension_FullRangeVideo) as? Bool) == true { range = "pc" }
                codec = codecName(CMFormatDescriptionGetMediaSubType(fd))
            }
            var hasAudio = false, audioDescription: String?
            if let a = try await asset.loadTracks(withMediaType: .audio).first, let afd = try await a.load(.formatDescriptions).first {
                hasAudio = true
                let ch = CMAudioFormatDescriptionGetStreamBasicDescription(afd)?.pointee.mChannelsPerFrame ?? 0
                audioDescription = "\(audioCodecName(afd)) \(ch) ch"
            }
            let value = fps.split(separator: "/").compactMap { Double($0) }
            let fpsValue = value.count == 2 && value[1] != 0 ? value[0] / value[1] : 24
            return ShotInfo(width: w, height: h, fps: fps, frames: frames, duration: Double(frames) / max(fpsValue, 1), colorSpace: matrix,
                            colorPrimaries: primaries, colorTransfer: transfer, colorRange: range, codec: codec, hasAudio: hasAudio, audioDescription: audioDescription)
        }
    }

    public static func countFrames(_ url: URL) throws -> Int {
        do {
            return try blocking {
                let asset = AVURLAsset(url: url)
                return try await sampleTimes(asset, try await videoTrack(asset, url), url).count
            }
        } catch let e as ProbeError { throw e } catch { throw ProbeError(message: "Cannot count frames in \(url.lastPathComponent): \(error.localizedDescription)") }
    }

    /// Thumbnail from the middle frame (the source's own colour tags honoured by the system decoder), JPEG, 640 px wide, sRGB.
    public static func thumbnail(of url: URL, info: ShotInfo, to dest: URL) throws {
        try FileManager.default.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)
        let mid = info.frames / 2, (w, h) = (info.width, info.height)
        let image: CGImage
        do {
            image = try blocking { () async throws -> CGImage in
                let asset = AVURLAsset(url: url)
                let times = try await sampleTimes(asset, try await videoTrack(asset, url), url)
                let g = AVAssetImageGenerator(asset: asset)
                g.requestedTimeToleranceBefore = .zero; g.requestedTimeToleranceAfter = .zero
                g.maximumSize = CGSize(width: 640, height: CGFloat(max(2, (640 * h / max(w, 1)) / 2 * 2)))
                return try await g.image(at: times[min(mid, times.count - 1)]).image
            }
        } catch { throw ProbeError(message: "thumbnail failed for \(url.lastPathComponent): \(error.localizedDescription)") }
        // normalise to sRGB (what the UI assumes), then JPEG
        guard let ctx = CGContext(data: nil, width: image.width, height: image.height, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                  bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { throw ProbeError(message: "thumbnail failed for \(url.lastPathComponent)") }
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        guard let srgb = ctx.makeImage(), let d = CGImageDestinationCreateWithURL(dest as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else {
            throw ProbeError(message: "thumbnail failed for \(url.lastPathComponent)")
        }
        CGImageDestinationAddImage(d, srgb, [kCGImageDestinationLossyCompressionQuality: 0.9] as CFDictionary)
        guard CGImageDestinationFinalize(d) else { throw ProbeError(message: "thumbnail failed for \(url.lastPathComponent)") }
    }
}
