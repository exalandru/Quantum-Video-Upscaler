@preconcurrency import AVFoundation
import CoreVideo
import Foundation
import MLX
import VideoToolbox

extension MediaIO {
    // ------------------------------------------------------------------------------------------------------------ audio window
    /// The audio samples that belong to frames `start ..< start + count` (count 0: to the end) of a clip at `fps`, for a track at
    /// `rate` Hz: `first` = ceil(start / fps * rate), `count` = ceil(count / fps * rate), exact integer arithmetic.
    /// The count is the reference's: every audio case of goldens/final (8 frames @ 24 fps, 32 kHz) has 10667 samples = ceil(10666.67);
    /// the first-sample rule (first sample at or after the window start) is the same convention and not covered by a golden value.
    public static func audioSampleRange(start: Int, count: Int, fps: String, rate: Int) -> (first: Int, count: Int?) {
        let f = fpsFraction(fps)
        func ceilDiv(_ a: Int, _ b: Int) -> Int { (a + b - 1) / b }
        // seconds = k * den / num; samples = k * den * rate / num
        return (ceilDiv(start * f.den * rate, f.num), count > 0 ? ceilDiv(count * f.den * rate, f.num) : nil)
    }

    /// '24/1' | '24000/1001' | '25' -> (num, den) reduced.
    public static func fpsFraction(_ fps: String) -> (num: Int, den: Int) {
        func gcd(_ a: Int, _ b: Int) -> Int { b == 0 ? abs(a) : gcd(b, a % b) }
        let parts = fps.split(separator: "/")
        if parts.count == 2, let n = Int(parts[0]), let d = Int(parts[1]), d != 0 { let g = max(gcd(n, d), 1); return (n / g, d / g) }
        let v = Double(fps) ?? 24
        if v == v.rounded() { return (Int(v), 1) }
        let d = 100000, n = Int((v * Double(d)).rounded()), g = gcd(n, d)
        return (n / g, d / g)
    }

    /// The audio of `from`, first audio track, decoded to 24-bit signed little-endian interleaved LPCM (source rate and channels),
    /// cut to a sample window and handed out as sample buffers that start at time zero.
    final class AudioCarry {
        let reader: AVAssetReader
        let output: AVAssetReaderTrackOutput
        let rate: Int, channels: Int
        let settings: [String: Any]
        let first: Int
        var remaining: Int?
        var nextOut = 0                      // index of the next output sample
        var pending: CMSampleBuffer?
        let format: CMAudioFormatDescription
        var layout: Data?

        /// nil when the source has no (decodable) audio track.
        init?(from path: String, start: Int, count: Int, fps: String) throws {
            let found = try MediaIO.blocking { () async throws -> (AVURLAsset, AVAssetTrack, Int, Int)? in
                let asset = AVURLAsset(url: URL(fileURLWithPath: path))
                guard let t = try await asset.loadTracks(withMediaType: .audio).first, try await t.load(.isDecodable),
                      let fd = try await t.load(.formatDescriptions).first,
                      let asbd = CMAudioFormatDescriptionGetStreamBasicDescription(fd)?.pointee else { return nil }
                return (asset, t, Int(asbd.mSampleRate), Int(asbd.mChannelsPerFrame))
            }
            guard let (asset, track, rate, channels) = found, rate > 0, channels > 0 else { return nil }
            self.rate = rate; self.channels = channels
            let w = MediaIO.audioSampleRange(start: start, count: count, fps: fps, rate: rate)
            first = w.first; remaining = w.count
            var layoutStruct = AudioChannelLayout()
            layoutStruct.mChannelLayoutTag = channels == 1 ? kAudioChannelLayoutTag_Mono : channels == 2 ? kAudioChannelLayoutTag_Stereo
                : (kAudioChannelLayoutTag_DiscreteInOrder | UInt32(channels))
            let layoutData = Data(bytes: &layoutStruct, count: MemoryLayout<AudioChannelLayout>.size)
            layout = layoutData
            settings = [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: rate, AVNumberOfChannelsKey: channels, AVLinearPCMBitDepthKey: 24,
                        AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false, AVLinearPCMIsNonInterleaved: false,
                        AVChannelLayoutKey: layoutData]
            var asbd = AudioStreamBasicDescription(mSampleRate: Float64(rate), mFormatID: kAudioFormatLinearPCM,
                                                   mFormatFlags: kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked, mBytesPerPacket: UInt32(channels * 3),
                                                   mFramesPerPacket: 1, mBytesPerFrame: UInt32(channels * 3), mChannelsPerFrame: UInt32(channels), mBitsPerChannel: 24, mReserved: 0)
            var fmt: CMAudioFormatDescription?
            guard CMAudioFormatDescriptionCreate(allocator: nil, asbd: &asbd, layoutSize: 0, layout: nil, magicCookieSize: 0, magicCookie: nil,
                                                 extensions: nil, formatDescriptionOut: &fmt) == noErr, let fmt else { throw EngineError("cannot describe the audio of \(path)") }
            format = fmt
            reader = try AVAssetReader(asset: asset)
            output = AVAssetReaderTrackOutput(track: track, outputSettings: [
                AVFormatIDKey: kAudioFormatLinearPCM, AVLinearPCMBitDepthKey: 24, AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false,
                AVLinearPCMIsNonInterleaved: false])
            output.alwaysCopiesSampleData = false
            reader.add(output)
            // a little before the window: PCM buffers are trimmed by sample index below, so only the cut is exact, not the read range
            let t0 = max(0, Double(w.first) / Double(rate) - 0.1)
            reader.timeRange = CMTimeRange(start: CMTime(seconds: t0, preferredTimescale: 600), duration: .positiveInfinity)
            guard reader.startReading() else { throw EngineError("cannot read the audio of \(path): \(reader.error?.localizedDescription ?? "unknown error")") }
        }

        /// The next buffer of the window (timestamps from 0), or nil at its end.
        func next() throws -> CMSampleBuffer? {
            while remaining != 0 {
                guard let sb = output.copyNextSampleBuffer() else {
                    if reader.status == .failed { throw EngineError("audio decode failed: \(reader.error?.localizedDescription ?? "unknown error")") }
                    return nil
                }
                let n = CMSampleBufferGetNumSamples(sb)
                guard n > 0, let block = CMSampleBufferGetDataBuffer(sb) else { continue }
                let pts = CMSampleBufferGetPresentationTimeStamp(sb)
                let i0 = Int((pts.seconds * Double(rate)).rounded())
                let lo = max(i0, first + nextOut), hi = min(i0 + n, remaining.map { first + nextOut + $0 } ?? Int.max)
                guard hi > lo else { if i0 >= first + nextOut + (remaining ?? Int.max) { return nil }; continue }
                let bpf = channels * 3, len = (hi - lo) * bpf
                var bytes = [UInt8](repeating: 0, count: len)
                guard CMBlockBufferCopyDataBytes(block, atOffset: (lo - i0) * bpf, dataLength: len, destination: &bytes) == kCMBlockBufferNoErr else { throw EngineError("audio buffer read failed") }
                var bb: CMBlockBuffer?
                guard CMBlockBufferCreateWithMemoryBlock(allocator: nil, memoryBlock: nil, blockLength: len, blockAllocator: nil, customBlockSource: nil, offsetToData: 0,
                                                         dataLength: len, flags: kCMBlockBufferAssureMemoryNowFlag, blockBufferOut: &bb) == kCMBlockBufferNoErr, let bb,
                      CMBlockBufferReplaceDataBytes(with: bytes, blockBuffer: bb, offsetIntoDestination: 0, dataLength: len) == kCMBlockBufferNoErr else { throw EngineError("audio buffer alloc failed") }
                var out: CMSampleBuffer?
                guard CMAudioSampleBufferCreateReadyWithPacketDescriptions(allocator: nil, dataBuffer: bb, formatDescription: format, sampleCount: hi - lo,
                                                                          presentationTimeStamp: CMTime(value: CMTimeValue(nextOut), timescale: CMTimeScale(rate)),
                                                                          packetDescriptions: nil, sampleBufferOut: &out) == noErr, let out else { throw EngineError("audio buffer create failed") }
                nextOut += hi - lo
                if let r = remaining { remaining = r - (hi - lo) }
                return out
            }
            return nil
        }
    }

    // ------------------------------------------------------------------------------------------------------------ video encoder
    /// rgb48le frames in -> a ProRes .mov, written to `<path>.part.mov` and renamed on close (frame count on disk asserted).
    /// `.intermediate`: ProRes 4444 XQ 12-bit without alpha (the stage files, BT.709 tagged); `.final`: ProRes 422 HQ.
    /// Colour tags: by default the BT.709 trio (primaries / transfer / matrix, limited range); `matrixOnlyTags` (the "log" output)
    /// tags only the matrix (primaries and transfer stay unspecified). `comment` is stored as the movie comment.
    /// With `audioFrom` the first audio track of that file is carried over as pcm_s24le, cut to the frame window `audioRange`;
    /// no audio stream when the source has none. Never anything like -shortest: the video defines the duration.
    public final class Encoder {
        public enum Kind: Sendable { case intermediate, final }

        public let path: String
        let tmp: String
        let width: Int, height: Int, kind: Kind
        let fps: (num: Int, den: Int)
        let writer: AVAssetWriter
        let videoIn: AVAssetWriterInput
        let adaptor: AVAssetWriterInputPixelBufferAdaptor
        var audioIn: AVAssetWriterInput?
        var audio: AudioCarry?
        let matrixOnly: Bool
        public private(set) var count = 0
        var finished = false

        public init(path: String, width: Int, height: Int, fps: String, kind: Kind, audioFrom: String? = nil, audioRange: (start: Int, count: Int)? = nil,
                    matrixOnlyTags: Bool = false, comment: String? = nil) throws {
            self.path = path; self.width = width; self.height = height; self.kind = kind; matrixOnly = matrixOnlyTags
            self.fps = MediaIO.fpsFraction(fps)
            tmp = path + ".part.mov"
            try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
            try? FileManager.default.removeItem(atPath: tmp)
            writer = try AVAssetWriter(outputURL: URL(fileURLWithPath: tmp), fileType: .mov)
            let pixfmt = kind == .intermediate ? kCVPixelFormatType_4444AYpCbCr16 : kCVPixelFormatType_422YpCbCr16
            var vs: [String: Any] = [AVVideoCodecKey: kind == .intermediate ? AVVideoCodecType(rawValue: "ap4x") : AVVideoCodecType.proRes422HQ,
                                     AVVideoWidthKey: width, AVVideoHeightKey: height]
            // without this the XQ stream carries an alpha plane (yuva444p12le)
            if kind == .intermediate { vs[AVVideoCompressionPropertiesKey] = [kVTCompressionPropertyKey_PreserveAlphaChannel as String: false] }
            if !matrixOnlyTags {
                vs[AVVideoColorPropertiesKey] = [AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2, AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                                                 AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2]
            }
            videoIn = AVAssetWriterInput(mediaType: .video, outputSettings: vs)
            videoIn.expectsMediaDataInRealTime = false
            adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: videoIn, sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: pixfmt, kCVPixelBufferWidthKey as String: width, kCVPixelBufferHeightKey as String: height])
            writer.add(videoIn)
            if let src = audioFrom {
                let r = audioRange ?? (0, 0)
                if let a = try AudioCarry(from: src, start: r.start, count: r.count, fps: fps) {
                    let ain = AVAssetWriterInput(mediaType: .audio, outputSettings: a.settings)
                    ain.expectsMediaDataInRealTime = false
                    writer.add(ain)
                    audio = a; audioIn = ain
                }
            }
            if let comment {
                // both places QuickTime readers look at: the mdta key and the classic udta ©cmt
                let m = AVMutableMetadataItem(); m.keySpace = .quickTimeMetadata; m.key = AVMetadataKey.quickTimeMetadataKeyComment as NSString; m.value = comment as NSString
                let u = AVMutableMetadataItem(); u.keySpace = .quickTimeUserData; u.key = AVMetadataKey.quickTimeUserDataKeyComment as NSString; u.value = comment as NSString
                writer.metadata = [m, u]
            }
            guard writer.startWriting() else { throw EngineError("cannot start writing \(path): \(writer.error?.localizedDescription ?? "unknown error")") }
            writer.startSession(atSourceTime: .zero)
        }

        func fail(_ what: String) -> EngineError { EngineError("\(what): \(writer.error?.localizedDescription ?? "writer status \(writer.status.rawValue)")") }

        /// Waits for the input to take more data; fails fast when the writer died. `idle` runs while waiting: the writer interleaves
        /// by time and holds the video input back until the audio has caught up, so waiting without feeding the audio would deadlock.
        func waitReady(_ input: AVAssetWriterInput, idle: () throws -> Void = {}) throws {
            while !input.isReadyForMoreMediaData {
                if writer.status == .failed || writer.status == .cancelled { throw fail("encoder stopped") }
                try idle()
                usleep(500)
            }
        }

        /// Moves the audio that belongs before `seconds` into the file (interleaving), or everything with `.infinity`.
        func pumpAudio(upTo seconds: Double) throws {
            guard let a = audio, let ain = audioIn else { return }
            while true {
                if a.pending == nil { a.pending = try a.next() }
                guard let sb = a.pending else { ain.markAsFinished(); audioIn = nil; audio = nil; return }
                guard CMSampleBufferGetPresentationTimeStamp(sb).seconds < seconds else { return }
                if seconds.isFinite { guard ain.isReadyForMoreMediaData else { return } } else { try waitReady(ain) }
                guard ain.append(sb) else { throw fail("audio write failed") }
                a.pending = nil
            }
        }

        /// The frame as the writer's pixel format: BT.709 limited range from our maths; `y416` (A, Y', Cb, Cr) or `v216` (Cb, Y0, Cr, Y1, chroma co-sited, [1 2 1] / 4).
        func pack(_ frame: Data) -> (values: [UInt16], rowValues: Int) {
            let rgb = frame.withUnsafeBytes { raw in
                MLXArray(UnsafeBufferPointer(start: raw.bindMemory(to: UInt16.self).baseAddress, count: width * height * 3), [height, width, 3])
            }.asType(.float32) / Float(65535)
            let c = MediaIO.yCbCr709(fromRGB: rgb)
            let y = c[.ellipsis, 0], cb = c[.ellipsis, 1], cr = c[.ellipsis, 2]
            func u16(_ x: MLXArray) -> MLXArray { clip(round(x), min: 0, max: 65535).asType(.uint16) }
            if kind == .intermediate {
                let alpha = MLXArray.full([height, width], values: MLXArray(UInt16(65535)))
                let p = stacked([alpha, u16(y), u16(cb), u16(cr)], axis: -1).reshaped([height, width * 4])
                eval(p)
                return (p.asArray(UInt16.self), width * 4)
            }
            let np = (width + 1) / 2
            func evenWidth(_ x: MLXArray) -> MLXArray { width % 2 == 0 ? x : concatenated([x, x[0..., (width - 1)...]], axis: 1) }
            func chroma(_ x: MLXArray) -> MLXArray {
                let p = concatenated([x[0..., 0 ..< 1], x, x[0..., (width - 1)...], x[0..., (width - 1)...]], axis: 1)    // [-1 ... width + 1]
                let a = p[0..., 0 ..< 2 * np].reshaped([height, np, 2])[.ellipsis, 0]
                let b = p[0..., 1 ..< 2 * np + 1].reshaped([height, np, 2])[.ellipsis, 0]
                let d = p[0..., 2 ..< 2 * np + 2].reshaped([height, np, 2])[.ellipsis, 0]
                return (a + Float(2) * b + d) / Float(4)
            }
            let yy = evenWidth(y).reshaped([height, np, 2])
            let p = stacked([u16(chroma(cb)), u16(yy[.ellipsis, 0]), u16(chroma(cr)), u16(yy[.ellipsis, 1])], axis: -1).reshaped([height, np * 4])
            eval(p)
            return (p.asArray(UInt16.self), np * 4)
        }

        public func write(_ frame: Data) throws {
            guard !finished else { throw EngineError("encoder is closed") }
            guard frame.count == width * height * 6 else { throw EngineError("encoder got a frame of \(frame.count) bytes, expected \(width * height * 6)") }
            let (vals, rowValues) = pack(frame)
            let t = Double(count * fps.den) / Double(fps.num)
            try waitReady(videoIn) { try pumpAudio(upTo: t + 1) }
            guard let pool = adaptor.pixelBufferPool else { throw fail("encoder has no pixel buffer pool") }
            var pbOut: CVPixelBuffer?
            guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pbOut) == kCVReturnSuccess, let pb = pbOut else { throw EngineError("cannot allocate a pixel buffer") }
            CVPixelBufferLockBaseAddress(pb, [])
            let dst = CVPixelBufferGetBaseAddress(pb)!, stride = CVPixelBufferGetBytesPerRow(pb)
            vals.withUnsafeBytes { src in
                for r in 0 ..< height { memcpy(dst + r * stride, src.baseAddress! + r * rowValues * 2, rowValues * 2) }
            }
            CVPixelBufferUnlockBaseAddress(pb, [])
            // the matrix always; primaries / transfer come from the writer's colour properties unless the output is tagged matrix-only
            CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, .shouldPropagate)
            guard adaptor.append(pb, withPresentationTime: CMTime(value: CMTimeValue(count * fps.den), timescale: CMTimeScale(fps.num))) else { throw fail("video write failed") }
            count += 1
            try pumpAudio(upTo: Double(count * fps.den) / Double(fps.num))
        }

        /// Finishes the file, asserts the frame count on disk and moves it into place.
        public func close() throws {
            guard !finished else { return }
            finished = true
            videoIn.markAsFinished()
            try pumpAudio(upTo: .infinity)
            let sem = DispatchSemaphore(value: 0)
            writer.finishWriting { sem.signal() }
            sem.wait()
            guard writer.status == .completed else { try? FileManager.default.removeItem(atPath: tmp); throw fail("encode failed") }
            try MediaIO.assertFrameCount(tmp, expected: count)
            if FileManager.default.fileExists(atPath: path) { try FileManager.default.removeItem(atPath: path) }
            try FileManager.default.moveItem(atPath: tmp, toPath: path)
        }

        public func abort() {
            finished = true
            if writer.status == .writing { writer.cancelWriting() }
            try? FileManager.default.removeItem(atPath: tmp)
        }
    }
}
