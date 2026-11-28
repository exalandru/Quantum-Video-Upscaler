import AVFoundation
import CoreVideo
import ImageIO
import MediaTestSupport
import MLX
import VideoToolbox
import XCTest
@testable import SeedVR2MLX

/// The AVFoundation media layer: decoder regression bound against the frozen reference decode, exact Y'CbCr maths, the `y416` layout,
/// encoder output (checked with an independent atom reader, not AVFoundation), round trips, audio window, PNG16, refusals.
final class MediaIOTests: XCTestCase {
    static func clip(_ name: String) throws -> String {
        let p = Repo.clips[name]!
        try XCTSkipUnless(FileManager.default.fileExists(atPath: p), "golden clip missing: \(p)")
        return p
    }

    func scratch(_ name: String) -> String {
        let p = Repo.scratch.appendingPathComponent("mediaio_\(name)").path
        try? FileManager.default.removeItem(atPath: p)
        return p
    }

    func unit(_ frames: [Data], w: Int, h: Int) -> MLXArray { unitFrames(frames, height: h, width: w) }

    // ------------------------------------------------------------------------------------------------------------ decoder
    /// Different decoder + exact maths, not swscale: Apple's ProRes decoder keeps more than 10 bit and chroma is upsampled by
    /// VideoToolbox, the reference graph rounds through 10-bit and its own scaler. Measured 52.0 dB (face480) / 55.0 dB (char1080) at max abs ~1800/65535.
    func testDecoderAgainstFrozenReferenceDecodeOfFirstFrame() throws {
        for (name, npy, matrix, size) in [("face480", "face480_f0.npy", "bt601", (854, 480)), ("char1080", "char1080_f0.npy", "bt709", (1920, 1080))] {
            let path = try Self.clip(name)
            let info = try MediaIO.probe(path)
            XCTAssertEqual([info.width, info.height], [size.0, size.1], name)
            XCTAssertEqual(info.fps, "24/1"); XCTAssertEqual(MediaIO.matrix(for: info), matrix, name); XCTAssertEqual(info.colorRange, "tv")
            var got: [Data] = []
            try MediaIO.readFrames(path, info: info, start: 0, count: 1) { got.append($0) }
            XCTAssertEqual(got.count, 1)
            let gold = try Goldens.npy("media", "inputs/\(npy)")
            let m = Metric.of(unit(got, w: info.width, h: info.height)[0], gold.unit)
            print("[parity] decoder \(name): \(m), max abs \(Int((m.maxAbs * 65535).rounded()))/65535 (bound: >= 50 dB, <= 2500/65535)")
            XCTAssertGreaterThanOrEqual(m.psnr, 50, name)
            XCTAssertLessThanOrEqual(m.maxAbs * 65535, 2500, name)
        }
    }

    func testProbeNumbersOfTheGoldenClips() throws {
        let info = try MediaIO.probe(try Self.clip("face480"))
        XCTAssertEqual(info.colorSpace, "smpte170m")
        XCTAssertEqual(info.frames, try MediaIO.countFrames(try Self.clip("face480")))
        XCTAssertGreaterThan(info.frames, 96)       // hone goldens sample frame 96
        XCTAssertEqual(try MediaIO.probe(try Self.clip("char1080")).colorSpace, "bt709")
    }

    func testStartAndCountSelectExactlyThoseFrames() throws {
        let src = scratch("range.mov")
        try TestClip.write(src, frames: 12)
        let info = try MediaIO.probe(src)
        XCTAssertEqual(info.frames, 12)
        var all: [Data] = []
        try MediaIO.readFrames(src, info: info, start: 0, count: 0) { all.append($0) }
        XCTAssertEqual(all.count, 12)
        for (s, c) in [(3, 4), (0, 5), (9, 0), (11, 1), (5, 7)] {
            var part: [Data] = []
            try MediaIO.readFrames(src, info: info, start: s, count: c) { part.append($0) }
            let n = c > 0 ? c : 12 - s
            XCTAssertEqual(part, Array(all[s ..< s + n]), "start \(s) count \(c)")
        }
        XCTAssertThrowsError(try MediaIO.readFrames(src, info: info, start: 12, count: 1) { _ in })
        XCTAssertThrowsError(try MediaIO.readFrames(src, info: info, start: 0, count: 0) { _ in throw EngineError("stop") }) { XCTAssertEqual("\($0)", "stop") }
        XCTAssertEqual(try MediaIO.countFrames(src), 12)
    }

    /// The same on long-GOP H.264 with B-frames (the usual user source): a start between keyframes must not hand out the frames the
    /// decoder needs before it, and frames must come in presentation order.
    func testStartAndCountOnLongGOPH264() throws {
        let src = scratch("range_h264.mp4")
        let (w, h, n) = (96, 64, 40)
        let writer = try AVAssetWriter(outputURL: URL(fileURLWithPath: src), fileType: .mp4)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: w, AVVideoHeightKey: h,
            AVVideoCompressionPropertiesKey: [AVVideoMaxKeyFrameIntervalKey: 30, AVVideoAllowFrameReorderingKey: true,
                                              AVVideoAverageBitRateKey: 2_000_000, AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel]])
        input.expectsMediaDataInRealTime = false
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA, kCVPixelBufferWidthKey as String: w, kCVPixelBufferHeightKey as String: h])
        writer.add(input)
        XCTAssertTrue(writer.startWriting()); writer.startSession(atSourceTime: .zero)
        for i in 0 ..< n {
            while !input.isReadyForMoreMediaData { usleep(500) }
            var pb: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &pb)
            CVPixelBufferLockBaseAddress(pb!, [])
            let base = CVPixelBufferGetBaseAddress(pb!)!.assumingMemoryBound(to: UInt8.self), stride = CVPixelBufferGetBytesPerRow(pb!)
            for y in 0 ..< h { for x in 0 ..< w {
                let o = y * stride + x * 4, bar = abs(x - (i * 7) % w) < 6
                base[o] = UInt8((i * 6) % 256); base[o + 1] = bar ? 240 : UInt8(y * 3); base[o + 2] = bar ? 240 : UInt8(x * 2); base[o + 3] = 255
            }}
            CVPixelBufferUnlockBaseAddress(pb!, [])
            XCTAssertTrue(adaptor.append(pb!, withPresentationTime: CMTime(value: CMTimeValue(i), timescale: 24)))
        }
        input.markAsFinished()
        let sem = DispatchSemaphore(value: 0); writer.finishWriting { sem.signal() }; sem.wait()
        XCTAssertEqual(writer.status, .completed)

        let info = try MediaIO.probe(src)
        XCTAssertEqual(info.frames, n)
        XCTAssertEqual(info.fps, "24/1")
        var all: [Data] = []
        try MediaIO.readFrames(src, info: info, start: 0, count: 0) { all.append($0) }
        XCTAssertEqual(all.count, n)
        for (s, c) in [(5, 4), (17, 3), (29, 2), (31, 5), (33, 0)] {
            var part: [Data] = []
            try MediaIO.readFrames(src, info: info, start: s, count: c) { part.append($0) }
            let k = c > 0 ? c : n - s
            XCTAssertEqual(part.count, k, "start \(s) count \(c)")
            // identical decoder, closed GOPs: the frames are bit-identical to the full decode's
            XCTAssertTrue(part == Array(all[s ..< s + k]), "start \(s) count \(c): not the frames \(s)..<\(s + k)")
        }
    }

    // ------------------------------------------------------------------------------------------------------------ conversion
    /// Closed-form ITU-R conversion in double precision (independent of the MLX implementation).
    func reference(y: Double, cb: Double, cr: Double, kr: Double, kb: Double, full: Bool) -> [Double] {
        let yn: Double, cbn: Double, crn: Double
        if full { yn = y / 65535; cbn = (cb - 32768) / 65535; crn = (cr - 32768) / 65535 }
        else { yn = (y - 4096) / 56064; cbn = (cb - 32768) / 57344; crn = (cr - 32768) / 57344 }
        let r = yn + 2 * (1 - kr) * crn, b = yn + 2 * (1 - kb) * cbn
        return [r, (yn - kr * r - kb * b) / (1 - kr - kb), b]
    }

    func testYCbCrToRGBMatchesTheITUFormulas() {
        var codes: [[Float]] = []
        for y in stride(from: 4096, through: 60160, by: 7000) { for cb in [4096, 20000, 32768, 50000, 61440] { for cr in [4096, 26000, 32768, 40000, 61440] { codes.append([Float(y), Float(cb), Float(cr)]) } } }
        let flat = codes.flatMap { $0 }
        let ycc = MLXArray(flat, [codes.count, 3])
        for (matrix, kr, kb) in [("bt601", 0.299, 0.114), ("bt709", 0.2126, 0.0722)] {
            for full in [false, true] {
                let got = MediaIO.rgb(fromYCbCr: ycc, matrix: matrix, fullRange: full).asArray(Float.self)
                var worst = 0.0
                for (i, c) in codes.enumerated() {
                    let ref = reference(y: Double(c[0]), cb: Double(c[1]), cr: Double(c[2]), kr: kr, kb: kb, full: full)
                    for k in 0 ..< 3 { worst = max(worst, abs(Double(got[i * 3 + k]) - ref[k]) * 65535) }
                }
                print("[parity] ycbcr -> rgb \(matrix) \(full ? "pc" : "tv"): worst \(String(format: "%.4f", worst))/65535")
                XCTAssertLessThanOrEqual(worst, 1, "\(matrix) full \(full)")
            }
        }
        // limited range anchors: black / white of Y' map to 0 / 1, mid grey with neutral chroma stays neutral
        let anchors = MediaIO.rgb(fromYCbCr: MLXArray([Float(4096), 32768, 32768, 60160, 32768, 32768], [2, 3]), matrix: "bt709", fullRange: false).asArray(Float.self)
        for (g, w) in zip(anchors, [0, 0, 0, 1, 1, 1] as [Float]) { XCTAssertEqual(g, w, accuracy: 1e-6) }
    }

    func makeY416(w: Int, h: Int, _ pixel: (Int, Int) -> [UInt16]) throws -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        XCTAssertEqual(CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_4444AYpCbCr16, [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &pb), kCVReturnSuccess)
        let buf = try XCTUnwrap(pb)
        CVPixelBufferLockBaseAddress(buf, [])
        let base = CVPixelBufferGetBaseAddress(buf)!.assumingMemoryBound(to: UInt16.self), stride = CVPixelBufferGetBytesPerRow(buf) / 2
        for y in 0 ..< h { for x in 0 ..< w { let p = pixel(x, y); for k in 0 ..< 4 { base[y * stride + x * 4 + k] = p[k] } } }
        CVPixelBufferUnlockBaseAddress(buf, [])
        CVBufferSetAttachment(buf, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, .shouldPropagate)
        return buf
    }

    /// The y416 component order (A, Y', Cb, Cr per pixel) is pinned against VideoToolbox's own conversion of the same buffer, which does
    /// not depend on any assumption of ours: Cr high must give R > B > G for a Y' of mid grey with Cb neutral.
    func testY416ComponentOrderAgreesWithVideoToolbox() throws {
        let w = 8, h = 4
        let pb = try makeY416(w: w, h: h) { x, _ in [65535, 32128, 32768 + UInt16(x * 500), 40000 + UInt16(x * 1000)] }     // A Y Cb Cr
        var session: VTPixelTransferSession?
        XCTAssertEqual(VTPixelTransferSessionCreate(allocator: nil, pixelTransferSessionOut: &session), noErr)
        var dstOut: CVPixelBuffer?
        CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_64RGBALE, nil, &dstOut)
        let dst = try XCTUnwrap(dstOut)
        XCTAssertEqual(VTPixelTransferSessionTransferImage(try XCTUnwrap(session), from: pb, to: dst), noErr)
        let ours = try MediaIO.rgb48(from: pb, matrix: "bt709", fullRange: false).withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
        CVPixelBufferLockBaseAddress(dst, .readOnly)
        let b = CVPixelBufferGetBaseAddress(dst)!.assumingMemoryBound(to: UInt16.self), stride = CVPixelBufferGetBytesPerRow(dst) / 2
        for y in 0 ..< h { for x in 0 ..< w {
            let r = Double(b[y * stride + x * 4]), g = Double(b[y * stride + x * 4 + 1]), bl = Double(b[y * stride + x * 4 + 2])
            XCTAssertGreaterThan(r, bl); XCTAssertGreaterThan(bl, g)       // VT: red-shifted pixel => the buffer's channel order is A Y Cb Cr
            let o = (y * w + x) * 3
            for (k, v) in [r, g, bl].enumerated() { XCTAssertEqual(Double(ours[o + k]), v, accuracy: 700, "pixel \(x),\(y) channel \(k)") }   // VT's 64-bit path is only ~10-bit exact
        } }
        CVPixelBufferUnlockBaseAddress(dst, .readOnly)
    }

    // ------------------------------------------------------------------------------------------------------------ encoder
    func smoothFrame(_ i: Int, w: Int, h: Int) -> Data {
        var px = [UInt16](repeating: 0, count: w * h * 3)
        for y in 0 ..< h { for x in 0 ..< w {
            let o = (y * w + x) * 3
            px[o] = UInt16(20000 + 25000 * (sin(Double(x) / 11 + Double(i) * 0.2) * 0.5 + 0.5))
            px[o + 1] = UInt16(15000 + 30000 * (cos(Double(y) / 9) * 0.5 + 0.5))
            px[o + 2] = UInt16(10000 + 40000 * (Double(x + y) / Double(w + h)))
        } }
        return px.withUnsafeBufferPointer { Data(buffer: $0) }
    }

    /// Colour varies only vertically: horizontal chroma subsampling loses nothing, so what is left is the codec's 10-bit quantisation
    /// (and proves the chroma siting of the 4:2:2 packing: a shifted filter would show here).
    func verticalFrame(_ i: Int, w: Int, h: Int) -> Data {
        var px = [UInt16](repeating: 0, count: w * h * 3)
        for y in 0 ..< h { for x in 0 ..< w {
            let o = (y * w + x) * 3, t = Double(y) / Double(h - 1)
            px[o] = UInt16(10000 + 40000 * t); px[o + 1] = UInt16(50000 - 30000 * t + Double(i) * 500); px[o + 2] = UInt16(20000 + 20000 * sin(t * 6))
        } }
        return px.withUnsafeBufferPointer { Data(buffer: $0) }
    }

    func roundTrip(_ kind: MediaIO.Encoder.Kind, fourCC: String, content: (Int, Int, Int) -> Data = { MediaIOTests().smoothFrame($0, w: $1, h: $2) }) throws -> Metric {
        let (w, h, n) = (160, 96, 6)
        let out = scratch("rt_\(fourCC).mov")
        let enc = try MediaIO.Encoder(path: out, width: w, height: h, fps: "24/1", kind: kind)
        let src = (0 ..< n).map { content($0, w, h) }
        for f in src { try enc.write(f) }
        try enc.close()
        XCTAssertFalse(FileManager.default.fileExists(atPath: out + ".part.mov"))
        let qt = try QuickTimeInfo.read(out)
        XCTAssertEqual(qt.video?.fourCC, fourCC); XCTAssertEqual(qt.video?.samples, n)
        XCTAssertEqual([qt.video?.width, qt.video?.height], [w, h])
        let info = try MediaIO.probe(out)
        XCTAssertEqual([info.width, info.height, info.frames], [w, h, n]); XCTAssertEqual(info.fps, "24/1")
        XCTAssertEqual(info.colorSpace, "bt709"); XCTAssertEqual(info.colorRange, "tv")
        var back: [Data] = []
        try MediaIO.readFrames(out, info: info, start: 0, count: 0) { back.append($0) }
        return Metric.of(unit(back, w: w, h: h), unit(src, w: w, h: h))
    }

    func testRoundTripXQ() throws {
        let m = try roundTrip(.intermediate, fourCC: "ap4x")
        print("[parity] round trip XQ 4444 12-bit: \(m) (bound >= 60 dB)")
        XCTAssertGreaterThanOrEqual(m.psnr, 60)
    }

    func testRoundTripHQ() throws {
        let m = try roundTrip(.final, fourCC: "apch")
        print("[parity] round trip 422 HQ: \(m) (bound >= 45 dB: measured 47.5, the content has strong horizontal chroma gradients)")
        XCTAssertGreaterThanOrEqual(m.psnr, 45)
    }

    func testRoundTripHQWithoutHorizontalChromaDetail() throws {
        let m = try roundTrip(.final, fourCC: "apch", content: { MediaIOTests().verticalFrame($0, w: $1, h: $2) })
        print("[parity] round trip 422 HQ, vertical-only colour: \(m) (bound >= 55 dB)")
        XCTAssertGreaterThanOrEqual(m.psnr, 55)
    }

    func testOddWidthHQ() throws {
        let out = scratch("odd.mov")
        let enc = try MediaIO.Encoder(path: out, width: 33, height: 20, fps: "24/1", kind: .final)
        for i in 0 ..< 3 { try enc.write(smoothFrame(i, w: 33, h: 20)) }
        try enc.close()
        XCTAssertEqual(try MediaIO.probe(out).width, 33)
    }

    func testTagsAndCommentOfFlatAndLogOutputs() throws {
        for (kind, fcc) in [(MediaIO.Encoder.Kind.intermediate, "ap4x"), (.final, "apch")] {
            let flat = scratch("flat_\(fcc).mov"), log = scratch("log_\(fcc).mov")
            try TestClip.write(flat, frames: 3, kind: kind)
            let enc = try MediaIO.Encoder(path: log, width: 96, height: 64, fps: "24/1", kind: kind, matrixOnlyTags: true, comment: "QVU colour: test")
            for i in 0 ..< 3 { try enc.write(TestClip.frame(i, width: 96, height: 64)) }
            try enc.close()
            let f = try QuickTimeInfo.read(flat), l = try QuickTimeInfo.read(log)
            XCTAssertEqual(f.video?.fourCC, fcc)
            XCTAssertEqual([f.video?.colr?.primaries, f.video?.colr?.transfer, f.video?.colr?.matrix], [1, 1, 1], "flat \(fcc)")
            XCTAssertEqual([l.video?.colr?.primaries, l.video?.colr?.transfer, l.video?.colr?.matrix], [2, 2, 1], "log \(fcc)")
            XCTAssertTrue(f.comments.isEmpty)
            XCTAssertTrue(l.comments.contains("QVU colour: test"), "\(l.comments)")
        }
    }

    // ------------------------------------------------------------------------------------------------------------ audio
    func testAudioSampleRuleReproducesEveryGoldenAudioCase() throws {
        let meta = try Goldens.meta("final")
        var matched: [String] = []
        for (name, c) in (meta["cases"] as! [String: [String: Any]]).sorted(by: { $0.key < $1.key }) {
            guard let streams = Goldens.streamSummary(c)?["streams"] as? [[String: Any]],
                  let a = streams.first(where: { $0["codec_type"] as? String == "audio" }) else { continue }
            let job = c["job"] as! [String: Any], p = job["params"] as! [String: Any]
            let r = job["range"] as! [String: Int]
            let rate = Int(a["sample_rate"] as! String)!, want = Int(a["nb_frames"] as! String)!
            let aStart = (p["audio_start"] as? Int) ?? 0, aCount = (p["audio_count"] as? Int) ?? r["count"]!
            XCTAssertEqual(MediaIO.audioSampleRange(start: aStart, count: aCount, fps: "24/1", rate: rate).count, want, name)
            // and the written file
            let out = scratch("audio_\(name).mov")
            let enc = try MediaIO.Encoder(path: out, width: 96, height: 64, fps: "24/1", kind: .final, audioFrom: try Self.clip("face480"), audioRange: (aStart, aCount))
            for i in 0 ..< r["count"]! { try enc.write(TestClip.frame(i, width: 96, height: 64)) }
            try enc.close()
            let qt = try QuickTimeInfo.read(out)
            XCTAssertEqual(qt.audio?.samples, want, name)
            XCTAssertEqual([qt.audio?.channels, qt.audio?.bits, qt.audio.map { Int($0.rate) }], [a["channels"] as? Int, 24, rate], name)
            XCTAssertEqual(qt.audio?.bigEndian, false)
            matched.append("\(name)=\(want)")
        }
        XCTAssertEqual(matched.count, 4)
        print("[parity] audio sample rule ceil(count/fps*rate) matched golden cases: \(matched.joined(separator: ", "))")
    }

    /// Whole first audio track as 24-bit LE interleaved PCM bytes.
    func pcm(_ path: String) throws -> Data {
        let asset = AVURLAsset(url: URL(fileURLWithPath: path))
        let sem = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var track: AVAssetTrack?
        Task { track = try? await asset.loadTracks(withMediaType: .audio).first; sem.signal() }
        sem.wait()
        let r = try AVAssetReader(asset: asset)
        let out = AVAssetReaderTrackOutput(track: try XCTUnwrap(track), outputSettings: [AVFormatIDKey: kAudioFormatLinearPCM, AVLinearPCMBitDepthKey: 24,
                                           AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false, AVLinearPCMIsNonInterleaved: false])
        r.add(out); r.startReading()
        var d = Data()
        while let sb = out.copyNextSampleBuffer(), let bb = CMSampleBufferGetDataBuffer(sb) {
            var chunk = [UInt8](repeating: 0, count: CMBlockBufferGetDataLength(bb))
            CMBlockBufferCopyDataBytes(bb, atOffset: 0, dataLength: chunk.count, destination: &chunk)
            d.append(contentsOf: chunk)
        }
        return d
    }

    /// The carried audio is the source's samples of the window, not just the right number of them.
    func testCarriedAudioIsTheSourceWindow() throws {
        let clip = try Self.clip("face480")
        let all = try pcm(clip)
        for (start, count) in [(10, 8), (0, 5), (33, 3)] {
            let out = scratch("window_\(start).mov")
            let enc = try MediaIO.Encoder(path: out, width: 96, height: 64, fps: "24/1", kind: .final, audioFrom: clip, audioRange: (start, count))
            for i in 0 ..< count { try enc.write(TestClip.frame(i, width: 96, height: 64)) }
            try enc.close()
            let w = MediaIO.audioSampleRange(start: start, count: count, fps: "24/1", rate: 32000)
            XCTAssertEqual(try pcm(out), all.subdata(in: w.first * 6 ..< (w.first + w.count!) * 6), "start \(start) count \(count)")
        }
    }

    /// Several seconds of video with the whole audio window: the writer's interleaving must not stall either input.
    func testLongClipWithAudioDoesNotStall() throws {
        let clip = try Self.clip("face480")
        let out = scratch("long.mov"), n = 120
        let enc = try MediaIO.Encoder(path: out, width: 96, height: 64, fps: "24/1", kind: .final, audioFrom: clip, audioRange: (0, n))
        for i in 0 ..< n { try enc.write(TestClip.frame(i, width: 96, height: 64)) }
        try enc.close()
        let qt = try QuickTimeInfo.read(out)
        XCTAssertEqual(qt.video?.samples, n); XCTAssertEqual(qt.audio?.samples, n * 32000 / 24)
    }

    func testAudioWindowStartAndMissingAudio() throws {
        XCTAssertEqual(MediaIO.audioSampleRange(start: 10, count: 8, fps: "24/1", rate: 32000).first, 13334)
        XCTAssertEqual(MediaIO.audioSampleRange(start: 0, count: 24, fps: "24000/1001", rate: 48000).count, 48048)
        XCTAssertNil(MediaIO.audioSampleRange(start: 3, count: 0, fps: "24/1", rate: 48000).count)
        // a source without audio gives a file without an audio stream
        let src = scratch("noaudio_src.mov"), out = scratch("noaudio_out.mov")
        try TestClip.write(src, frames: 3)
        let enc = try MediaIO.Encoder(path: out, width: 96, height: 64, fps: "24/1", kind: .final, audioFrom: src, audioRange: (0, 3))
        for i in 0 ..< 3 { try enc.write(TestClip.frame(i, width: 96, height: 64)) }
        try enc.close()
        XCTAssertNil(try QuickTimeInfo.read(out).audio)
    }

    // ------------------------------------------------------------------------------------------------------------ PNG16, refusals
    func testPNG16KeepsEvery16BitValue() throws {
        let (w, h) = (37, 11)
        var px = [UInt16](repeating: 0, count: w * h * 3)
        for i in 0 ..< px.count { px[i] = UInt16(truncatingIfNeeded: i * 2749 + 17) }
        let data = px.withUnsafeBufferPointer { Data(buffer: $0) }
        let out = scratch("p16.png")
        try MediaIO.writePNG16(path: out, frame: data, width: w, height: h)
        XCTAssertFalse(FileManager.default.fileExists(atPath: out + ".part.png"))
        let back = try Repo.readPNG16(out)
        XCTAssertEqual(back, data)
    }

    func testUnsupportedSourceIsRefusedWithTheFileName() throws {
        let bad = scratch("not a video.mkv")
        try Data("this is not media".utf8).write(to: URL(fileURLWithPath: bad))
        XCTAssertThrowsError(try MediaIO.probe(bad)) {
            let m = "\($0)"
            XCTAssertTrue(m.contains("not a video.mkv") && m.contains("AVFoundation"), m)
        }
        XCTAssertThrowsError(try MediaIO.probe("/nonexistent/clip.mov")) { XCTAssertTrue("\($0)".contains("clip.mov")) }
    }

    /// A full-range (pc) source: the probe reports `pc`, and the decoded black / white are 0 / 65535 (VideoToolbox rescales into y416's limited range).
    func testFullRangeSourceDecodesToFullSwing() throws {
        let out = scratch("fullrange.mov"), (w, h) = (64, 64)
        let wr = try AVAssetWriter(outputURL: URL(fileURLWithPath: out), fileType: .mov)
        let vin = AVAssetWriterInput(mediaType: .video, outputSettings: [AVVideoCodecKey: AVVideoCodecType.hevc, AVVideoWidthKey: w, AVVideoHeightKey: h,
            AVVideoColorPropertiesKey: [AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2, AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                                        AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2]])
        let ad = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: vin, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, kCVPixelBufferWidthKey as String: w, kCVPixelBufferHeightKey as String: h])
        wr.add(vin); XCTAssertTrue(wr.startWriting()); wr.startSession(atSourceTime: .zero)
        for i in 0 ..< 3 {
            while !vin.isReadyForMoreMediaData { usleep(1000) }
            var pb: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(nil, try XCTUnwrap(ad.pixelBufferPool), &pb)
            let buf = try XCTUnwrap(pb)
            CVPixelBufferLockBaseAddress(buf, [])
            let y = CVPixelBufferGetBaseAddressOfPlane(buf, 0)!.assumingMemoryBound(to: UInt8.self), ys = CVPixelBufferGetBytesPerRowOfPlane(buf, 0)
            for r in 0 ..< h { for c in 0 ..< w { y[r * ys + c] = c < w / 2 ? 0 : 255 } }
            let uv = CVPixelBufferGetBaseAddressOfPlane(buf, 1)!.assumingMemoryBound(to: UInt8.self), us = CVPixelBufferGetBytesPerRowOfPlane(buf, 1)
            for r in 0 ..< h / 2 { for c in 0 ..< w { uv[r * us + c] = 128 } }
            CVPixelBufferUnlockBaseAddress(buf, [])
            ad.append(buf, withPresentationTime: CMTime(value: CMTimeValue(i), timescale: 24))
        }
        vin.markAsFinished()
        let sem = DispatchSemaphore(value: 0)
        wr.finishWriting { sem.signal() }; sem.wait()
        let info = try MediaIO.probe(out)
        XCTAssertEqual(info.colorRange, "pc"); XCTAssertEqual(info.frames, 3)
        var first: Data?
        try MediaIO.readFrames(out, info: info, start: 0, count: 1) { first = $0 }
        let px = try XCTUnwrap(first).withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
        for k in 0 ..< 3 {
            XCTAssertLessThan(px[(10 * w + 5) * 3 + k], 400, "black, channel \(k)")
            XCTAssertGreaterThan(px[(10 * w + 60) * 3 + k], 65535 - 400, "white, channel \(k)")
        }
    }

    func testFPSStrings() {
        XCTAssertEqual(MediaIO.fpsString(minFrameDuration: CMTime(value: 1001, timescale: 24000), nominal: 0), "24000/1001")
        XCTAssertEqual(MediaIO.fpsString(minFrameDuration: CMTime(value: 25, timescale: 600), nominal: 0), "24/1")
        XCTAssertEqual(MediaIO.fpsString(minFrameDuration: .invalid, nominal: 29.97), "30000/1001")
        XCTAssertEqual(MediaIO.fpsString(minFrameDuration: CMTime(value: 1, timescale: 25), nominal: 25), "25/1")
        XCTAssertEqual(MediaIO.fpsString(minFrameDuration: CMTime(value: 1, timescale: 12), nominal: 0), "12/1")
    }
}
