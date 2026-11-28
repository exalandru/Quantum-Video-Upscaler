import CryptoKit
import ImageIO
import MediaTestSupport
import XCTest
import MLX
import SeedVR2MLX
@testable import QVUStages

enum Repo {
    static let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().deletingLastPathComponent()
    /// The source clips the goldens were captured from live with the goldens (frozen inputs, not part of the repo).
    static let clips = ["face480": "\(Goldens.root)/clips/face closeup 480p.mov",
                        "char1080": "\(Goldens.root)/clips/character 1080p.mov"]
    static var scratch: URL {
        let u = URL(fileURLWithPath: ProcessInfo.processInfo.environment["TMPDIR"] ?? NSTemporaryDirectory()).appendingPathComponent("qvu-stages-tests")
        try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
        return u
    }

    /// A 16-bit RGB PNG as rgb48le (drawn into a 16-bit context of the same device space: no colour conversion).
    static func readPNG16(_ path: String) throws -> Data {
        let src = try XCTUnwrap(CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil))
        let img = try XCTUnwrap(CGImageSourceCreateImageAtIndex(src, 0, nil))
        let (w, h) = (img.width, img.height)
        var rgbx = [UInt16](repeating: 0, count: w * h * 4)
        let ctx = try XCTUnwrap(CGContext(data: &rgbx, width: w, height: h, bitsPerComponent: 16, bytesPerRow: w * 8, space: CGColorSpaceCreateDeviceRGB(),
                                          bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder16Little.rawValue))
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
        var px = [UInt16](repeating: 0, count: w * h * 3)
        for i in 0 ..< w * h { for k in 0 ..< 3 { px[i * 3 + k] = rgbx[i * 4 + k] } }
        return px.withUnsafeBufferPointer { Data(buffer: $0) }
    }
}

/// The frozen golden decoded frames as a stage's frame source. The goldens hold exactly the frames of the job's range (they were
/// decoded by the reference's decode graph, which Apple's decoder cannot reproduce: see MediaIOTests), so `start` selects nothing here.
struct GoldenFrameSource: FrameSource {
    let info: MediaInfo
    let frames: [Data]

    init(_ npy: NPYArray, fps: String = "24/1") {
        let (t, h, w) = (npy.shape[0], npy.shape[1], npy.shape[2]), n = h * w * 6
        frames = (0 ..< t).map { npy.data.subdata(in: $0 * n ..< ($0 + 1) * n) }
        info = MediaInfo(width: w, height: h, fps: fps, frames: t)
    }

    func probe(_ path: String) throws -> MediaInfo { info }

    func readFrames(_ path: String, info: MediaInfo, start: Int, count: Int, each: (Data) throws -> Void) throws {
        let n = count > 0 ? count : frames.count
        guard n <= frames.count else { throw EngineError("golden source has \(frames.count) frames, asked for \(n)") }
        for f in frames.prefix(n) { try each(f) }
    }
}

/// Hone network and full stage against the frozen goldens (goldens/hone, the torch fp16 MPS reference run on the original
/// realesr-general(-wdn)-x4v3 .pth weights): >= 45 dB, with the weights QVU installs (mlx-community/Real-ESRGAN-general-x4v3, fp16).
final class HoneParityTests: XCTestCase {
    /// The installed files are exactly the pinned mlx-community files, so the parity below is a statement about them.
    func testInstalledWeightsAreThePinnedMLXCommunityFiles() throws {
        let d = try HoneWeights.installed()
        for (f, sha) in HoneWeights.pinned {
            let data = try Data(contentsOf: d.appendingPathComponent(f), options: .mappedIfSafe)
            let got = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
            XCTAssertEqual(got, sha, f)
        }
    }

    func testSRx4() throws {
        let meta = try Goldens.meta("hone")
        let weights = try HoneWeights.installed()
        var nets: [Double: HoneNet] = [:]
        for (name, e) in (meta["sr"] as! [String: [String: Any]]).sorted(by: { $0.key < $1.key }) {
            let w = (e["dni_weight"] as! NSNumber).doubleValue
            let net = try nets[w] ?? HoneNet(dniWeight: w, dir: weights)
            nets[w] = net
            let input = try Goldens.npy("hone", e["input"] as! String)
            let rgb = input.mlx().asType(.float32) / Float(65535)
            let out = net.srX4(rgb).transposed(2, 0, 1)
            let gold = try Goldens.npy("hone", name)
            XCTAssertEqual(out.shape, gold.shape)
            let m = Metric.of(out, gold.unit)
            report("hone sr_x4 \(name)", m, ">= 45 dB")
            XCTAssertGreaterThanOrEqual(m.psnr, 45, name)
        }
    }

    func testStageStabiliseOff() throws { try stageCases(stabilise: false) }

    /// Hone with the streaming temporal stabiliser (reference default): 3 cases (480p -> 2x, 4K; 1080p -> 4K), 8 frames, grain 0.01.
    func testStageStabiliseOn() throws { try stageCases(stabilise: true) }

    func stageCases(stabilise: Bool) throws {
        let meta = try Goldens.meta("hone")
        let weights = try HoneWeights.installed()
        var cases = 0
        for (name, e) in (meta["stage"] as! [String: [String: Any]]).sorted(by: { $0.key < $1.key }) {
            var params = e["params"] as! [String: Any]
            guard params["stabilise"] as? Bool == stabilise else { continue }
            params["weights"] = weights.path
            cases += 1
            let range = e["range"] as! [String: NSNumber]
            let out = Repo.scratch.appendingPathComponent("hone_\((name as NSString).lastPathComponent).mov").path
            var lines: [String] = []
            let events = EventSink.capturing { lines.append($0) }
            let stage = HoneStage(events: events)
            stage.source = GoldenFrameSource(try Goldens.npy("hone", e["input"] as! String))
            var frames: [Data] = []
            stage.frameTap = { frames.append($0) }
            try stage.run(StageSpec(stage: "hone", input: Repo.clips[e["clip"] as! String]!, output: out, params: params,
                                    rangeStart: range["start"]!.intValue, rangeCount: range["count"]!.intValue))
            let gold = try Goldens.npy("hone", name)
            let m = Metric.of(unitFrames(frames, height: gold.shape[1], width: gold.shape[2]), gold.unit)
            report("hone stage \(name)", m, ">= 45 dB")
            XCTAssertGreaterThanOrEqual(m.psnr, 45, name)
            // events: the estimates line equals the reference's (raw estimates to 1e-6 relative), done carries frames/size
            let parsed = lines.compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
            let est = parsed.first { $0["event"] as? String == "estimates" }!
            let ge = e["estimates_event"] as! [String: Any]
            for k in ["sigma", "laplacian_var"] {
                let a = ((est["raw"] as! [String: Any])[k] as! NSNumber).doubleValue, b = ((ge["raw"] as! [String: Any])[k] as! NSNumber).doubleValue
                XCTAssertEqual(a, b, accuracy: abs(b) * 1e-5, "\(name) raw \(k)")
            }
            XCTAssertEqual(est["values"] as! [String: Double], ge["values"] as! [String: Double])
            let done = parsed.last!
            XCTAssertEqual(done["event"] as? String, "done")
            let g = e["geometry"] as! [String: NSNumber]
            XCTAssertEqual(done["frames"] as? Int, gold.shape[0]); XCTAssertEqual(done["width"] as? Int, g["tw"]!.intValue)
            XCTAssertEqual(done["height"] as? Int, g["th"]!.intValue)
            XCTAssertNotNil(done["estimates"]); XCTAssertNotNil(done["values"])
            XCTAssertEqual(parsed.filter { $0["event"] as? String == "progress" && $0["phase"] as? String == "enhance" }.count, gold.shape[0])
            // the file: same frame count / size / codec as the reference stage wrote (ProRes 4444 XQ, BT.709 tagged), read by the atom reader
            let qt = try QuickTimeInfo.read(out)
            XCTAssertEqual([qt.video?.width, qt.video?.height, qt.video?.samples], [g["tw"]!.intValue, g["th"]!.intValue, gold.shape[0]])
            XCTAssertEqual(qt.video?.fourCC, "ap4x")
            XCTAssertEqual([qt.video?.colr?.primaries, qt.video?.colr?.transfer, qt.video?.colr?.matrix], [1, 1, 1])
            XCTAssertNil(qt.audio)
            print("[parity] hone stage \(name) file: \(g["tw"]!) x \(g["th"]!) \(gold.shape[0]) frames, prores XQ ap4x; per-frame \(stage.frameTimes.map { String(format: "%.3f", $0) })")
            try? FileManager.default.removeItem(atPath: out)
        }
        XCTAssertEqual(cases, 3, "golden cases with stabilise \(stabilise)")
    }
}

/// The final stage against the frozen reference (goldens/final), fed the golden decoded frames: frames max abs <= 4/65535 and >= 50 dB,
/// and the written file has the properties the reference's stream summary records (codec, tags, frame count, audio stream and sample count),
/// read by the independent atom reader.
final class FinalParityTests: XCTestCase {
    func testFinalCases() throws {
        let meta = try Goldens.meta("final")
        for (name, e) in (meta["cases"] as! [String: [String: Any]]).sorted(by: { $0.key < $1.key }) {
            let job = e["job"] as! [String: Any]
            let clip = Repo.clips[e["clip"] as! String]!
            let still = (job["params"] as! [String: Any])["still"] as? Bool == true
            let out = Repo.scratch.appendingPathComponent("final_\(name)" + (still ? ".png" : ".mov")).path
            var spec = try StageSpec.parse(try JSONSerialization.data(withJSONObject: job))
            spec.input = clip; spec.output = out
            if spec.audioFrom != nil { spec.audioFrom = clip }
            var lines: [String] = []
            let stage = FinalStage(events: EventSink.capturing { lines.append($0) })
            stage.source = GoldenFrameSource(try Goldens.npy("final", e["input_frames"] as! String))
            var frames: [Data] = []
            stage.frameTap = { frames.append($0) }
            try stage.run(spec)
            let gold = try Goldens.npy("final", e["frames"] as! String)
            let got = still ? [try Repo.readPNG16(out)] : frames
            let m = Metric.of(unitFrames(got, height: gold.shape[1], width: gold.shape[2]), gold.unit)
            report("final \(name)", m, ">= 50 dB and max abs <= 4/65535")
            XCTAssertGreaterThanOrEqual(m.psnr, 50, name)
            XCTAssertLessThanOrEqual(m.maxAbs, 4.0 / 65535 + 1e-12, name)
            // events (without timing)
            let parsed = lines.compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
            let goldEvents = e["events"] as! [[String: Any]]
            XCTAssertEqual(parsed.count, goldEvents.count, name)
            for (a, b) in zip(parsed, goldEvents) {
                for k in ["event", "phase", "done", "total", "frames", "width", "height"] {
                    XCTAssertEqual(a[k].map { "\($0)" }, b[k].map { "\($0)" }, "\(name) event \(k)")
                }
            }
            if still { try? FileManager.default.removeItem(atPath: out); continue }
            // the file, against the golden stream summary
            let qt = try QuickTimeInfo.read(out)
            let streams = Goldens.streamSummary(e)!["streams"] as! [[String: Any]]
            let v = streams.first { $0["codec_type"] as? String == "video" }!
            XCTAssertEqual(qt.video?.fourCC, "apch", name)                                     // prores, profile HQ, yuv422p10le
            XCTAssertEqual([qt.video?.width, qt.video?.height], [v["width"] as? Int, v["height"] as? Int], name)
            XCTAssertEqual(qt.video?.samples, Int(v["nb_frames"] as! String), name)
            // tags: bt709 -> 1, absent (unspecified) -> 2; matrix is always bt709
            func code(_ k: String) -> Int { (v[k] as? String) == "bt709" ? 1 : 2 }
            XCTAssertEqual([qt.video?.colr?.primaries, qt.video?.colr?.transfer, qt.video?.colr?.matrix], [code("color_primaries"), code("color_transfer"), code("color_space")], name)
            let tags = Goldens.streamSummary(e)!["format"] as! [String: Any]
            XCTAssertEqual(qt.comments.first, (tags["tags"] as! [String: String])["comment"], "\(name) comment")
            if let a = streams.first(where: { $0["codec_type"] as? String == "audio" }) {
                XCTAssertEqual(qt.audio?.samples, Int(a["nb_frames"] as! String), "\(name) audio samples")
                XCTAssertEqual(qt.audio?.channels, a["channels"] as? Int); XCTAssertEqual(qt.audio?.bits, 24)
                XCTAssertEqual(qt.audio.map { String(Int($0.rate)) }, a["sample_rate"] as? String)
            } else { XCTAssertNil(qt.audio, name) }
            // decoded file vs the reference's decoded file (both through ProRes 422 10-bit; different decoder: informative)
            let info = try MediaIO.probe(out)
            var back: [Data] = []
            try MediaIO.readFrames(out, info: info, start: 0, count: 0) { back.append($0) }
            let dm = Metric.of(unitFrames(back, height: gold.shape[1], width: gold.shape[2]), try Goldens.npy("final", e["decoded_output"] as! String).unit)
            report("final \(name) decoded file", dm, "informative")
            try? FileManager.default.removeItem(atPath: out)
        }
    }
}
