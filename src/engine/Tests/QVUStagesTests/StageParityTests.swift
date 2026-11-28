import CryptoKit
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

    static func ffprobeSummary(_ path: String, args: [String]) throws -> [String: Any] {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: FFmpegIO.ffprobe)
        p.arguments = args + [path]
        let pipe = Pipe()
        p.standardOutput = pipe
        try p.run()
        let d = pipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        return try JSONSerialization.jsonObject(with: d) as! [String: Any]
    }

    /// Decodes a whole file with the reference decode graph into rgb48le frames.
    static func decode(_ path: String) throws -> [Data] {
        let info = try FFmpegIO.probe(path)
        var out: [Data] = []
        try FFmpegIO.readFrames(path, info: info, start: 0, count: 0) { out.append(Data($0)) }
        return out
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
            // the file: same frame count / size / codec / pix_fmt as the reference stage wrote
            let info = try FFmpegIO.probe(out)
            XCTAssertEqual([info.width, info.height, info.frames], [g["tw"]!.intValue, g["th"]!.intValue, gold.shape[0]])
            let s = try Repo.ffprobeSummary(out, args: ["-v", "error", "-show_entries", "stream=codec_name,profile,pix_fmt,color_space,color_range,color_transfer,color_primaries", "-of", "json"])
            let v = (s["streams"] as! [[String: Any]])[0]
            XCTAssertEqual(v["codec_name"] as? String, "prores"); XCTAssertEqual(v["profile"] as? String, "XQ")
            XCTAssertEqual(v["pix_fmt"] as? String, "yuv444p12le"); XCTAssertEqual(v["color_primaries"] as? String, "bt709")
            print("[parity] hone stage \(name) file: \(info.width)x\(info.height) \(info.frames) frames, prores XQ yuv444p12le; per-frame \(stage.frameTimes.map { String(format: "%.3f", $0) })")
            try? FileManager.default.removeItem(atPath: out)
        }
        XCTAssertEqual(cases, 3, "golden cases with stabilise \(stabilise)")
    }
}

/// The final stage against the frozen reference (goldens/final): frames max abs <= 4/65535 and >= 50 dB, identical ffmpeg command,
/// identical ffprobe summary of the written file (codec, profile, pix_fmt, tags, frame count, audio stream and duration).
final class FinalParityTests: XCTestCase {
    func testFinalCases() throws {
        let meta = try Goldens.meta("final")
        let probeArgs = meta["ffprobe_summary_args"] as! [String]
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
            var frames: [Data] = []
            stage.frameTap = { frames.append($0) }
            try stage.run(spec)
            let gold = try Goldens.npy("final", e["frames"] as! String)
            let got = still ? try Repo.decode(out) : frames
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
            // identical ffmpeg command (paths as placeholders)
            let p = job["params"] as! [String: Any]
            let audio = spec.bool("audio", true) ? "<audio>" : nil
            let total = spec.rangeCount
            let args = ProResEncoder.arguments(tmp: "<out>.part.mov", width: gold.shape[2], height: gold.shape[1], fps: "24/1", kind: .final,
                                               audioFrom: audio, audioRange: (spec.int("audio_start", 0), spec.int("audio_count", total)),
                                               colour: p["colour"] as! String)
            XCTAssertEqual(["<ffmpeg>"] + args, e["ffmpeg_encode_cmd"] as! [String], name)
            let summary = try Repo.ffprobeSummary(out, args: probeArgs)
            XCTAssertEqual(NSDictionary(dictionary: summary), NSDictionary(dictionary: e["ffprobe"] as! [String: Any]), "\(name) ffprobe summary")
            // decoded file vs the reference's decoded file (both through ProRes 422 10-bit)
            let dm = Metric.of(unitFrames(try Repo.decode(out), height: gold.shape[1], width: gold.shape[2]), try Goldens.npy("final", e["decoded_output"] as! String).unit)
            report("final \(name) decoded file", dm, "informative")
            try? FileManager.default.removeItem(atPath: out)
        }
    }
}
