import Foundation
import XCTest
import MLX
import SeedVR2MLX
@testable import QVUStages

/// The standalone `stabilise` stage and stabilise_frame against the frozen reference goldens (goldens/stabilise): >= 45 dB on the
/// uint16 frames handed to the encoder, identical frame count / size / codec / ffmpeg command / done event.
final class StabiliseParityTests: XCTestCase {
    func testSplitSigma() throws {
        let meta = try Goldens.meta("stabilise")
        for (k, v) in meta["split_sigma"] as! [String: NSNumber] {
            let parts = k.split(separator: "/")
            XCTAssertEqual(Stabiliser.splitSigma(height: Int(parts[0])!, band: String(parts[1])), v.doubleValue, k)
        }
        for (k, v) in meta["split_sigma_override"] as! [String: NSNumber] {
            let parts = k.split(separator: "/")
            XCTAssertEqual(Stabiliser.splitSigma(height: Int(parts[0])!, band: "medium", split: Double(parts[1])!), v.doubleValue, k)
        }
    }

    /// stabilise_frame on the decoded golden input (float32 output) for 3 (t, radius, band) cases.
    func testStabiliseFrameGoldens() throws {
        let meta = try Goldens.meta("stabilise")
        let frames = try Goldens.npy("stabilise", "inputs/frames.npy")
        let T = frames.shape[0], H = frames.shape[1], W = frames.shape[2]
        let all = frames.data.withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
        let gpu = frames.mlx()
        let halves = (0 ..< T).map { t in all.withUnsafeBufferPointer { Stabiliser.halfLumaU8(rgb48: $0.baseAddress! + t * H * W * 3, width: W, height: H) } }
        for (name, e) in (meta["frame"] as! [String: [String: Any]]).sorted(by: { $0.key < $1.key }) {
            let t = e["t"] as! Int, nbs = e["neighbours"] as! [Int], sigma = (e["sigma"] as! NSNumber).doubleValue
            let dis = DISOpticalFlow.medium
            let list = nbs.map { n in
                (frame: gpu[n], flowHalf: dis.calc(halves[t].pixels, halves[n].pixels, width: halves[t].width, height: halves[t].height))
            }
            let out = Stabiliser.stabiliseFrame(cur: gpu[t], neighbours: list, halfWidth: halves[t].width, halfHeight: halves[t].height,
                                                strength: 1, sigma: sigma)
            let m = Metric.of(out, try Goldens.npy("stabilise", e["output"] as! String).unit)
            report("stabilise_frame \(name)", m, ">= 45 dB")
            XCTAssertGreaterThanOrEqual(m.psnr, 45, name)
        }
    }

    func testStageCases() throws {
        let meta = try Goldens.meta("stabilise")
        let input = try Goldens.url("stabilise", "input.mov").path
        for (name, e) in (meta["stage"] as! [String: [String: Any]]).sorted(by: { $0.key < $1.key }) {
            let params = e["params"] as! [String: Any]
            let out = Repo.scratch.appendingPathComponent("stabilise_\(name).mov").path
            var lines: [String] = []
            let stage = StabiliseStage(events: EventSink.capturing { lines.append($0) })
            var got: [Data] = []
            stage.frameTap = { got.append($0) }
            try stage.run(StageSpec(stage: "stabilise", input: input, output: out, params: params))
            let gold = try Goldens.npy("stabilise", e["frames"] as! String)
            XCTAssertEqual(got.count, gold.shape[0], name)
            let m = Metric.of(unitFrames(got, height: gold.shape[1], width: gold.shape[2]), gold.unit)
            report("stabilise stage \(name)", m, ">= 45 dB")
            XCTAssertGreaterThanOrEqual(m.psnr, 45, name)
            // done event: frames / width / height as the reference's
            let parsed = lines.compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
            let done = parsed.last!
            let gdone = (e["events"] as! [[String: Any]]).last!
            for k in ["event", "frames", "width", "height"] { XCTAssertEqual(done[k].map { "\($0)" }, gdone[k].map { "\($0)" }, "\(name) done \(k)") }
            // the ffmpeg command and the file
            let args = ProResEncoder.arguments(tmp: "<out>.part.mov", width: gold.shape[2], height: gold.shape[1], fps: "24/1", kind: .intermediate)
            XCTAssertEqual(["<ffmpeg>"] + args, e["ffmpeg_encode_cmd"] as! [String], name)
            let info = try FFmpegIO.probe(out)
            XCTAssertEqual([info.width, info.height, info.frames], [gold.shape[2], gold.shape[1], gold.shape[0]], name)
            let s = try Repo.ffprobeSummary(out, args: ["-v", "error", "-show_entries", "stream=codec_name,profile,pix_fmt", "-of", "json"])
            let v = (s["streams"] as! [[String: Any]])[0]
            XCTAssertEqual(v["codec_name"] as? String, "prores"); XCTAssertEqual(v["profile"] as? String, "XQ")
            XCTAssertEqual(v["pix_fmt"] as? String, "yuv444p12le")
            print("[parity] stabilise stage \(name) file: \(info.width)x\(info.height) \(info.frames) frames, prores XQ yuv444p12le")
            try? FileManager.default.removeItem(atPath: out)
        }
    }

    func testStageErrors() throws {
        let input = try Goldens.url("stabilise", "input.mov").path
        let out = Repo.scratch.appendingPathComponent("stabilise_bad.mov").path
        XCTAssertThrowsError(try StabiliseStage(events: EventSink.capturing { _ in }).run(
            StageSpec(stage: "stabilise", input: input, output: out, params: ["pick": 10])))
        XCTAssertFalse(FileManager.default.fileExists(atPath: out))
        XCTAssertThrowsError(try NativeStages.run(StageSpec(stage: "nope", input: input, output: out), events: EventSink.capturing { _ in }))
    }
}
