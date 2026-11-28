import Foundation
import MLX
import XCTest
@testable import SeedVR2MLX

/// The stage-job contract of the engine process: parsing of the file the app writes, events, weight checks. Heavier cases
/// (a real run on a tiny synthetic movie) skip when no SeedVR2 model is installed (install one with the app or
/// `qvu-cli install 3b --precision q6`).
final class EngineContractTests: XCTestCase {
    /// Params of an installed model, as the app writes them; skips when none is installed.
    func installed() throws -> String {
        guard let p = Paths.installedSeedParams() else { throw XCTSkip("no SeedVR2 model installed in \(Paths.installedModels.path)") }
        return p.map { "\"\($0.key)\":\"\($0.value)\"" }.joined(separator: ",")
    }

    func testParsesTheJSONTheAppWrites() throws {
        // verbatim shape of QueueController.runStep (spec + params from Stage.engineParams + MLX extras)
        let json = """
        {"input":"/tmp/a b.mov","output":"/tmp/stage-1.mov","stage":"seedvr2",
         "params":{"model":"7b_sharp","output":"x4","softness":0.25,"color":"wavelet","seed":123456,"batch":"33",
                   "precision":"q6","dit":"/m/seedvr2-7b-sharp/q6/dit.safetensors","vae":"/m/seedvr2-vae/vae.safetensors",
                   "text_pos":"/app/text_pos.safetensors"},
         "range":{"start":40,"count":21}}
        """
        let j = try StageJob.parse(Data(json.utf8))
        XCTAssertEqual(j.stage, "seedvr2"); XCTAssertEqual(j.input, "/tmp/a b.mov"); XCTAssertEqual(j.output, "/tmp/stage-1.mov")
        XCTAssertEqual(j.model, "7b_sharp"); XCTAssertEqual(j.outputSpec, "x4"); XCTAssertEqual(j.softness, 0.25)
        XCTAssertEqual(j.colour, "wavelet"); XCTAssertEqual(j.seed, 123456); XCTAssertEqual(j.batch, "33")
        XCTAssertEqual(j.precision, "q6"); XCTAssertEqual(j.ditPath, "/m/seedvr2-7b-sharp/q6/dit.safetensors")
        XCTAssertEqual(j.vaePath, "/m/seedvr2-vae/vae.safetensors"); XCTAssertEqual(j.textPosPath, "/app/text_pos.safetensors")
        XCTAssertEqual(try SeedWeights.resolve(job: j).dit.lastPathComponent, "dit.safetensors")
        XCTAssertEqual(j.rangeStart, 40); XCTAssertEqual(j.rangeCount, 21)
        // defaults: no range, numeric batch / output, no precision
        let k = try StageJob.parse(Data(#"{"stage":"seedvr2","input":"i","output":"o","params":{"output":1080,"batch":1}}"#.utf8))
        XCTAssertEqual(k.outputSpec, "1080"); XCTAssertEqual(k.batch, "1"); XCTAssertEqual(k.precision, "q8"); XCTAssertEqual(k.rangeCount, 0)
        XCTAssertThrowsError(try SeedWeights.resolve(job: k)) { XCTAssertTrue("\($0)".contains("required")) }
        XCTAssertThrowsError(try StageJob.parse(Data("[]".utf8)))
        XCTAssertThrowsError(try StageJob.parse(Data(#"{"input":"i","output":"o"}"#.utf8)))
    }

    func testEventLinesMatchTheAppProtocol() throws {
        var lines: [String] = []
        let ev = EventSink.capturing { lines.append($0) }
        ev.progress("vae_encode", 3, 21); ev.progress("vae_encode", 3, 21)          // duplicate dropped
        ev.memory(peakGB: 12.34)
        ev.done(frames: 21, width: 1708, height: 960, seconds: 116.52, peakGB: 30.93, extra: ["batch": 21, "overlap": 0])
        ev.error("boom")
        XCTAssertEqual(lines.count, 4)
        let objs = try lines.map { try XCTUnwrap(JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]) }
        XCTAssertEqual(objs[0]["event"] as? String, "progress"); XCTAssertEqual(objs[0]["phase"] as? String, "vae_encode")
        XCTAssertEqual(objs[0]["done"] as? Int, 3); XCTAssertEqual(objs[0]["total"] as? Int, 21)
        XCTAssertEqual(objs[1]["event"] as? String, "memory"); XCTAssertEqual(objs[1]["peak_gb"] as? Double, 12.3)
        XCTAssertEqual(objs[2]["event"] as? String, "done")
        for k in ["frames", "width", "height", "seconds", "peak_gb", "batch", "overlap"] { XCTAssertNotNil(objs[2][k], k) }
        XCTAssertEqual(objs[2]["seconds"] as? Double, 116.5)
        XCTAssertEqual(objs[3]["event"] as? String, "error"); XCTAssertEqual(objs[3]["message"] as? String, "boom")
        // serve mode tags every event with the request id
        lines = []
        ev.tag = ["id": "r1"]; ev.progress("dit", 1, 2)
        XCTAssertTrue(lines[0].contains("\"id\":\"r1\""))
    }

    func testDecodeFilterKeepsTheReferenceColourHandling() {
        let sd = MediaInfo(width: 854, height: 480, fps: "24/1", frames: 145, colorSpace: "smpte170m", colorRange: "tv")
        XCTAssertEqual(FFmpegIO.decodeFilter(info: sd, start: 0, count: 0),
                       "scale=in_color_matrix=bt601:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int,format=rgb48le")
        let hd = MediaInfo(width: 1920, height: 1080, fps: "24/1", frames: 100, colorSpace: "bt709", colorRange: "pc")
        XCTAssertEqual(FFmpegIO.decodeFilter(info: hd, start: 40, count: 21),
                       "trim=start_frame=40:end_frame=61,setpts=PTS-STARTPTS,scale=in_color_matrix=bt709:in_range=pc:out_range=pc:flags=accurate_rnd+full_chroma_int,format=rgb48le")
        XCTAssertEqual(FFmpegIO.matrix(for: MediaInfo(width: 1, height: 1, fps: "1/1", frames: 1, colorSpace: nil)), "bt709")
    }

    func testWeightFilesAreCheckedAgainstTheirManifests() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-weights-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let ditDir = dir.appendingPathComponent("seedvr2-3b/q6"), vaeDir = dir.appendingPathComponent("seedvr2-vae")
        for d in [ditDir, vaeDir] { try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true) }
        let w = SeedWeights(dit: ditDir.appendingPathComponent("dit.safetensors"), vae: vaeDir.appendingPathComponent("vae.safetensors"),
                            textPos: dir.appendingPathComponent("text_pos.safetensors"))
        for f in [w.dit, w.vae, w.textPos] { try Data(count: 10).write(to: f) }
        func manifest(_ d: URL, _ name: String, _ bytes: Int, bits: Int? = nil) throws {
            var o: [String: Any] = ["files": [["path": name, "bytes": bytes, "sha256": "x"]]]
            if let b = bits { o["bits"] = b }
            try JSONSerialization.data(withJSONObject: o).write(to: d.appendingPathComponent("qvu-model.json"))
        }
        try manifest(ditDir, "dit.safetensors", 10, bits: 6); try manifest(vaeDir, "vae.safetensors", 10)
        XCTAssertNoThrow(try w.checkSizes())
        XCTAssertEqual(w.ditBits(), 6)
        try manifest(vaeDir, "vae.safetensors", 11)
        XCTAssertThrowsError(try w.checkSizes()) { XCTAssertTrue("\($0)".contains("the manifest says 11"), "\($0)") }
        try FileManager.default.removeItem(at: w.textPos)
        XCTAssertThrowsError(try w.checkSizes()) { XCTAssertTrue("\($0)".contains("missing"), "\($0)") }
    }

    /// A real (tiny) run: 9 synthetic frames, x2, an installed model. Checks the output file, the events and the model lifecycle.
    func testEngineRunsATinyJobAndReleasesTheModels() throws {
        let weights = try installed()
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-engine-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let src = dir.appendingPathComponent("in.mov").path
        let gen = Process()
        gen.executableURL = URL(fileURLWithPath: FFmpegIO.ffmpeg)
        gen.arguments = ["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=24:duration=0.5", "-frames:v", "9", "-c:v", "prores_ks", "-profile:v", "3", src]
        try gen.run(); gen.waitUntilExit()
        XCTAssertEqual(gen.terminationStatus, 0)

        var lines: [String] = []
        let ev = EventSink.capturing { lines.append($0) }
        let engine = SeedVR2Engine(events: ev)
        let out = dir.appendingPathComponent("out.mov").path
        let job = try StageJob.parse(Data(#"{"stage":"seedvr2","input":"\#(src)","output":"\#(out)","params":{"output":"x2","softness":0.3,"color":"lab","seed":7,"batch":"auto",\#(weights)},"range":{"start":0,"count":9}}"#.utf8))
        let s = try engine.run(job)
        XCTAssertEqual(s.frames, 9); XCTAssertEqual(s.width, 192); XCTAssertEqual(s.height, 128)
        XCTAssertEqual(try FFmpegIO.countFrames(out), 9)
        let info = try FFmpegIO.probe(out)
        XCTAssertEqual(info.width, 192); XCTAssertEqual(info.height, 128)
        XCTAssertFalse(FileManager.default.fileExists(atPath: out + ".part.mov"))
        let objs = lines.compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
        let phases = objs.filter { $0["event"] as? String == "progress" }.compactMap { $0["phase"] as? String }
        var order: [String] = []
        for p in phases where order.last != p { order.append(p) }
        XCTAssertEqual(order, ["decode", "vae_encode", "dit", "vae_decode", "encode"])
        XCTAssertEqual(objs.last?["event"] as? String, "done")
        XCTAssertEqual(objs.last?["frames"] as? Int, 9)
        XCTAssertGreaterThan(objs.last?["peak_gb"] as? Double ?? 0, 0)
        XCTAssertFalse(engine.modelsLoaded, "models are released at the end of a one-shot run")

        // same engine in serve mode keeps the models for the next request
        engine.keepModelsLoaded = true
        lines = []
        try engine.run(job)
        XCTAssertTrue(engine.modelsLoaded)
        let second = lines.compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }.last
        try engine.run(job)
        let third = lines.compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }.last
        XCTAssertEqual(second?["event"] as? String, "done")
        XCTAssertLessThan(third?["load_s"] as? Double ?? 99, 0.5, "the warm run does not load weights")
        engine.unloadModels()
        XCTAssertFalse(engine.modelsLoaded)
    }

    /// Overlapping batches (batch 9, overlap 4) with a padded last batch: every frame comes out exactly once.
    func testOverlapBlendingAndPaddingKeepTheFrameCount() throws {
        let weights = try installed()
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-overlap-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let src = dir.appendingPathComponent("in.mov").path
        let gen = Process()
        gen.executableURL = URL(fileURLWithPath: FFmpegIO.ffmpeg)
        gen.arguments = ["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=24", "-frames:v", "22", "-c:v", "prores_ks", src]
        try gen.run(); gen.waitUntilExit()
        var lines: [String] = []
        let engine = SeedVR2Engine(events: EventSink.capturing { lines.append($0) })
        for (batch, n) in [("9", 22), ("auto", 22), ("5", 22)] {
            lines = []
            let out = dir.appendingPathComponent("out-\(batch).mov").path
            let job = try StageJob.parse(Data(#"{"stage":"seedvr2","input":"\#(src)","output":"\#(out)","params":{"output":"x2","batch":"\#(batch)","color":"wavelet",\#(weights)}}"#.utf8))
            let s = try engine.run(job)
            XCTAssertEqual(s.frames, n, "batch \(batch)")
            XCTAssertEqual(try FFmpegIO.countFrames(out), n, "batch \(batch)")
            // progress is in frames of the shot: never above the total (overlapping batches process more), ending at the total
            let prog = lines.compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }.filter { $0["event"] as? String == "progress" }
            for p in prog { XCTAssertLessThanOrEqual(p["done"] as? Int ?? 0, p["total"] as? Int ?? 0, "\(p)") }
            for phase in ["vae_encode", "dit", "vae_decode"] {
                let last = prog.last { $0["phase"] as? String == phase }
                XCTAssertEqual(last?["done"] as? Int, n, "\(phase) ends at the total (batch \(batch))")
            }
        }
    }

    func testCancelStopsBetweenSteps() throws {
        let weights = try installed()
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-cancel-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let src = dir.appendingPathComponent("in.mov").path
        let gen = Process()
        gen.executableURL = URL(fileURLWithPath: FFmpegIO.ffmpeg)
        gen.arguments = ["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=24", "-frames:v", "9", "-c:v", "prores_ks", src]
        try gen.run(); gen.waitUntilExit()
        let cancel = CancelToken()
        var n = 0
        let ev = EventSink.capturing { l in if l.contains("\"phase\":\"dit\"") { n += 1; if n == 3 { cancel.cancel() } } }
        let engine = SeedVR2Engine(events: ev, cancel: cancel)
        let out = dir.appendingPathComponent("out.mov").path
        let job = try StageJob.parse(Data(#"{"stage":"seedvr2","input":"\#(src)","output":"\#(out)","params":{"output":"x2",\#(weights)}}"#.utf8))
        XCTAssertThrowsError(try engine.run(job)) { XCTAssertTrue(($0 as? EngineError)?.isCancelled == true) }
        XCTAssertFalse(FileManager.default.fileExists(atPath: out))
    }
}
