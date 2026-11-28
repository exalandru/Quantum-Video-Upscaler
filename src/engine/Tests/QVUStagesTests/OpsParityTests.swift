import XCTest
import MLX
@testable import QVUStages

/// Op-level parity against the frozen reference goldens (goldens/hone_math, goldens/media, goldens/colour_out, goldens/hone).
/// Float ops: PSNR >= 50 dB AND max abs error <= 4/65535 (both required, data 0..1).
final class OpsParityTests: XCTestCase {
    static let maxAbs = 4.0 / 65535.0
    static let minPSNR = 50.0

    func check(_ name: String, _ got: MLXArray, _ gold: NPYArray, maxAbs: Double = OpsParityTests.maxAbs, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(got.shape, gold.shape, name, file: file, line: line)
        guard got.shape == gold.shape else { return }
        let m = Metric.of(got, gold.unit)
        report(name, m, String(format: ">= %.0f dB and max abs <= %.3g", Self.minPSNR, maxAbs))
        XCTAssertGreaterThanOrEqual(m.psnr, Self.minPSNR, name, file: file, line: line)
        XCTAssertLessThanOrEqual(m.maxAbs, maxAbs, name, file: file, line: line)
    }

    // ---------------------------------------------------------------- hone_math
    func testGaussianBlur() throws {
        let meta = try Goldens.meta("hone_math")
        for (name, e) in (meta["blur"] as! [String: [String: Any]]).sorted(by: { $0.key < $1.key }) {
            let x = try Goldens.npy("hone_math", e["input"] as! String).mlx()
            check("blur \(name)", CV.gaussianBlur(x, sigma: (e["sigma"] as! NSNumber).doubleValue), try Goldens.npy("hone_math", e["output"] as! String))
        }
    }

    func testFilters() throws {
        let meta = try Goldens.meta("hone_math")
        let sr = try Goldens.npy("hone_math", "inputs/sr_face480_2x.npy").mlx()
        let lan = try Goldens.npy("hone_math", "inputs/lan_face480_2x.npy").mlx()
        for (name, e) in (meta["filters"] as! [String: [String: Any]]).sorted(by: { $0.key < $1.key }) {
            let gold = try Goldens.npy("hone_math", e["output"] as! String)
            let got: MLXArray
            if name.hasPrefix("details_") {
                got = HoneMath.applyDetails(sr, amount: (e["amount"] as! NSNumber).doubleValue)
            } else if name.hasPrefix("sharpen_") {
                got = HoneMath.applySharpen(sr, amount: (e["amount"] as! NSNumber).doubleValue)
            } else if name.hasPrefix("recover_") {
                got = HoneMath.recoverOriginal(sr, lan, amount: 0.2)
            } else {
                let v = e["values"] as! [String: NSNumber], p = e["params"] as! [String: NSNumber]
                let grain = p["grain"]?.doubleValue ?? 0
                var normals: MLXArray? = nil
                if grain > 0, let seed = e["seed"] as? NSNumber {
                    var rng = NumpyRNG(seed: seed.uint64Value)
                    normals = MLXArray(rng.standardNormalFloat32(count: sr.dim(0) * sr.dim(1)), [sr.dim(0), sr.dim(1)])
                }
                got = HoneMath.postprocess(sr: sr, lanczos: lan,
                                           values: .init(noise: v["noise"]!.doubleValue, details: v["details"]!.doubleValue, sharpen: v["sharpen"]!.doubleValue),
                                           recover: p["recover"]?.doubleValue ?? 0.2, grain: grain, grainSize: p["grain_size"]?.doubleValue ?? 1.0, normals: normals)
            }
            check("filter \(name)", got, gold)
        }
    }

    func testGrain() throws {
        let meta = try Goldens.meta("hone_math")
        for (name, e) in (meta["grain"] as! [String: [String: Any]]).sorted(by: { $0.key < $1.key }) {
            let shape = (e["shape"] as! [NSNumber]).map(\.intValue)
            var rng = NumpyRNG(seed: (e["seed"] as! NSNumber).uint64Value)
            let g = HoneMath.makeGrain(height: shape[0], width: shape[1], amount: (e["amount"] as! NSNumber).doubleValue,
                                       size: (e["size"] as! NSNumber).doubleValue, rng: &rng)
            check("grain \(name)", g, try Goldens.npy("hone_math", e["output"] as! String))
        }
    }

    func testEstimators() throws {
        let meta = try Goldens.meta("hone_math")
        for (clip, e) in (meta["estimate"] as! [String: [String: Any]]).sorted(by: { $0.key < $1.key }) {
            let frames = try Goldens.npy("hone_math", e["frames"] as! String)
            let T = frames.shape[0], H = frames.shape[1], W = frames.shape[2]
            let all = frames.data.withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
            let idx = (e["sample_indices"] as! [NSNumber]).map(\.intValue)
            XCTAssertEqual(idx, HoneStage.sampleIndices(T))
            let samples = idx.map { i in all[(i * H * W * 3) ..< ((i + 1) * H * W * 3)].map { Float($0) / 65535 } }
            // gray and Laplacian of the first sample, bit for bit
            let g0 = HoneMath.toGray(samples[0], count: H * W)
            let gold = try Goldens.npy("hone_math", e["gray_f0"] as! String).floats()
            XCTAssertEqual(zip(g0, gold).filter { $0.0.bitPattern != $0.1.bitPattern }.count, 0, "gray \(clip)")
            let lap = CV.laplacian(g0, width: W, height: H)
            let lg = try Goldens.npy("hone_math", e["laplacian_f0"] as! String).floats()
            let lm = Metric.of(lap.map(Double.init), lg.map(Double.init))
            report("laplacian \(clip)", lm, "max abs <= 1e-6")
            XCTAssertLessThanOrEqual(lm.maxAbs, 1e-6)
            let est = HoneMath.estimate(frames: samples, width: W, height: H)
            let raw = e["raw"] as! [String: NSNumber], auto = e["auto"] as! [String: NSNumber]
            print("[parity] estimate \(clip): sigma \(est.sigma) vs \(raw["sigma"]!), lap var \(est.laplacianVar) vs \(raw["laplacian_var"]!)")
            XCTAssertEqual(est.sigma, raw["sigma"]!.doubleValue, accuracy: 1e-12, "sigma \(clip)")
            XCTAssertEqual(est.laplacianVar, raw["laplacian_var"]!.doubleValue, accuracy: raw["laplacian_var"]!.doubleValue * 1e-5, "laplacian var \(clip)")
            XCTAssertEqual(est.auto.noise, auto["noise"]!.doubleValue, accuracy: 1e-9)
            XCTAssertEqual(est.auto.details, auto["details"]!.doubleValue, accuracy: 1e-5)
            XCTAssertEqual(est.auto.sharpen, auto["sharpen"]!.doubleValue, accuracy: 1e-5)
        }
    }

    func testTables() throws {
        let meta = try Goldens.meta("hone_math")
        for (t, v) in meta["sample_indices"] as! [String: [NSNumber]] { XCTAssertEqual(HoneStage.sampleIndices(Int(t)!), v.map(\.intValue), "sample_indices \(t)") }
        for (n, v) in meta["dni_weight"] as! [String: NSNumber] { XCTAssertEqual(HoneMath.dniWeight(noise: Double(n)!), v.doubleValue) }
        for e in meta["sliders"] as! [[String: Any]] {
            let a = HoneMath.autoValues(sigma: (e["sigma"] as! NSNumber).doubleValue, laplacianVar: (e["laplacian_var"] as! NSNumber).doubleValue)
            let g = e["auto"] as! [String: NSNumber]
            XCTAssertEqual(a.noise, g["noise"]!.doubleValue, accuracy: 1e-15); XCTAssertEqual(a.details, g["details"]!.doubleValue, accuracy: 1e-15)
            XCTAssertEqual(a.sharpen, g["sharpen"]!.doubleValue, accuracy: 1e-15)
        }
        for e in meta["resolve_values"] as! [[String: Any]] {
            let au = e["auto"] as! [String: NSNumber]
            let v = try HoneMath.resolveValues(mode: e["mode"] as! String, params: e["params"] as! [String: Any],
                                               auto: .init(noise: au["noise"]!.doubleValue, details: au["details"]!.doubleValue, sharpen: au["sharpen"]!.doubleValue))
            let g = e["values"] as! [String: NSNumber]
            XCTAssertEqual(v, .init(noise: g["noise"]!.doubleValue, details: g["details"]!.doubleValue, sharpen: g["sharpen"]!.doubleValue))
        }
        var n = 0
        for e in meta["target_size"] as! [[String: Any]] {
            let scale = e["scale"] as! String, w = (e["w"] as! NSNumber).intValue, h = (e["h"] as! NSNumber).intValue
            if let out = e["out"] as? [NSNumber] {
                let r = try HoneMath.targetSize(scale, inW: w, inH: h)
                XCTAssertEqual([r.w, r.h], out.map(\.intValue), "target_size \(scale) \(w)x\(h)")
            } else {
                XCTAssertThrowsError(try HoneMath.targetSize(scale, inW: w, inH: h), "target_size \(scale) must fail")
            }
            n += 1
        }
        for (k, v) in meta["tile_ranges"] as! [String: [[NSNumber]]] {
            let p = k.split(separator: "/").map { Int($0)! }
            XCTAssertEqual(HoneMath.tileRanges(p[0], core: p[1]).map { [$0.0, $0.1] }, v.map { $0.map(\.intValue) })
        }
        print("[parity] hone_math tables: \(n) target_size cases exact")
    }

    // ---------------------------------------------------------------- media
    func testMediaTables() throws {
        let meta = try Goldens.meta("media")
        func ints(_ e: [String: Any], _ k: String) -> Int { (e[k] as! NSNumber).intValue }
        for e in meta["cover_geometry"] as! [[String: Any]] {
            let g = MediaGeometry.coverGeometry(w: ints(e, "w"), h: ints(e, "h"), tw: ints(e, "tw"), th: ints(e, "th"))
            XCTAssertEqual([g.rw, g.rh, g.x0, g.y0], (e["out"] as! [NSNumber]).map(\.intValue))
        }
        for e in meta["fit_size"] as! [[String: Any]] {
            let g = MediaGeometry.fitSize(w: ints(e, "w"), h: ints(e, "h"), tw: ints(e, "tw"), th: ints(e, "th"))
            XCTAssertEqual([g.w, g.h], (e["out"] as! [NSNumber]).map(\.intValue))
        }
        for e in meta["aspect_matches"] as! [[String: Any]] {
            XCTAssertEqual(MediaGeometry.aspectMatches(w: ints(e, "w"), h: ints(e, "h"), tw: ints(e, "tw"), th: ints(e, "th")), e["out"] as! Bool)
        }
        for e in meta["audio_trim_args"] as! [[String: Any]] {
            XCTAssertEqual(MediaGeometry.audioTrimArgs(start: ints(e, "start"), count: ints(e, "count"), fps: e["fps"] as! String), e["out"] as! [String])
        }
    }

    func testResize() throws {
        let meta = try Goldens.meta("media")
        for (name, e) in (meta["resize"] as! [String: [String: Any]]).sorted(by: { $0.key < $1.key }) {
            let interp = e["interpolation"] as! String
            let input = try Goldens.npy("media", e["input"] as! String)
            if input.kind == .u8 { continue }          // uint8 INTER_AREA (the stabiliser's flow input) is Part B
            let d = (e["dsize"] as! [NSNumber]).map(\.intValue)
            let it: CV.Interpolation = interp == "lanczos4" ? .lanczos4 : interp == "area" ? .area : .linear
            check("resize \(name)", CV.resize(input.mlx(), width: d[0], height: d[1], it), try Goldens.npy("media", e["output"] as! String))
        }
        for (name, e) in (meta["resize_fit"] as! [String: [String: Any]]).sorted(by: { $0.key < $1.key }) {
            let x = try Goldens.npy("media", e["input"] as! String).mlx()
            check("resize_fit \(name)", MediaGeometry.resizeFit(x, tw: (e["tw"] as! NSNumber).intValue, th: (e["th"] as! NSNumber).intValue),
                  try Goldens.npy("media", e["output"] as! String))
        }
    }

    // ---------------------------------------------------------------- colour
    func testColourTransforms() throws {
        let meta = try Goldens.meta("colour_out")
        let m = meta["matrices"] as! [String: [[NSNumber]]]
        for (k, ours) in [("M_709_TO_XYZ", ColourOut.m709ToXYZ), ("M_DWG_TO_XYZ", ColourOut.mDWGToXYZ), ("M_709_TO_DWG", ColourOut.m709ToDWG), ("M_DWG_TO_709", ColourOut.mDWGTo709)] {
            for r in 0 ..< 3 { for c in 0 ..< 3 { XCTAssertEqual(ours[r][c], m[k]![r][c].doubleValue, accuracy: 1e-13, k) } }
        }
        for (name, e) in (meta["cases"] as! [String: [String: Any]]).sorted(by: { $0.key < $1.key }) {
            let input = try Goldens.npy("colour_out", e["input"] as! String)
            let x = input.mlx()
            let op = name.split(separator: "/")[0]
            let got: MLXArray
            switch op {
            case "flat_rgb": got = ColourOut.flatRGB(x)
            case "unflat_rgb": got = ColourOut.unflatRGB(x)
            case "rec709_to_dwg_di": got = ColourOut.rec709ToDWGDI(x)
            default:
                // float64 on the CPU, from the float64 golden input
                let gold = try Goldens.npy("colour_out", e["output"] as! String)
                let m = Metric.of(ColourOut.dwgDIToRec709(input.doubles()), gold.doubles())
                report("colour \(name) (float64)", m, ">= 50 dB and max abs <= 6.1e-05")
                XCTAssertGreaterThanOrEqual(m.psnr, Self.minPSNR, name); XCTAssertLessThanOrEqual(m.maxAbs, Self.maxAbs, name)
                continue
            }
            check("colour \(name)", got, try Goldens.npy("colour_out", e["output"] as! String))
        }
    }

    // ---------------------------------------------------------------- torch AA bicubic (hone.resize_to)
    func testTorchResizeOnly() throws {
        let meta = try Goldens.meta("hone")
        for (name, e) in (meta["resize"] as! [String: [String: Any]]).sorted(by: { $0.key < $1.key }) {
            let sr = try Goldens.npy("hone", e["input"] as! String).mlx().asType(.float32).transposed(1, 2, 0)
            func i(_ k: String) -> Int { (e[k] as! NSNumber).intValue }
            let r = CV.torchResizeBicubicAA(sr, width: i("rw"), height: i("rh"))[i("cy") ..< i("cy") + i("th"), i("cx") ..< i("cx") + i("tw")]
            let m = Metric.of(r, try Goldens.npy("hone", name).unit)
            report("hone resize-only \(name)", m, ">= 45 dB")
            XCTAssertGreaterThanOrEqual(m.psnr, 45)
        }
    }
}
