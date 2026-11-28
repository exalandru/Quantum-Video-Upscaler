import XCTest
import MLX
@testable import SeedVR2MLX

final class DiTWeightKeysTests: XCTestCase {
    static let ditURL = URL(fileURLWithPath: ProcessInfo.processInfo.environment["QVU_DIT"] ?? "/Volumes/Assets/QVU/models/SEEDVR2/seedvr2_ema_7b_sharp_fp16.safetensors")

    func testKeyTableEqualsCheckpoint() throws {
        try XCTSkipUnless(FileManager.default.fileExists(atPath: Self.ditURL.path))
        let ws = try WeightStore(safetensors: Self.ditURL)
        let expected = Set(ditExpectedKeys()), actual = Set(ws.keys)
        XCTAssertEqual(expected.subtracting(actual), [])
        XCTAssertEqual(actual.subtracting(expected), [])
        XCTAssertEqual(actual.count, 1128)
    }
}

/// Window partition against numz's `make_720Pwindows_bysize` / `make_shifted_...` (counts and shape multisets
/// were printed from the numz code for these grids).
final class DiTWindowTests: XCTestCase {
    func shapes(_ t: Int, _ h: Int, _ w: Int, shifted: Bool) -> (Int, [String: Int]) {
        let r = windowRanges(size: (t, h, w), num: (4, 3, 3), shifted: shifted)
        var d: [String: Int] = [:]
        for (a, b, c) in r { d["\(a.count)x\(b.count)x\(c.count)", default: 0] += 1 }
        return (r.count, d)
    }

    func testWindowsMatchNumz() {
        var (n, d) = shapes(6, 60, 107, shifted: false)
        XCTAssertEqual(n, 48); XCTAssertEqual(d, ["2x15x26": 12, "2x15x27": 36])
        (n, d) = shapes(6, 60, 107, shifted: true)
        XCTAssertEqual(n, 100); XCTAssertEqual(d["1x15x27"], 18); XCTAssertEqual(d["2x7x13"], 4); XCTAssertEqual(d.count, 12)
        (n, d) = shapes(6, 30, 40, shifted: false)
        XCTAssertEqual(n, 12); XCTAssertEqual(d, ["2x12x17": 3, "2x12x23": 3, "2x18x17": 3, "2x18x23": 3])
        (n, d) = shapes(6, 30, 40, shifted: true)
        XCTAssertEqual(n, 36)
        (n, d) = shapes(1, 60, 107, shifted: true)
        XCTAssertEqual(n, 25)
        (n, d) = shapes(6, 120, 214, shifted: false)
        XCTAssertEqual(n, 192); XCTAssertEqual(d, ["2x15x25": 24, "2x15x27": 168])
        (n, d) = shapes(6, 120, 214, shifted: true)
        XCTAssertEqual(n, 324)
    }

    func testPlansTileTheGridExactly() {
        for (t, h, w) in [(6, 60, 107), (6, 30, 40), (1, 60, 107), (5, 33, 45), (21, 17, 9)] {
            for shifted in [false, true] {
                let p = makeWindowPlan(t: t, h: h, w: w, window: (4, 3, 3), shifted: shifted)
                let inv = p.inverse.asArray(Int32.self)
                XCTAssertEqual(Set(inv).count, t * h * w)
            }
        }
    }
}

/// Block-by-block and full-forward parity against numz (bf16) on the small video case `dit_small`
/// (21 frames at 640x480 -> 6x60x80 latents, 7200 tokens, shifted and unshifted windows, edge windows).
final class DiTParityTests: XCTestCase {
    func loadSmall() throws -> (SeedVR2DiT, [String: MLXArray], [String: MLXArray]) {
        try XCTSkipUnless(FileManager.default.fileExists(atPath: DiTWeightKeysTests.ditURL.path))
        let call = try loadArrays(url: try Paths.golden("dit_small", "dit_call1.safetensors"))
        let blk = try loadArrays(url: try Paths.golden("dit_small", "dit_blocks1.safetensors"))
        return (try SeedVR2DiT.load(from: DiTWeightKeysTests.ditURL, dtype: .bfloat16, ropeAngleDType: .bfloat16), call, blk)
    }

    func testEmbedAndBlocks() throws {
        let (dit, call, blk) = try loadSmall()
        let sh = call["vid_shape"]!.asArray(Int.self)
        let shape = (t: sh[0], h: sh[1], w: sh[2])
        let (vid, txt, emb) = dit.embed(vid: call["vid"]!, shape: shape, txt: call["txt"]!, timestep: 1000)
        let pv = parity(vid, blk["vid_in.0"]!), pt = parity(txt, blk["txt_in.0"]!), pe = parity(emb, blk["emb_in.0"]!)
        print("[parity] DiT embed vid \(pv.relL2) txt \(pt.relL2) emb \(pe.relL2)")
        XCTAssertLessThan(pv.relL2, 6e-3); XCTAssertLessThan(pt.relL2, 6e-3); XCTAssertLessThan(pe.relL2, 6e-3)
        // every block, each fed with the golden output of the previous one (isolated error)
        var gv = blk["vid_in.0"]!, gt = blk["txt_in.0"]!
        var worst: Float = 0
        for i in 0 ..< dit.cfg.layers {
            let r = dit.runBlock(i, vid: gv, txt: gt, emb: emb, shape: shape)
            gv = blk["block\(i).0"]!; gt = blk["block\(i).1"]!
            let pvb = parity(r.vid, gv), ptb = parity(r.txt, gt)
            worst = max(worst, pvb.relL2)
            XCTAssertLessThan(pvb.relL2, 2e-2, "block \(i) vid")
            XCTAssertLessThan(ptb.relL2, 2e-2, "block \(i) txt")
        }
        print("[parity] DiT per-block (golden input) worst vid relL2 = \(worst)")
    }

    func testFullForwardAndOneStep() throws {
        let (dit, call, _) = try loadSmall()
        let sh = call["vid_shape"]!.asArray(Int.self)
        let shape = (t: sh[0], h: sh[1], w: sh[2])
        let out = try dit.forward(vid: call["vid"]!, shape: shape, txt: call["txt"]!, timestep: 1000)
        let p = parity(out, call["out"]!)
        print("[parity] DiT full forward (36 blocks) vs numz bf16: \(p)")
        XCTAssertLessThan(p.relL2, 6e-2)          // two bf16 chains diverge; exact-math MLX fp32 sits at 3.3e-2 from numz
        // x0 = noise - v against the latent numz decoded
        let vae = try loadArrays(url: try Paths.golden("dit_small", "vae_decode_1.safetensors"))
        let noise = call["vid"]![0..., 0 ..< 16]
        let x0 = try dit.denoiseOneStep(noise: noise, condition: call["vid"]![0..., 16...], shape: shape, txt: call["txt"]!)
        let ref = ncthwToNthwc(vae["z"]!).reshaped(-1, 16).asType(.float32) * 0.9152
        let px = parity(x0, ref)
        print("[parity] one-step latent vs numz decode input: \(px)")
        XCTAssertLessThan(px.relL2, 8e-2)   // 5.3e-2 measured: bf16 chain divergence, not a port error
    }

    /// The two shipped precisions (MLX affine, group 64, block Linears) against the bf16 DiT of the same MLX code.
    func testQ8AndQ6StayClose() throws {
        var results: [Int: Double] = [:]
        for bits in [8, 6] {
            let (dit, call, _) = try loadSmall()
            let sh = call["vid_shape"]!.asArray(Int.self)
            let shape = (t: sh[0], h: sh[1], w: sh[2])
            let ref = try dit.forward(vid: call["vid"]!, shape: shape, txt: call["txt"]!, timestep: 1000)
            eval(ref)
            dit.quantizeBlocks(bits: bits)
            let q = try dit.forward(vid: call["vid"]!, shape: shape, txt: call["txt"]!, timestep: 1000)
            let p = parity(q, ref)
            print("[parity] q\(bits) vs bf16 (same MLX code): \(p)")
            results[bits] = Double(p.relL2)
        }
        XCTAssertLessThan(results[8]!, 5e-2)
        XCTAssertLessThan(results[6]!, 1e-1)          // measured 6.8e-2 (7B) / 4.7e-2 (3B); bf16 vs numz is itself 3.9e-2
        XCTAssertGreaterThan(results[6]!, results[8]!)           // fewer bits, larger error: the bits really changed
    }
}
