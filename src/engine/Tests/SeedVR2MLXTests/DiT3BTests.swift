import XCTest
import MLX
@testable import SeedVR2MLX

/// SeedVR2 3B (numz `configs_3b`): key table, and parity against numz bf16 goldens (`dit_small_3b`: same 21-frame clip crop as `dit_small`).
final class DiT3BKeyTests: XCTestCase {
    static let ditURL = URL(fileURLWithPath: ProcessInfo.processInfo.environment["QVU_DIT3B"] ?? "/Volumes/Assets/QVU/models/SEEDVR2/seedvr2_ema_3b_fp16.safetensors")

    func testKeyTableMatchesNumzModelDefinition() throws {
        // Fixtures/keys/3b.txt is derived from numz's model definition; the Swift table (loader and converter) must equal it
        let table = try Paths.keyTable("3b")
        let ours = ditExpectedKeys(.b3)
        XCTAssertEqual(ours.count, 635); XCTAssertEqual(Set(ours), table)
        XCTAssertEqual(ditExpectedKeys(.b7).count, 1128)
    }
    func testConfig() {
        let c = DiTConfig.b3
        XCTAssertEqual(c.dim, 2560); XCTAssertEqual(c.heads, 20); XCTAssertEqual(c.headDim, 128); XCTAssertEqual(c.layers, 32)
        XCTAssertEqual(c.mmLayers, 10); XCTAssertEqual(c.mlpHidden, 6912); XCTAssertEqual(c.embDim, 15360)
        XCTAssertFalse(c.isShared(layer: 9)); XCTAssertTrue(c.isShared(layer: 10))
        XCTAssertEqual(DiTConfig.forModel("3b").dim, 2560); XCTAssertEqual(DiTConfig.forModel("7b_sharp").dim, 3072)
        XCTAssertEqual(DiTConfig.b7.mlpHidden, 12288)
    }
    func testKeysEqualCheckpoint() throws {
        try XCTSkipUnless(FileManager.default.fileExists(atPath: Self.ditURL.path))
        let ws = try WeightStore(safetensors: Self.ditURL)
        XCTAssertEqual(Set(ws.keys), Set(ditExpectedKeys(.b3)))
    }
}

final class DiT3BParityTests: XCTestCase {
    func loadSmall() throws -> (SeedVR2DiT, [String: MLXArray], [String: MLXArray]) {
        try XCTSkipUnless(FileManager.default.fileExists(atPath: DiT3BKeyTests.ditURL.path))
        let call = try loadArrays(url: try Paths.golden("dit_small_3b", "dit_call1.safetensors"))
        let blk = try loadArrays(url: try Paths.golden("dit_small_3b", "dit_blocks1.safetensors"))
        return (try SeedVR2DiT.load(from: DiT3BKeyTests.ditURL, config: .b3, dtype: .bfloat16, ropeAngleDType: .bfloat16), call, blk)
    }

    func testEmbedAndBlocks() throws {
        let (dit, call, blk) = try loadSmall()
        let sh = call["vid_shape"]!.asArray(Int.self)
        let shape = (t: sh[0], h: sh[1], w: sh[2])
        let (vid, txt, emb) = dit.embed(vid: call["vid"]!, shape: shape, txt: call["txt"]!, timestep: 1000)
        let pv = parity(vid, blk["vid_in.0"]!), pt = parity(txt, blk["txt_in.0"]!), pe = parity(emb, blk["emb_in.0"]!)
        print("[parity 3B] embed vid \(pv.relL2) txt \(pt.relL2) emb \(pe.relL2)")
        XCTAssertLessThan(pv.relL2, 6e-3); XCTAssertLessThan(pt.relL2, 6e-3); XCTAssertLessThan(pe.relL2, 6e-3)
        var gv = blk["vid_in.0"]!, gt = blk["txt_in.0"]!
        var worst: Float = 0, worstTxt: Float = 0
        var rows: [String] = []
        for i in 0 ..< dit.cfg.layers {
            let r = dit.runBlock(i, vid: gv, txt: gt, emb: emb, shape: shape)
            gv = blk["block\(i).0"]!; gt = blk["block\(i).1"]!
            let pvb = parity(r.vid, gv), ptb = parity(r.txt, gt)
            worst = max(worst, pvb.relL2); worstTxt = max(worstTxt, ptb.relL2)
            rows.append("block \(i): vid \(pvb.relL2) txt \(ptb.relL2)")
            XCTAssertLessThan(pvb.relL2, 2e-2, "block \(i) vid")
            XCTAssertLessThan(ptb.relL2, 2e-2, "block \(i) txt")
        }
        print("[parity 3B] per-block (golden input) worst vid relL2 = \(worst), worst txt \(worstTxt)\n" + rows.joined(separator: "\n"))
    }

    func testFullForwardAndOneStep() throws {
        let (dit, call, _) = try loadSmall()
        let sh = call["vid_shape"]!.asArray(Int.self)
        let shape = (t: sh[0], h: sh[1], w: sh[2])
        let out = try dit.forward(vid: call["vid"]!, shape: shape, txt: call["txt"]!, timestep: 1000)
        let p = parity(out, call["out"]!)
        print("[parity 3B] full forward (32 blocks, output norm) vs numz bf16: \(p)")
        XCTAssertLessThan(p.relL2, 6e-2)
        let vae = try loadArrays(url: try Paths.golden("dit_small_3b", "vae_decode_1.safetensors"))
        let noise = call["vid"]![0..., 0 ..< 16]
        let x0 = try dit.denoiseOneStep(noise: noise, condition: call["vid"]![0..., 16...], shape: shape, txt: call["txt"]!)
        let ref = ncthwToNthwc(vae["z"]!).reshaped(-1, 16).asType(.float32) * 0.9152
        let px = parity(x0, ref)
        print("[parity 3B] one-step latent vs numz decode input: \(px)")
        XCTAssertLessThan(px.relL2, 8e-2)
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
            print("[parity 3B] q\(bits) vs bf16 (same MLX code): \(p)")
            results[bits] = Double(p.relL2)
        }
        XCTAssertLessThan(results[8]!, 5e-2)
        XCTAssertLessThan(results[6]!, 1e-1)          // measured 6.8e-2 (7B) / 4.7e-2 (3B); bf16 vs numz is itself 3.9e-2
        XCTAssertGreaterThan(results[6]!, results[8]!)           // fewer bits, larger error: the bits really changed
    }
}
