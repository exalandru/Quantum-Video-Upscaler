import XCTest
@testable import SeedVR2MLX

/// Pure planning rules (no GPU).
final class EnginePlanTests: XCTestCase {
    func testOutputSizeRule() {
        XCTAssertEqual(SeedPlan.shortSide(spec: "x4", width: 854, height: 480), 1920)
        XCTAssertEqual(SeedPlan.shortSide(spec: "2160", width: 854, height: 480), 2160)
        let a = SeedPlan.outputSize(width: 854, height: 480, short: 2160)       // reference output_size: 3842x2160
        XCTAssertEqual(a.w, 3842); XCTAssertEqual(a.h, 2160)
        let b = SeedPlan.outputSize(width: 854, height: 480, short: 1920)
        XCTAssertEqual(b.w, 3416); XCTAssertEqual(b.h, 1920)
        let p = SeedPlan.outputSize(width: 480, height: 854, short: 960)         // portrait
        XCTAssertEqual(p.w, 960); XCTAssertEqual(p.h, 1708)
        XCTAssertEqual(ImageOps.pad16(1708), 1712); XCTAssertEqual(ImageOps.pad16(1920), 1920)
    }

    func testBatchRule() {
        XCTAssertTrue(SeedPlan.resolveBatch(choice: "auto", frames: 145, short: 1080) == (145, 0))
        XCTAssertTrue(SeedPlan.resolveBatch(choice: "auto", frames: 145, short: 1920) == (33, 4))
        XCTAssertTrue(SeedPlan.resolveBatch(choice: "auto", frames: 1, short: 1920) == (1, 0))
        XCTAssertTrue(SeedPlan.resolveBatch(choice: "whole", frames: 21, short: 1920) == (21, 0))
        XCTAssertTrue(SeedPlan.resolveBatch(choice: "whole", frames: 22, short: 1920) == (25, 0))
        XCTAssertTrue(SeedPlan.resolveBatch(choice: "9", frames: 145, short: 960) == (9, 4))
        XCTAssertTrue(SeedPlan.resolveBatch(choice: "999", frames: 21, short: 960) == (21, 0))
    }

    func testBatchesFollowNumzLoop() {
        let p = SeedPlan.batches(total: 145, batch: 33, overlap: 4)          // step 29: 0,29,58,87,116
        XCTAssertEqual(p.ranges, [0..<33, 29..<62, 58..<91, 87..<120, 116..<145])
        XCTAssertEqual(p.overlap, 4)
        XCTAssertEqual(SeedPlan.batches(total: 21, batch: 21, overlap: 0).ranges, [0..<21])
        // a trailing batch that is only overlap is dropped (numz `end - idx <= overlap` break)
        XCTAssertEqual(SeedPlan.batches(total: 62, batch: 33, overlap: 4).ranges, [0..<33, 29..<62])
        XCTAssertEqual(SeedPlan.batches(total: 63, batch: 33, overlap: 4).ranges, [0..<33, 29..<62, 58..<63])
        XCTAssertEqual(SeedPlan.batches(total: 10, batch: 5, overlap: 5).overlap, 0)       // overlap >= batch resets to 0
    }

    func testFourNPlusOnePaddingUsesReversedFrames() {
        XCTAssertEqual(SeedPlan.paddedIndices(t: 21), Array(0..<21))
        XCTAssertEqual(SeedPlan.paddedIndices(t: 1), [0])
        // t = 6 -> 9: 3 reversed frames before the last: 2,3,4 reversed = 4,3,2
        XCTAssertEqual(SeedPlan.paddedIndices(t: 6), [0, 1, 2, 3, 4, 5, 4, 3, 2])
        // t = 2 -> 5 (count 3 >= t): [f0 f1] + reversed(f1) + repeat(last, count - t + 1 = 2)
        XCTAssertEqual(SeedPlan.paddedIndices(t: 2), [0, 1, 1, 1, 1])
        XCTAssertEqual(SeedPlan.paddedIndices(t: 4).count, 5)
    }

    func testBlendWeights() {
        XCTAssertEqual(SeedPlan.blendWeights(overlap: 4), [1, 1, 0, 0].map { Float($0) }, accuracy: 1e-6)    // Hann between 1/3 and 2/3
        let w5 = SeedPlan.blendWeights(overlap: 5)
        XCTAssertEqual(w5[0], 1, accuracy: 1e-6); XCTAssertEqual(w5[4], 0, accuracy: 1e-6); XCTAssertEqual(w5[2], 0.5, accuracy: 1e-6)
        XCTAssertEqual(SeedPlan.blendWeights(overlap: 2), [1, 0])
        XCTAssertEqual(SeedPlan.blendWeights(overlap: 1), [1])
    }

    func testLatentNoiseTimestepKeepsNumzShape() {
        // numz hands timestep_transform latent.shape[1:] = (h, w, C); values computed independently (reference implementation).
        XCTAssertEqual(SeedPlan.shiftedNoiseTimestep(scale: 0.5, latent: (6, 240, 428, 16)), 932.0318102925138, accuracy: 1e-6)
        XCTAssertEqual(SeedPlan.shiftedNoiseTimestep(scale: 0.3, latent: (6, 60, 107, 16)), 424.0193371230122, accuracy: 1e-6)
        XCTAssertEqual(SeedPlan.shiftedNoiseTimestep(scale: 0, latent: (6, 60, 107, 16)), 0, accuracy: 1e-9)
        XCTAssertEqual(SeedPlan.shiftedNoiseTimestep(scale: 1, latent: (6, 60, 107, 16)), 1000, accuracy: 1e-9)
    }

    /// Fixtures/keys/7b.txt (derived from numz's model definition) is the table the Swift loader and the converter consume.
    func testCommittedKeyTableMatchesTheLoader() throws {
        let keys = try Paths.keyTable("7b")
        XCTAssertEqual(keys, Set(ditExpectedKeys()))
        XCTAssertEqual(keys.count, 1128)
        let k3 = try Paths.keyTable("3b")
        XCTAssertEqual(k3.count, 635)
        XCTAssertTrue(k3.contains("blocks.31.attn.proj_qkv.all.weight"))     // 3B: shared (".all") weights after the 10 MM layers
    }

    func testTileCount() {
        XCTAssertEqual(SeedVR2VAE.tileCount(height: 960, width: 1712, tile: TileConfig(), encode: true), 2)
        XCTAssertEqual(SeedVR2VAE.tileCount(height: 480, width: 640, tile: TileConfig(), encode: true), 1)
        XCTAssertEqual(SeedVR2VAE.tileCount(height: 1920, width: 3424, tile: TileConfig(), encode: true), 8)    // 2 x 4: a last tile that is only overlap is skipped (numz)
        XCTAssertEqual(SeedVR2VAE.tileCount(height: 100, width: 100, tile: nil, encode: false), 1)
    }
}

private func == (a: (batch: Int, overlap: Int), b: (Int, Int)) -> Bool { a.batch == b.0 && a.overlap == b.1 }
private func XCTAssertEqual(_ a: [Float], _ b: [Float], accuracy: Float, file: StaticString = #filePath, line: UInt = #line) {
    XCTAssertEqual(a.count, b.count, file: file, line: line)
    for (x, y) in zip(a, b) { XCTAssertEqual(x, y, accuracy: accuracy, file: file, line: line) }
}
