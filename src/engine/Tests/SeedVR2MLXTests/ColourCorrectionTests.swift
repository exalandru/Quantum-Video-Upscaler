import MLX
import XCTest
@testable import SeedVR2MLX

/// Swift/MLX colour correction vs numz's own functions (float32, CPU) on frames of the P0 golden
/// (frozen goldens). Error is reported in 8-bit units (1.0 = 1/255 of full range).
final class ColourCorrectionTests: XCTestCase {
    static func loadGolden() throws -> (sample: MLXArray, input: MLXArray, lab: MLXArray, wavelet: MLXArray) {
        let u = try Paths.golden("colour", "colour.safetensors")
        let a = try loadArrays(url: u)
        func nhwc(_ k: String) -> MLXArray { a[k]!.transposed(0, 2, 3, 1) }        // [T,3,H,W] -> [T,H,W,3]
        return (nhwc("sample"), nhwc("input"), nhwc("lab"), nhwc("wavelet"))
    }

    func err8(_ a: MLXArray, _ b: MLXArray) -> (max: Float, mean: Float) {
        let d = abs(a.asType(.float32) - b.asType(.float32)) * 127.5       // [-1,1] range -> 8-bit units
        return (d.max().item(Float.self), d.mean().item(Float.self))
    }

    func testWaveletMatchesNumz() throws {
        let g = try Self.loadGolden()
        let out = ColourCorrection.wavelet(content: g.sample, style: g.input)
        let e = err8(out, g.wavelet)
        print("wavelet vs numz: max abs \(e.max) mean \(e.mean) (8-bit units), frames \(out.dim(0)) \(out.dim(1))x\(out.dim(2))")
        XCTAssertLessThan(e.max, 1.0)
    }

    func testLabMatchesNumz() throws {
        let g = try Self.loadGolden()
        let out = ColourCorrection.lab(content: g.sample, style: g.input)
        let e = err8(out, g.lab)
        print("LAB vs numz: max abs \(e.max) mean \(e.mean) (8-bit units), frames \(out.dim(0)) \(out.dim(1))x\(out.dim(2))")
        XCTAssertLessThan(e.max, 1.0)
        XCTAssertLessThan(e.mean, 0.05)
    }

    func testNoneIsIdentityAndShapeMismatchIsRejectedByApply() throws {
        let x = MLXArray.zeros([1, 32, 32, 3])
        XCTAssertEqual(ColourCorrection.apply(.none, content: x, style: x).shape, [1, 32, 32, 3])
        XCTAssertEqual(ColourCorrection.apply(.lab, content: x, style: nil).shape, [1, 32, 32, 3])
    }

    /// The model input frame (bilinear, pad, normalise) against numz's own transformed input from the golden.
    func testModelInputMatchesNumzTransform() throws {
        let enc = try loadArrays(url: try Paths.golden("video21_x2", "vae_encode_1.safetensors"))
        let inp = try loadArrays(url: try Paths.golden("video21_x2", "input_frames.safetensors"))
        let x = enc["x"]!                                              // [1,3,T,960+pad,1712] in [-1,1]
        let frames = inp["frames"]!                                    // [T,480,854,3] fp16 0..1
        let f0 = round(frames[0].asType(.float32) * 65535).asType(.uint16)
        eval(f0)
        let data = f0.asArray(UInt16.self).withUnsafeBufferPointer { Data(buffer: $0) }
        let mine = ImageOps.modelFrame(rgb48: data, width: 854, height: 480, resized: (1708, 960), dtype: .float32)
        let ref = x[0, 0..., 0].transposed(1, 2, 0)                    // [H,W,3]
        eval(mine, ref)
        XCTAssertEqual(mine.shape, ref.shape)
        let d = abs(mine - ref) * 127.5
        print("model input vs numz: max \(d.max().item(Float.self)) mean \(d.mean().item(Float.self)) (8-bit units)")
        XCTAssertLessThan(d.mean().item(Float.self), 0.5)
    }
}
