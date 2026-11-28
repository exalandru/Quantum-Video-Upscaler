import XCTest
import MLX
@testable import SeedVR2MLX

/// Parity of the MLX VAE against numz (PyTorch MPS) goldens (frozen, /Volumes/Assets/QVU/goldens).
/// Goldens "fp32" are numz's VAE run in float32 (exact reference); "native" are numz's own bf16 run
/// (what QVU renders today; its distance from fp32 is the noise floor MLX cannot beat).
final class VAEParityTests: XCTestCase {
    func check(dtype: DType, encTol: Float, decTol: Float, frames: [Int]) throws {
        let vae = try SeedVR2VAE.load(from: Paths.vae, dtype: dtype)
        for t in frames {
            let g = try loadArrays(url: try Paths.golden("video21_x2", "vae_unit_t\(t).safetensors"))
            let z = try vae.encode(ncthwToNthwc(g["x"]!))
            let pe = parity(z, ncthwToNthwc(g["enc_fp32"]!))
            print("[parity] \(dtype) T=\(t) encode vs fp32: \(pe)")
            XCTAssertLessThan(pe.relL2, encTol, "encode T=\(t)")
            // decode the fp32 latent so decode error is not compounded with encode error
            let y = try vae.decode(ncthwToNthwc(g["enc_fp32"]!))
            let pd = parity(y, ncthwToNthwc(g["dec_fp32"]!))
            print("[parity] \(dtype) T=\(t) decode vs fp32: \(pd)")
            XCTAssertLessThan(pd.relL2, decTol, "decode T=\(t)")
        }
    }

    func testFP32_exact() throws { try check(dtype: .float32, encTol: 1e-5, decTol: 1e-5, frames: [1, 5, 9, 21]) }
    func testFP16() throws { try check(dtype: .float16, encTol: 4e-3, decTol: 2e-3, frames: [1, 5, 9, 21]) }

    /// Streaming must not depend on how the clip is sliced: a 21-frame clip encoded slice-by-slice
    /// equals the same clip with a different slice size (causal cache correctness at slice borders).
    func testSliceSizeInvariance() throws {
        let g = try loadArrays(url: try Paths.golden("video21_x2", "vae_unit_t21.safetensors"))
        let x = ncthwToNthwc(g["x"]!)
        var cfg = VAEConfig()
        let a = try SeedVR2VAE.load(from: Paths.vae, config: cfg, dtype: .float32).encode(x)
        cfg.sliceFrames = 8
        let b = try SeedVR2VAE.load(from: Paths.vae, config: cfg, dtype: .float32).encode(x)
        let p = parity(a, b)
        print("[parity] slice 4 vs slice 8 encode: \(p)")
        XCTAssertLessThan(p.relL2, 1e-5)
    }
}

final class VAEPipelineGoldenTests: XCTestCase {
    /// Whole-clip stages (21 frames, 1712x960, numz tiling 1024/128) against numz's own bf16 output.
    /// numz bf16 is itself ~6e-3 (encode) / 3e-3 (decode) away from fp32 truth, so the bound is that noise floor.
    func testTiledEncodeDecodeVsNumz() throws {
        let e = try loadArrays(url: try Paths.golden("video21_x2", "vae_encode_1.safetensors"))
        let d = try loadArrays(url: try Paths.golden("video21_x2", "vae_decode_1.safetensors"))
        let vae = try SeedVR2VAE.load(from: Paths.vae, dtype: .float16)
        let tile = TileConfig(size: 1024, overlap: 128)
        let z = try vae.encode(ncthwToNthwc(e["x"]!), tile: tile)
        let pe = parity(z, ncthwToNthwc(e["latent_raw"]!))
        print("[parity] tiled encode vs numz bf16: \(pe)")
        XCTAssertLessThan(pe.relL2, 2e-2)
        let y = try vae.decode(ncthwToNthwc(d["z"]!), tile: tile)
        let pd = parity(y, ncthwToNthwc(d["sample"]!))
        print("[parity] tiled decode vs numz bf16: \(pd)")
        XCTAssertLessThan(pd.relL2, 5e-3)
    }
}
