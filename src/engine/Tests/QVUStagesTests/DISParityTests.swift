import Foundation
import XCTest
import MLX
@testable import QVUStages

/// The stabiliser's optical flow (port of cv2 5.0 DIS PRESET_MEDIUM) and its building blocks against the frozen reference goldens
/// (goldens/stabilise pairs, goldens/media syn_u8). Gates: uint8 INTER_AREA bit-exact; DIS flow (half size) mean endpoint
/// error <= 0.05 px and p99 <= 0.25 px; warped frame and confidence >= 50 dB.
final class DISParityTests: XCTestCase {
    static let pairs = ["0_1", "4_0", "4_8", "9_5"]

    func u8(_ a: NPYArray) -> [UInt8] { a.data.withUnsafeBytes { Array($0.bindMemory(to: UInt8.self)) } }
    func f32(_ a: NPYArray) -> [Float] { a.floats() }

    struct EPE: CustomStringConvertible {
        let mean: Double, p99: Double, max: Double, exact: Double
        var description: String { String(format: "EPE mean %.4f px, p99 %.4f px, max %.3f px, bit-identical %.1f %%", mean, p99, max, exact * 100) }
    }

    static func epe(_ a: [Float], _ b: [Float]) -> EPE {
        precondition(a.count == b.count)
        var e = [Double](repeating: 0, count: a.count / 2)
        var same = 0
        for k in 0 ..< e.count {
            let dx = Double(a[2 * k] - b[2 * k]), dy = Double(a[2 * k + 1] - b[2 * k + 1])
            e[k] = (dx * dx + dy * dy).squareRoot()
            if a[2 * k] == b[2 * k] && a[2 * k + 1] == b[2 * k + 1] { same += 1 }
        }
        let mean = e.reduce(0, +) / Double(e.count)
        e.sort()
        let p99 = e[min(e.count - 1, Int((Double(e.count - 1) * 0.99).rounded()))]
        return EPE(mean: mean, p99: p99, max: e.last ?? 0, exact: Double(same) / Double(e.count))
    }

    // ---------------------------------------------------------------- acceptance 1: uint8 INTER_AREA
    func testAreaU8Golden() throws {
        let x = try Goldens.npy("media", "inputs/syn_u8.npy"), g = try Goldens.npy("media", "resize/syn_u8_area_427x240.npy")
        let out = CVCPU.resizeAreaU8(u8(x), width: x.shape[1], height: x.shape[0], toWidth: g.shape[1], height: g.shape[0])
        let gold = u8(g)
        let mismatches = zip(out, gold).filter { $0 != $1 }.count
        print("[parity] uint8 INTER_AREA syn_u8 854x480 -> 427x240: \(mismatches) mismatching pixels (threshold 0)")
        XCTAssertEqual(mismatches, 0)
        // the stabiliser's own a8 / b8 (luma -> uint8 -> half size) of every golden pair
        let meta = try Goldens.meta("stabilise")
        let frames = try Goldens.npy("stabilise", "inputs/frames.npy")
        let T = frames.shape[0], H = frames.shape[1], W = frames.shape[2]
        let all = frames.data.withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
        for (name, e) in (meta["pairs"] as! [String: [String: Any]]).sorted(by: { $0.key < $1.key }) {
            for (key, idx) in [("a8", e["a"] as! Int), ("b8", e["b"] as! Int)] {
                precondition(idx < T)
                let frame = Array(all[(idx * H * W * 3) ..< ((idx + 1) * H * W * 3)])
                let half = Stabiliser.halfLumaU8(rgb48: frame, width: W, height: H)
                let gold = u8(try Goldens.npy("stabilise", e[key] as! String))
                let bad = zip(half.pixels, gold).filter { $0 != $1 }.count
                print("[parity] stabilise pair \(name) \(key) (luma -> uint8 -> INTER_AREA half): \(bad) mismatching pixels (threshold 0)")
                XCTAssertEqual(bad, 0, "\(name) \(key)")
            }
        }
    }

    // ---------------------------------------------------------------- acceptance 2: DIS flow
    func testDISFlowGoldens() throws {
        let meta = try Goldens.meta("stabilise")
        for name in DISParityTests.pairs {
            let e = (meta["pairs"] as! [String: [String: Any]])[name]!
            let a = try Goldens.npy("stabilise", e["a8"] as! String), b = try Goldens.npy("stabilise", e["b8"] as! String)
            let gold = f32(try Goldens.npy("stabilise", e["flow_half"] as! String))
            let t0 = Date()
            let flow = DISOpticalFlow.medium.calc(u8(a), u8(b), width: a.shape[1], height: a.shape[0])
            let dt = Date().timeIntervalSince(t0)
            let m = DISParityTests.epe(flow, gold)
            print("[parity] DIS medium pair \(name) half size \(a.shape[1])x\(a.shape[0]): \(m) (thresholds mean <= 0.05, p99 <= 0.25); \(String(format: "%.3f", dt)) s")
            XCTAssertLessThanOrEqual(m.mean, 0.05, name)
            XCTAssertLessThanOrEqual(m.p99, 0.25, name)
        }
    }

    /// Warp (remap INTER_LINEAR, BORDER_REFLECT of the full-size neighbour by the upscaled golden flow), low passes and
    /// confidence against the goldens; the flow upscale itself against flow.npy.
    func testWarpAndConfidenceGoldens() throws {
        let meta = try Goldens.meta("stabilise")
        let frames = try Goldens.npy("stabilise", "inputs/frames.npy")
        let unit = frames.unit
        for name in DISParityTests.pairs {
            let e = (meta["pairs"] as! [String: [String: Any]])[name]!
            let ia = e["a"] as! Int, ib = e["b"] as! Int
            let sigma = (e["sigma"] as! NSNumber).doubleValue
            let half = try Goldens.npy("stabilise", e["flow_half"] as! String)
            let H = frames.shape[1], W = frames.shape[2]
            let flow = Stabiliser.upscaleFlow(f32(half), halfWidth: half.shape[1], halfHeight: half.shape[0], width: W, height: H)
            let gflow = f32(try Goldens.npy("stabilise", e["flow"] as! String))
            let fm = DISParityTests.epe(flow, gflow)
            print("[parity] stabilise pair \(name) flow upscale (INTER_LINEAR x2 * scale): \(fm) (informative)")
            let a = unit[ia], b = unit[ib]
            let goldWarped = try Goldens.npy("stabilise", e["warped"] as! String).unit
            let warped = Stabiliser.warp(b, flow: MLXArray(flow, [H, W, 2]))
            let wm = Metric.of(warped, goldWarped)
            report("stabilise pair \(name) warped", wm, ">= 50 dB")
            XCTAssertGreaterThanOrEqual(wm.psnr, 50, name)
            // the stage's path: flow upscale fused into the warp of the uint16 frame
            let fused = Stabiliser.warp(u16: frames.mlx()[ib], flowHalf: f32(half), halfWidth: half.shape[1], halfHeight: half.shape[0])
            let fm2 = Metric.of(fused, goldWarped)
            report("stabilise pair \(name) warped (fused flow upscale, uint16 source)", fm2, ">= 50 dB")
            XCTAssertGreaterThanOrEqual(fm2.psnr, 50, name)
            let lpA = CV.gaussianBlur(a, sigma: sigma), lpW = CV.gaussianBlur(warped, sigma: sigma)
            let lm = Metric.of(lpW, try Goldens.npy("stabilise", e["lowpass_warped"] as! String).unit)
            report("stabilise pair \(name) lowpass(warped)", lm, ">= 50 dB")
            XCTAssertGreaterThanOrEqual(lm.psnr, 50, name)
            let conf = Stabiliser.confidence(lumaLowpassT: Stabiliser.luma(lpA), lumaLowpassW: Stabiliser.luma(lpW), strength: 1)
            let cm = Metric.of(conf, try Goldens.npy("stabilise", e["confidence"] as! String).unit)
            report("stabilise pair \(name) confidence", cm, ">= 50 dB")
            XCTAssertGreaterThanOrEqual(cm.psnr, 50, name)
        }
    }

    // ---------------------------------------------------------------- cv2 building blocks (frozen goldens)
    /// goldens/stabilise/cv2_blocks (frozen dev fixtures, cv2 5.0): the single building blocks bit-identical; the DIS
    /// configurations with the pyramid / refinement cut down are informative (the gate is testDISFlowGoldens).
    func testBuildingBlocksAgainstCV2() throws {
        func load(_ n: String) throws -> NPYArray { try Goldens.npy("stabilise", "cv2_blocks/\(n).npy") }
        let a8n = try Goldens.npy("stabilise", "pairs/0_1/a8.npy"), b8n = try Goldens.npy("stabilise", "pairs/0_1/b8.npy")
        let a8 = u8(a8n), b8 = u8(b8n), W = a8n.shape[1], H = a8n.shape[0]
        // pyramid
        var cur = a8, cw = W, ch = H
        for l in 1 ... 4 {
            let g = try load("area_l\(l)")
            let nxt = CVCPU.resizeAreaU8(cur, width: cw, height: ch, toWidth: g.shape[1], height: g.shape[0])
            let bad = zip(nxt, u8(g)).filter { $0 != $1 }.count
            print("[dev] area level \(l) \(cw)x\(ch) -> \(g.shape[1])x\(g.shape[0]): \(bad) mismatches")
            XCTAssertEqual(bad, 0)
            cur = nxt; cw = g.shape[1]; ch = g.shape[0]
        }
        let crop = (0 ..< H).flatMap { y in a8[(y * W) ..< (y * W + 425)] }
        let odd = CVCPU.resizeAreaU8(crop, width: 425, height: H, toWidth: 212, height: 120)
        XCTAssertEqual(zip(odd, u8(try load("area_odd"))).filter { $0 != $1 }.count, 0, "area odd")
        let g = CVCPU.spatialGradient(a8, width: W, height: H)
        let gx = try load("grad_x").data.withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) }
        let gy = try load("grad_y").data.withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) }
        XCTAssertEqual(g.dx, gx); XCTAssertEqual(g.dy, gy)
        for (k, s) in [(1, (26, 15, 53, 30, 1)), (2, (53, 30, 106, 60, 1)), (3, (213, 120, 427, 240, 2))] {
            let r = CVCPU.resizeLinearF32(f32(try load("lin_in\(k)")), width: s.0, height: s.1, channels: s.4, toWidth: s.2, height: s.3)
            let ref = f32(try load("lin_out\(k)"))
            let bad = zip(r, ref).filter { $0 != $1 }.count
            print("[dev] resize linear \(k): \(bad) / \(r.count) differ, max \(zip(r, ref).map { abs($0 - $1) }.max()!)")
            XCTAssertEqual(bad, 0)
        }
        let mx = f32(try load("remap_mx")), my = f32(try load("remap_my"))
        var rem = [Float](repeating: 0, count: W * H)
        let src = a8.map { Float($0) }
        src.withUnsafeBufferPointer { s in mx.withUnsafeBufferPointer { x in my.withUnsafeBufferPointer { y in rem.withUnsafeMutableBufferPointer { d in
            CVCPU.remapLinear(s.baseAddress!, width: W, height: H, channels: 1, mapX: x.baseAddress!, mapY: y.baseAddress!, dst: d.baseAddress!,
                              width: W, rows: 0 ..< H, border: .replicate)
        } } } }
        let rref = f32(try load("remap_rep"))
        print("[dev] remap replicate: \(zip(rem, rref).filter { $0 != $1 }.count) differ")
        XCTAssertEqual(rem, rref)
        let sin = f32(try load("sobel_in"))
        var sx = sin, sy = sin
        sin.withUnsafeBufferPointer { s in
            sx.withUnsafeMutableBufferPointer { CVCPU.sobelX1(s.baseAddress!, $0.baseAddress!, width: W, height: H) }
            sy.withUnsafeMutableBufferPointer { CVCPU.sobelY1(s.baseAddress!, $0.baseAddress!, width: W, height: H) }
        }
        XCTAssertEqual(sx, f32(try load("sobel_x"))); XCTAssertEqual(sy, f32(try load("sobel_y")))
        // variational refinement alone
        let ini = f32(try load("vr_init"))
        for (n, it) in [("vr_out_1x1", (1, 1)), ("vr_out", (5, 5))] {
            var u = (0 ..< W * H).map { ini[2 * $0] }, v = (0 ..< W * H).map { ini[2 * $0 + 1] }
            var vr = VariationalRefinement()
            vr.alpha = 20; vr.delta = 5; vr.gamma = 10; vr.epsilon = 0.01; vr.fixedPointIterations = it.0; vr.sorIterations = it.1
            vr.calcUV(a8, b8, width: W, height: H, u: &u, v: &v)
            var uv = [Float](repeating: 0, count: 2 * W * H)
            for k in 0 ..< W * H { uv[2 * k] = u[k]; uv[2 * k + 1] = v[k] }
            print("[dev] \(n): \(DISParityTests.epe(uv, f32(try load(n))))")
        }
        // DIS configurations
        for pair in DISParityTests.pairs {
            let a = u8(try Goldens.npy("stabilise", "pairs/\(pair)/a8.npy")), b = u8(try Goldens.npy("stabilise", "pairs/\(pair)/b8.npy"))
            for (n, cfg) in [("c0_single_novr", (1, 0)), ("c0b_two_novr", (2, 0)), ("c1_novr", (-1, 0)), ("c3_single_vr", (1, 5)), ("c2_full", (-1, 5))] {
                var d = DISOpticalFlow.medium
                d.coarsestScale = cfg.0; d.variationalRefinementIterations = cfg.1
                let f = d.calc(a, b, width: W, height: H)
                print("[dev] DIS \(pair) \(n): \(DISParityTests.epe(f, f32(try load("\(pair)_\(n)"))))")
            }
        }
    }
}
