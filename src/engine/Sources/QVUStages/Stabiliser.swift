import Foundation
import MLX
import MLXFast
import SeedVR2MLX

/// Port of the former worker's stabilise module (frozen goldens/stabilise): temporal stabilisation of the detail band.
///
/// Per frame t and neighbour n (|t - n| <= radius): DIS optical flow (cv2 PRESET_MEDIUM port, CPU) on half-resolution uint8 luma
/// from t to n, upscaled (INTER_LINEAR) and scaled to full size; the neighbour is warped onto t (remap INTER_LINEAR,
/// BORDER_REFLECT); confidence = strength * exp(-(|luma(lowpass(warped)) - luma(lowpass(t))| / 0.02)^2);
///     out = LP_t + (HP_t + sum conf * HP_n) / (1 + sum conf)        LP = GaussianBlur(sigma), HP = x - LP.
/// The full-resolution part runs on the GPU (custom Metal kernels for the warp and the separable blur).
public enum Stabiliser {
    public static let sigmaFine = 2.0, sigmaMedium = 8.0, gridHeight = 1920.0
    public static let sigmaConf: Float = 0.02
    public static let defaultRadius = 4

    /// split_sigma: Gaussian sigma (px) of the band split at this output height (`split` overrides the band, 0/nil = unset).
    public static func splitSigma(height: Int, band: String = "medium", split: Double? = nil) -> Double {
        let base: Double
        if let s = split, s != 0 { base = s } else { base = band == "fine" ? sigmaFine : sigmaMedium }
        return max(0.5, base * Double(height) / gridHeight)
    }

    // ---------------------------------------------------------------- CPU: flow input
    public struct HalfLuma: Sendable { public let pixels: [UInt8]; public let width: Int; public let height: Int }

    /// flow_luma's input: luma (f @ [0.2126, 0.7152, 0.0722], float32) of the uint16 frame / 65535, clip(0, 1) * 255 truncated
    /// to uint8, INTER_AREA to (max(w / 2, 8), max(h / 2, 8)).
    public static func halfLumaU8(rgb48 px: UnsafePointer<UInt16>, width w: Int, height h: Int) -> HalfLuma {
        var full = [UInt8](repeating: 0, count: w * h)
        full.withUnsafeMutableBufferPointer { o in
            let ob = o.baseAddress!
            CVCPU.parallelRanges(h, chunks: 16) { rows in
                for y in rows {
                    let s = px + y * w * 3, d = ob + y * w
                    for x in 0 ..< w {
                        let r = Float(s[3 * x]) / 65535, g = Float(s[3 * x + 1]) / 65535, b = Float(s[3 * x + 2]) / 65535
                        let l = (r * 0.2126 + g * 0.7152) + b * 0.0722
                        d[x] = UInt8(min(max(l, 0), 1) * 255)
                    }
                }
            }
        }
        let hw = max(w / 2, 8), hh = max(h / 2, 8)
        precondition(hw <= w && hh <= h, "frames below 16 px are not supported by the stabiliser")
        return HalfLuma(pixels: CVCPU.resizeAreaU8(full, width: w, height: h, toWidth: hw, height: hh), width: hw, height: hh)
    }

    public static func halfLumaU8(rgb48 px: [UInt16], width w: Int, height h: Int) -> HalfLuma {
        px.withUnsafeBufferPointer { halfLumaU8(rgb48: $0.baseAddress!, width: w, height: h) }
    }

    // ---------------------------------------------------------------- GPU: full-resolution part
    /// flow_half [hh, hw, 2] -> INTER_LINEAR to (W, H) * [W / hw, H / hh] as an MLX array [H, W, 2].
    public static func upscaleFlow(_ half: [Float], halfWidth hw: Int, halfHeight hh: Int, width W: Int, height H: Int) -> [Float] {
        let f = CVCPU.resizeLinearF32(half, width: hw, height: hh, channels: 2, toWidth: W, height: H)
        let sx = Float(Double(W) / Double(hw)), sy = Float(Double(H) / Double(hh))
        var out = f
        for k in 0 ..< W * H { out[2 * k] = f[2 * k] * sx; out[2 * k + 1] = f[2 * k + 1] * sy }
        return out
    }

    static let warpKernel = MLXFast.metalKernel(
        name: "qvu_stab_warp",
        inputNames: ["src", "flow", "dims"],            // dims = [W, H]
        outputNames: ["out"],
        source: """
            uint i = thread_position_in_grid.x;
            int W = dims[0], H = dims[1];
            if ((int)i >= W * H) return;
            int y = (int)i / W, x = (int)i - y * W;
            float sx = (float)x + flow[2 * i], sy = (float)y + flow[2 * i + 1];
            float fx = metal::floor(sx), fy = metal::floor(sy);
            float a = sx - fx, b = sy - fy;
            int ix = (int)fx, iy = (int)fy;
            int xs[2] = {ix, ix + 1}, ys[2] = {iy, iy + 1};
            for (int k = 0; k < 2; k++) {
                // BORDER_REFLECT: fedcba|abcdefgh|hgfedcb
                int p = xs[k] % (2 * W); if (p < 0) p += 2 * W; xs[k] = p < W ? p : 2 * W - 1 - p;
                int q = ys[k] % (2 * H); if (q < 0) q += 2 * H; ys[k] = q < H ? q : 2 * H - 1 - q;
            }
            for (int c = 0; c < 3; c++) {
                float p00 = (float)src[(ys[0] * W + xs[0]) * 3 + c] / 65535.0f;
                float p01 = (float)src[(ys[0] * W + xs[1]) * 3 + c] / 65535.0f;
                float p10 = (float)src[(ys[1] * W + xs[0]) * 3 + c] / 65535.0f;
                float p11 = (float)src[(ys[1] * W + xs[1]) * 3 + c] / 65535.0f;
                float v0 = metal::fma(a, p01 - p00, p00), v1 = metal::fma(a, p11 - p10, p10);
                out[i * 3 + c] = metal::fma(b, v1 - v0, v0);
            }
            """)

    /// remap(img, grid + flow, INTER_LINEAR, BORDER_REFLECT) of a uint16 frame (as float / 65535), [H, W, 3] float32.
    public static func warp(u16 img: MLXArray, flow: MLXArray) -> MLXArray {
        let H = img.dim(0), W = img.dim(1)
        return warpKernel([img, flow.asType(.float32), MLXArray([Int32(W), Int32(H)])], grid: (W * H, 1, 1), threadGroup: (256, 1, 1),
                          outputShapes: [[H, W, 3]], outputDTypes: [.float32])[0]
    }

    static let warpKernelF32 = MLXFast.metalKernel(
        name: "qvu_stab_warp_f32", inputNames: ["src", "flow", "dims"], outputNames: ["out"], source: warpSourceFloat)

    /// Same warp for a float32 frame [H, W, 3].
    public static func warp(_ img: MLXArray, flow: MLXArray) -> MLXArray {
        let H = img.dim(0), W = img.dim(1)
        return warpKernelF32([img.asType(.float32), flow.asType(.float32), MLXArray([Int32(W), Int32(H)])], grid: (W * H, 1, 1), threadGroup: (256, 1, 1),
                 outputShapes: [[H, W, 3]], outputDTypes: [.float32])[0]
    }

    static let warpSourceFloat = """
        uint i = thread_position_in_grid.x;
        int W = dims[0], H = dims[1];
        if ((int)i >= W * H) return;
        int y = (int)i / W, x = (int)i - y * W;
        float sx = (float)x + flow[2 * i], sy = (float)y + flow[2 * i + 1];
        float fx = metal::floor(sx), fy = metal::floor(sy);
        float a = sx - fx, b = sy - fy;
        int ix = (int)fx, iy = (int)fy;
        int xs[2] = {ix, ix + 1}, ys[2] = {iy, iy + 1};
        for (int k = 0; k < 2; k++) {
            int p = xs[k] % (2 * W); if (p < 0) p += 2 * W; xs[k] = p < W ? p : 2 * W - 1 - p;
            int q = ys[k] % (2 * H); if (q < 0) q += 2 * H; ys[k] = q < H ? q : 2 * H - 1 - q;
        }
        for (int c = 0; c < 3; c++) {
            float p00 = src[(ys[0] * W + xs[0]) * 3 + c], p01 = src[(ys[0] * W + xs[1]) * 3 + c];
            float p10 = src[(ys[1] * W + xs[0]) * 3 + c], p11 = src[(ys[1] * W + xs[1]) * 3 + c];
            float v0 = metal::fma(a, p01 - p00, p00), v1 = metal::fma(a, p11 - p10, p10);
            out[i * 3 + c] = metal::fma(b, v1 - v0, v0);
        }
        """

    /// Separable pass of cv2.GaussianBlur on float32 [H, W, 3] (BORDER_REFLECT_101), along x (AXIS 0) or y (AXIS 1).
    static let blurKernel = MLXFast.metalKernel(
        name: "qvu_stab_blur",
        inputNames: ["src", "k", "dims"],              // dims = [W, H, K]
        outputNames: ["out"],
        source: """
            uint i = thread_position_in_grid.x;
            int W = dims[0], H = dims[1], K = dims[2], r = K / 2;
            if ((int)i >= W * H * 3) return;
            int c = (int)(i % 3), p = (int)(i / 3);
            int y = p / W, x = p - y * W;
            int n = AXIS == 0 ? W : H;
            int pos = AXIS == 0 ? x : y;
            float s = 0.0f;
            int stride = AXIS == 0 ? 3 : W * 3;
            int base = AXIS == 0 ? (y * W) * 3 + c : x * 3 + c;
            if (pos - r >= 0 && pos + r < n) {
                device const float* p = src + base + (pos - r) * stride;
                for (int t = 0; t < K; t++) s = metal::fma(k[t], p[t * stride], s);
            } else {
                for (int t = 0; t < K; t++) {
                    int q = pos + t - r;
                    if (n == 1) q = 0;
                    else { while (q < 0 || q >= n) q = q < 0 ? -q : 2 * (n - 1) - q; }
                    s = metal::fma(k[t], src[base + q * stride], s);
                }
            }
            out[i] = s;
            """)

    /// cv2.GaussianBlur(x, (0, 0), sigma) of a float32 [H, W, 3] image: rows, then columns.
    public static func lowpass(_ x: MLXArray, sigma: Double) -> MLXArray {
        let K = CV.gaussianKSize(sigma: sigma)
        let k = MLXArray(CV.gaussianKernel(n: K, sigma: sigma))
        let H = x.dim(0), W = x.dim(1)
        let dims = MLXArray([Int32(W), Int32(H), Int32(K)])
        let rows = blurKernel([x.asType(.float32), k, dims], template: [("AXIS", 0)], grid: (W * H * 3, 1, 1), threadGroup: (256, 1, 1),
                              outputShapes: [[H, W, 3]], outputDTypes: [.float32])[0]
        return blurKernel([rows, k, dims], template: [("AXIS", 1)], grid: (W * H * 3, 1, 1), threadGroup: (256, 1, 1),
                          outputShapes: [[H, W, 3]], outputDTypes: [.float32])[0]
    }

    /// luma(f) = f @ [0.2126, 0.7152, 0.0722] -> [H, W].
    public static func luma(_ x: MLXArray) -> MLXArray {
        (x[0..., 0..., 0] * Float(0.2126) + x[0..., 0..., 1] * Float(0.7152)) + x[0..., 0..., 2] * Float(0.0722)
    }

    /// confidence: exp(-(|lum_lp_w - lum_lp_t| / 0.02)^2)[..., None] * strength.
    public static func confidence(lumaLowpassT t: MLXArray, lumaLowpassW w: MLXArray, strength: Double) -> MLXArray {
        let z = abs(w - t) / sigmaConf
        return (exp(-(z * z)) * Float(strength)).expandedDimensions(axis: -1)
    }

    /// Per-column / per-row taps of cv2.resize(flow_half, (W, H), INTER_LINEAR) for 2-channel float32 (resizeGeneric_): x taps per
    /// element (pixel x channel) with the code path OpenCV takes for it (0: NEON part `s0 * a0 + s1 * a1`, 1: scalar tail
    /// `fma(s0, a0, s1 * a1)`, 2: copy beyond xmax), y rows clamped with `fma(r0, b0, r1 * b1)`; plus [W / hw, H / hh].
    struct FlowTaps {
        let xs: MLXArray, xa: MLXArray, xm: MLXArray, ys: MLXArray, yb: MLXArray, scale: MLXArray
        init(hw: Int, hh: Int, W: Int, H: Int) {
            let scaleX = 1.0 / (Double(W) / Double(hw)), scaleY = 1.0 / (Double(H) / Double(hh))
            var sxs = [Int32](repeating: 0, count: W * 2), xa = [Float](repeating: 0, count: W * 4), xm = [Int32](repeating: 0, count: W * 2)
            var xmax = W
            var per: [(Int, Float)] = []
            for dx in 0 ..< W {
                var fx = Float((Double(dx) + 0.5) * scaleX - 0.5)
                var sx = Int(fx.rounded(.down)); fx -= Float(sx)
                if sx < 0 { fx = 0; sx = 0 }
                if sx + 1 >= hw { xmax = min(xmax, dx); if sx >= hw - 1 { fx = 0; sx = hw - 1 } }
                per.append((sx, fx))
            }
            let xmaxE = xmax * 2, len0 = xmaxE & ~3
            for e in 0 ..< W * 2 {
                let (sx, fx) = per[e / 2]
                sxs[e] = Int32(sx); xa[2 * e] = 1 - fx; xa[2 * e + 1] = fx
                xm[e] = e < len0 ? 0 : (e < xmaxE ? 1 : 2)
            }
            var ys = [Int32](repeating: 0, count: H * 2), yb = [Float](repeating: 0, count: H * 2)
            for dy in 0 ..< H {
                var fy = Float((Double(dy) + 0.5) * scaleY - 0.5)
                let sy = Int(fy.rounded(.down)); fy -= Float(sy)
                ys[2 * dy] = Int32(min(max(sy, 0), hh - 1)); ys[2 * dy + 1] = Int32(min(max(sy + 1, 0), hh - 1))
                yb[2 * dy] = 1 - fy; yb[2 * dy + 1] = fy
            }
            self.xs = MLXArray(sxs); self.xa = MLXArray(xa); self.xm = MLXArray(xm); self.ys = MLXArray(ys); self.yb = MLXArray(yb)
            self.scale = MLXArray([Float(Double(W) / Double(hw)), Float(Double(H) / Double(hh))])
        }
    }

    static let flowTapsLock = NSLock()
    nonisolated(unsafe) static var flowTapsCache: [String: FlowTaps] = [:]   // sound: only touched inside flowTaps(), under flowTapsLock
    static func flowTaps(hw: Int, hh: Int, W: Int, H: Int) -> FlowTaps {
        flowTapsLock.lock(); defer { flowTapsLock.unlock() }
        let k = "\(hw) \(hh) \(W) \(H)"
        if let t = flowTapsCache[k] { return t }
        let t = FlowTaps(hw: hw, hh: hh, W: W, H: H)
        flowTapsCache[k] = t
        return t
    }

    /// flow_luma's upscale (INTER_LINEAR, * [W / hw, H / hh]) fused with the warp of a uint16 frame: one pass, no full-size flow.
    static let warpHalfFlowKernel = MLXFast.metalKernel(
        name: "qvu_stab_warp_halfflow",
        inputNames: ["src", "fh", "xs", "xa", "xm", "ys", "yb", "scale", "dims"],      // dims = [W, H, hw]
        outputNames: ["out"],
        source: """
            uint i = thread_position_in_grid.x;
            int W = dims[0], H = dims[1], hw = dims[2];
            if ((int)i >= W * H) return;
            int y = (int)i / W, x = (int)i - y * W;
            float fl[2];
            for (int c = 0; c < 2; c++) {
                int e = 2 * x + c;
                int sx = xs[e], m = xm[e];
                float a0 = xa[2 * e], a1 = xa[2 * e + 1];
                float r[2];
                for (int k = 0; k < 2; k++) {
                    int row = ys[2 * y + k];
                    float s0 = fh[(row * hw + sx) * 2 + c];
                    if (m == 2) { r[k] = s0; continue; }
                    float s1 = fh[(row * hw + sx + 1) * 2 + c];
                    float p1 = s1 * a1;
                    r[k] = m == 0 ? s0 * a0 + p1 : metal::precise::fma(s0, a0, p1);
                }
                fl[c] = metal::precise::fma(r[0], yb[2 * y], r[1] * yb[2 * y + 1]) * scale[c];
            }
            float sx = (float)x + fl[0], sy = (float)y + fl[1];
            float fx = metal::floor(sx), fy = metal::floor(sy);
            float a = sx - fx, b = sy - fy;
            int ix = (int)fx, iy = (int)fy;
            int xx[2] = {ix, ix + 1}, yy[2] = {iy, iy + 1};
            for (int k = 0; k < 2; k++) {
                int p = xx[k] % (2 * W); if (p < 0) p += 2 * W; xx[k] = p < W ? p : 2 * W - 1 - p;
                int q = yy[k] % (2 * H); if (q < 0) q += 2 * H; yy[k] = q < H ? q : 2 * H - 1 - q;
            }
            for (int c = 0; c < 3; c++) {
                float p00 = (float)src[(yy[0] * W + xx[0]) * 3 + c] / 65535.0f;
                float p01 = (float)src[(yy[0] * W + xx[1]) * 3 + c] / 65535.0f;
                float p10 = (float)src[(yy[1] * W + xx[0]) * 3 + c] / 65535.0f;
                float p11 = (float)src[(yy[1] * W + xx[1]) * 3 + c] / 65535.0f;
                float v0 = metal::fma(a, p01 - p00, p00), v1 = metal::fma(a, p11 - p10, p10);
                out[i * 3 + c] = metal::fma(b, v1 - v0, v0);
            }
            """)

    /// remap(nb / 65535, grid + upscale(flow_half), INTER_LINEAR, BORDER_REFLECT) of a uint16 frame [H, W, 3].
    public static func warp(u16 img: MLXArray, flowHalf: [Float], halfWidth hw: Int, halfHeight hh: Int) -> MLXArray {
        let H = img.dim(0), W = img.dim(1)
        let t = flowTaps(hw: hw, hh: hh, W: W, H: H)
        return warpHalfFlowKernel([img, MLXArray(flowHalf, [hh * hw * 2]), t.xs, t.xa, t.xm, t.ys, t.yb, t.scale,
                                   MLXArray([Int32(W), Int32(H), Int32(hw)])],
                                  grid: (W * H, 1, 1), threadGroup: (256, 1, 1), outputShapes: [[H, W, 3]], outputDTypes: [.float32])[0]
    }

    /// One neighbour's contribution: conf = strength * exp(-(|luma(lpW) - lumT| / 0.02)^2); num += conf * (w - lpW); den += conf.
    static let accumulateKernel = MLXFast.metalKernel(
        name: "qvu_stab_accumulate",
        inputNames: ["w", "lpw", "lumt", "num", "den", "params"],      // params = [strength], dims via shapes
        outputNames: ["num_out", "den_out"],
        source: """
            uint i = thread_position_in_grid.x;
            if (i >= lumt_shape[0] * lumt_shape[1]) return;
            float l = (lpw[3 * i] * 0.2126f + lpw[3 * i + 1] * 0.7152f) + lpw[3 * i + 2] * 0.0722f;
            float z = metal::abs(l - lumt[i]) / 0.02f;
            float c = metal::precise::exp(-(z * z)) * params[0];
            for (int k = 0; k < 3; k++) num_out[3 * i + k] = num[3 * i + k] + c * (w[3 * i + k] - lpw[3 * i + k]);
            den_out[i] = den[i] + c;
            """)

    /// stabilise_frame for a uint16 frame `cur` with its neighbours (uint16 frames + DIS flows at half size, t -> n).
    public static func stabiliseFrame(cur: MLXArray, neighbours: [(frame: MLXArray, flowHalf: [Float])], halfWidth hw: Int, halfHeight hh: Int,
                                      strength: Double, sigma: Double) -> MLXArray {
        let c = cur.asType(.float32) / Float(65535)
        if strength <= 0 || neighbours.isEmpty { return c }
        let H = cur.dim(0), W = cur.dim(1)
        let lpT = lowpass(c, sigma: sigma)
        let lumLpT = luma(lpT)
        var num = c - lpT
        var den = MLXArray.ones([H, W, 1], type: Float.self)
        let params = MLXArray([Float(strength)])
        for nb in neighbours {
            let w = warp(u16: nb.frame, flowHalf: nb.flowHalf, halfWidth: hw, halfHeight: hh)
            let lpW = lowpass(w, sigma: sigma)
            let r = accumulateKernel([w, lpW, lumLpT, num, den, params], grid: (W * H, 1, 1), threadGroup: (256, 1, 1),
                                     outputShapes: [[H, W, 3], [H, W, 1]], outputDTypes: [.float32, .float32])
            num = r[0]; den = r[1]
            // submitted per neighbour: one lazy graph over all neighbours kept their full-size temporaries alive at once
            // (4K Hone: peak footprint 11.1 GB -> 8.6 GB)
            asyncEval(num, den)
        }
        return lpT + num / den
    }
}

/// The sliding window of the streaming stabiliser: frames (uint16 on the GPU + half-size uint8 luma on the CPU), DIS flows of a
/// frame computed on a background queue (all neighbours concurrently) while the GPU and the encoder work on earlier frames.
public final class StabiliserWindow {
    public let total: Int, radius: Int, strength: Double, sigma: Double
    public let width: Int, height: Int
    var frames: [Int: MLXArray] = [:]
    var halves: [Int: Stabiliser.HalfLuma] = [:]
    var halfW = 0, halfH = 0
    let dis = DISOpticalFlow.medium
    let flowQueue = DispatchQueue(label: "qvu.stabilise.flow", qos: .userInitiated, attributes: .concurrent)

    final class Job: @unchecked Sendable {   // sound: `flows` is written once on flowQueue before done.leave() and read only after done.wait()
        let t: Int, neighbours: [Int]
        var flows: [[Float]] = []
        let done = DispatchGroup()
        init(t: Int, neighbours: [Int]) { self.t = t; self.neighbours = neighbours }
    }
    var jobs: [Job] = []
    /// Test / bench hook: seconds spent waiting for flows (the CPU part not hidden behind GPU / encoder work).
    public private(set) var flowWait = 0.0

    public init(total: Int, radius: Int, strength: Double, sigma: Double, width: Int, height: Int) {
        self.total = total; self.radius = max(1, radius); self.strength = strength; self.sigma = sigma
        self.width = width; self.height = height
    }

    public static func bounds(_ t: Int, total: Int, radius: Int) -> (lo: Int, hi: Int) { (max(0, t - radius), min(total - 1, t + radius)) }

    /// Adds frame `idx` (uint16 [H, W, 3] on the GPU and the same pixels on the CPU for the flow input).
    public func add(_ idx: Int, gpu: MLXArray, cpu: UnsafePointer<UInt16>) {
        frames[idx] = gpu
        let h = Stabiliser.halfLumaU8(rgb48: cpu, width: width, height: height)
        halves[idx] = h
        halfW = h.width; halfH = h.height
    }

    /// Starts the flows of frame t (its whole window must have been added).
    public func submit(_ t: Int) {
        let (lo, hi) = StabiliserWindow.bounds(t, total: total, radius: radius)
        let nbs = (lo ... hi).filter { $0 != t }
        let job = Job(t: t, neighbours: nbs)
        let cur = halves[t]!
        let others = nbs.map { halves[$0]! }
        let dis = self.dis
        job.done.enter()
        flowQueue.async {
            var out = [[Float]](repeating: [], count: others.count)
            let lock = NSLock()
            CVCPU.concurrentPerform(iterations: others.count) { k in
                let f = dis.calc(cur.pixels, others[k].pixels, width: cur.width, height: cur.height)
                lock.lock(); out[k] = f; lock.unlock()
            }
            job.flows = out
            job.done.leave()
        }
        jobs.append(job)
    }

    public var pendingCount: Int { jobs.count }

    /// Drops the frames before `t` (none of the remaining frames needs them).
    public func evict(before t: Int) {
        for k in frames.keys where k < t { frames[k] = nil }
        for k in halves.keys where k < t { halves[k] = nil }
    }

    /// First frame index any pending or future job (from `nextSubmit` on) still needs.
    public func firstNeeded(nextSubmit: Int) -> Int { (jobs.first?.t ?? nextSubmit) - radius }

    /// Waits for the oldest submitted frame's flows and returns its stabilised float32 frame (lazy MLX graph); drops frames
    /// no later frame needs.
    public func next() -> (t: Int, frame: MLXArray) {
        let job = jobs.removeFirst()
        let t0 = Date()
        job.done.wait()
        flowWait += Date().timeIntervalSince(t0)
        let nbs = zip(job.neighbours, job.flows).map { (frame: frames[$0.0]!, flowHalf: $0.1) }
        let out = Stabiliser.stabiliseFrame(cur: frames[job.t]!, neighbours: nbs, halfWidth: halfW, halfHeight: halfH,
                                            strength: strength, sigma: sigma)
        let keepFrom = job.t + 1 - radius
        for k in frames.keys where k < keepFrom { frames[k] = nil }
        for k in halves.keys where k < keepFrom { halves[k] = nil }
        return (job.t, out)
    }
}

/// Stage `stabilise` (stabilise.run): input = the SeedVR2 stage output (ProRes 4444 XQ), output = the same kind of file.
/// params: strength (0..1, default 1), radius (1..6, default 4), band ("fine" | "medium", default medium), split (px on the
/// 1920-line grid), pick (write only that frame: single-frame previews).
public final class StabiliseStage {
    let events: EventSink
    let cancel: CancelToken?
    public var frameTap: ((Data) -> Void)?
    public var frameTimes: [Double] = []
    public private(set) var peakGB = 0.0

    /// Where frames come from: AVFoundation in production; the parity tests inject the golden decoded frames.
    public var source: FrameSource = MediaIO.source

    public init(events: EventSink, cancel: CancelToken? = nil) { self.events = events; self.cancel = cancel }

    public func run(_ job: StageSpec) throws {
        let t0 = Date()
        let info = try source.probe(job.input)
        let total = info.frames, w = info.width, h = info.height
        guard w >= 16 && h >= 16 else { throw EngineError("stabilise: frames below 16 px are not supported") }
        let strength = job.double("strength", 1.0)
        let radius = min(6, max(1, job.int("radius", Stabiliser.defaultRadius)))
        let pick: Int? = (job.params["pick"] as? NSNumber)?.intValue
        if let p = pick, p < 0 || p >= total { throw EngineError("stabilise: pick \(p) outside 0..<\(total)") }
        let split = (job.params["split"] as? NSNumber)?.doubleValue
        let sigma = Stabiliser.splitSigma(height: h, band: job.string("band", "medium"), split: split)
        let enc = try ProResEncoder(path: job.output, width: w, height: h, fps: info.fps, kind: .intermediate)
        let win = StabiliserWindow(total: total, radius: radius, strength: strength, sigma: sigma, width: w, height: h)
        let monitor = FootprintMonitor(events: events)
        monitor.start()
        let previousCacheLimit = Memory.cacheLimit
        defer { Memory.cacheLimit = previousCacheLimit; Memory.clearCache() }
        Memory.cacheLimit = Int((Double(ProcessInfo.processInfo.environment["QVU_STAB_CACHE_GB"] ?? "") ?? 8.0) * 1e9)
        events.progress("stabilise", 0, total)
        let wanted: (Int) -> Bool = { t in pick == nil || t == pick! }
        let lastNeeded = pick.map { min(total - 1, $0 + radius) } ?? total - 1
        var read = 0, nextSubmit = 0, done = 0, written = 0
        var pendingOut: MLXArray? = nil
        var tFrame = Date()
        func writePending() throws {
            guard let p = pendingOut else { return }
            pendingOut = nil
            let bytes = MediaGeometry.data(p)
            frameTap?(bytes)
            try enc.write(bytes)
            written += 1
        }
        func finishOne() throws {
            let (t, out) = win.next()
            let q = MediaGeometry.quantise(out)
            asyncEval(q)
            try writePending()
            pendingOut = q
            done = t + 1
            events.progress("stabilise", done, total)
            frameTimes.append(Date().timeIntervalSince(tFrame)); tFrame = Date()
            if done % 8 == 0 { Memory.clearCache() }
        }
        func submitReady(eof: Bool) throws {
            while nextSubmit < read && (eof || nextSubmit + radius < read) {
                if wanted(nextSubmit) {
                    win.submit(nextSubmit)
                    if win.pendingCount > 2 { try finishOne() }
                }
                nextSubmit += 1
            }
        }
        do {
            do {
                try source.readFrames(job.input, info: info, start: 0, count: 0) { data in
                    try cancel?.check()
                    let gpu: MLXArray = data.withUnsafeBytes { raw in
                        MLXArray(UnsafeBufferPointer(start: raw.bindMemory(to: UInt16.self).baseAddress, count: w * h * 3), [h, w, 3])
                    }
                    data.withUnsafeBytes { raw in win.add(read, gpu: gpu, cpu: raw.bindMemory(to: UInt16.self).baseAddress!) }
                    read += 1
                    try submitReady(eof: read == total)
                    win.evict(before: win.firstNeeded(nextSubmit: nextSubmit))
                    if read > lastNeeded && pick != nil { throw StopDecoding() }
                }
            } catch is StopDecoding {}
            if pick == nil && read != total { throw EngineError("decoded \(read) frames, expected \(total)") }
            try submitReady(eof: true)
            while win.pendingCount > 0 { try cancel?.check(); try finishOne() }
            try writePending()
        } catch {
            enc.abort()
            _ = monitor.finish()
            throw error
        }
        let expected = pick == nil ? total : 1
        if written != expected { enc.abort(); _ = monitor.finish(); throw EngineError("stabilised \(written) frames, expected \(expected)") }
        events.progress("stabilise", total, total)
        events.progress("stab_encode", 0, 1)
        try enc.close()
        events.progress("stab_encode", 1, 1)
        peakGB = monitor.finish()
        if ProcessInfo.processInfo.environment["QVU_PROFILE"] == "1" {
            FileHandle.standardError.write(Data(String(format: "[profile] stabilise: flow wait %.3f s total over %d frames\n", win.flowWait, written).utf8))
        }
        events.done(frames: expected, width: w, height: h, seconds: Date().timeIntervalSince(t0), peakGB: peakGB)
    }
}
