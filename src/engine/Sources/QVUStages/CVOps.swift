import Foundation
import MLX

/// Separable resampling taps for one axis: output i = sum_k w[i, k] * input[idx[i, k]] (k = 0 ..< width).
public struct Taps: Equatable {
    public let outSize: Int
    public let width: Int
    public var idx: [Int32]        // [outSize * width]
    public var w: [Float]          // [outSize * width]

    init(outSize: Int, width: Int) {
        self.outSize = outSize; self.width = width
        idx = [Int32](repeating: 0, count: outSize * width); w = [Float](repeating: 0, count: outSize * width)
    }

    /// Applies the taps along `axis` of `x` (any float dtype; summed in float32, ascending k).
    public func apply(_ x: MLXArray, axis: Int) -> MLXArray {
        var shape = [Int](repeating: 1, count: x.ndim)
        shape[axis] = outSize
        var acc: MLXArray? = nil
        let xi = x.asType(.float32)
        for k in 0 ..< width {
            let ik = MLXArray((0 ..< outSize).map { idx[$0 * width + k] })
            let wk = MLXArray((0 ..< outSize).map { w[$0 * width + k] }).reshaped(shape)
            let term = xi.take(ik, axis: axis) * wk
            acc = acc.map { $0 + term } ?? term
        }
        return acc!
    }
}

/// OpenCV-faithful image ops (cv2 5.0 / 4.x semantics) on float32 MLX arrays `[H, W]` or `[H, W, C]`.
public enum CV {
    // ---------------------------------------------------------------- borders
    /// BORDER_REFLECT_101 (cv2 BORDER_DEFAULT): ... 2 1 | 0 1 2 ... n-1 | n-2 ...
    public static func reflect101(_ i: Int, _ n: Int) -> Int {
        if n == 1 { return 0 }
        var p = i
        while p < 0 || p >= n { p = p < 0 ? -p : 2 * (n - 1) - p }
        return p
    }

    // ---------------------------------------------------------------- GaussianBlur
    /// cv2 kernel size for `ksize=(0, 0)`: cvRound(sigma * 4 * 2 + 1) | 1 for float images (3 instead of 4 for 8-bit).
    public static func gaussianKSize(sigma: Double, eightBit: Bool = false) -> Int {
        Int((sigma * (eightBit ? 3 : 4) * 2 + 1).rounded(.toNearestOrEven)) | 1
    }

    /// cv2.getGaussianKernel(n, sigma) for sigma > 0 (double precision, normalised, then float32).
    public static func gaussianKernel(n: Int, sigma: Double) -> [Float] {
        let s = sigma > 0 ? sigma : ((Double(n) - 1) * 0.5 - 1) * 0.3 + 0.8
        let scale2X = -0.5 / (s * s)
        var k = [Double](repeating: 0, count: n)
        var sum = 0.0
        for i in 0 ..< n {
            let x = Double(i) - Double(n - 1) * 0.5
            k[i] = exp(scale2X * x * x); sum += k[i]
        }
        return k.map { Float($0 / sum) }
    }

    /// cv2.GaussianBlur(x, (0, 0), sigma) on float32 (BORDER_DEFAULT = reflect 101), rows then columns.
    /// Each pass gathers the reflect-padded axis once and sums K shifted views (ascending k).
    public static func gaussianBlur(_ x: MLXArray, sigma: Double) -> MLXArray {
        let k = gaussianKernel(n: gaussianKSize(sigma: sigma), sigma: sigma)
        return blurAxis(blurAxis(x.asType(.float32), kernel: k, axis: 1), kernel: k, axis: 0)
    }

    static func blurAxis(_ x: MLXArray, kernel: [Float], axis: Int) -> MLXArray {
        let n = x.dim(axis), r = kernel.count / 2
        let xp = x.take(MLXArray((-r ..< n + r).map { Int32(reflect101($0, n)) }), axis: axis)
        var acc: MLXArray? = nil
        for (k, w) in kernel.enumerated() {
            let view = axis == 0 ? xp[k ..< k + n] : xp[0..., k ..< k + n]
            let term = view * w
            acc = acc.map { $0 + term } ?? term
        }
        return acc!
    }

    // ---------------------------------------------------------------- Laplacian (ksize 1, CV_32F), CPU
    /// cv2.Laplacian(gray, CV_32F) with the default ksize=1 kernel [0 1 0; 1 -4 1; 0 1 0], BORDER_DEFAULT.
    public static func laplacian(_ g: [Float], width w: Int, height h: Int) -> [Float] {
        var out = [Float](repeating: 0, count: w * h)
        for y in 0 ..< h {
            let yu = reflect101(y - 1, h), yd = reflect101(y + 1, h)
            for x in 0 ..< w {
                let xl = reflect101(x - 1, w), xr = reflect101(x + 1, w)
                let c = g[y * w + x]
                out[y * w + x] = (g[yu * w + x] + g[y * w + xl]) + (-4 * c) + (g[y * w + xr] + g[yd * w + x])
            }
        }
        return out
    }

    // ---------------------------------------------------------------- resize
    public enum Interpolation { case linear, area, lanczos4 }

    /// cv2.resize(x, (outW, outH), interpolation) on float32 `[H, W(, C)]`: horizontal pass, then vertical.
    public static func resize(_ x: MLXArray, width outW: Int, height outH: Int, _ interp: Interpolation) -> MLXArray {
        let h = x.dim(0), w = x.dim(1)
        if h == outH && w == outW { return x.asType(.float32) }
        var y = x
        if outW != w { y = taps(interp, inSize: w, outSize: outW).apply(y, axis: 1) }
        if outH != h { y = taps(interp, inSize: h, outSize: outH).apply(y, axis: 0) }
        return y.asType(.float32)
    }

    private static let tapsLock = NSLock()
    nonisolated(unsafe) private static var tapsCache: [String: Taps] = [:]   // sound: only touched inside cached(), under tapsLock

    /// Taps tables are cached per (kind, in, out): the stage asks for the same few every frame.
    static func cached(_ key: String, _ make: () -> Taps) -> Taps {
        tapsLock.lock(); defer { tapsLock.unlock() }
        if let t = tapsCache[key] { return t }
        let t = make()
        tapsCache[key] = t
        return t
    }

    public static func taps(_ interp: Interpolation, inSize: Int, outSize: Int) -> Taps {
        cached("\(interp) \(inSize) \(outSize)") { makeTaps(interp, inSize: inSize, outSize: outSize) }
    }

    static func makeTaps(_ interp: Interpolation, inSize: Int, outSize: Int) -> Taps {
        switch interp {
        case .linear: return linearTaps(inSize: inSize, outSize: outSize)
        case .lanczos4: return lanczos4Taps(inSize: inSize, outSize: outSize)
        case .area:
            precondition(inSize >= outSize, "INTER_AREA is only ported for downscaling")
            return areaTaps(inSize: inSize, outSize: outSize)
        }
    }

    /// resizeGeneric source position: fx = (float)((dx + 0.5) * scale - 0.5), scale = 1 / (out / in).
    static func srcPos(_ dx: Int, inSize: Int, outSize: Int) -> (sx: Int, fx: Float) {
        let scale = 1.0 / (Double(outSize) / Double(inSize))
        let f = Float((Double(dx) + 0.5) * scale - 0.5)
        let sx = Int(f.rounded(.down))
        return (sx, f - Float(sx))
    }

    static func linearTaps(inSize: Int, outSize: Int) -> Taps {
        var t = Taps(outSize: outSize, width: 2)
        for d in 0 ..< outSize {
            var (sx, fx) = srcPos(d, inSize: inSize, outSize: outSize)
            if sx < 0 { fx = 0; sx = 0 }
            if sx >= inSize - 1 { fx = 0; sx = inSize - 1 }
            t.idx[2 * d] = Int32(sx); t.idx[2 * d + 1] = Int32(min(sx + 1, inSize - 1))
            t.w[2 * d] = 1 - fx; t.w[2 * d + 1] = fx
        }
        return t
    }

    /// cv2 interpolateLanczos4 coefficients (8 taps, sx - 3 ... sx + 4), replicate border.
    static func lanczos4Taps(inSize: Int, outSize: Int) -> Taps {
        let s45 = 0.70710678118654752440084436210485
        let cs: [(Double, Double)] = [(1, 0), (-s45, -s45), (0, 1), (s45, -s45), (-1, 0), (s45, s45), (0, -1), (-s45, s45)]
        var t = Taps(outSize: outSize, width: 8)
        for d in 0 ..< outSize {
            let (sx, fx) = srcPos(d, inSize: inSize, outSize: outSize)
            var c = [Float](repeating: 0, count: 8)
            if fx < Float.ulpOfOne {
                c[3] = 1
            } else {
                let x = Double(fx)
                let y0 = -(x + 3) * Double.pi * 0.25, s0 = sin(y0), c0 = cos(y0)
                var sum: Float = 0
                for i in 0 ..< 8 {
                    let y = -(x + 3 - Double(i)) * Double.pi * 0.25
                    c[i] = Float((cs[i].0 * s0 + cs[i].1 * c0) / (y * y))
                    sum += c[i]
                }
                let inv = 1 / sum
                for i in 0 ..< 8 { c[i] *= inv }
            }
            for k in 0 ..< 8 {
                t.idx[8 * d + k] = Int32(min(max(sx - 3 + k, 0), inSize - 1)); t.w[8 * d + k] = c[k]
            }
        }
        return t
    }

    /// cv2 computeResizeAreaTab (downscale), padded to the widest output cell with zero weights.
    static func areaTaps(inSize: Int, outSize: Int) -> Taps {
        let scale = Double(inSize) / Double(outSize)
        var cells: [[(Int, Float)]] = []
        for dx in 0 ..< outSize {
            let fsx1 = Double(dx) * scale, fsx2 = fsx1 + scale
            let cellWidth = min(scale, Double(inSize) - fsx1)
            var sx1 = Int(fsx1.rounded(.up)), sx2 = Int(fsx2.rounded(.down))
            sx2 = min(sx2, inSize - 1); sx1 = min(sx1, sx2)
            var c: [(Int, Float)] = []
            if Double(sx1) - fsx1 > 1e-3 { c.append((sx1 - 1, Float((Double(sx1) - fsx1) / cellWidth))) }
            if sx1 < sx2 { for sx in sx1 ..< sx2 { c.append((sx, Float(1.0 / cellWidth))) } }
            if fsx2 - Double(sx2) > 1e-3 { c.append((sx2, Float(min(min(fsx2 - Double(sx2), 1.0), cellWidth) / cellWidth))) }
            cells.append(c)
        }
        let width = cells.map(\.count).max() ?? 1
        var t = Taps(outSize: outSize, width: width)
        for (d, c) in cells.enumerated() {
            for (k, e) in c.enumerated() { t.idx[d * width + k] = Int32(e.0); t.w[d * width + k] = e.1 }
            for k in c.count ..< width { t.idx[d * width + k] = Int32(c.last?.0 ?? 0) }
        }
        return t
    }

    // ---------------------------------------------------------------- torch antialiased bicubic
    /// torch `F.interpolate(mode="bicubic", antialias=True, align_corners=False)` taps (PIL-style, a = -0.5, support 2 * scale
    /// when downscaling; window truncated at the borders and renormalised).
    public static func torchBicubicAATaps(inSize: Int, outSize: Int) -> Taps {
        let scale = Double(inSize) / Double(outSize)
        let support = scale >= 1 ? 2.0 * scale : 2.0
        let invscale = scale >= 1 ? 1.0 / scale : 1.0
        func filter(_ v: Double) -> Double {
            let a = -0.5, x = abs(v)
            if x < 1 { return ((a + 2) * x - (a + 3)) * x * x + 1 }
            if x < 2 { return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a }
            return 0
        }
        var rows: [[(Int, Double)]] = []
        for i in 0 ..< outSize {
            let center = scale * (Double(i) + 0.5)
            let xmin = max(Int(center - support + 0.5), 0)
            let xsize = min(Int(center + support + 0.5), inSize) - xmin
            var ws: [(Int, Double)] = []
            var total = 0.0
            for j in 0 ..< xsize {
                let w = filter((Double(j + xmin) - center + 0.5) * invscale)
                ws.append((xmin + j, w)); total += w
            }
            if total != 0 { ws = ws.map { ($0.0, $0.1 / total) } }
            rows.append(ws)
        }
        let width = rows.map(\.count).max() ?? 1
        var t = Taps(outSize: outSize, width: width)
        for (d, r) in rows.enumerated() {
            for (k, e) in r.enumerated() { t.idx[d * width + k] = Int32(e.0); t.w[d * width + k] = Float(e.1) }
            for k in r.count ..< width { t.idx[d * width + k] = Int32(r.last?.0 ?? 0) }
        }
        return t
    }

    /// hone.resize_to: torch AA bicubic to (rw, rh) (width pass, then height), then the centred crop.
    public static func torchResizeBicubicAA(_ x: MLXArray, width rw: Int, height rh: Int) -> MLXArray {
        var y = x.asType(.float32)
        if y.dim(1) != rw || y.dim(0) != rh {
            let (iw, ih) = (y.dim(1), y.dim(0))
            y = cached("aa \(iw) \(rw)") { torchBicubicAATaps(inSize: iw, outSize: rw) }.apply(y, axis: 1)
            y = cached("aa \(ih) \(rh)") { torchBicubicAATaps(inSize: ih, outSize: rh) }.apply(y, axis: 0)
        }
        return y
    }
}
