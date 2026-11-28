import Foundation

/// CPU ports of the OpenCV 5.0 primitives the DIS optical flow and the stabiliser's warp use, faithful to the arithmetic of the
/// code paths cv2 5.0 (arm64, NEON, Apple clang with the default -ffp-contract=on) takes:
///   - NEON intrinsic paths: plain IEEE multiplies / adds (no fusion), except where OpenCV calls v_fma / v_muladd;
///   - scalar C++ paths: `a * b + c` inside one statement is contracted to a fused multiply-add (`addingProduct`).
/// Images are dense row-major buffers (`[T]`, width * height * channels).
public enum CVCPU {
    public enum Border { case replicate, reflect, reflect101 }

    /// cv::borderInterpolate for the out-of-range coordinate `p` of an axis of length `n` (n >= 1).
    @inline(__always)
    public static func borderIndex(_ p: Int, _ n: Int, _ border: Border) -> Int {
        if p >= 0 && p < n { return p }
        if n == 1 { return 0 }
        switch border {
        case .replicate: return p < 0 ? 0 : n - 1
        case .reflect, .reflect101:
            let delta = border == .reflect101 ? 1 : 0
            var q = p
            repeat {
                if q < 0 { q = -q - 1 + delta } else { q = n - 1 - (q - n) - delta }
            } while q < 0 || q >= n
            return q
        }
    }

    // ---------------------------------------------------------------- resize INTER_AREA, uint8, 1 channel
    /// cv2.resize(src, (dw, dh), interpolation=INTER_AREA) for a uint8 single-channel image (downscale only).
    /// Exact 2x in both axes: resizeAreaFast (NEON: (a + b + c + d + 2) >> 2); otherwise resizeArea_<uchar, float>.
    public static func resizeAreaU8(_ src: [UInt8], width sw: Int, height sh: Int, toWidth dw: Int, height dh: Int) -> [UInt8] {
        precondition(dw <= sw && dh <= sh, "INTER_AREA is only ported for downscaling")
        if dw == sw && dh == sh { return src }
        let scaleX = 1.0 / (Double(dw) / Double(sw)), scaleY = 1.0 / (Double(dh) / Double(sh))
        let isx = Int(scaleX.rounded(.toNearestOrEven)), isy = Int(scaleY.rounded(.toNearestOrEven))
        let fast = abs(scaleX - Double(isx)) < Double.ulpOfOne && abs(scaleY - Double(isy)) < Double.ulpOfOne
        var dst = [UInt8](repeating: 0, count: dw * dh)
        if fast && isx == 2 && isy == 2 {
            src.withUnsafeBufferPointer { s in
                dst.withUnsafeMutableBufferPointer { d in
                    for y in 0 ..< dh {
                        let r0 = s.baseAddress! + 2 * y * sw, r1 = r0 + sw
                        let o = d.baseAddress! + y * dw
                        for x in 0 ..< dw {
                            let v = Int(r0[2 * x]) + Int(r0[2 * x + 1]) + Int(r1[2 * x]) + Int(r1[2 * x + 1]) + 2
                            o[x] = UInt8(v >> 2)
                        }
                    }
                }
            }
            return dst
        }
        precondition(!fast, "INTER_AREA fast path is only ported for 2x")
        let xtab = areaTab(ssize: sw, dsize: dw, scale: scaleX)
        let ytab = areaTab(ssize: sh, dsize: dh, scale: scaleY)
        var buf = [Float](repeating: 0, count: dw), sum = [Float](repeating: 0, count: dw)
        src.withUnsafeBufferPointer { s in
            dst.withUnsafeMutableBufferPointer { d in
                func store(_ dy: Int) {
                    // saturate_cast<uchar>(float): round half to even (NEON v_round / lrintf), clamp
                    for x in 0 ..< dw { d[dy * dw + x] = UInt8(max(0, min(255, Int(sum[x].rounded(.toNearestOrEven))))) }
                }
                var prevDy = ytab.first?.di ?? 0
                for k in 0 ..< dw { sum[k] = 0 }
                for e in ytab {
                    let beta = e.alpha
                    for k in 0 ..< dw { buf[k] = 0 }
                    let row = s.baseAddress! + e.si * sw
                    for t in xtab { buf[t.di] = buf[t.di].addingProduct(Float(row[t.si]), t.alpha) }   // scalar: contracted
                    // inter_area::mul / muladd: NEON for dx + 4 < width (plain), scalar tail (contracted)
                    let simdEnd = dw > 4 ? ((dw - 1) / 4) * 4 : 0
                    if e.di != prevDy {
                        store(prevDy)
                        for x in 0 ..< dw { sum[x] = beta * buf[x] }
                        prevDy = e.di
                    } else {
                        for x in 0 ..< simdEnd { sum[x] = sum[x] + beta * buf[x] }
                        for x in simdEnd ..< dw { sum[x] = sum[x].addingProduct(beta, buf[x]) }
                    }
                }
                store(prevDy)
            }
        }
        return dst
    }

    struct AreaTap { let di: Int; let si: Int; let alpha: Float }

    /// computeResizeAreaTab (cn = 1).
    static func areaTab(ssize: Int, dsize: Int, scale: Double) -> [AreaTap] {
        var tab: [AreaTap] = []
        for dx in 0 ..< dsize {
            let fsx1 = Double(dx) * scale, fsx2 = fsx1 + scale
            let cellWidth = min(scale, Double(ssize) - fsx1)
            var sx1 = Int(fsx1.rounded(.up)), sx2 = Int(fsx2.rounded(.down))
            sx2 = min(sx2, ssize - 1); sx1 = min(sx1, sx2)
            if Double(sx1) - fsx1 > 1e-3 { tab.append(AreaTap(di: dx, si: sx1 - 1, alpha: Float((Double(sx1) - fsx1) / cellWidth))) }
            if sx1 < sx2 { for sx in sx1 ..< sx2 { tab.append(AreaTap(di: dx, si: sx, alpha: Float(1.0 / cellWidth))) } }
            if fsx2 - Double(sx2) > 1e-3 {
                tab.append(AreaTap(di: dx, si: sx2, alpha: Float(min(min(fsx2 - Double(sx2), 1.0), cellWidth) / cellWidth)))
            }
        }
        return tab
    }

    // ---------------------------------------------------------------- resize INTER_LINEAR, float32
    /// cv2.resize(src, (dw, dh), interpolation=INTER_LINEAR) on float32 with `cn` interleaved channels (resizeGeneric_):
    /// horizontal HResizeLinear (NEON X4 part plain `s0 * a0 + s1 * a1`, scalar tail fused, copy beyond xmax), vertical
    /// VResizeLinear `fma(S0, b0, S1 * b1)` with the source rows clamped (the y weights are not clamped).
    public static func resizeLinearF32(_ src: [Float], width sw: Int, height sh: Int, channels cn: Int, toWidth dw: Int, height dh: Int) -> [Float] {
        if sw == dw && sh == dh { return src }
        let scaleX = 1.0 / (Double(dw) / Double(sw)), scaleY = 1.0 / (Double(dh) / Double(sh))
        let isx = Int(scaleX.rounded(.toNearestOrEven)), isy = Int(scaleY.rounded(.toNearestOrEven))
        let fast = abs(scaleX - Double(isx)) < Double.ulpOfOne && abs(scaleY - Double(isy)) < Double.ulpOfOne
        // cv2 turns an exact integer 2x downscale into INTER_AREA. Unreachable in production: every caller (DIS level-to-level
        // and final flow upscales, Stabiliser.upscaleFlow half -> full) upscales, so scaleX, scaleY <= 1 and isx, isy are 0 or 1.
        precondition(!(fast && isx == 2 && isy == 2), "exact 2x INTER_LINEAR downscale (cv2 -> INTER_AREA) has no caller and is not ported")
        if cn == 1 && dw == 2 * sw && dh == 2 * sh { return resize2xKleidiCV(src, width: sw, height: sh) }
        // x taps (element units)
        var xofs = [Int](repeating: 0, count: dw * cn), alpha = [Float](repeating: 0, count: dw * cn * 2)
        var xmax = dw
        for dx in 0 ..< dw {
            var fx = Float((Double(dx) + 0.5) * scaleX - 0.5)
            var sx = Int(fx.rounded(.down)); fx -= Float(sx)
            if sx < 0 { fx = 0; sx = 0 }
            if sx + 1 >= sw { xmax = min(xmax, dx); if sx >= sw - 1 { fx = 0; sx = sw - 1 } }
            for k in 0 ..< cn { xofs[dx * cn + k] = sx * cn + k; alpha[(dx * cn + k) * 2] = 1 - fx; alpha[(dx * cn + k) * 2 + 1] = fx }
        }
        let width = dw * cn, xmaxE = xmax * cn, len0 = xmaxE & ~3
        // horizontal pass of every source row that is needed
        var rowsH = [Float](repeating: 0, count: sh * width)
        src.withUnsafeBufferPointer { s in
            rowsH.withUnsafeMutableBufferPointer { r in
                for y in 0 ..< sh {
                    let S = s.baseAddress! + y * sw * cn, D = r.baseAddress! + y * width
                    for dx in 0 ..< len0 { let sx = xofs[dx]; D[dx] = S[sx] * alpha[2 * dx] + S[sx + cn] * alpha[2 * dx + 1] }
                    for dx in len0 ..< xmaxE { let sx = xofs[dx]; D[dx] = (S[sx + cn] * alpha[2 * dx + 1]).addingProduct(S[sx], alpha[2 * dx]) }
                    for dx in xmaxE ..< width { D[dx] = S[xofs[dx]] }
                }
            }
        }
        var dst = [Float](repeating: 0, count: dh * width)
        rowsH.withUnsafeBufferPointer { r in
            dst.withUnsafeMutableBufferPointer { d in
                for dy in 0 ..< dh {
                    var fy = Float((Double(dy) + 0.5) * scaleY - 0.5)
                    let sy = Int(fy.rounded(.down)); fy -= Float(sy)
                    let b0 = 1 - fy, b1 = fy
                    let y0 = min(max(sy, 0), sh - 1), y1 = min(max(sy + 1, 0), sh - 1)
                    let S0 = r.baseAddress! + y0 * width, S1 = r.baseAddress! + y1 * width, D = d.baseAddress! + dy * width
                    for x in 0 ..< width { D[x] = (S1[x] * b1).addingProduct(S0[x], b0) }
                }
            }
        }
        return dst
    }

    /// cv2 5.0 on arm64 hands exact 2x INTER_LINEAR upscales of 1-channel float32 to its KleidiCV HAL (resize_2x2_f32):
    /// weights 3/4, 1/4 (1D, edge rows / columns) and 9/16, 3/16, 3/16, 1/16 (2D); NEON part (4 source columns at a time while
    /// x + 4 < width) `fma(d, w, fma(c, w, fma(b, w, a * w)))` (vmlaq_n_f32 chains), scalar remainder and the border columns
    /// contracted the other way round (`fma(a, w, b * w)` first).
    static func resize2xKleidiCV(_ src: [Float], width sw: Int, height sh: Int) -> [Float] {
        let dw = 2 * sw, dh = 2 * sh
        var dst = [Float](repeating: 0, count: dw * dh)
        // clang's arm_neon.h defines vmlaq_n_f32 as the C expression `a + b * c`, so -ffp-contract=on fuses it
        @inline(__always) func l1v(_ n: Float, _ f: Float) -> Float { (n * 0.75).addingProduct(f, 0.25) }
        @inline(__always) func l1s(_ n: Float, _ f: Float) -> Float { (f * 0.25).addingProduct(n, 0.75) }
        @inline(__always) func l2v(_ a: Float, _ b: Float, _ c: Float, _ d: Float) -> Float {
            (a * 0.5625).addingProduct(b, 0.1875).addingProduct(c, 0.1875).addingProduct(d, 0.0625)
        }
        @inline(__always) func l2s(_ a: Float, _ b: Float, _ c: Float, _ d: Float) -> Float {
            (b * 0.1875).addingProduct(a, 0.5625).addingProduct(c, 0.1875).addingProduct(d, 0.0625)
        }
        src.withUnsafeBufferPointer { sp in dst.withUnsafeMutableBufferPointer { dp in
            let S = sp.baseAddress!, D = dp.baseAddress!
            func edgeRow(_ s: UnsafePointer<Float>, _ d: UnsafeMutablePointer<Float>) {
                d[0] = s[0]; d[dw - 1] = s[sw - 1]
                var x = 0
                while x + 4 < sw { for k in x ..< x + 4 { d[2 * k + 1] = l1v(s[k], s[k + 1]); d[2 * k + 2] = l1v(s[k + 1], s[k]) }; x += 4 }
                while x + 1 < sw { d[2 * x + 1] = l1s(s[x], s[x + 1]); d[2 * x + 2] = l1s(s[x + 1], s[x]); x += 1 }
            }
            edgeRow(S, D)
            for y in 0 ..< max(sh - 1, 0) {
                let r0 = S + y * sw, r1 = r0 + sw, d0 = D + (2 * y + 1) * dw, d1 = d0 + dw
                d0[0] = l1s(r0[0], r1[0]); d1[0] = l1s(r1[0], r0[0])
                d0[dw - 1] = l1s(r0[sw - 1], r1[sw - 1]); d1[dw - 1] = l1s(r1[sw - 1], r0[sw - 1])
                var x = 0
                while x + 4 < sw {
                    for k in x ..< x + 4 {
                        let a = r0[k], b = r0[k + 1], c = r1[k], d = r1[k + 1]
                        d0[2 * k + 1] = l2v(a, b, c, d); d0[2 * k + 2] = l2v(b, a, d, c)
                        d1[2 * k + 1] = l2v(c, a, d, b); d1[2 * k + 2] = l2v(d, b, c, a)
                    }
                    x += 4
                }
                while x + 1 < sw {
                    let a = r0[x], b = r0[x + 1], c = r1[x], d = r1[x + 1]
                    d0[2 * x + 1] = l2s(a, b, c, d); d0[2 * x + 2] = l2s(b, a, d, c)
                    d1[2 * x + 1] = l2s(c, a, d, b); d1[2 * x + 2] = l2s(d, b, c, a)
                    x += 1
                }
            }
            edgeRow(S + (sh - 1) * sw, D + (dh - 1) * dw)
        } }
        return dst
    }

    // ---------------------------------------------------------------- gradients
    /// cv2.spatialGradient(src) (ksize 3, BORDER_DEFAULT = reflect 101): Sobel dx / dy as int16.
    public static func spatialGradient(_ src: [UInt8], width w: Int, height h: Int) -> (dx: [Int16], dy: [Int16]) {
        var gx = [Int16](repeating: 0, count: w * h), gy = [Int16](repeating: 0, count: w * h)
        src.withUnsafeBufferPointer { s in
            gx.withUnsafeMutableBufferPointer { ox in
                gy.withUnsafeMutableBufferPointer { oy in
                    for y in 0 ..< h {
                        let ru = s.baseAddress! + borderIndex(y - 1, h, .reflect101) * w
                        let rc = s.baseAddress! + y * w
                        let rd = s.baseAddress! + borderIndex(y + 1, h, .reflect101) * w
                        for x in 0 ..< w {
                            let xl = x > 0 ? x - 1 : borderIndex(x - 1, w, .reflect101)
                            let xr = x < w - 1 ? x + 1 : borderIndex(x + 1, w, .reflect101)
                            let a = Int(ru[xl]), b = Int(ru[x]), c = Int(ru[xr])
                            let d = Int(rc[xl]), f = Int(rc[xr])
                            let g = Int(rd[xl]), hh = Int(rd[x]), i = Int(rd[xr])
                            ox[y * w + x] = Int16((c - a) + 2 * (f - d) + (i - g))
                            oy[y * w + x] = Int16((g - a) + 2 * (hh - b) + (i - c))
                        }
                    }
                }
            }
        }
        return (gx, gy)
    }

    /// cv2.Sobel(src, -1, 1, 0, ksize=1, BORDER_REPLICATE) on float32: src[x + 1] - src[x - 1].
    public static func sobelX1(_ src: UnsafePointer<Float>, _ dst: UnsafeMutablePointer<Float>, width w: Int, height h: Int) {
        for y in 0 ..< h {
            let s = src + y * w, d = dst + y * w
            if w == 1 { d[0] = 0; continue }
            d[0] = s[1] - s[0]
            for x in 1 ..< w - 1 { d[x] = s[x + 1] - s[x - 1] }
            d[w - 1] = s[w - 1] - s[w - 2]
        }
    }

    /// cv2.Sobel(src, -1, 0, 1, ksize=1, BORDER_REPLICATE) on float32: src[y + 1] - src[y - 1].
    public static func sobelY1(_ src: UnsafePointer<Float>, _ dst: UnsafeMutablePointer<Float>, width w: Int, height h: Int) {
        for y in 0 ..< h {
            let u = src + max(y - 1, 0) * w, dn = src + min(y + 1, h - 1) * w, d = dst + y * w
            for x in 0 ..< w { d[x] = dn[x] - u[x] }
        }
    }

    /// cv2.copyMakeBorder(src, b, b, b, b, BORDER_REPLICATE) for uint8.
    public static func replicateBorder(_ src: [UInt8], width w: Int, height h: Int, border b: Int) -> [UInt8] {
        let we = w + 2 * b, he = h + 2 * b
        var out = [UInt8](repeating: 0, count: we * he)
        src.withUnsafeBufferPointer { s in
            out.withUnsafeMutableBufferPointer { o in
                for ye in 0 ..< he {
                    let y = min(max(ye - b, 0), h - 1)
                    let row = s.baseAddress! + y * w, orow = o.baseAddress! + ye * we
                    for xe in 0 ..< b { orow[xe] = row[0] }
                    (orow + b).update(from: row, count: w)
                    for xe in (b + w) ..< we { orow[xe] = row[w - 1] }
                }
            }
        }
        return out
    }

    // ---------------------------------------------------------------- remap INTER_LINEAR, float32
    /// cv2.remap(src, mapX, mapY, INTER_LINEAR, border) for float32 with `cn` channels (remapLinearInvoker_32FC*):
    /// ix = floor(sx), a = sx - ix, v0 = fma(a, p01 - p00, p00), v1 = fma(a, p11 - p10, p10), out = fma(b, v1 - v0, v0);
    /// out-of-range taps through borderInterpolate. `mapX` / `mapY` have the destination size.
    public static func remapLinear(_ src: UnsafePointer<Float>, width sw: Int, height sh: Int, channels cn: Int,
                                   mapX: UnsafePointer<Float>, mapY: UnsafePointer<Float>, dst: UnsafeMutablePointer<Float>,
                                   width dw: Int, rows: Range<Int>, border: Border) {
        let bx: Border = sw <= 1 ? .replicate : border, by: Border = sh <= 1 ? .replicate : border
        for y in rows {
            for x in 0 ..< dw {
                let sx = mapX[y * dw + x], sy = mapY[y * dw + x]
                let fx = sx.rounded(.down), fy = sy.rounded(.down)
                let ix = Int(fx), iy = Int(fy)
                let a = sx - fx, b = sy - fy
                let o = dst + (y * dw + x) * cn
                if ix >= 0 && ix < sw - 1 && iy >= 0 && iy < sh - 1 {
                    let p = src + (iy * sw + ix) * cn
                    for c in 0 ..< cn {
                        let p00 = p[c], p01 = p[cn + c], p10 = p[sw * cn + c], p11 = p[sw * cn + cn + c]
                        let v0 = p00.addingProduct(a, p01 - p00), v1 = p10.addingProduct(a, p11 - p10)
                        o[c] = v0.addingProduct(b, v1 - v0)
                    }
                } else {
                    let x0 = borderIndex(ix, sw, bx), x1 = borderIndex(ix + 1, sw, bx)
                    let y0 = borderIndex(iy, sh, by), y1 = borderIndex(iy + 1, sh, by)
                    for c in 0 ..< cn {
                        let p00 = src[(y0 * sw + x0) * cn + c], p01 = src[(y0 * sw + x1) * cn + c]
                        let p10 = src[(y1 * sw + x0) * cn + c], p11 = src[(y1 * sw + x1) * cn + c]
                        let v0 = p00.addingProduct(a, p01 - p00), v1 = p10.addingProduct(a, p11 - p10)
                        o[c] = v0.addingProduct(b, v1 - v0)
                    }
                }
            }
        }
    }

    /// Runs `body(range)` over `0 ..< n` split in about `chunks` contiguous ranges, concurrently.
    public static func parallelRanges(_ n: Int, chunks: Int, _ body: (Range<Int>) -> Void) {
        let k = max(1, min(chunks, n))
        if k == 1 { body(0 ..< n); return }
        let step = (n + k - 1) / k
        concurrentPerform(iterations: k) { c in
            let lo = c * step, hi = min(n, lo + step)
            if lo < hi { body(lo ..< hi) }
        }
    }

    /// `DispatchQueue.concurrentPerform` for a non-Sendable, non-escaping body (data-parallel loops over raw buffers).
    /// Contract: `body` may run concurrently with itself, so iterations must write disjoint data (or synchronise) and only read
    /// shared state that nothing mutates during the call.
    public static func concurrentPerform(iterations: Int, _ body: (Int) -> Void) {
        withoutActuallyEscaping(body) { body in
            let shared = ConcurrentBody(body)
            DispatchQueue.concurrentPerform(iterations: iterations) { shared.body($0) }
        }
    }
}

/// Carries `concurrentPerform`'s body into Dispatch's @Sendable worker closure.
private struct ConcurrentBody: @unchecked Sendable {   // sound: concurrentPerform is synchronous (body never outlives the call) and the caller contract above makes concurrent calls race-free
    let body: (Int) -> Void
    init(_ body: @escaping (Int) -> Void) { self.body = body }
}
