import Foundation

/// Port of OpenCV 5.0 `cv::DISOpticalFlow` (modules/video/src/dis_flow.cpp, CPU path) with its variational refinement
/// (variational_refinement.cpp): coarse-to-fine Gaussian (INTER_AREA) pyramid, inverse search on 8x8 patches with mean
/// normalisation and forward / backward spatial propagation in 8 fixed stripes, densification by photometric-error weighted
/// averaging, red-black SOR variational refinement, bilinear upscaling between levels. Same parameters and the same float
/// arithmetic order as the NEON build of cv2 (see CVCPU for the fusion rules), deterministic.
public struct DISOpticalFlow: Sendable {
    public var finestScale = 2
    public var patchSize = 8
    public var patchStride = 4
    public var gradientDescentIterations = 16
    public var variationalRefinementIterations = 5
    public var variationalRefinementAlpha: Float = 20
    public var variationalRefinementGamma: Float = 10
    public var variationalRefinementDelta: Float = 5
    public var variationalRefinementEpsilon: Float = 0.01
    public var useMeanNormalization = true
    public var useSpatialPropagation = true
    /// -1: automatic (cv::DISOpticalFlow::setCoarsestScale).
    public var coarsestScale = -1
    let borderSize = 16

    public init() {}

    /// DISOpticalFlow::create(PRESET_MEDIUM).
    public static var medium: DISOpticalFlow {
        var d = DISOpticalFlow()
        d.patchSize = 8; d.finestScale = 1; d.patchStride = 3; d.gradientDescentIterations = 25; d.variationalRefinementIterations = 5
        return d
    }

    struct Level {
        var w = 0, h = 0
        var i0: [UInt8] = [], i1: [UInt8] = [], i1ext: [UInt8] = []
        var i0x: [Int16] = [], i0y: [Int16] = []
    }

    /// Flow from `i0` to `i1` (uint8 grey, `width` x `height`): [height * width * 2] interleaved (dx, dy), like `dis.calc(i0, i1, None)`.
    public func calc(_ i0: [UInt8], _ i1: [UInt8], width W: Int, height H: Int) -> [Float] {
        precondition(i0.count == W * H && i1.count == W * H)
        var finest = finestScale, psz = patchSize
        let a = Int(log(Double(max(W, H)) / (4.0 * Double(psz))) / log(2.0) + 0.5)
        let mn = min(W, H) / psz
        let b = mn > 0 ? Int(log(Double(mn)) / log(2.0)) : -1
        let maxPossible = min(a, b)
        var coarsest = coarsestScale != -1 ? min(coarsestScale, maxPossible) : maxPossible
        precondition(coarsest >= 0, "The input image must have either width or height >= 12")
        if coarsest < finest {
            // autoSelectPatchSizeAndScales(original width)
            func autoCoarsest(_ wd: Int) -> Int {
                max(0, Int(log2f((2.0 * Float(wd)) / (5.0 * Float(psz))).rounded(.down)))
            }
            switch finest {
            case 1: psz = 8; coarsest = autoCoarsest(W); finest = max(coarsest - 2, 0)
            case 3: psz = 12; coarsest = autoCoarsest(W); finest = max(coarsest - 4, 0)
            case 4: psz = 12; coarsest = autoCoarsest(W); finest = max(coarsest - 5, 0)
            default: psz = 8; coarsest = autoCoarsest(W); finest = max(coarsest - 2, 0)
            }
        }

        // prepareBuffers
        var levels = [Level](repeating: Level(), count: coarsest + 1)
        var fraction = 1
        for i in 0 ... coarsest {
            if i == finest {
                let rows = H / fraction, cols = W / fraction
                levels[i].w = cols; levels[i].h = rows
                levels[i].i0 = CVCPU.resizeAreaU8(i0, width: W, height: H, toWidth: cols, height: rows)
                levels[i].i1 = CVCPU.resizeAreaU8(i1, width: W, height: H, toWidth: cols, height: rows)
            } else if i > finest {
                let p = levels[i - 1]
                let rows = p.h / 2, cols = p.w / 2
                levels[i].w = cols; levels[i].h = rows
                levels[i].i0 = CVCPU.resizeAreaU8(p.i0, width: p.w, height: p.h, toWidth: cols, height: rows)
                levels[i].i1 = CVCPU.resizeAreaU8(p.i1, width: p.w, height: p.h, toWidth: cols, height: rows)
            }
            if i >= finest {
                levels[i].i1ext = CVCPU.replicateBorder(levels[i].i1, width: levels[i].w, height: levels[i].h, border: borderSize)
                let g = CVCPU.spatialGradient(levels[i].i0, width: levels[i].w, height: levels[i].h)
                levels[i].i0x = g.dx; levels[i].i0y = g.dy
            }
            fraction *= 2
        }

        var ux = [Float](repeating: 0, count: levels[coarsest].w * levels[coarsest].h)
        var uy = ux
        var vr = VariationalRefinement()
        vr.alpha = variationalRefinementAlpha; vr.delta = variationalRefinementDelta; vr.gamma = variationalRefinementGamma
        vr.epsilon = variationalRefinementEpsilon; vr.sorIterations = 5; vr.fixedPointIterations = variationalRefinementIterations

        for i in stride(from: coarsest, through: finest, by: -1) {
            let L = levels[i]
            let w = L.w, h = L.h
            let ws = 1 + (w - psz) / patchStride, hs = 1 + (h - psz) / patchStride
            let st = structureTensor(L.i0x, L.i0y, w: w, h: h, ws: ws, hs: hs, psz: psz)
            var sx = [Float](repeating: 0, count: ws * hs), sy = sx
            let numIter = useSpatialPropagation ? 2 : 1
            let nstripes = 8           // fixed with spatial propagation (reproducible); one stripe per thread otherwise
            let stripeSz = Int((Double(hs) / Double(nstripes)).rounded(.up))
            sx.withUnsafeMutableBufferPointer { sxp in
                sy.withUnsafeMutableBufferPointer { syp in
                    let sxb = sxp.baseAddress!, syb = syp.baseAddress!
                    CVCPU.concurrentPerform(iterations: nstripes) { s in     // stripes write disjoint rows of Sx / Sy
                        patchInverseSearch(stripe: s, stripeSz: stripeSz, hs: hs, ws: ws, w: w, h: h, psz: psz, numIter: numIter,
                                           Sx: sxb, Sy: syb, Ux: ux, Uy: uy, L: L, st: st)
                    }
                }
            }
            densify(Ux: &ux, Uy: &uy, Sx: sx, Sy: sy, L: L, ws: ws, hs: hs, psz: psz)
            if variationalRefinementIterations > 0 {
                vr.calcUV(L.i0, L.i1, width: w, height: h, u: &ux, v: &uy)
            }
            if i > finest {
                let n = levels[i - 1]
                ux = CVCPU.resizeLinearF32(ux, width: w, height: h, channels: 1, toWidth: n.w, height: n.h).map { $0 * 2 }
                uy = CVCPU.resizeLinearF32(uy, width: w, height: h, channels: 1, toWidth: n.w, height: n.h).map { $0 * 2 }
            }
        }
        let F = levels[finest]
        var u = [Float](repeating: 0, count: F.w * F.h * 2)
        for k in 0 ..< F.w * F.h { u[2 * k] = ux[k]; u[2 * k + 1] = uy[k] }
        let scale = Float(1 << finest)
        return CVCPU.resizeLinearF32(u, width: F.w, height: F.h, channels: 2, toWidth: W, height: H).map { $0 * scale }
    }

    struct Tensor { var xx: [Float], yy: [Float], xy: [Float], x: [Float], y: [Float] }

    /// precomputeStructureTensor: patch sums of I0x^2, I0y^2, I0x*I0y, I0x, I0y on the sparse grid (separable running sums).
    func structureTensor(_ gx: [Int16], _ gy: [Int16], w: Int, h: Int, ws: Int, hs: Int, psz: Int) -> Tensor {
        let pstr = patchStride
        var axx = [Float](repeating: 0, count: h * ws), ayy = axx, axy = axx, ax = axx, ay = axx
        for i in 0 ..< h {
            var sxx: Float = 0, syy: Float = 0, sxy: Float = 0, sx: Float = 0, sy: Float = 0
            let xr = i * w
            for j in 0 ..< psz {
                let a = Int(gx[xr + j]), b = Int(gy[xr + j])
                sxx += Float(a * a); syy += Float(b * b); sxy += Float(a * b); sx += Float(a); sy += Float(b)
            }
            axx[i * ws] = sxx; ayy[i * ws] = syy; axy[i * ws] = sxy; ax[i * ws] = sx; ay[i * ws] = sy
            var js = 1
            if psz < w {
                for j in psz ..< w {
                    let a = Int(gx[xr + j]), b = Int(gy[xr + j]), a0 = Int(gx[xr + j - psz]), b0 = Int(gy[xr + j - psz])
                    sxx += Float(a * a - a0 * a0); syy += Float(b * b - b0 * b0); sxy += Float(a * b - a0 * b0)
                    sx += Float(a - a0); sy += Float(b - b0)
                    if (j - psz + 1) % pstr == 0 {
                        axx[i * ws + js] = sxx; ayy[i * ws + js] = syy; axy[i * ws + js] = sxy; ax[i * ws + js] = sx; ay[i * ws + js] = sy
                        js += 1
                    }
                }
            }
        }
        var t = Tensor(xx: [Float](repeating: 0, count: hs * ws), yy: [], xy: [], x: [], y: [])
        t.yy = t.xx; t.xy = t.xx; t.x = t.xx; t.y = t.xx
        var sxx = [Float](repeating: 0, count: ws), syy = sxx, sxy = sxx, sx = sxx, sy = sxx
        for i in 0 ..< psz {
            for j in 0 ..< ws {
                sxx[j] += axx[i * ws + j]; syy[j] += ayy[i * ws + j]; sxy[j] += axy[i * ws + j]; sx[j] += ax[i * ws + j]; sy[j] += ay[i * ws + j]
            }
        }
        for j in 0 ..< ws { t.xx[j] = sxx[j]; t.yy[j] = syy[j]; t.xy[j] = sxy[j]; t.x[j] = sx[j]; t.y[j] = sy[j] }
        var isv = 1
        if psz < h {
            for i in psz ..< h {
                for j in 0 ..< ws {
                    sxx[j] += (axx[i * ws + j] - axx[(i - psz) * ws + j])
                    syy[j] += (ayy[i * ws + j] - ayy[(i - psz) * ws + j])
                    sxy[j] += (axy[i * ws + j] - axy[(i - psz) * ws + j])
                    sx[j] += (ax[i * ws + j] - ax[(i - psz) * ws + j])
                    sy[j] += (ay[i * ws + j] - ay[(i - psz) * ws + j])
                }
                if (i - psz + 1) % pstr == 0 {
                    for j in 0 ..< ws {
                        t.xx[isv * ws + j] = sxx[j]; t.yy[isv * ws + j] = syy[j]; t.xy[isv * ws + j] = sxy[j]
                        t.x[isv * ws + j] = sx[j]; t.y[isv * ws + j] = sy[j]
                    }
                    isv += 1
                }
            }
        }
        return t
    }

    /// PatchInverseSearch_ParBody for one stripe (spatial propagation stays inside the stripe, as in OpenCV).
    func patchInverseSearch(stripe: Int, stripeSz: Int, hs: Int, ws: Int, w: Int, h: Int, psz: Int, numIter: Int,
                            Sx: UnsafeMutablePointer<Float>, Sy: UnsafeMutablePointer<Float>, Ux: [Float], Uy: [Float], L: Level, st: Tensor) {
        let psz2 = psz / 2, bsz = borderSize, wExt = w + 2 * bsz, pstr = patchStride
        let iLo = Float(bsz - psz) + 1.0, iHi = Float(bsz + h) - 1.0
        let jLo = Float(bsz - psz) + 1.0, jHi = Float(bsz + w) - 1.0
        let numInner = Int((Float(gradientDescentIterations) / Float(numIter)).rounded(.down))
        let meanNorm = useMeanNormalization
        Ux.withUnsafeBufferPointer { uxp in Uy.withUnsafeBufferPointer { uyp in
        L.i0.withUnsafeBufferPointer { i0p in L.i1ext.withUnsafeBufferPointer { i1p in
        L.i0x.withUnsafeBufferPointer { gxp in L.i0y.withUnsafeBufferPointer { gyp in
            let I0 = i0p.baseAddress!, I1 = i1p.baseAddress!, GX = gxp.baseAddress!, GY = gyp.baseAddress!
            let UX = uxp.baseAddress!, UY = uyp.baseAddress!

            @inline(__always) func weights(_ i: Int, _ j: Int, _ ux: Float, _ uy: Float) -> (ptr: UnsafePointer<UInt8>, w: SIMD4<Float>) {
                let iI1 = min(max((Float(i) + uy) + Float(bsz), iLo), iHi)
                let jI1 = min(max((Float(j) + ux) + Float(bsz), jLo), jHi)
                let di = iI1 - iI1.rounded(.down), dj = jI1 - jI1.rounded(.down)
                let w11 = di * dj, w10 = di * (1 - dj), w01 = (1 - di) * dj, w00 = (1 - di) * (1 - dj)
                return (I1 + Int(iI1) * wExt + Int(jI1), SIMD4(w00, w01, w10, w11))
            }
            @inline(__always) func ssd(_ i: Int, _ j: Int, _ ux: Float, _ uy: Float) -> Float {
                let (p1, wt) = weights(i, j, ux, uy)
                return DISOpticalFlow.computeSSD8(I0 + i * w + j, p1, w, wExt, wt, meanNorm: meanNorm)
            }

            for iter in 0 ..< numIter {
                let dir: Int, startIs: Int, endIs: Int, startJs: Int, endJs: Int, startI: Int, startJ: Int
                if iter % 2 == 0 {
                    dir = 1; startIs = min(stripe * stripeSz, hs); endIs = min((stripe + 1) * stripeSz, hs)
                    startJs = 0; endJs = ws; startI = startIs * pstr; startJ = 0
                } else {
                    dir = -1; startIs = min((stripe + 1) * stripeSz, hs) - 1; endIs = min(stripe * stripeSz, hs) - 1
                    startJs = ws - 1; endJs = -1; startI = startIs * pstr; startJ = (ws - 1) * pstr
                }
                var i = startI
                var isv = startIs
                while dir * isv < dir * endIs {
                    var j = startJ
                    var js = startJs
                    while dir * js < dir * endJs {
                        let idx = isv * ws + js
                        if iter == 0 {
                            Sx[idx] = UX[(i + psz2) * w + j + psz2]
                            Sy[idx] = UY[(i + psz2) * w + j + psz2]
                        }
                        var minSSD: Float = 1e10
                        if useSpatialPropagation {
                            minSSD = ssd(i, j, Sx[idx], Sy[idx])
                            if dir * js > dir * startJs {
                                let c = ssd(i, j, Sx[idx - dir], Sy[idx - dir])
                                if c < minSSD { minSSD = c; Sx[idx] = Sx[idx - dir]; Sy[idx] = Sy[idx - dir] }
                            }
                            if dir * isv > dir * startIs {
                                let n = idx - dir * ws
                                let c = ssd(i, j, Sx[n], Sy[n])
                                if c < minSSD { minSSD = c; Sx[idx] = Sx[n]; Sy[idx] = Sy[n] }
                            }
                        }
                        var curUx = Sx[idx], curUy = Sy[idx]
                        let xx = st.xx[idx], yy = st.yy[idx], xy = st.xy[idx]
                        var detH = (-(xy * xy)).addingProduct(xx, yy)          // xx * yy - xy * xy, contracted
                        if abs(detH) < 0.001 { detH = 0.001 }
                        let invH11 = yy / detH, invH12 = -xy / detH, invH22 = xx / detH
                        var prevSSD: Float = 1e10
                        let xg = st.x[idx], yg = st.y[idx]
                        for _ in 0 ..< numInner {
                            let (p1, wt) = weights(i, j, curUx, curUy)
                            let r = DISOpticalFlow.processPatch8(I0 + i * w + j, p1, GX + i * w + j, GY + i * w + j, w, wExt, wt,
                                                                 meanNorm: meanNorm, xGradSum: xg, yGradSum: yg)
                            let dx = (invH12 * r.dUy).addingProduct(invH11, r.dUx)
                            let dy = (invH22 * r.dUy).addingProduct(invH12, r.dUx)
                            curUx -= dx; curUy -= dy
                            if r.ssd >= prevSSD { break }
                            prevSSD = r.ssd
                        }
                        let ex = Double(curUx - Sx[idx]), ey = Double(curUy - Sy[idx])
                        if (ex * ex + ey * ey).squareRoot() <= Double(psz) { Sx[idx] = curUx; Sy[idx] = curUy }
                        j += dir * pstr
                        js += dir
                    }
                    i += dir * pstr
                    isv += dir
                }
            }
        } } } } } }
    }

    /// 8 columns of a patch row as two float vectors (NEON v_load_expand + v_cvt_f32).
    @inline(__always) static func row8(_ p: UnsafePointer<UInt8>) -> (SIMD4<Float>, SIMD4<Float>) {
        let v = UnsafeRawPointer(p).loadUnaligned(as: SIMD8<UInt8>.self)
        return (SIMD4<Float>(SIMD4<Int32>(truncatingIfNeeded: v.lowHalf)), SIMD4<Float>(SIMD4<Int32>(truncatingIfNeeded: v.highHalf)))
    }

    @inline(__always) static func row8(_ p: UnsafePointer<Int16>) -> (SIMD4<Float>, SIMD4<Float>) {
        let v = UnsafeRawPointer(p).loadUnaligned(as: SIMD8<Int16>.self)
        return (SIMD4<Float>(SIMD4<Int32>(truncatingIfNeeded: v.lowHalf)), SIMD4<Float>(SIMD4<Int32>(truncatingIfNeeded: v.highHalf)))
    }

    /// vaddvq_f32: (a0 + a1) + (a2 + a3).
    @inline(__always) static func reduce(_ v: SIMD4<Float>) -> Float { (v[0] + v[1]) + (v[2] + v[3]) }

    /// computeSSD / computeSSDMeanNorm (patch 8, NEON path).
    @inline(__always)
    static func computeSSD8(_ i0: UnsafePointer<UInt8>, _ i1: UnsafePointer<UInt8>, _ s0: Int, _ s1: Int, _ wt: SIMD4<Float>, meanNorm: Bool) -> Float {
        let w00 = SIMD4(repeating: wt[0]), w01 = SIMD4(repeating: wt[1]), w10 = SIMD4(repeating: wt[2]), w11 = SIMD4(repeating: wt[3])
        var sq = SIMD4<Float>(repeating: 0), sm = SIMD4<Float>(repeating: 0)
        var (aL, aR) = row8(i1), (bL, bR) = row8(i1 + 1)
        var p1 = i1 + s1, p0 = i0
        for _ in 0 ..< 8 {
            let (cL, cR) = row8(p1), (dL, dR) = row8(p1 + 1)
            let (eL, eR) = row8(p0)
            let dl = (((w00 * aL + w01 * bL) + w10 * cL) + w11 * dL) - eL
            let dr = (((w00 * aR + w01 * bR) + w10 * cR) + w11 * dR) - eR
            sq = sq + (dl * dl + dr * dr)
            sm = sm + (dl + dr)
            aL = cL; aR = cR; bL = dL; bR = dR
            p0 += s0; p1 += s1
        }
        if !meanNorm { return reduce(sq) }
        let sumDiff = reduce(sm), sumSq = reduce(sq)
        return sumSq - sumDiff * sumDiff / 64
    }

    /// processPatch / processPatchMeanNorm (patch 8, NEON path).
    @inline(__always)
    static func processPatch8(_ i0: UnsafePointer<UInt8>, _ i1: UnsafePointer<UInt8>, _ gx: UnsafePointer<Int16>, _ gy: UnsafePointer<Int16>,
                              _ s0: Int, _ s1: Int, _ wt: SIMD4<Float>, meanNorm: Bool, xGradSum: Float, yGradSum: Float)
        -> (ssd: Float, dUx: Float, dUy: Float) {
        let w00 = SIMD4(repeating: wt[0]), w01 = SIMD4(repeating: wt[1]), w10 = SIMD4(repeating: wt[2]), w11 = SIMD4(repeating: wt[3])
        var sq = SIMD4<Float>(repeating: 0), sm = SIMD4<Float>(repeating: 0), sxm = sq, sym = sq
        var (aL, aR) = row8(i1), (bL, bR) = row8(i1 + 1)
        var p1 = i1 + s1, p0 = i0, px = gx, py = gy
        for _ in 0 ..< 8 {
            let (cL, cR) = row8(p1), (dL, dR) = row8(p1 + 1)
            let (eL, eR) = row8(p0)
            let dl = (((w00 * aL + w01 * bL) + w10 * cL) + w11 * dL) - eL
            let dr = (((w00 * aR + w01 * bR) + w10 * cR) + w11 * dR) - eR
            let (xL, xR) = row8(px), (yL, yR) = row8(py)
            sxm = sxm + (dl * xL + dr * xR)
            sym = sym + (dl * yL + dr * yR)
            sq = sq + (dl * dl + dr * dr)
            sm = sm + (dl + dr)
            aL = cL; aR = cR; bL = dL; bR = dR
            p0 += s0; p1 += s1; px += s0; py += s0
        }
        if !meanNorm { return (reduce(sq), reduce(sxm), reduce(sym)) }
        let sumX = reduce(sxm), sumY = reduce(sym), sumDiff = reduce(sm), sumSq = reduce(sq)
        return (sumSq - sumDiff * sumDiff / 64, sumX - sumDiff * xGradSum / 64, sumY - sumDiff * yGradSum / 64)
    }

    /// Densification_ParBody: dense flow = weighted average of the sparse vectors of every patch covering the pixel,
    /// weight 1 / max(1, |I1(x + u) - I0(x)|).
    func densify(Ux: inout [Float], Uy: inout [Float], Sx: [Float], Sy: [Float], L: Level, ws: Int, hs: Int, psz: Int) {
        let w = L.w, h = L.h, pstr = patchStride
        let eps: Float = 0.001
        let jMax = Float(w) - 1.0 - eps, iMax = Float(h) - 1.0 - eps
        Ux.withUnsafeMutableBufferPointer { uxp in Uy.withUnsafeMutableBufferPointer { uyp in
        Sx.withUnsafeBufferPointer { sxp in Sy.withUnsafeBufferPointer { syp in
        L.i0.withUnsafeBufferPointer { i0p in L.i1.withUnsafeBufferPointer { i1p in
            let UX = uxp.baseAddress!, UY = uyp.baseAddress!, SX = sxp.baseAddress!, SY = syp.baseAddress!
            let I0 = i0p.baseAddress!, I1 = i1p.baseAddress!
            CVCPU.parallelRanges(h, chunks: 16) { rows in
                var startIs = 0, endIs = -1
                func updI(_ i: Int) {
                    if i % pstr == 0 && i + psz <= h { endIs += 1 }
                    if i - psz >= 0 && (i - psz) % pstr == 0 && startIs < endIs { startIs += 1 }
                }
                for i in 0 ..< rows.lowerBound { updI(i) }
                for i in rows {
                    updI(i)
                    var startJs = 0, endJs = -1
                    for j in 0 ..< w {
                        if j % pstr == 0 && j + psz <= w { endJs += 1 }
                        if j - psz >= 0 && (j - psz) % pstr == 0 && startJs < endJs { startJs += 1 }
                        var sumCoef: Float = 0, sumUx: Float = 0, sumUy: Float = 0
                        let i0v = Float(I0[i * w + j])
                        if startIs <= endIs {
                            for isv in startIs ... endIs {
                                if startJs > endJs { break }
                                for js in startJs ... endJs {
                                    let sx = SX[isv * ws + js], sy = SY[isv * ws + js]
                                    let jm = min(max(Float(j) + sx, 0), jMax)
                                    let im = min(max(Float(i) + sy, 0), iMax)
                                    let jl = Int(jm), ju = jl + 1, il = Int(im), iu = il + 1
                                    let fjl = Float(jl), fju = Float(ju), fil = Float(il), fiu = Float(iu)
                                    // ((T1 + T2) + T3) + T4 - I0 with Tk = (a * b) * I1, contracted left to right
                                    var diff = ((fju - jm) * (im - fil) * Float(I1[iu * w + jl]))
                                        .addingProduct((jm - fjl) * (im - fil), Float(I1[iu * w + ju]))
                                    diff = diff.addingProduct((jm - fjl) * (fiu - im), Float(I1[il * w + ju]))
                                    diff = diff.addingProduct((fju - jm) * (fiu - im), Float(I1[il * w + jl]))
                                    diff = diff - i0v
                                    let coef = 1 / max(1.0, abs(diff))
                                    sumUx = sumUx.addingProduct(coef, sx)
                                    sumUy = sumUy.addingProduct(coef, sy)
                                    sumCoef += coef
                                }
                            }
                        }
                        UX[i * w + j] = sumUx / sumCoef
                        UY[i * w + j] = sumUy / sumCoef
                    }
                }
            }
        } } } } } }
    }
}

/// Port of cv::VariationalRefinement (calcUV): red-black buffers with repeated borders, data term (colour + gradient
/// constancy), smoothness term, `fixedPointIterations` x (`sorIterations` red-black SOR sweeps).
struct VariationalRefinement {
    var fixedPointIterations = 5, sorIterations = 5
    var omega: Float = 1.6, alpha: Float = 20, delta: Float = 5, gamma: Float = 10, zeta: Float = 0.1, epsilon: Float = 0.001

    /// Red ((i + j) even) and black elements of a w x h float image, each (h + 2) x (ceil(w / 2) + 2) with repeated borders.
    struct RB {
        var red: [Float], black: [Float]
        let bw: Int, rows: Int
        let redEven: Int, redOdd: Int, blackEven: Int, blackOdd: Int
        init(w: Int, h: Int) {
            bw = Int((Double(w) / 2).rounded(.up)) + 2; rows = h + 2
            red = [Float](repeating: 0, count: bw * rows); black = red
            if w % 2 == 0 { redEven = bw - 2; redOdd = bw - 2; blackEven = bw - 2; blackOdd = bw - 2 }
            else { redEven = bw - 2; blackOdd = bw - 2; redOdd = bw - 3; blackEven = bw - 3 }
        }
        func len(red r: Bool, row i: Int) -> Int { r ? (i % 2 == 0 ? redEven : redOdd) : (i % 2 == 0 ? blackEven : blackOdd) }
        var lens: Lens { Lens(redEven: redEven, redOdd: redOdd, blackEven: blackEven, blackOdd: blackOdd) }
    }

    struct Lens {
        let redEven: Int, redOdd: Int, blackEven: Int, blackOdd: Int
        func len(red r: Bool, row i: Int) -> Int { r ? (i % 2 == 0 ? redEven : redOdd) : (i % 2 == 0 ? blackEven : blackOdd) }
    }

    static func split(_ dst: inout RB, _ src: UnsafePointer<Float>, w: Int, h: Int) {
        let bw = dst.bw
        dst.red.withUnsafeMutableBufferPointer { rp in dst.black.withUnsafeMutableBufferPointer { bp in
            let R = rp.baseAddress!, B = bp.baseAddress!
            for i in 0 ..< h {
                let s = src + i * w, r = R + (i + 1) * bw, b = B + (i + 1) * bw
                r[0] = s[0]; b[0] = s[0]
                var bj = 1, j = 0
                if i % 2 == 0 {
                    while j < w - 1 { r[bj] = s[j]; b[bj] = s[j + 1]; bj += 1; j += 2 }
                } else {
                    while j < w - 1 { b[bj] = s[j]; r[bj] = s[j + 1]; bj += 1; j += 2 }
                }
                if j < w { r[bj] = s[j]; b[bj] = s[j] } else { j -= 1 }
                r[bw - 1] = s[j]; b[bw - 1] = s[j]
            }
            let last = dst.rows - 1
            (R + last * bw).update(from: B + (last - 1) * bw, count: bw)
            (B + last * bw).update(from: R + (last - 1) * bw, count: bw)
            R.update(from: B + bw, count: bw)
            B.update(from: R + bw, count: bw)
        } }
    }

    static func merge(_ dst: UnsafeMutablePointer<Float>, _ src: RB, w: Int, h: Int) {
        let bw = src.bw
        for i in 0 ..< h {
            let r = (i + 1) * bw, d = dst + i * w
            var bj = 1, j = 0
            if i % 2 == 0 {
                while j < w - 1 { d[j] = src.red[r + bj]; d[j + 1] = src.black[r + bj]; bj += 1; j += 2 }
                if j < w { d[j] = src.red[r + bj] }
            } else {
                while j < w - 1 { d[j] = src.black[r + bj]; d[j + 1] = src.red[r + bj]; bj += 1; j += 2 }
                if j < w { d[j] = src.black[r + bj] }
            }
        }
    }

    static func updateRepeatedBorders(_ d: inout RB) {
        let bw = d.bw
        let re = d.redEven, ro = d.redOdd, be = d.blackEven, bo = d.blackOdd, rows = d.rows
        d.red.withUnsafeMutableBufferPointer { rp in d.black.withUnsafeMutableBufferPointer { bp in
            let R = rp.baseAddress!, B = bp.baseAddress!
            for i in 0 ..< rows - 2 {
                let r = R + (i + 1) * bw, b = B + (i + 1) * bw
                if i % 2 == 0 {
                    b[0] = r[1]
                    if re > be { b[be + 1] = r[re] } else { r[re + 1] = b[be] }
                } else {
                    r[0] = b[1]
                    if ro < bo { r[ro + 1] = b[bo] } else { b[bo + 1] = r[ro] }
                }
            }
            let last = rows - 1
            (R + last * bw).update(from: B + (last - 1) * bw, count: bw)
            (B + last * bw).update(from: R + (last - 1) * bw, count: bw)
            R.update(from: B + bw, count: bw)
            B.update(from: R + bw, count: bw)
        } }
    }

    /// Refines the flow (u, v) from I0 to I1 in place.
    func calcUV(_ I0: [UInt8], _ I1: [UInt8], width w: Int, height h: Int, u: inout [Float], v: inout [Float]) {
        let n = w * h
        // prepareBuffers: warp I1 (float) by the flow, average / temporal difference, first and second derivatives
        let i1f = I1.map { Float($0) }
        var mapX = [Float](repeating: 0, count: n), mapY = mapX
        for i in 0 ..< h { for j in 0 ..< w { mapX[i * w + j] = Float(j) + u[i * w + j]; mapY[i * w + j] = Float(i) + v[i * w + j] } }
        var warped = [Float](repeating: 0, count: n)
        i1f.withUnsafeBufferPointer { s in mapX.withUnsafeBufferPointer { mx in mapY.withUnsafeBufferPointer { my in
            warped.withUnsafeMutableBufferPointer { d in
                CVCPU.remapLinear(s.baseAddress!, width: w, height: h, channels: 1, mapX: mx.baseAddress!, mapY: my.baseAddress!,
                                  dst: d.baseAddress!, width: w, rows: 0 ..< h, border: .replicate)
            }
        } } }
        var avg = [Float](repeating: 0, count: n), iz = avg
        for k in 0 ..< n { let a = Float(I0[k]); avg[k] = a * 0.5 + warped[k] * 0.5; iz[k] = warped[k] - a }
        var ix = avg, iy = avg, ixz = avg, iyz = avg, ixx = avg, ixy = avg, iyy = avg
        avg.withUnsafeBufferPointer { a in iz.withUnsafeBufferPointer { z in
            ix.withUnsafeMutableBufferPointer { CVCPU.sobelX1(a.baseAddress!, $0.baseAddress!, width: w, height: h) }
            iy.withUnsafeMutableBufferPointer { CVCPU.sobelY1(a.baseAddress!, $0.baseAddress!, width: w, height: h) }
            ixz.withUnsafeMutableBufferPointer { CVCPU.sobelX1(z.baseAddress!, $0.baseAddress!, width: w, height: h) }
            iyz.withUnsafeMutableBufferPointer { CVCPU.sobelY1(z.baseAddress!, $0.baseAddress!, width: w, height: h) }
        } }
        ix.withUnsafeBufferPointer { a in
            ixx.withUnsafeMutableBufferPointer { CVCPU.sobelX1(a.baseAddress!, $0.baseAddress!, width: w, height: h) }
            ixy.withUnsafeMutableBufferPointer { CVCPU.sobelY1(a.baseAddress!, $0.baseAddress!, width: w, height: h) }
        }
        iy.withUnsafeBufferPointer { a in iyy.withUnsafeMutableBufferPointer { CVCPU.sobelY1(a.baseAddress!, $0.baseAddress!, width: w, height: h) } }

        func rb(_ x: [Float]) -> RB { var r = RB(w: w, h: h); x.withUnsafeBufferPointer { VariationalRefinement.split(&r, $0.baseAddress!, w: w, h: h) }; return r }
        let Ix = rb(ix), Iy = rb(iy), Iz = rb(iz), Ixx = rb(ixx), Ixy = rb(ixy), Iyy = rb(iyy), Ixz = rb(ixz), Iyz = rb(iyz)
        var A11 = RB(w: w, h: h), A12 = A11, A22 = A11, b1 = A11, b2 = A11, weights = A11, dWu = A11, dWv = A11
        let Wu = rb(u), Wv = rb(v)
        var tWu = Wu, tWv = Wv

        let zeta2 = zeta * zeta, eps2 = epsilon * epsilon, gamma2 = gamma / 2, delta2 = delta / 2, alpha2 = alpha / 2
        let bw = A11.bw, lens = A11.lens
        let rowChunks = 16

        for _ in 0 ..< fixedPointIterations {
            // ComputeDataTerm (red, black)
            for red in [true, false] {
                withPtrs(red, Ix, Iy, Iz, Ixx, Ixy, Iyy, Ixz, Iyz) { pIx, pIy, pIz, pIxx, pIxy, pIyy, pIxz, pIyz in
                withMut(red, &A11, &A12, &A22, &b1, &b2) { pa11, pa12, pa22, pb1, pb2 in
                withPtrs2(red, dWu, dWv) { pdU, pdV in
                    CVCPU.parallelRanges(h, chunks: rowChunks) { rows in
                        for i in rows {
                            let o = (i + 1) * bw + 1
                            let len = lens.len(red: red, row: i)
                            let simdEnd = len >= 4 ? (len / 4) * 4 : 0
                            for j in 0 ..< len {
                                let k = o + j
                                let Ix = pIx[k], Iy = pIy[k], Iz = pIz[k], dU = pdU[k], dV = pdV[k]
                                let Ixx = pIxx[k], Ixy = pIxy[k], Iyy = pIyy[k], Ixz = pIxz[k], Iyz = pIyz[k]
                                if j < simdEnd {
                                    var dn = (Ix * Ix + Iy * Iy) + zeta2
                                    let ik = (Iz + Ix * dU) + Iy * dV
                                    var wgt = (delta2 / ((ik * ik) / dn + eps2).squareRoot()) / dn
                                    var a11 = wgt * (Ix * Ix) + zeta2, a12 = wgt * (Ix * Iy), a22 = wgt * (Iy * Iy) + zeta2
                                    var bb1 = 0 - wgt * (Iz * Ix), bb2 = 0 - wgt * (Iz * Iy)
                                    dn = (Ixx * Ixx + Ixy * Ixy) + zeta2
                                    let dn2 = (Iyy * Iyy + Ixy * Ixy) + zeta2
                                    let ikx = (Ixz + Ixx * dU) + Ixy * dV, iky = (Iyz + Ixy * dU) + Iyy * dV
                                    wgt = gamma2 / (((ikx * ikx) / dn + (iky * iky) / dn2) + eps2).squareRoot()
                                    a11 = a11 + wgt * ((Ixx * Ixx) / dn + (Ixy * Ixy) / dn2)
                                    a12 = a12 + wgt * ((Ixx * Ixy) / dn + (Ixy * Iyy) / dn2)
                                    a22 = a22 + wgt * ((Ixy * Ixy) / dn + (Iyy * Iyy) / dn2)
                                    bb1 = bb1 - wgt * ((Ixx * Ixz) / dn + (Ixy * Iyz) / dn2)
                                    bb2 = bb2 - wgt * ((Ixy * Ixz) / dn + (Iyy * Iyz) / dn2)
                                    pa11[k] = a11; pa12[k] = a12; pa22[k] = a22; pb1[k] = bb1; pb2[k] = bb2
                                } else {
                                    var dn = (Iy * Iy).addingProduct(Ix, Ix) + zeta2
                                    let ik = Iz.addingProduct(Ix, dU).addingProduct(Iy, dV)
                                    var wgt = (delta2 / (ik * ik / dn + eps2).squareRoot()) / dn
                                    var a11 = zeta2.addingProduct(wgt, Ix * Ix), a12 = wgt * (Ix * Iy), a22 = zeta2.addingProduct(wgt, Iy * Iy)
                                    var bb1 = -wgt * (Iz * Ix), bb2 = -wgt * (Iz * Iy)
                                    dn = (Ixy * Ixy).addingProduct(Ixx, Ixx) + zeta2
                                    let dn2 = (Ixy * Ixy).addingProduct(Iyy, Iyy) + zeta2
                                    let ikx = Ixz.addingProduct(Ixx, dU).addingProduct(Ixy, dV)
                                    let iky = Iyz.addingProduct(Ixy, dU).addingProduct(Iyy, dV)
                                    wgt = gamma2 / (ikx * ikx / dn + iky * iky / dn2 + eps2).squareRoot()
                                    a11 = a11.addingProduct(wgt, Ixx * Ixx / dn + Ixy * Ixy / dn2)
                                    a12 = a12.addingProduct(wgt, Ixx * Ixy / dn + Ixy * Iyy / dn2)
                                    a22 = a22.addingProduct(wgt, Ixy * Ixy / dn + Iyy * Iyy / dn2)
                                    bb1 = bb1.addingProduct(-wgt, Ixx * Ixz / dn + Ixy * Iyz / dn2)
                                    bb2 = bb2.addingProduct(-wgt, Ixy * Ixz / dn + Iyy * Iyz / dn2)
                                    pa11[k] = a11; pa12[k] = a12; pa22[k] = a22; pb1[k] = bb1; pb2[k] = bb2
                                }
                            }
                        }
                    }
                } } }
            }
            // ComputeSmoothnessTermHorPass (red, black): weights and the horizontal terms
            for red in [true, false] {
                let nOffEven = red ? 1 : 2, nOffOdd = red ? 2 : 1
                withMutWeights(red, &weights, &A11, &A22, &b1, &b2) { W, Au, Av, Bu, Bv, An_u, An_v, Bn_u, Bn_v in
                withPtrs4(red, tWu, tWv, Wu, Wv) { cWu, cWv, cWun, cWvn, pWu, pWv, pWun, pWvn in
                    CVCPU.parallelRanges(h, chunks: rowChunks) { rows in
                        for i in rows {
                            let o = (i + 1) * bw + 1
                            let on = (i + 1) * bw + (i % 2 == 0 ? nOffEven : nOffOdd)
                            let onr = (i + 2) * bw + 1
                            let len = lens.len(red: red, row: i)
                            let evenNeOdd = red ? (lens.redEven != lens.redOdd) : (lens.blackEven != lens.blackOdd)
                            let touches: Bool = i % 2 == 0 ? (evenNeOdd ? red : !red) : (evenNeOdd ? !red : red)
                            func horElement(_ j: Int, fused: Bool, update: Bool = true) {
                                let cu = cWu[o + j], cv = cWv[o + j]
                                let ux = cWun[on + j] - cu, vx = cWvn[on + j] - cv
                                let uy = cWun[onr + j] - cu, vy = cWvn[onr + j] - cv
                                let s: Float
                                if fused {
                                    s = (vx * vx).addingProduct(ux, ux).addingProduct(uy, uy).addingProduct(vy, vy) + eps2
                                } else {
                                    s = (((ux * ux + vx * vx) + uy * uy) + vy * vy) + eps2
                                }
                                let wgt = alpha2 / s.squareRoot()
                                W[o + j] = wgt
                                guard update else { return }
                                let gux = wgt * (pWun[on + j] - pWu[o + j]), gvx = wgt * (pWvn[on + j] - pWv[o + j])
                                Bu[o + j] += gux; Au[o + j] += wgt; Bv[o + j] += gvx; Av[o + j] += wgt
                                Bn_u[on + j] -= gux; An_u[on + j] += wgt; Bn_v[on + j] -= gvx; An_v[on + j] += wgt
                            }
                            // NEON part for j < len - 4 (4 at a time, plain), scalar (contracted) up to len - 1, then the last
                            // element without the update to its right neighbour when that is outside the image
                            var j = 0
                            while j < len - 4 {
                                for t in j ..< j + 4 { horElement(t, fused: false) }
                                j += 4
                            }
                            while j < len - 1 { horElement(j, fused: true); j += 1 }
                            horElement(len - 1, fused: true, update: !touches)
                        }
                    }
                } }
            }
            // ComputeSmoothnessTermVertPass (red, black), all rows but the last
            for red in [true, false] {
                withMutWeights(red, &weights, &A11, &A22, &b1, &b2) { W, Au, Av, Bu, Bv, An_u, An_v, Bn_u, Bn_v in
                withPtrs4(red, Wu, Wv, Wu, Wv) { pWu, pWv, pWun, pWvn, _, _, _, _ in
                    CVCPU.parallelRanges(h - 1, chunks: rowChunks) { rows in
                        for i in rows {
                            let o = (i + 1) * bw + 1, onr = (i + 2) * bw + 1
                            let len = lens.len(red: red, row: i)
                            for j in 0 ..< len {
                                let wgt = W[o + j]
                                let uy = wgt * (pWun[onr + j] - pWu[o + j]), vy = wgt * (pWvn[onr + j] - pWv[o + j])
                                Bu[o + j] += uy; Au[o + j] += wgt; Bv[o + j] += vy; Av[o + j] += wgt
                                Bn_u[onr + j] -= uy; An_u[onr + j] += wgt; Bn_v[onr + j] -= vy; An_v[onr + j] += wgt
                            }
                        }
                    }
                } }
            }
            // red-black SOR
            for _ in 0 ..< sorIterations {
                for red in [true, false] {
                    let nOffEven = red ? 1 : 2, nOffOdd = red ? 2 : 1
                    sor(red: red, nOffEven: nOffEven, nOffOdd: nOffOdd, h: h, bw: bw, lens: lens, A11: A11, A12: A12, A22: A22, b1: b1, b2: b2,
                        weights: weights, dWu: &dWu, dWv: &dWv, chunks: rowChunks)
                }
            }
            for k in 0 ..< tWu.red.count {
                tWu.red[k] = Wu.red[k] + dWu.red[k]; tWu.black[k] = Wu.black[k] + dWu.black[k]
                tWv.red[k] = Wv.red[k] + dWv.red[k]; tWv.black[k] = Wv.black[k] + dWv.black[k]
            }
            VariationalRefinement.updateRepeatedBorders(&tWu)
            VariationalRefinement.updateRepeatedBorders(&tWv)
        }
        u.withUnsafeMutableBufferPointer { VariationalRefinement.merge($0.baseAddress!, tWu, w: w, h: h) }
        v.withUnsafeMutableBufferPointer { VariationalRefinement.merge($0.baseAddress!, tWv, w: w, h: h) }
    }

    func sor(red: Bool, nOffEven: Int, nOffOdd: Int, h: Int, bw: Int, lens: Lens, A11: RB, A12: RB, A22: RB, b1: RB, b2: RB, weights: RB,
             dWu: inout RB, dWv: inout RB, chunks: Int) {
        let omega = self.omega
        func cur(_ r: RB) -> [Float] { red ? r.red : r.black }
        func nxt(_ r: RB) -> [Float] { red ? r.black : r.red }
        cur(A11).withUnsafeBufferPointer { a11p in cur(A12).withUnsafeBufferPointer { a12p in cur(A22).withUnsafeBufferPointer { a22p in
        cur(b1).withUnsafeBufferPointer { b1p in cur(b2).withUnsafeBufferPointer { b2p in
        cur(weights).withUnsafeBufferPointer { wp in nxt(weights).withUnsafeBufferPointer { wnp in
        withRB(&dWu, red: red) { du, dun in withRB(&dWv, red: red) { dv, dvn in
            let pa11 = a11p.baseAddress!, pa12 = a12p.baseAddress!, pa22 = a22p.baseAddress!, pb1 = b1p.baseAddress!, pb2 = b2p.baseAddress!
            let pW = wp.baseAddress!, pWn = wnp.baseAddress!
            CVCPU.parallelRanges(h, chunks: chunks) { rows in
                for i in rows {
                    let o = (i + 1) * bw + 1
                    let on = (i + 1) * bw + (i % 2 == 0 ? nOffEven : nOffOdd)
                    let onr = (i + 2) * bw + 1, opr = i * bw + 1
                    let len = lens.len(red: red, row: i)
                    let simdEnd = len >= 4 ? (len / 4) * 4 : 0
                    for j in 0 ..< len {
                        let k = o + j
                        if j < simdEnd {
                            let sU = ((pWn[on + j - 1] * dun[on + j - 1] + pW[k] * dun[on + j]) + pWn[opr + j] * dun[opr + j]) + pW[k] * dun[onr + j]
                            let sV = ((pWn[on + j - 1] * dvn[on + j - 1] + pW[k] * dvn[on + j]) + pWn[opr + j] * dvn[opr + j]) + pW[k] * dvn[onr + j]
                            let nu = du[k] + omega * ((((sU + pb1[k]) - dv[k] * pa12[k]) / pa11[k]) - du[k])
                            du[k] = nu
                            dv[k] = dv[k] + omega * ((((sV + pb2[k]) - nu * pa12[k]) / pa22[k]) - dv[k])
                        } else {
                            let sU = (pW[k] * dun[on + j]).addingProduct(pWn[on + j - 1], dun[on + j - 1])
                                .addingProduct(pWn[opr + j], dun[opr + j]).addingProduct(pW[k], dun[onr + j])
                            let sV = (pW[k] * dvn[on + j]).addingProduct(pWn[on + j - 1], dvn[on + j - 1])
                                .addingProduct(pWn[opr + j], dvn[opr + j]).addingProduct(pW[k], dvn[onr + j])
                            let nu = du[k].addingProduct(omega, (sU + pb1[k]).addingProduct(-dv[k], pa12[k]) / pa11[k] - du[k])
                            du[k] = nu
                            dv[k] = dv[k].addingProduct(omega, (sV + pb2[k]).addingProduct(-nu, pa12[k]) / pa22[k] - dv[k])
                        }
                    }
                }
            }
        } }
        } } } } } } }
    }
}

// ---------------------------------------------------------------- pointer plumbing for the red-black buffers
private func withRB<R>(_ b: inout VariationalRefinement.RB, red: Bool, _ body: (UnsafeMutablePointer<Float>, UnsafeMutablePointer<Float>) -> R) -> R {
    b.red.withUnsafeMutableBufferPointer { r in b.black.withUnsafeMutableBufferPointer { k in
        red ? body(r.baseAddress!, k.baseAddress!) : body(k.baseAddress!, r.baseAddress!)
    } }
}

private func withPtrs(_ red: Bool, _ a: VariationalRefinement.RB, _ b: VariationalRefinement.RB, _ c: VariationalRefinement.RB,
                      _ d: VariationalRefinement.RB, _ e: VariationalRefinement.RB, _ f: VariationalRefinement.RB,
                      _ g: VariationalRefinement.RB, _ h: VariationalRefinement.RB,
                      _ body: (UnsafePointer<Float>, UnsafePointer<Float>, UnsafePointer<Float>, UnsafePointer<Float>,
                               UnsafePointer<Float>, UnsafePointer<Float>, UnsafePointer<Float>, UnsafePointer<Float>) -> Void) {
    func p(_ x: VariationalRefinement.RB) -> [Float] { red ? x.red : x.black }
    p(a).withUnsafeBufferPointer { a in p(b).withUnsafeBufferPointer { b in p(c).withUnsafeBufferPointer { c in p(d).withUnsafeBufferPointer { d in
    p(e).withUnsafeBufferPointer { e in p(f).withUnsafeBufferPointer { f in p(g).withUnsafeBufferPointer { g in p(h).withUnsafeBufferPointer { h in
        body(a.baseAddress!, b.baseAddress!, c.baseAddress!, d.baseAddress!, e.baseAddress!, f.baseAddress!, g.baseAddress!, h.baseAddress!)
    } } } } } } } }
}

private func withPtrs2(_ red: Bool, _ a: VariationalRefinement.RB, _ b: VariationalRefinement.RB,
                       _ body: (UnsafePointer<Float>, UnsafePointer<Float>) -> Void) {
    func p(_ x: VariationalRefinement.RB) -> [Float] { red ? x.red : x.black }
    p(a).withUnsafeBufferPointer { a in p(b).withUnsafeBufferPointer { b in body(a.baseAddress!, b.baseAddress!) } }
}

/// (cur, cur, next, next) of the flows: tempW_u / tempW_v (current iterate) and W_u / W_v (input flow).
private func withPtrs4(_ red: Bool, _ a: VariationalRefinement.RB, _ b: VariationalRefinement.RB, _ c: VariationalRefinement.RB,
                       _ d: VariationalRefinement.RB,
                       _ body: (UnsafePointer<Float>, UnsafePointer<Float>, UnsafePointer<Float>, UnsafePointer<Float>,
                                UnsafePointer<Float>, UnsafePointer<Float>, UnsafePointer<Float>, UnsafePointer<Float>) -> Void) {
    func cur(_ x: VariationalRefinement.RB) -> [Float] { red ? x.red : x.black }
    func nxt(_ x: VariationalRefinement.RB) -> [Float] { red ? x.black : x.red }
    cur(a).withUnsafeBufferPointer { ac in cur(b).withUnsafeBufferPointer { bc in nxt(a).withUnsafeBufferPointer { an in nxt(b).withUnsafeBufferPointer { bn in
    cur(c).withUnsafeBufferPointer { cc in cur(d).withUnsafeBufferPointer { dc in nxt(c).withUnsafeBufferPointer { cn in nxt(d).withUnsafeBufferPointer { dn in
        body(ac.baseAddress!, bc.baseAddress!, an.baseAddress!, bn.baseAddress!, cc.baseAddress!, dc.baseAddress!, cn.baseAddress!, dn.baseAddress!)
    } } } } } } } }
}

private func withMut(_ red: Bool, _ a: inout VariationalRefinement.RB, _ b: inout VariationalRefinement.RB, _ c: inout VariationalRefinement.RB,
                     _ d: inout VariationalRefinement.RB, _ e: inout VariationalRefinement.RB,
                     _ body: (UnsafeMutablePointer<Float>, UnsafeMutablePointer<Float>, UnsafeMutablePointer<Float>,
                              UnsafeMutablePointer<Float>, UnsafeMutablePointer<Float>) -> Void) {
    withRB(&a, red: red) { a, _ in withRB(&b, red: red) { b, _ in withRB(&c, red: red) { c, _ in withRB(&d, red: red) { d, _ in
    withRB(&e, red: red) { e, _ in body(a, b, c, d, e) } } } } }
}

/// (weights cur, A11 cur, A22 cur, b1 cur, b2 cur, A11 next, A22 next, b1 next, b2 next).
private func withMutWeights(_ red: Bool, _ w: inout VariationalRefinement.RB, _ a11: inout VariationalRefinement.RB,
                            _ a22: inout VariationalRefinement.RB, _ b1: inout VariationalRefinement.RB, _ b2: inout VariationalRefinement.RB,
                            _ body: (UnsafeMutablePointer<Float>, UnsafeMutablePointer<Float>, UnsafeMutablePointer<Float>,
                                     UnsafeMutablePointer<Float>, UnsafeMutablePointer<Float>, UnsafeMutablePointer<Float>,
                                     UnsafeMutablePointer<Float>, UnsafeMutablePointer<Float>, UnsafeMutablePointer<Float>) -> Void) {
    withRB(&w, red: red) { wc, _ in withRB(&a11, red: red) { au, aun in withRB(&a22, red: red) { av, avn in
    withRB(&b1, red: red) { bu, bun in withRB(&b2, red: red) { bv, bvn in
        body(wc, au, av, bu, bv, aun, avn, bun, bvn)
    } } } } }
}
