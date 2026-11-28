import Foundation
import MLX

/// Output colour transforms of the final stage (ports of the former worker's flat and davinci modules), float32 on MLX.
public enum ColourOut {
    // ---------------------------------------------------------------- flat
    static let yScale = Float(876.0 / 1023.0), cScale = Float(896.0 / 1023.0)
    static let kr = 0.2126, kb = 0.0722
    static let kg = 1.0 - kr - kb

    static func rgbToYccCodes(_ rgb: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        let r = rgb[.ellipsis, 0], g = rgb[.ellipsis, 1], b = rgb[.ellipsis, 2]
        let y = r * Float(kr) + g * Float(kg) + b * Float(kb)
        let cb = (b - y) / Float(2.0 * (1.0 - kb))
        let cr = (r - y) / Float(2.0 * (1.0 - kr))
        return (y * Float(876) + Float(64), cb * Float(896) + Float(512), cr * Float(896) + Float(512))
    }

    static func yccCodesToRgb(_ y: MLXArray, _ cb: MLXArray, _ cr: MLXArray) -> MLXArray {
        let yn = (y - Float(64)) / Float(876), cbn = (cb - Float(512)) / Float(896), crn = (cr - Float(512)) / Float(896)
        let r = yn + crn * Float(2.0 * (1.0 - kr))
        let b = yn + cbn * Float(2.0 * (1.0 - kb))
        let g = (yn - r * Float(kr) - b * Float(kb)) / Float(kg)
        return stacked([r, g, b], axis: -1)
    }

    /// flat.flat_rgb: Y' = 876/1023 Y + 64, C' = 896/1023 (C - 512) + 512 on 10-bit limited-range BT.709 codes.
    public static func flatRGB(_ rgb: MLXArray) -> MLXArray {
        let (y, cb, cr) = rgbToYccCodes(rgb.asType(.float32))
        return yccCodesToRgb(y * yScale + Float(64), (cb - Float(512)) * cScale + Float(512), (cr - Float(512)) * cScale + Float(512))
    }

    public static func unflatRGB(_ rgb: MLXArray) -> MLXArray {
        let (y, cb, cr) = rgbToYccCodes(rgb.asType(.float32))
        return yccCodesToRgb((y - Float(64)) / yScale, (cb - Float(512)) / cScale + Float(512), (cr - Float(512)) / cScale + Float(512))
    }

    // ---------------------------------------------------------------- DaVinci Wide Gamut / Intermediate
    public static let comment = "QVU colour: DaVinci Wide Gamut / DaVinci Intermediate (from Rec.709 Gamma 2.4)"
    static let gamma = 2.4
    static let d65 = (0.3127, 0.3290)
    static let rec709Primaries = [(0.640, 0.330), (0.300, 0.600), (0.150, 0.060)]
    static let dwgPrimaries = [(0.8000, 0.3130), (0.1682, 0.9877), (0.0790, -0.1155)]
    static let diA = 0.0075, diB = 7.0, diC = 0.07329248, diM = 10.44426855, diLinCut = 0.00262409, diLogCut = 0.02740668

    public typealias M3 = [[Double]]

    static func inv3(_ m: M3) -> M3 {
        let a = m[0][0], b = m[0][1], c = m[0][2], d = m[1][0], e = m[1][1], f = m[1][2], g = m[2][0], h = m[2][1], i = m[2][2]
        let A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g
        let det = a * A + b * B + c * C
        return [[A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
                [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
                [C / det, -(a * h - b * g) / det, (a * e - b * d) / det]]
    }

    static func mul3(_ x: M3, _ y: M3) -> M3 {
        (0 ..< 3).map { r in (0 ..< 3).map { c in (0 ..< 3).reduce(0.0) { $0 + x[r][$1] * y[$1][c] } } }
    }

    /// Linear RGB -> XYZ from xy primaries and white (Y of white = 1).
    static func rgbToXYZ(_ primaries: [(Double, Double)]) -> M3 {
        let p: M3 = (0 ..< 3).map { row in primaries.map { (x, y) in [x / y, 1.0, (1 - x - y) / y][row] } }
        let w = [d65.0 / d65.1, 1.0, (1 - d65.0 - d65.1) / d65.1]
        let pi = inv3(p)
        let s = (0 ..< 3).map { r in (0 ..< 3).reduce(0.0) { $0 + pi[r][$1] * w[$1] } }
        return (0 ..< 3).map { r in (0 ..< 3).map { c in p[r][c] * s[c] } }
    }

    public static let m709ToXYZ = rgbToXYZ(rec709Primaries)
    public static let mDWGToXYZ = rgbToXYZ(dwgPrimaries)
    public static let m709ToDWG = mul3(inv3(mDWGToXYZ), m709ToXYZ)
    public static let mDWGTo709 = inv3(m709ToDWG)

    static func applyMatrix(_ x: MLXArray, _ m: M3) -> MLXArray {
        let r = x[.ellipsis, 0], g = x[.ellipsis, 1], b = x[.ellipsis, 2]
        let out = (0 ..< 3).map { i in r * Float(m[i][0]) + g * Float(m[i][1]) + b * Float(m[i][2]) }
        return stacked(out, axis: -1)
    }

    static func signedPow(_ v: MLXArray, _ e: Double) -> MLXArray { sign(v) * pow(abs(v), Float(e)) }

    static func diEncode(_ lin: MLXArray) -> MLXArray {
        let hi = (log2(maximum(lin, Float(0)) + Float(diA)) + Float(diB)) * Float(diC)
        return which(lin .<= Float(diLinCut), lin * Float(diM), hi)
    }

    /// davinci.rec709_to_dwg_di (the reference computes in float64; float32 here, ~1e-7 relative).
    public static func rec709ToDWGDI(_ rgb: MLXArray) -> MLXArray {
        diEncode(applyMatrix(signedPow(rgb.asType(.float32), gamma), m709ToDWG))
    }

    /// davinci.dwg_di_to_rec709 in float64 on the CPU (interleaved RGB). Only the inverse direction needs float64: near black the
    /// 1/2.4 power amplifies float32 rounding of the matrix to ~3e-3. Not used by any stage (round-trip checks, tools).
    public static func dwgDIToRec709(_ code: [Double]) -> [Double] {
        var out = [Double](repeating: 0, count: code.count)
        let m = mDWGTo709
        func dec(_ c: Double) -> Double { c <= diLogCut ? c / diM : pow(2.0, c / diC - diB) - diA }
        func enc(_ l: Double) -> Double { l == 0 ? 0 : (l < 0 ? -1.0 : 1.0) * pow(abs(l), 1 / gamma) }
        for i in stride(from: 0, to: code.count, by: 3) {
            let r = dec(code[i]), g = dec(code[i + 1]), b = dec(code[i + 2])
            for k in 0 ..< 3 { out[i + k] = enc(r * m[k][0] + g * m[k][1] + b * m[k][2]) }
        }
        return out
    }

    /// The final stage's transform for the `colour` parameter ("flat" default, "log", anything else = Rec.709 untouched).
    public static func apply(_ rgb: MLXArray, colour: String) -> MLXArray {
        switch colour {
        case "flat": return flatRGB(rgb)
        case "log": return rec709ToDWGDI(rgb)
        default: return rgb
        }
    }
}
