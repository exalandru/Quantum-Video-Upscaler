import Foundation

/// "Flat for grading": the levels squeeze Topaz applied (limited-range video treated as full range, re-encoded to limited).
/// Y' = 0.8563 Y + 64, C' = 0.8759 (C - 512) + 512 on 10-bit code values. The engine applies it while encoding;
/// this type owns the inverse (the 3D LUT written next to the output) and the shared constants.
public enum FlatTransform {
    public static let yScale = 876.0 / 1023.0
    public static let cScale = 896.0 / 1023.0

    public static func forward(y: Double, cb: Double, cr: Double) -> (Double, Double, Double) {
        (yScale * y + 64, cScale * (cb - 512) + 512, cScale * (cr - 512) + 512)
    }
    public static func inverse(y: Double, cb: Double, cr: Double) -> (Double, Double, Double) {
        ((y - 64) / yScale, (cb - 512) / cScale + 512, (cr - 512) / cScale + 512)
    }

    // BT.709
    static let kr = 0.2126, kb = 0.0722, kg = 1 - 0.2126 - 0.0722

    public static func rgbToCodes(r: Double, g: Double, b: Double) -> (Double, Double, Double) {
        let y = kr * r + kg * g + kb * b
        return (64 + 876 * y, 512 + 896 * (b - y) / (2 * (1 - kb)), 512 + 896 * (r - y) / (2 * (1 - kr)))
    }
    public static func codesToRGB(y: Double, cb: Double, cr: Double) -> (Double, Double, Double) {
        let yn = (y - 64) / 876, cbn = (cb - 512) / 896, crn = (cr - 512) / 896
        let r = yn + 2 * (1 - kr) * crn
        let b = yn + 2 * (1 - kb) * cbn
        return (r, (yn - kr * r - kb * b) / kg, b)
    }

    /// RGB of a pixel as encoded in the flat file -> the original RGB (what the LUT does), clamped to 0..1.
    public static func unflatRGB(r: Double, g: Double, b: Double) -> (Double, Double, Double) {
        let c = rgbToCodes(r: r, g: g, b: b)
        let i = inverse(y: c.0, cb: c.1, cr: c.2)
        let o = codesToRGB(y: i.0, cb: i.1, cr: i.2)
        func cl(_ v: Double) -> Double { min(1, max(0, v)) }
        return (cl(o.0), cl(o.1), cl(o.2))
    }

    /// Adobe/Resolve .cube text (red varies fastest): input = full-range RGB of the decoded flat file.
    public static func cubeText(size n: Int = 33) -> String {
        var s = "# QVU: undo 'Flat for grading' (inverse of Y' = 0.8563 Y + 64, C' = 0.8759 (C - 512) + 512, BT.709)\n"
        s += "TITLE \"QVU flat to Rec.709\"\nLUT_3D_SIZE \(n)\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n"
        let d = Double(n - 1)
        for bi in 0..<n { for gi in 0..<n { for ri in 0..<n {
            let o = unflatRGB(r: Double(ri) / d, g: Double(gi) / d, b: Double(bi) / d)
            s += String(format: "%.6f %.6f %.6f\n", o.0, o.1, o.2)
        } } }
        return s
    }

    public static func writeCube(to url: URL, size: Int = 33) throws {
        try cubeText(size: size).write(to: url, atomically: true, encoding: .utf8)
    }
}
