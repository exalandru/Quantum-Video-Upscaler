import Foundation
import MLX
import SeedVR2MLX

/// Pure functions of the Hone stage (port of the former worker's hone_math module): DNI weight, estimators, slider mapping, geometry,
/// post filters. Post filters run on float32 MLX arrays `[H, W, 3]` in 0..1.
public enum HoneMath {
    public static let uhd = (w: 3840, h: 2160)
    public static let aspectTolerance = 0.005

    // ---------------------------------------------------------------- DNI
    public static func dniWeight(noise: Double) -> Double { min(max((noise + 1) / 2, 0), 1) }

    // ---------------------------------------------------------------- estimators (CPU)
    /// (0.2126 r + 0.7152 g + 0.0722 b) in float32, as numpy evaluates it on a float32 frame.
    public static func toGray(_ rgb: [Float], count: Int) -> [Float] {
        var g = [Float](repeating: 0, count: count)
        let kr = Float(0.2126), kg = Float(0.7152), kb = Float(0.0722)
        rgb.withUnsafeBufferPointer { p in
            for i in 0 ..< count { g[i] = kr * p[3 * i] + kg * p[3 * i + 1] + kb * p[3 * i + 2] }
        }
        return g
    }

    /// Donoho MAD on the diagonal Haar band: median(|HH|) / 0.6745 (float64).
    public static func noiseSigma(gray g: [Float], width: Int, height: Int) -> Double {
        let h2 = height / 2, w2 = width / 2
        var hh = [Double](repeating: 0, count: h2 * w2)
        for y in 0 ..< h2 {
            for x in 0 ..< w2 {
                let a = Double(g[(2 * y) * width + 2 * x]), b = Double(g[(2 * y) * width + 2 * x + 1])
                let c = Double(g[(2 * y + 1) * width + 2 * x]), d = Double(g[(2 * y + 1) * width + 2 * x + 1])
                hh[y * w2 + x] = abs((a - b - c + d) / 2)
            }
        }
        return median(hh) / 0.6745
    }

    /// Variance of cv2.Laplacian (float64 accumulation).
    public static func sharpness(gray g: [Float], width: Int, height: Int) -> Double {
        let l = CV.laplacian(g, width: width, height: height)
        var s = 0.0
        for v in l { s += Double(v) }
        let mean = s / Double(l.count)
        var q = 0.0
        for v in l { let d = Double(v) - mean; q += d * d }
        return q / Double(l.count)
    }

    public static func median(_ v: [Double]) -> Double {
        guard !v.isEmpty else { return .nan }
        let s = v.sorted(), n = s.count
        return n % 2 == 1 ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / 2
    }

    public static func noiseSlider(sigma: Double) -> Double { min(max(sigma / 0.0125 - 1, -1), 1) }

    public static func sharpenSlider(laplacianVar v: Double) -> Double {
        let lv = log10(max(v, 1e-9))
        return min(max((-2.5 - lv) * 0.5, 0), 0.6)
    }

    public static func detailsSlider(sharpen: Double) -> Double { min(max(0.5 * sharpen, 0), 0.5) }

    public struct Values: Equatable {
        public var noise: Double, details: Double, sharpen: Double
        public init(noise: Double, details: Double, sharpen: Double) { self.noise = noise; self.details = details; self.sharpen = sharpen }
        public var json: [String: Any] { ["noise": noise, "details": details, "sharpen": sharpen] }
    }

    public static func autoValues(sigma: Double, laplacianVar: Double) -> Values {
        let s = sharpenSlider(laplacianVar: laplacianVar)
        return Values(noise: noiseSlider(sigma: sigma), details: detailsSlider(sharpen: s), sharpen: s)
    }

    /// Median of the per-frame estimates over float RGB frames (interleaved [H*W*3] 0..1).
    public static func estimate(frames: [[Float]], width: Int, height: Int) -> (auto: Values, sigma: Double, laplacianVar: Double) {
        var sig: [Double] = [], lap: [Double] = []
        for f in frames {
            let g = toGray(f, count: width * height)
            sig.append(noiseSigma(gray: g, width: width, height: height))
            lap.append(sharpness(gray: g, width: width, height: height))
        }
        let s = median(sig), l = median(lap)
        return (autoValues(sigma: s, laplacianVar: l), s, l)
    }

    public static func resolveValues(mode: String, params: [String: Any], auto: Values) throws -> Values {
        func p(_ k: String) -> Double { (params[k] as? NSNumber)?.doubleValue ?? 0 }
        let v: Values
        switch mode {
        case "auto": v = auto
        case "relative": v = Values(noise: auto.noise + p("noise"), details: auto.details + p("details"), sharpen: auto.sharpen + p("sharpen"))
        case "manual": v = Values(noise: p("noise"), details: p("details"), sharpen: p("sharpen"))
        default: throw EngineError("unknown settings mode '\(mode)'")
        }
        func c(_ x: Double) -> Double { min(max(x, -1), 1) }
        return Values(noise: c(v.noise), details: c(v.details), sharpen: c(v.sharpen))
    }

    // ---------------------------------------------------------------- geometry
    static func parseBox(_ scale: String) -> (Int, Int)? {
        let t = scale.hasPrefix("custom:") ? String(scale.dropFirst(7)) : scale
        let parts = t.lowercased().split(separator: "x", omittingEmptySubsequences: false)
        guard parts.count == 2, let a = Int(parts[0]), let b = Int(parts[1]), a > 0, b > 0,
              parts.allSatisfy({ !$0.isEmpty && $0.allSatisfy(\.isASCII) && $0.allSatisfy(\.isNumber) }) else { return nil }
        return (a, b)
    }

    /// Hone output size (hone_math.target_size).
    public static func targetSize(_ scale: String, inW: Int, inH: Int) throws -> (w: Int, h: Int) {
        if scale == "1x" { return (inW, inH) }
        if scale == "2x" || scale == "4x" { let k = scale == "2x" ? 2 : 4; return (inW * k, inH * k) }
        guard let box = scale == "fit4k" ? (uhd.w, uhd.h) : parseBox(scale) else { throw EngineError("unknown scale '\(scale)'") }
        let (bw, bh) = box
        if abs((Double(inW) / Double(inH)) / (Double(bw) / Double(bh)) - 1) <= aspectTolerance { return (bw, bh) }
        let s = min(Double(bw) / Double(inW), Double(bh) / Double(inH))
        let ow = pyRound(Double(inW) * s), oh = pyRound(Double(inH) * s)
        if abs(ow - bw) <= 4 && abs(oh - bh) <= 4 { return (bw, bh) }
        return (ow - ow % 2, oh - oh % 2)
    }

    /// round() of the reference on a float: half to even.
    public static func pyRound(_ x: Double) -> Int { Int(x.rounded(.toNearestOrEven)) }

    public static func tileRanges(_ length: Int, core: Int) -> [(Int, Int)] {
        stride(from: 0, to: length, by: core).map { ($0, min($0 + core, length)) }
    }

    // ---------------------------------------------------------------- post filters (MLX, float32 [H, W, 3])
    public static func luma(_ rgb: MLXArray) -> MLXArray {
        rgb[.ellipsis, 0] * Float(0.2126) + rgb[.ellipsis, 1] * Float(0.7152) + rgb[.ellipsis, 2] * Float(0.0722)
    }

    public static func applyDetails(_ sr: MLXArray, amount: Double, sigma: Double = 1.5) -> MLXArray {
        if abs(amount) < 1e-6 { return sr }
        let low = CV.gaussianBlur(sr, sigma: sigma)
        return low + (sr - low) * Float(1 + 0.8 * amount)
    }

    public static func applySharpen(_ rgb: MLXArray, amount: Double, sigma: Double = 1.2, strength: Double = 1.5) -> MLXArray {
        if abs(amount) < 1e-6 { return rgb }
        let y = luma(rgb)
        let delta = (y - CV.gaussianBlur(y, sigma: sigma)) * Float(amount * strength)
        return rgb + delta.expandedDimensions(axis: -1)
    }

    /// Luma grain (make_grain): numpy standard normals (bit-exact stream), blurred to `size` px, rescaled to std = amount.
    public static func makeGrain(height: Int, width: Int, amount: Double, size: Double, rng: inout NumpyRNG) -> MLXArray {
        let n = rng.standardNormalFloat32(count: height * width)
        return grainFromNormals(MLXArray(n, [height, width]), amount: amount, size: size)
    }

    static func grainFromNormals(_ n0: MLXArray, amount: Double, size: Double) -> MLXArray {
        var n = n0
        if size > 0.6 { n = CV.gaussianBlur(n, sigma: size) }
        // float32 std, two-pass like numpy (the mean first), accumulated in float32 on the GPU
        let mean = n.mean()
        let d = n - mean
        let s = sqrt((d * d).mean())
        let sv = Double(s.item(Float.self))
        return sv > 0 ? n * Float(amount / sv) : n
    }

    public static func applyGrain(_ rgb: MLXArray, amount: Double, size: Double, rng: inout NumpyRNG) -> MLXArray {
        if amount <= 0 { return rgb }
        return rgb + makeGrain(height: rgb.dim(0), width: rgb.dim(1), amount: amount, size: size, rng: &rng).expandedDimensions(axis: -1)
    }

    public static func recoverOriginal(_ enhanced: MLXArray, _ lanczos: MLXArray, amount: Double) -> MLXArray {
        if amount <= 0 { return enhanced }
        return enhanced * Float(1 - amount) + lanczos * Float(amount)
    }

    /// details -> sharpen -> recover original -> grain -> clamp. `normals`: precomputed float32 standard normals for the grain
    /// (`rng.standardNormalFloat32(count: H * W)`), so the CPU draw can overlap the GPU work; nil = no grain draw needed.
    public static func postprocess(sr: MLXArray, lanczos: MLXArray, values: Values, recover: Double, grain: Double, grainSize: Double,
                                   normals: MLXArray?) -> MLXArray {
        var x = applyDetails(sr, amount: values.details)
        x = applySharpen(x, amount: values.sharpen)
        x = recoverOriginal(x, lanczos, amount: recover)
        if grain > 0, let n = normals { x = x + grainFromNormals(n, amount: grain, size: grainSize).expandedDimensions(axis: -1) }
        return clip(x, min: 0, max: 1)
    }
}

