import Foundation
import MLX

/// Port of numz's colour correction (`src/utils/color_fix.py`): wavelet reconstruction and the LAB transfer
/// (wavelet base + CIELAB histogram matching, luminance weight 0.8). All maths in float32, channels-last `[T, H, W, 3]`
/// in [-1, 1]. Frame-wise parts run in chunks of frames to bound temporaries; the histogram match is global per call
/// (as numz: one call per output batch).
public enum ColourCorrection {
    public enum Method: String, Sendable { case lab, wavelet, none }

    /// Frames processed at once in the per-frame stages.
    public static let chunkFrames = 4

    // MARK: wavelet

    /// numz `wavelet_blur`: 3x3 binomial kernel with dilation `radius`, replicate padding; radius capped at min(H, W) / 8.
    static func waveletBlur(_ x: MLXArray, radius: Int) -> MLXArray {
        let H = x.dim(1), W = x.dim(2)
        let r = min(radius, max(1, min(H, W) / 8))
        let p = padded(x, widths: [IntOrPair(0), IntOrPair((r, r)), IntOrPair((r, r)), IntOrPair(0)], mode: .edge)
        var acc: MLXArray? = nil
        for dy in -1 ... 1 {
            for dx in -1 ... 1 {
                let w: Float = (dy == 0 ? 0.5 : 0.25) * (dx == 0 ? 0.5 : 0.25)       // 1/16, 1/8, 1/4
                let y0 = r + dy * r, x0 = r + dx * r
                let t = p[0..., y0 ..< (y0 + H), x0 ..< (x0 + W), 0...] * w
                acc = acc.map { $0 + t } ?? t
            }
        }
        return acc!
    }

    /// numz `wavelet_decomposition` (5 levels): (high frequency, low frequency).
    static func waveletDecomposition(_ image: MLXArray, levels: Int = 5) -> (high: MLXArray, low: MLXArray) {
        var high = MLXArray.zeros(image.shape, dtype: image.dtype)
        var img = image
        var low = image
        for i in 0 ..< levels {
            low = waveletBlur(img, radius: 1 << i)
            high = high + (img - low)
            img = low
        }
        return (high, low)
    }

    /// numz `wavelet_reconstruction(content, style)`: content details + style colours, clamped to [-1, 1].
    public static func wavelet(content: MLXArray, style: MLXArray) -> MLXArray {
        precondition(content.shape == style.shape, "colour correction: content \(content.shape) vs style \(style.shape)")
        var outs: [MLXArray] = []
        var t = 0
        while t < content.dim(0) {
            let e = min(t + chunkFrames, content.dim(0))
            let c = content[t ..< e].asType(.float32), s = style[t ..< e].asType(.float32)
            let r = clip(waveletDecomposition(c).high + waveletDecomposition(s).low, min: -1, max: 1)
            eval(r)
            outs.append(r)
            t = e
        }
        return outs.count == 1 ? outs[0] : concatenated(outs, axis: 0)
    }

    // MARK: LAB

    static let epsilon: Float = 6.0 / 29.0
    static let kappa: Float = Float(Foundation.pow(29.0 / 3.0, 3.0))

    /// sRGB [0, 1] `[N, 3]` -> (L, a, b) planes, D65 (numz `_rgb_to_lab_batch`).
    static func rgbToLab(_ rgb: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        let lin = which(rgb .> 0.04045, MLX.pow((rgb + 0.055) / 1.055, 2.4), rgb / 12.92)
        let m = MLXArray([0.4124564, 0.3575761, 0.1804375, 0.2126729, 0.7151522, 0.0721750, 0.0193339, 0.1191920, 0.9503041] as [Float], [3, 3])
        let xyz = matmul(lin, m.transposed())
        let X = xyz[0..., 0] / 0.95047, Y = xyz[0..., 1], Z = xyz[0..., 2] / 1.08883
        let eps3 = epsilon * epsilon * epsilon
        func f(_ v: MLXArray) -> MLXArray { which(v .> eps3, MLX.pow(v, 1.0 / 3.0), (v * kappa + 16.0) / 116.0) }
        let fx = f(X), fy = f(Y), fz = f(Z)
        return (fy * 116.0 - 16.0, (fx - fy) * 500.0, (fy - fz) * 200.0)
    }

    /// (L, a, b) planes -> sRGB [0, 1] `[N, 3]` (numz `_lab_to_rgb_batch`).
    static func labToRgb(_ L: MLXArray, _ a: MLXArray, _ b: MLXArray) -> MLXArray {
        let fy = (L + 16.0) / 116.0
        let fx = a / 500.0 + fy
        let fz = fy - b / 200.0
        func inv(_ v: MLXArray) -> MLXArray { which(v .> epsilon, MLX.pow(v, 3.0), (v * 116.0 - 16.0) / kappa) }
        let x = inv(fx) * 0.95047, y = inv(fy), z = inv(fz) * 1.08883
        let xyz = stacked([x, y, z], axis: -1)
        let mi = MLXArray([3.2404542, -1.5371385, -0.4985314, -0.9692660, 1.8760108, 0.0415560, 0.0556434, -0.2040259, 1.0572252] as [Float], [3, 3])
        let lin = matmul(xyz, mi.transposed())
        let rgb = which(lin .> 0.0031308, MLX.pow(maximum(lin, 0.0), 1.0 / 2.4) * 1.055 - 0.055, lin * 12.92)
        return clip(rgb, min: 0, max: 1)
    }

    /// numz `_histogram_matching_channel` for equal sizes: the pixel of rank k receives the reference value of rank k.
    static func histogramMatch(_ source: MLXArray, _ reference: MLXArray) -> MLXArray {
        precondition(source.size == reference.size && source.size < Int(Int32.max), "histogram match size")
        let idx = argSort(source)
        let ref = sorted(reference)
        let out = putAlong(MLXArray.zeros(source.shape, dtype: .float32), idx, values: ref, axis: 0)
        eval(out)
        return out
    }

    /// numz `lab_color_transfer(content, style, luminance_weight)`.
    public static func lab(content: MLXArray, style: MLXArray, luminanceWeight: Float = 0.8) -> MLXArray {
        precondition(content.shape == style.shape, "colour correction: content \(content.shape) vs style \(style.shape)")
        let T = content.dim(0), H = content.dim(1), W = content.dim(2)
        let base = wavelet(content: content, style: style)
        var cl: [[MLXArray]] = [[], [], []], sl: [[MLXArray]] = [[], [], []]
        var t = 0
        while t < T {
            let e = min(t + chunkFrames, T)
            let c = (clip(base[t ..< e], min: -1, max: 1) + 1) * 0.5
            let s = (clip(style[t ..< e].asType(.float32), min: -1, max: 1) + 1) * 0.5
            let (cL, ca, cb) = rgbToLab(c.reshaped(-1, 3))
            let (sL, sa, sb) = rgbToLab(s.reshaped(-1, 3))
            eval(cL, ca, cb, sL, sa, sb)
            for (i, v) in [cL, ca, cb].enumerated() { cl[i].append(v) }
            for (i, v) in [sL, sa, sb].enumerated() { sl[i].append(v) }
            t = e
        }
        func cat(_ a: [MLXArray]) -> MLXArray { let r = a.count == 1 ? a[0] : concatenated(a, axis: 0); eval(r); return r }
        let (cL, ca, cb) = (cat(cl[0]), cat(cl[1]), cat(cl[2]))
        let (sL, sa, sb) = (cat(sl[0]), cat(sl[1]), cat(sl[2]))
        cl = []; sl = []
        let ma = histogramMatch(ca, sa), mb = histogramMatch(cb, sb)
        var rL = cL
        if luminanceWeight < 1 {
            let mL = histogramMatch(cL, sL)
            rL = cL * luminanceWeight + mL * (1 - luminanceWeight)
            eval(rL)
        }
        let per = H * W
        var outs: [MLXArray] = []
        t = 0
        while t < T {
            let e = min(t + chunkFrames, T)
            let r = per * t ..< per * e
            let rgb = labToRgb(rL[r], ma[r], mb[r])
            let o = (rgb * 2.0 - 1.0).reshaped(e - t, H, W, 3)
            eval(o)
            outs.append(o)
            t = e
        }
        return outs.count == 1 ? outs[0] : concatenated(outs, axis: 0)
    }

    public static func apply(_ method: Method, content: MLXArray, style: MLXArray?) -> MLXArray {
        guard let style, method != .none else { return content.asType(.float32) }
        switch method {
        case .lab: return lab(content: content, style: style)
        case .wavelet: return wavelet(content: content, style: style)
        case .none: return content.asType(.float32)
        }
    }
}
