import Foundation
import MLX

/// Geometry and frame plumbing of the former worker's media module (fit / cover / audio trim, uint16 <-> float conversion).
public enum MediaGeometry {
    /// Scale-to-cover: (rw, rh, x0, y0) = resized size and the centred crop origin (media.cover_geometry).
    public static func coverGeometry(w: Int, h: Int, tw: Int, th: Int) -> (rw: Int, rh: Int, x0: Int, y0: Int) {
        let s = max(Double(tw) / Double(w), Double(th) / Double(h))
        let rw = max(tw, HoneMath.pyRound(Double(w) * s)), rh = max(th, HoneMath.pyRound(Double(h) * s))
        return (rw, rh, (rw - tw) / 2, (rh - th) / 2)
    }

    public static func fitSize(w: Int, h: Int, tw: Int = 3840, th: Int = 2160) -> (w: Int, h: Int) {
        let s = min(Double(tw) / Double(w), Double(th) / Double(h))
        let ow = HoneMath.pyRound(Double(w) * s), oh = HoneMath.pyRound(Double(h) * s)
        if abs(ow - tw) <= 4 && abs(oh - th) <= 4 { return (tw, th) }
        return (ow - ow % 2, oh - oh % 2)
    }

    public static func aspectMatches(w: Int, h: Int, tw: Int, th: Int, tol: Double = 0.005) -> Bool {
        abs((Double(w) / Double(h)) / (Double(tw) / Double(th)) - 1) <= tol
    }

    /// '24/1' | '24000/1001' | '25' -> (num, den) reduced.
    public static func fpsFraction(_ fps: String) -> (num: Int, den: Int) {
        func gcd(_ a: Int, _ b: Int) -> Int { b == 0 ? abs(a) : gcd(b, a % b) }
        let parts = fps.split(separator: "/")
        if parts.count == 2, let n = Int(parts[0]), let d = Int(parts[1]), d != 0 { let g = max(gcd(n, d), 1); return (n / g, d / g) }
        // a decimal rate: limit_denominator(100000) is not needed by any caller (ffprobe always reports n/d); exact for integers
        let v = Double(fps) ?? 24
        if v == v.rounded() { return (Int(v), 1) }
        let d = 100000, n = Int((v * Double(d)).rounded()), g = gcd(n, d)
        return (n / g, d / g)
    }

    /// ['-ss', start/fps, '-t', count/fps] with 9 decimals (count 0: no -t), media.audio_trim_args.
    public static func audioTrimArgs(start: Int, count: Int, fps: String) -> [String] {
        let f = fpsFraction(fps)
        // float(Fraction(k) / f) = (k * den) / num, correctly rounded
        func secs(_ k: Int) -> String { String(format: "%.9f", Double(k * f.den) / Double(f.num)) }
        var out = ["-ss", secs(start)]
        if count != 0 { out += ["-t", secs(count)] }
        return out
    }

    /// media.resize_fit: float32 [H, W, 3] -> exactly [th, tw, 3]. Matching aspect: cover + centred crop (LANCZOS4 up, AREA down);
    /// otherwise fit inside with black bars.
    public static func resizeFit(_ rgb: MLXArray, tw: Int, th: Int) -> MLXArray {
        let h = rgb.dim(0), w = rgb.dim(1)
        if w == tw && h == th { return rgb }
        if aspectMatches(w: w, h: h, tw: tw, th: th) {
            let g = coverGeometry(w: w, h: h, tw: tw, th: th)
            let r = CV.resize(rgb, width: g.rw, height: g.rh, g.rw >= w ? .lanczos4 : .area)
            return r[g.y0 ..< g.y0 + th, g.x0 ..< g.x0 + tw]
        }
        let s = min(Double(tw) / Double(w), Double(th) / Double(h))
        let rw = min(tw, HoneMath.pyRound(Double(w) * s)), rh = min(th, HoneMath.pyRound(Double(h) * s))
        let r = CV.resize(rgb, width: rw, height: rh, s >= 1 ? .lanczos4 : .area)
        let x0 = (tw - rw) / 2, y0 = (th - rh) / 2
        return padded(r, widths: [IntOrPair((y0, th - rh - y0)), IntOrPair((x0, tw - rw - x0)), IntOrPair(0)])
    }

    // ---------------------------------------------------------------- frames
    /// rgb48le bytes -> float32 [H, W, 3] in 0..1 (`f.astype(np.float32) / 65535.0`).
    public static func floatFrame(rgb48 data: Data, width: Int, height: Int) -> MLXArray {
        let n = width * height * 3
        let u: MLXArray = data.withUnsafeBytes { raw in
            MLXArray(UnsafeBufferPointer(start: raw.bindMemory(to: UInt16.self).baseAddress, count: n), [height, width, 3])
        }
        return u.asType(.float32) / Float(65535)
    }

    /// float [H, W, 3] -> uint16 the way media.Encoder.write quantises: clip(0, 1) * 65535 + 0.5, truncated (lazy).
    public static func quantise(_ x: MLXArray) -> MLXArray {
        (clip(x.asType(.float32), min: 0, max: 1) * Float(65535) + Float(0.5)).asType(.uint16)
    }

    /// uint16 array -> rgb48le bytes (evaluates).
    public static func data(_ u: MLXArray) -> Data {
        eval(u)
        return u.asArray(UInt16.self).withUnsafeBufferPointer { Data(buffer: $0) }
    }

    /// float [H, W, 3] -> rgb48le bytes, quantised like media.Encoder.write.
    public static func rgb48(_ x: MLXArray) -> Data { data(quantise(x)) }
}
