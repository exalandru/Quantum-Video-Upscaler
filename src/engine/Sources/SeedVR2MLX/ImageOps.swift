import Foundation
import MLX

/// Pixel plumbing of the engine: numz's resize / pad / normalise (SideResize bilinear, DivisiblePad, Normalize(0.5, 0.5)).
public enum ImageOps {
    /// torch `interpolate(mode: bilinear, align_corners: false, antialias: false)` source taps for one axis:
    /// `src = (dst + 0.5) * in/out - 0.5`, clamped at 0; second tap clamped at `in - 1`.
    static func taps(inSize: Int, outSize: Int) -> (i0: [Int32], i1: [Int32], w1: [Float]) {
        let scale = Double(inSize) / Double(outSize)
        var i0 = [Int32](), i1 = [Int32](), w1 = [Float]()
        for d in 0 ..< outSize {
            let src = max(0, (Double(d) + 0.5) * scale - 0.5)
            let f = min(Int(src.rounded(.down)), inSize - 1)
            i0.append(Int32(f)); i1.append(Int32(min(f + 1, inSize - 1))); w1.append(Float(src - Double(f)))
        }
        return (i0, i1, w1)
    }

    /// Bilinear resize of `[H, W, C]` (or `[T, H, W, C]`) float32 to `(outH, outW)`.
    public static func resizeBilinear(_ x: MLXArray, outH: Int, outW: Int) -> MLXArray {
        let hAxis = x.ndim - 3, wAxis = x.ndim - 2
        var y = x
        if outH != x.dim(hAxis) {
            let t = taps(inSize: x.dim(hAxis), outSize: outH)
            var shape = [Int](repeating: 1, count: x.ndim); shape[hAxis] = outH
            let w1 = MLXArray(t.w1).reshaped(shape)
            y = y.take(MLXArray(t.i0), axis: hAxis) * (1 - w1) + y.take(MLXArray(t.i1), axis: hAxis) * w1
        }
        if outW != x.dim(wAxis) {
            let t = taps(inSize: x.dim(wAxis), outSize: outW)
            var shape = [Int](repeating: 1, count: x.ndim); shape[wAxis] = outW
            let w1 = MLXArray(t.w1).reshaped(shape)
            y = y.take(MLXArray(t.i0), axis: wAxis) * (1 - w1) + y.take(MLXArray(t.i1), axis: wAxis) * w1
        }
        return y
    }

    /// One source frame (rgb48le bytes, `[H, W, 3]` uint16) -> model input `[outH_pad, outW_pad, 3]` in [-1, 1]:
    /// resize to the output size (bilinear), clamp to [0, 1], pad bottom/right with black to a multiple of 16, normalise.
    /// `resized` is the true (resize) size before padding; the padded size is `pad16` of it.
    public static func modelFrame(rgb48: Data, width: Int, height: Int, resized: (w: Int, h: Int), dtype: DType = .float32) -> MLXArray {
        let n = width * height * 3
        let src: MLXArray = rgb48.withUnsafeBytes { raw -> MLXArray in
            let p = raw.bindMemory(to: UInt16.self)
            return MLXArray(UnsafeBufferPointer(start: p.baseAddress, count: n), [height, width, 3])
        }
        var f = src.asType(.float32) / 65535.0
        if resized.w != width || resized.h != height { f = resizeBilinear(f, outH: resized.h, outW: resized.w) }
        f = clip(f, min: 0, max: 1)
        let ph = pad16(resized.h) - resized.h, pw = pad16(resized.w) - resized.w
        if ph > 0 || pw > 0 { f = padded(f, widths: [IntOrPair((0, ph)), IntOrPair((0, pw)), IntOrPair(0)]) }
        return ((f - 0.5) / 0.5).asType(dtype)
    }

    public static func pad16(_ n: Int) -> Int { (n + 15) / 16 * 16 }

    /// `[H, W, 3]` in [-1, 1] -> rgb48le bytes (clamp, 0..65535, +0.5 rounding as the reference encoder).
    public static func rgb48Data(fromSigned x: MLXArray) -> Data {
        let v = (clip(x.asType(.float32), min: -1, max: 1) * 0.5 + 0.5) * 65535.0 + 0.5
        let u = v.asType(.uint16)
        eval(u)
        let arr = u.asArray(UInt16.self)
        return arr.withUnsafeBufferPointer { Data(buffer: $0) }
    }
}
