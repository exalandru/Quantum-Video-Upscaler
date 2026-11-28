import Foundation
import MLX

/// Spatial tiling with the same tile grid and feathering as numz (`tiled_encode` / `tiled_decode`):
/// tiles are `size` px of image space with `overlap` px between neighbours, blended with a raised-cosine
/// ramp. Tiling bounds the causal-conv caches (they scale with the tile, not the frame), which is what
/// makes 3416x1920 fit in a fraction of the untiled memory.
public struct TileConfig: Sendable {
    public var size: Int
    public var overlap: Int
    public init(size: Int = 1024, overlap: Int = 128) { self.size = size; self.overlap = overlap }
}

private struct TileAxis {
    let start: Int, end: Int      // latent units
}

/// numz tile grid along one axis (latent units). `total` = latent extent.
private func tileGrid(total: Int, tile: Int, overlap: Int, stride: Int) -> [TileAxis] {
    var out: [TileAxis] = []
    var s = 0
    while s < total {
        out.append(TileAxis(start: s, end: min(s + tile, total)))
        s += stride
    }
    return out
}

private func ramp(_ n: Int) -> [Float] {
    // 0.5 - 0.5 cos(pi * linspace(0, 1, n))
    if n == 1 { return [0] }
    return (0 ..< n).map { 0.5 - 0.5 * cos(Float.pi * Float($0) / Float(n - 1)) }
}

/// weights along one axis for a tile covering [start, end) of `total`, in units of `len` samples.
private func edgeWeights(len: Int, overlap: Int, hasPrev: Bool, hasNext: Bool, ramp r: [Float]) -> [Float] {
    var w = [Float](repeating: 1, count: len)
    let ov = max(0, min(overlap, len - 1))
    if ov > 0 {
        if hasPrev { for i in 0 ..< ov { w[i] = r[i] } }
        if hasNext { for i in 0 ..< ov { w[len - ov + i] = 1 - r[i] } }
    }
    return w
}

extension SeedVR2VAE {
    /// Number of spatial tiles a call of `encode`/`decode` with `tile` runs for an input of `height` x `width`
    /// (pixels for encode, latent cells for decode); 1 when it falls back to the untiled path. For progress reporting.
    public static func tileCount(height: Int, width: Int, tile: TileConfig?, encode: Bool) -> Int {
        guard let tc = tile else { return 1 }
        let sf = 8
        let lt = max(1, tc.size / sf)
        let (hLat, wLat) = encode ? ((height + sf - 1) / sf, (width + sf - 1) / sf) : (height, width)
        if encode ? (height <= tc.size && width <= tc.size) : (height <= lt && width <= lt) { return 1 }
        let lo = max(0, min(tc.overlap / sf, lt - 1))
        let stride = max(1, lt - lo)
        func axis(_ total: Int) -> Int {
            tileGrid(total: total, tile: lt, overlap: lo, stride: stride).enumerated().filter { !($0.element.start > 0 && ($0.element.end - $0.element.start) <= lo) }.count
        }
        return max(1, axis(hLat) * axis(wLat))
    }

    private func accumulate(_ result: inout MLXArray, _ count: inout MLXArray,
                            tile: MLXArray, y: Int, x: Int, wh: [Float], ww: [Float]) {
        let h = tile.dim(2), w = tile.dim(3)
        let wH = MLXArray(wh).reshaped(1, 1, h, 1, 1)
        let wW = MLXArray(ww).reshaped(1, 1, 1, w, 1)
        let weight = wH * wW                                          // [1,1,h,w,1]
        let ys = y ..< (y + h), xs = x ..< (x + w)
        result[0..., 0..., ys, xs, 0...] = result[0..., 0..., ys, xs, 0...] + tile.asType(.float32) * weight
        count[0..., 0..., ys, xs, 0...] = count[0..., 0..., ys, xs, 0...] + weight
        eval(result, count)
    }

    /// Encode with spatial tiles (numz `tiled_encode`). Falls back to the untiled path for small inputs.
    public func encode(_ x: MLXArray, tile: TileConfig?) throws -> MLXArray {
        guard let tc = tile else { return try encodeUntiled(x) }
        let x = x.asType(dtype)
        let H = x.dim(2), W = x.dim(3)
        if H <= tc.size && W <= tc.size { return try encodeUntiled(x) }
        let sf = 8
        let lt = max(1, tc.size / sf)
        let lo = max(0, min(tc.overlap / sf, lt - 1))
        let stride = max(1, lt - lo)
        let hLat = (H + sf - 1) / sf, wLat = (W + sf - 1) / sf
        let r = ramp(max(lo, 1))
        var result: MLXArray? = nil
        var count: MLXArray? = nil
        for ty in tileGrid(total: hLat, tile: lt, overlap: lo, stride: stride) {
            for tx in tileGrid(total: wLat, tile: lt, overlap: lo, stride: stride) {
                if (ty.start > 0 && (ty.end - ty.start) <= lo) || (tx.start > 0 && (tx.end - tx.start) <= lo) { continue }
                let y0 = ty.start * sf, y1 = min(ty.end * sf, H)
                let x0 = tx.start * sf, x1 = min(tx.end * sf, W)
                var enc = try encodeUntiled(x[0..., 0..., y0 ..< y1, x0 ..< x1, 0...])
                if result == nil {
                    result = MLXArray.zeros([1, enc.dim(1), hLat, wLat, cfg.latentChannels], dtype: .float32)
                    count = MLXArray.zeros([1, 1, hLat, wLat, 1], dtype: .float32)
                }
                let effH = min(ty.end - ty.start, enc.dim(2), hLat - ty.start)
                let effW = min(tx.end - tx.start, enc.dim(3), wLat - tx.start)
                enc = enc[0..., 0..., 0 ..< effH, 0 ..< effW, 0...]
                let wh = edgeWeights(len: effH, overlap: lo, hasPrev: ty.start > 0, hasNext: ty.end < hLat, ramp: r)
                let ww = edgeWeights(len: effW, overlap: lo, hasPrev: tx.start > 0, hasNext: tx.end < wLat, ramp: r)
                accumulate(&result!, &count!, tile: enc, y: ty.start, x: tx.start, wh: wh, ww: ww)
                try onTile?("encode")
            }
        }
        let out = result! / maximum(count!, 1e-6)
        eval(out)
        return out.asType(dtype)
    }

    /// Decode with spatial tiles (numz `tiled_decode`).
    public func decode(_ z: MLXArray, tile: TileConfig?) throws -> MLXArray {
        guard let tc = tile else { return try decodeUntiled(z) }
        let z = z.asType(dtype)
        let H = z.dim(2), W = z.dim(3)
        let sf = 8
        let lt = max(1, tc.size / sf)
        if H <= lt && W <= lt { return try decodeUntiled(z) }
        let lo = max(0, min(tc.overlap / sf, lt - 1))
        let stride = max(1, lt - lo)
        let r = ramp(max(tc.overlap, 1))                 // numz ramps decode in output pixels
        var result: MLXArray? = nil
        var count: MLXArray? = nil
        for ty in tileGrid(total: H, tile: lt, overlap: lo, stride: stride) {
            for tx in tileGrid(total: W, tile: lt, overlap: lo, stride: stride) {
                if (ty.start > 0 && (ty.end - ty.start) <= lo) || (tx.start > 0 && (tx.end - tx.start) <= lo) { continue }
                let dec = try decodeUntiled(z[0..., 0..., ty.start ..< ty.end, tx.start ..< tx.end, 0...])
                if result == nil {
                    result = MLXArray.zeros([1, dec.dim(1), H * sf, W * sf, 3], dtype: .float32)
                    count = MLXArray.zeros([1, 1, H * sf, W * sf, 1], dtype: .float32)
                }
                let hOut = (ty.end - ty.start) * sf, wOut = (tx.end - tx.start) * sf
                let wh = edgeWeights(len: hOut, overlap: tc.overlap, hasPrev: ty.start > 0, hasNext: ty.end < H, ramp: r)
                let ww = edgeWeights(len: wOut, overlap: tc.overlap, hasPrev: tx.start > 0, hasNext: tx.end < W, ramp: r)
                accumulate(&result!, &count!, tile: dec, y: ty.start * sf, x: tx.start * sf, wh: wh, ww: ww)
                try onTile?("decode")
            }
        }
        let out = result! / maximum(count!, 1e-6)
        eval(out)
        return out.asType(dtype)
    }

    public func encode(_ x: MLXArray) throws -> MLXArray { try encodeUntiled(x) }
    public func decode(_ z: MLXArray) throws -> MLXArray { try decodeUntiled(z) }
}
