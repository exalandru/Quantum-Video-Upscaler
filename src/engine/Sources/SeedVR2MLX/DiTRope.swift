import Foundation
import MLX

/// Axial 3D rotary embedding (rotary_embedding_torch, freqs_for="pixel", max_freq=256) applied to the first
/// 3 * 2 * nFreq channels of each head, positions normalised to [-1, 1] *inside each attention window*.
struct Rope3D {
    let freqs: MLXArray            // [nFreq]
    let nFreq: Int
    let angleDType: DType
    var rotDim: Int { 3 * 2 * nFreq }

    init(headDim: Int, angleDType: DType) {
        let d = headDim / 2 / 3                    // RotaryEmbedding(dim = head_dim // 2 // 3)
        let nf = d / 2
        nFreq = nf
        self.angleDType = angleDType
        // torch.linspace(1, max_freq / 2, nFreq) * pi, stored by numz as fp16 then cast to the compute dtype
        let f = (0 ..< nf).map { i -> Float in
            let v = nf == 1 ? 1 : 1 + Float(i) * (128 - 1) / Float(nf - 1)
            return v * Float.pi
        }
        freqs = MLXArray(f).asType(.float16).asType(angleDType)
    }

    /// cos/sin tables [Lg, 3*nFreq] (one entry per rotated pair) for a window of shape (t, h, w).
    func tables(t: Int, h: Int, w: Int) -> (cos: MLXArray, sin: MLXArray) {
        func axis(_ n: Int) -> MLXArray {
            let pos = n == 1 ? MLXArray([Float(-1)]) : MLXArray.linspace(Float(-1), Float(1), count: n)
            return pos.asType(angleDType).expandedDimensions(axis: 1) * freqs.expandedDimensions(axis: 0)    // [n, nFreq]
        }
        let at = axis(t), ah = axis(h), aw = axis(w)
        let tt = broadcast(at.reshaped(t, 1, 1, nFreq), to: [t, h, w, nFreq])
        let hh = broadcast(ah.reshaped(1, h, 1, nFreq), to: [t, h, w, nFreq])
        let ww = broadcast(aw.reshaped(1, 1, w, nFreq), to: [t, h, w, nFreq])
        let ang = concatenated([tt, hh, ww], axis: -1).reshaped(t * h * w, 3 * nFreq)
        return (MLX.cos(ang), MLX.sin(ang))
    }

    /// x: [W, L, heads, headDim]; cos/sin: [L, 3*nFreq]. Interleaved-pair rotation, fp32 math.
    func apply(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray { applyRotary(x, cos: cos, sin: sin, nFreq: nFreq) }
}

/// Interleaved-pair rotation of the first 3 * 2 * nFreq channels (rotary_embedding_torch `apply_rotary_emb`), fp32 math.
func applyRotary(_ x: MLXArray, cos: MLXArray, sin: MLXArray, nFreq: Int) -> MLXArray {
    let dt = x.dtype
    let rotDim = 3 * 2 * nFreq
    let rot = x[0..., 0..., 0..., 0 ..< rotDim].asType(.float32)
    let pairs = rot.reshaped(x.dim(0), x.dim(1), x.dim(2), 3 * nFreq, 2)
    let x1 = pairs[0..., 0..., 0..., 0..., 0], x2 = pairs[0..., 0..., 0..., 0..., 1]
    let c = cos.asType(.float32).reshaped(1, cos.dim(0), 1, 3 * nFreq)
    let s = sin.asType(.float32).reshaped(1, sin.dim(0), 1, 3 * nFreq)
    let o1 = x1 * c - x2 * s
    let o2 = x2 * c + x1 * s
    let rotated = stacked([o1, o2], axis: -1).reshaped(x.dim(0), x.dim(1), x.dim(2), rotDim).asType(dt)
    if rotDim == x.dim(3) { return rotated }
    return concatenated([rotated, x[0..., 0..., 0..., rotDim...]], axis: -1)
}

/// SeedVR2 3B rotary embedding (`NaMMRotaryEmbedding3d`, rope_dim 128): rotary_embedding_torch with freqs_for="lang", theta 10000,
/// dim = 128 // 3 = 42 -> 21 frequencies per axis (read from the checkpoint, stored fp16), integer positions. Video positions of a
/// window (t, h, w) are (L + i, j, k) with L the text length; text positions are 0 ..< L, the same angle on all three axis blocks.
/// 126 of the 128 channels are rotated.
struct RopeMM {
    let freqs: MLXArray            // [nFreq] in the angle dtype
    let nFreq: Int
    let angleDType: DType

    init(freqs f: MLXArray, angleDType: DType) {
        self.freqs = f.asType(.float16).asType(angleDType)
        self.nFreq = f.dim(0)
        self.angleDType = angleDType
    }

    private func axis(from start: Int, count n: Int) -> MLXArray {         // [n, nFreq]
        let pos = MLXArray((0 ..< n).map { Float(start + $0) }).asType(angleDType)
        return pos.expandedDimensions(axis: 1) * freqs.expandedDimensions(axis: 0)
    }

    func vidTables(t: Int, h: Int, w: Int, txtLen: Int) -> (cos: MLXArray, sin: MLXArray) {
        let at = axis(from: txtLen, count: t), ah = axis(from: 0, count: h), aw = axis(from: 0, count: w)
        let tt = broadcast(at.reshaped(t, 1, 1, nFreq), to: [t, h, w, nFreq])
        let hh = broadcast(ah.reshaped(1, h, 1, nFreq), to: [t, h, w, nFreq])
        let ww = broadcast(aw.reshaped(1, 1, w, nFreq), to: [t, h, w, nFreq])
        let ang = concatenated([tt, hh, ww], axis: -1).reshaped(t * h * w, 3 * nFreq)
        return (MLX.cos(ang), MLX.sin(ang))
    }

    func txtTables(length L: Int) -> (cos: MLXArray, sin: MLXArray) {
        let a = axis(from: 0, count: L)
        let ang = concatenated([a, a, a], axis: -1)
        return (MLX.cos(ang), MLX.sin(ang))
    }

    func apply(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray { applyRotary(x, cos: cos, sin: sin, nFreq: nFreq) }
}
