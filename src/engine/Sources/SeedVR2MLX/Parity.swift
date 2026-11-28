import Foundation
import MLX

public struct ParityResult: CustomStringConvertible {
    public let maxAbs: Float
    public let meanAbs: Float
    public let relL2: Float        // ||a - b|| / ||b||
    public let maxOverRange: Float // max|a - b| / max|b|
    public var description: String {
        String(format: "maxAbs=%.4g meanAbs=%.4g relL2=%.4g maxAbs/maxRef=%.4g", maxAbs, meanAbs, relL2, maxOverRange)
    }
}

/// Compares `a` (ours) with `ref` (golden) in float32.
public func parity(_ a: MLXArray, _ ref: MLXArray) -> ParityResult {
    precondition(a.shape == ref.shape, "parity shape mismatch \(a.shape) vs \(ref.shape)")
    let x = a.asType(.float32), r = ref.asType(.float32)
    let d = x - r
    let maxAbs = abs(d).max()
    let meanAbs = abs(d).mean()
    let num = sqrt((d * d).sum())
    let den = sqrt((r * r).sum())
    let maxRef = abs(r).max()
    eval(maxAbs, meanAbs, num, den, maxRef)
    let dn = den.item(Float.self)
    return ParityResult(maxAbs: maxAbs.item(Float.self), meanAbs: meanAbs.item(Float.self),
                        relL2: num.item(Float.self) / max(dn, 1e-30),
                        maxOverRange: maxAbs.item(Float.self) / max(maxRef.item(Float.self), 1e-30))
}

/// Golden tensors are stored in PyTorch layout [B, C, T, H, W]; the model uses [B, T, H, W, C].
public func ncthwToNthwc(_ a: MLXArray) -> MLXArray {
    // numz squeezes the time axis of single-frame results ([B, C, H, W]).
    (a.ndim == 4 ? a.expandedDimensions(axis: 2) : a).transposed(0, 2, 3, 4, 1)
}
public func nthwcToNcthw(_ a: MLXArray) -> MLXArray { a.transposed(0, 4, 1, 2, 3) }
