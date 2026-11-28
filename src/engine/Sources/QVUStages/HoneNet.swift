import Foundation
import MLX
import SeedVR2MLX

/// Real-ESRGAN SRVGGNetCompact (realesr-general-x4v3, num_feat 64, num_conv 32, x4, PReLU) on MLX, fp16 like the torch stage.
/// Weights: mlx-community/Real-ESRGAN-general-x4v3 (`model.safetensors` = realesr-general-x4v3, `model_wdn.safetensors` = its
/// denoise twin; fp16, the upstream key names, conv weights in MLX layout [out, 3, 3, in]), installed by the app into
/// `<models>/hone/`. The folder comes from the stage job (`params.weights`) or `$QVU_HONE_MODELS`.
/// Tiling identical to the reference hone.sr_x4: 320 px input tiles with a 32 px replicate-padded overlap that is discarded.
public final class HoneNet {
    public static let tileCore = 320
    public static let tilePad = 32
    public static let scale = 4
    static let numConv = 32
    public static let files = ("model.safetensors", "model_wdn.safetensors")

    let convW: [MLXArray]        // [out, 3, 3, in] fp16 (the file's layout)
    let convB: [MLXArray]
    let prelu: [MLXArray]        // [64] fp16
    public let dniWeight: Double

    /// `$QVU_HONE_MODELS` (tests and development); the app passes the folder in the job instead.
    public static var environmentDir: URL? { ProcessInfo.processInfo.environment["QVU_HONE_MODELS"].map { URL(fileURLWithPath: $0) } }

    /// Loads 'general' blended with 'wdn' by `w` (DNI: w * general + (1 - w) * wdn in float32; wdn is not read when w >= 0.999).
    public init(dniWeight w: Double, dir: URL? = HoneNet.environmentDir) throws {
        dniWeight = w
        guard let dir else { throw EngineError("Hone weights are not installed (no weights folder in the job and QVU_HONE_MODELS is not set)") }
        let gURL = dir.appendingPathComponent(HoneNet.files.0), dURL = dir.appendingPathComponent(HoneNet.files.1)
        guard FileManager.default.fileExists(atPath: gURL.path) else { throw EngineError("Hone weights are not installed: \(gURL.path) is missing") }
        let general = WeightStore(tensors: try loadArrays(url: gURL))
        var wdn: WeightStore? = nil
        if w < 0.999 {
            guard FileManager.default.fileExists(atPath: dURL.path) else { throw EngineError("Hone weights are not installed: \(dURL.path) is missing") }
            wdn = WeightStore(tensors: try loadArrays(url: dURL))
        }
        func t(_ key: String, _ shape: [Int]) throws -> MLXArray {
            let a = try general.take(key, shape: shape).asType(.float32)
            guard let b = try wdn?.take(key, shape: shape) else { return a }
            return a * Float(w) + b.asType(.float32) * Float(1 - w)
        }
        var cw: [MLXArray] = [], cb: [MLXArray] = [], pr: [MLXArray] = []
        for k in 0 ... HoneNet.numConv + 1 {
            let inC = k == 0 ? 3 : 64, outC = k == HoneNet.numConv + 1 ? 48 : 64
            cw.append(try t("body.\(2 * k).weight", [outC, 3, 3, inC]).asType(.float16))
            cb.append(try t("body.\(2 * k).bias", [outC]).asType(.float16))
            if k <= HoneNet.numConv { pr.append(try t("body.\(2 * k + 1).weight", [64]).asType(.float16)) }
        }
        try general.finish()
        try wdn?.finish()
        convW = cw; convB = cb; prelu = pr
        eval(convW + convB + prelu)
    }

    /// x: [N, H, W, 3] fp16 -> [N, 4H, 4W, 3] (fp16, unclamped), as spandrel's SRVGGNetCompact.forward.
    public func forward(_ x: MLXArray) -> MLXArray {
        var h = x
        for k in 0 ... HoneNet.numConv + 1 {
            h = conv2d(h, convW[k], stride: 1, padding: 1) + convB[k]
            if k <= HoneNet.numConv { h = maximum(h, 0) + prelu[k] * minimum(h, 0) }
        }
        let n = x.dim(0), H = x.dim(1), W = x.dim(2), s = HoneNet.scale
        // PixelShuffle(4): channel c*16 + i*4 + j -> pixel (4y + i, 4x + j) of colour c
        let up = h.reshaped(n, H, W, 3, s, s).transposed(0, 1, 4, 2, 5, 3).reshaped(n, H * s, W * s, 3)
        // + nearest x4 upsampled input
        let base = repeated(repeated(x, count: s, axis: 1), count: s, axis: 2)
        return up + base
    }

    /// hone.sr_x4: rgb float32 [H, W, 3] 0..1 -> float32 [4H, 4W, 3] (each tile clamped to 0..1 and rounded to fp16, as torch).
    public func srX4(_ rgb: MLXArray) -> MLXArray {
        let H = rgb.dim(0), W = rgb.dim(1), p = HoneNet.tilePad, s = HoneNet.scale
        // replicate pad
        let rows = MLXArray((-p ..< H + p).map { Int32(min(max($0, 0), H - 1)) })
        let cols = MLXArray((-p ..< W + p).map { Int32(min(max($0, 0), W - 1)) })
        let xp = rgb.take(rows, axis: 0).take(cols, axis: 1).asType(.float16)
        let ys = HoneMath.tileRanges(H, core: HoneNet.tileCore), xs = HoneMath.tileRanges(W, core: HoneNet.tileCore)
        // tiles of the same size run as one batch (identical per-tile results: convolution has no cross-batch terms)
        var groups: [String: [(Int, Int, Int, Int)]] = [:]
        var order: [String] = []
        for (y0, y1) in ys { for (x0, x1) in xs {
            let key = "\(y1 - y0)x\(x1 - x0)"
            if groups[key] == nil { order.append(key) }
            groups[key, default: []].append((y0, y1, x0, x1))
        } }
        var rowsOut: [Int: [Int: MLXArray]] = [:]
        for key in order {
            let tiles = groups[key]!
            let batch = stacked(tiles.map { (y0, y1, x0, x1) in xp[y0 ..< y1 + 2 * p, x0 ..< x1 + 2 * p] }, axis: 0)
            let res = forward(batch)
            for (i, (y0, y1, x0, x1)) in tiles.enumerated() {
                let core = res[i, p * s ..< (p + y1 - y0) * s, p * s ..< (p + x1 - x0) * s]
                rowsOut[y0, default: [:]][x0] = clip(core, min: 0, max: 1)
            }
        }
        let band = ys.map { (y0, _) in concatenated(xs.map { (x0, _) in rowsOut[y0]![x0]! }, axis: 1) }
        return concatenated(band, axis: 0).asType(.float32)
    }
}
