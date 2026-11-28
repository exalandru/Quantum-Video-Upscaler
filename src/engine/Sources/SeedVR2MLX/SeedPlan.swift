import Foundation

/// Pure planning rules shared with the app (Resolution) and numz's generation phases.
public enum SeedPlan {
    public static let wholeShotMaxFrames = 145
    public static let wholeShotMaxShort = 1080
    public static let batchTiled = 33
    public static let overlapTiled = 4

    /// spec: "x2" | "x4" | "1080" ...
    public static func shortSide(spec: String, width: Int, height: Int) -> Int {
        let short = min(width, height)
        if spec.hasPrefix("x"), let n = Int(spec.dropFirst()) { return short * n }
        return Int(spec) ?? short * 4
    }

    /// torchvision `resize(size)`: the short side becomes `short`, the long side `int(short * long / short_in)`.
    public static func resizeSize(width: Int, height: Int, short: Int) -> (w: Int, h: Int) {
        if width <= height { return (short, Int(Double(short) * Double(height) / Double(width))) }
        return (Int(Double(short) * Double(width) / Double(height)), short)
    }

    /// Final picture size: resize size cropped to even (854x480 -> 3842x2160 at 2160), as numz `true_target_dims`.
    public static func outputSize(width: Int, height: Int, short: Int) -> (w: Int, h: Int) {
        let r = resizeSize(width: width, height: height, short: short)
        return (r.w / 2 * 2, r.h / 2 * 2)
    }

    public static func wholeShotBatch(frames: Int) -> Int {
        frames <= 1 ? 1 : (frames % 4 == 1 ? frames : (frames / 4 + 1) * 4 + 1)
    }

    /// (batch size, temporal overlap) for "auto" | "whole" | "<n>". One frame is always batch 1.
    public static func resolveBatch(choice: String, frames: Int, short: Int) -> (batch: Int, overlap: Int) {
        if frames <= 1 { return (1, 0) }
        switch choice {
        case "auto":
            if frames <= wholeShotMaxFrames && short <= wholeShotMaxShort { return (frames, 0) }
            return (batchTiled, overlapTiled)
        case "whole":
            return (wholeShotBatch(frames: frames), 0)
        default:
            let b = max(5, min(Int(choice) ?? batchTiled, wholeShotBatch(frames: frames)))
            return (b, b < frames ? overlapTiled : 0)
        }
    }

    /// numz encode loop: batch ranges [start, end) over the source frames.
    public static func batches(total: Int, batch: Int, overlap: Int) -> (ranges: [Range<Int>], overlap: Int) {
        var ov = overlap
        var step = ov > 0 ? batch - ov : batch
        if step <= 0 { step = batch; ov = 0 }
        var out: [Range<Int>] = []
        var idx = 0
        while idx < total {
            let end = min(idx + batch, total)
            if idx > 0 && end - idx <= ov { break }
            out.append(idx ..< end)
            idx += step
        }
        return (out, ov)
    }

    /// numz `pad_video_temporal` (append, 4n+1): the source frame indices of the padded sequence of `t` frames.
    public static func paddedIndices(t: Int) -> [Int] {
        var idx = Array(0 ..< t)
        guard t % 4 != 1 else { return idx }
        let count = ((t - 1) / 4 + 1) * 4 + 1 - t
        if count >= t {
            let last = t - 1
            let reversed = t > 1 ? Array((1 ..< t).reversed()) : []
            idx += reversed + [Int](repeating: last, count: count - t + 1)
        } else {
            idx += Array(((t - count - 1) ..< (t - 1)).reversed())
        }
        return idx
    }

    /// numz `blend_overlapping_frames`: weight of the previous batch for each overlap frame (the current batch gets 1 - w).
    public static func blendWeights(overlap: Int) -> [Float] {
        if overlap >= 3 {
            return (0 ..< overlap).map { i in
                let t = Double(i) / Double(overlap - 1)
                let u = min(max((t - 1.0 / 3.0) / (1.0 / 3.0), 0), 1)
                return Float(0.5 + 0.5 * cos(Double.pi * u))
            }
        }
        if overlap == 1 { return [1] }
        return (0 ..< overlap).map { 1 - Float($0) / Float(overlap - 1) }
    }

    /// numz `timestep_transform` for `latent_noise_scale` > 0. numz passes `latent.shape[1:]` = (h, w, C) of the
    /// `[T', h, w, C]` latent where the function expects (T', h, w); this reproduces that (frames = (h-1)*4+1, height = w*8,
    /// width = C*8) because the parity target is numz's output, not the intent.
    public static func shiftedNoiseTimestep(scale: Double, latent: (t: Int, h: Int, w: Int, c: Int)) -> Double {
        let frames = Double((latent.h - 1) * 4 + 1)
        let heights = Double(latent.w * 8), widths = Double(latent.c * 8)
        let shift: Double
        if frames > 1 {
            let x1 = 256.0 * 256.0 * 37, x2 = 1280.0 * 720.0 * 145
            let m = (5.0 - 1.0) / (x2 - x1)
            shift = m * (heights * widths * frames) + (1.0 - m * x1)
        } else {
            let x1 = 256.0 * 256.0, x2 = 1024.0 * 1024.0
            let m = (3.2 - 1.0) / (x2 - x1)
            shift = m * (heights * widths) + (1.0 - m * x1)
        }
        let tn = scale
        return (shift * tn / (1 + (shift - 1) * tn)) * 1000.0
    }
}
