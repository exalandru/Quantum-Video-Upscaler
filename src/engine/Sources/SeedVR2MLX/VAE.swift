import Foundation
import MLX

/// SeedVR2 video VAE (encoder + decoder) with numz's temporal slicing and causal caches.
///
/// Tensors are channels-last: video [1, T, H, W, C]. Frame counts follow 4n+1 (T = 1 is an image).
/// Slicing mirrors numz (`slicing.split_size = 4`): the first call sees 1 + 4 frames (latents: 1 + 1),
/// later calls 4 frames (1 latent); each causal conv carries its cache between calls, so memory use is
/// bounded by one slice instead of the clip.
public final class SeedVR2VAE {
    public let cfg: VAEConfig
    let dtype: DType
    // The encoder is released after the encode phase (`releaseEncoder`), hence the implicitly unwrapped vars.
    private(set) var convIn: CausalConv3d!
    private(set) var downBlocks: [DownBlock3D]!
    private(set) var encMid: MidBlock3D!
    private(set) var encNormOut: FrameGroupNorm!
    private(set) var encConvOut: CausalConv3d!
    public private(set) var encoderLoaded = true

    let decConvIn: CausalConv3d
    let decMid: MidBlock3D
    let upBlocks: [UpBlock3D]
    let decNormOut: FrameGroupNorm
    let decConvOut: CausalConv3d

    /// Called after each temporal slice (index, count) — hook for progress and cancellation.
    public var onSlice: ((String, Int, Int) throws -> Void)?
    /// Called after each spatial tile (stage).
    public var onTile: ((String) throws -> Void)?

    public init(weights ws: WeightStore, config: VAEConfig = VAEConfig(), dtype: DType = .float16) throws {
        cfg = config; self.dtype = dtype
        let b = config.blockOut
        convIn = CausalConv3d(name: "encoder.conv_in", weightPT: try ws.take("encoder.conv_in.weight", shape: [b[0], config.inChannels, 3, 3, 3]),
                              bias: try ws.take("encoder.conv_in.bias"), stride: (1, 1), padding: (1, 1, 1), dtype: dtype)
        var blocks: [DownBlock3D] = []
        var c = b[0]
        for (i, out) in b.enumerated() {
            blocks.append(try DownBlock3D(i, cin: c, cout: out, cfg: config, ws: ws, dtype: dtype)); c = out
        }
        downBlocks = blocks
        encMid = try MidBlock3D("encoder.mid_block", c: b.last!, cfg: config, ws: ws, dtype: dtype)
        encNormOut = FrameGroupNorm(weight: try ws.take("encoder.conv_norm_out.weight"), bias: try ws.take("encoder.conv_norm_out.bias"), groups: config.groups, eps: config.eps, dtype: dtype)
        encConvOut = CausalConv3d(name: "encoder.conv_out", weightPT: try ws.take("encoder.conv_out.weight", shape: [2 * config.latentChannels, b.last!, 3, 3, 3]),
                                  bias: try ws.take("encoder.conv_out.bias"), stride: (1, 1), padding: (1, 1, 1), dtype: dtype)

        decConvIn = CausalConv3d(name: "decoder.conv_in", weightPT: try ws.take("decoder.conv_in.weight", shape: [b.last!, config.latentChannels, 3, 3, 3]),
                                 bias: try ws.take("decoder.conv_in.bias"), stride: (1, 1), padding: (1, 1, 1), dtype: dtype)
        decMid = try MidBlock3D("decoder.mid_block", c: b.last!, cfg: config, ws: ws, dtype: dtype)
        let rev = Array(b.reversed())
        var ub: [UpBlock3D] = []
        c = rev[0]
        for (i, out) in rev.enumerated() {
            ub.append(try UpBlock3D(i, cin: c, cout: out, cfg: config, ws: ws, dtype: dtype)); c = out
        }
        upBlocks = ub
        decNormOut = FrameGroupNorm(weight: try ws.take("decoder.conv_norm_out.weight"), bias: try ws.take("decoder.conv_norm_out.bias"), groups: config.groups, eps: config.eps, dtype: dtype)
        decConvOut = CausalConv3d(name: "decoder.conv_out", weightPT: try ws.take("decoder.conv_out.weight", shape: [3, rev.last!, 3, 3, 3]),
                                  bias: try ws.take("decoder.conv_out.bias"), stride: (1, 1), padding: (1, 1, 1), dtype: dtype)
        try ws.finish()
    }

    public static func load(from url: URL, config: VAEConfig = VAEConfig(), dtype: DType = .float16) throws -> SeedVR2VAE {
        try SeedVR2VAE(weights: try WeightStore(safetensors: url), config: config, dtype: dtype)
    }

    private var allConvs: [CausalConv3d] {
        var c: [CausalConv3d] = [decConvIn, decConvOut] + decMid.convs + upBlocks.flatMap { $0.convs }
        if encoderLoaded { c += [convIn, encConvOut] + downBlocks.flatMap { $0.convs } + encMid.convs }
        return c
    }

    /// Drops the encoder weights (the decoder stays). Call after the last encode of a job so the memory is free for the DiT.
    public func releaseEncoder() {
        guard encoderLoaded else { return }
        convIn = nil; downBlocks = nil; encMid = nil; encNormOut = nil; encConvOut = nil
        encoderLoaded = false
        Memory.clearCache()
    }

    func resetMemory() { for c in allConvs { c.resetMemory() } }

    // MARK: encoder

    func encodeSlice(_ x: MLXArray, _ state: MemoryState) -> MLXArray {
        var h: MLXArray
        if VAEOptions.frameWise {
            // Full-resolution head, one frame at a time: conv_in, block 0, resnets of block 1 (every conv
            // is 3-tap causal with a cache, so frame-wise execution equals slice-wise exactly).
            var frames: [MLXArray] = []
            var first = state != .active
            for f in 0 ..< x.dim(1) {
                let st: MemoryState = first ? .initializing : .active
                first = false
                var y = convIn(x[0..., f ..< (f + 1)], st)
                y = downBlocks[0](y, st)
                y = downBlocks[1].resnetsOnly(y, st)
                eval(y)
                frames.append(y)
            }
            h = concatenated(frames, axis: 1)
            if let d = downBlocks[1].down { h = d(h, state) }
            eval(h)
            for b in downBlocks.dropFirst(2) { h = b(h, state); if !VAEOptions.profile { eval(h) } }
        } else {
            h = prof("encoder.conv_in", { convIn(x, state) }, sync: { eval($0) })
            for b in downBlocks { h = b(h, state); if !VAEOptions.profile { eval(h) } }
        }
        h = encMid(h, state)
        h = prof("encoder.norm_out", { encNormOut(h, silu: true) }, sync: { eval($0) })
        return prof("encoder.conv_out", { encConvOut(h, state) }, sync: { eval($0) })
    }

    /// x: [1, T, H, W, 3] in [-1, 1] (T = 4n+1; H, W multiples of 8) -> posterior mean [1, T', H/8, W/8, 16]
    /// (the raw VAE latent: no scaling factor applied; use `scaleLatent`).
    public func encodeUntiled(_ x: MLXArray) throws -> MLXArray {
        let x = x.asType(dtype)
        let t = x.dim(1)
        let split = cfg.sliceFrames
        var outs: [MLXArray] = []
        if t - 1 > split {
            resetMemory()
            var s = 1
            var idx = 0
            let nSlices = (t - 1 + split - 1) / split
            while s < t {
                let e = min(s + split, t)
                let chunk = idx == 0 ? concatenated([x[0..., 0 ..< 1], x[0..., s ..< e]], axis: 1) : x[0..., s ..< e]
                let h = encodeSlice(chunk, idx == 0 ? .initializing : .active)
                eval(h)
                outs.append(h[0..., 0..., 0..., 0..., 0 ..< cfg.latentChannels])
                eval(outs[outs.count - 1])
                idx += 1
                try onSlice?("encode", idx, nSlices)
                s = e
            }
            resetMemory()
        } else {
            let h = encodeSlice(x, .disabled)
            outs.append(h[0..., 0..., 0..., 0..., 0 ..< cfg.latentChannels])
        }
        let z = outs.count == 1 ? outs[0] : concatenated(outs, axis: 1)
        eval(z)
        return z
    }

    // MARK: decoder

    func decodeSlice(_ z: MLXArray, _ state: MemoryState) -> MLXArray {
        var h = prof("decoder.conv_in", { decConvIn(z, state) }, sync: { eval($0) })
        h = decMid(h, state)
        if VAEOptions.frameWise {
            // Blocks 0-1 resnets at <= 1/4 resolution run per slice; everything from the second upsampler
            // on (the full-resolution tail) runs one output frame at a time.
            func trace(_ what: String) {
                if ProcessInfo.processInfo.environment["QVU_TRACE"] != nil { eval(h); print("  [trace] \(what): active \(Memory.activeMemory / 1_000_000) MB peak \(Memory.peakMemory / 1_000_000) MB") }
            }
            trace("after mid")
            h = upBlocks[0](h, state)
            eval(h)
            trace("after up0")
            h = upBlocks[1].resnetsOnly(h, state)
            trace("after up1 resnets")
            let up1 = upBlocks[1]
            var outs: [MLXArray] = []
            var first = state != .active
            for f in 0 ..< h.dim(1) {
                let ex = up1.expand(h[0..., f ..< (f + 1)], dropHead: state != .active && f == 0)
                for k in 0 ..< ex.dim(1) {
                    let st: MemoryState = first ? .initializing : .active
                    first = false
                    var y = up1.conv!(ex[0..., k ..< (k + 1)], st)
                    if ProcessInfo.processInfo.environment["QVU_TRACE"] != nil && outs.count < 2 { eval(y); print("  [trace] frame \(outs.count) after up1.conv: active \(Memory.activeMemory / 1_000_000) MB peak \(Memory.peakMemory / 1_000_000) MB") }
                    for b in upBlocks.dropFirst(2) { y = b(y, st) }
                    y = decNormOut(y, silu: true)
                    y = decConvOut(y, st)
                    eval(y)
                    outs.append(y)
                }
            }
            return concatenated(outs, axis: 1)
        }
        for b in upBlocks { h = b(h, state); if !VAEOptions.profile { eval(h) } }
        h = prof("decoder.norm_out", { decNormOut(h, silu: true) }, sync: { eval($0) })
        return prof("decoder.conv_out", { decConvOut(h, state) }, sync: { eval($0) })
    }

    /// z: [1, T', h, w, 16] raw latent (already divided by the scaling factor) -> [1, T, 8h, 8w, 3].
    public func decodeUntiled(_ z: MLXArray) throws -> MLXArray {
        let z = z.asType(dtype)
        let t = z.dim(1)
        let split = max(1, cfg.sliceFrames / 4)
        var outs: [MLXArray] = []
        if t - 1 > split {
            resetMemory()
            var s = 1
            var idx = 0
            let nSlices = (t - 1 + split - 1) / split
            while s < t {
                let e = min(s + split, t)
                let chunk = idx == 0 ? concatenated([z[0..., 0 ..< 1], z[0..., s ..< e]], axis: 1) : z[0..., s ..< e]
                let h = decodeSlice(chunk, idx == 0 ? .initializing : .active)
                eval(h)
                outs.append(h)
                idx += 1
                try onSlice?("decode", idx, nSlices)
                s = e
            }
            resetMemory()
        } else {
            outs.append(decodeSlice(z, .disabled))
        }
        let y = outs.count == 1 ? outs[0] : concatenated(outs, axis: 1)
        eval(y)
        return y
    }

    // MARK: latent scaling (numz infer.py: (z - shift) * scale on encode, z / scale + shift on decode)

    public func scaleLatent(_ z: MLXArray) -> MLXArray { (z - cfg.shiftingFactor) * cfg.scalingFactor }
    public func unscaleLatent(_ z: MLXArray) -> MLXArray { z / cfg.scalingFactor + cfg.shiftingFactor }
}
