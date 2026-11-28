import Foundation
import MLX
import MLXFast
import MLXNN

/// numz `MemoryState`: how a causal conv treats its temporal cache for this call.
public enum MemoryState {
    case disabled       // no cache kept (whole clip in one call)
    case initializing   // first slice: pad with replicated first frame, then store the cache
    case active         // later slices: prepend the cache from the previous slice
}

public enum ConvMode: Sendable {
    case conv3d         // one MLX conv3d call
    case perTap2D       // kt conv2d calls (frames folded into the batch), accumulated
}

public enum VAEOptions {
    nonisolated(unsafe) public static var convMode: ConvMode = .conv3d
    nonisolated(unsafe) public static var computeDType: DType = .float16
    /// Per-layer wall-clock profiling (adds eval() syncs).
    nonisolated(unsafe) public static var fusedNorm = true
    /// Run the full-resolution part of the network one frame at a time (bounds activation memory).
    nonisolated(unsafe) public static var frameWise = true
    nonisolated(unsafe) public static var profile = false
    nonisolated(unsafe) public static var profileTable: [String: Double] = [:]
    nonisolated(unsafe) public static var profilePeak: [String: Double] = [:]
}

@inline(__always) func ownedCopy(_ a: MLXArray) -> MLXArray {
    // Slices are views that keep the parent buffer alive; multiply forces a fresh buffer.
    a * MLXArray(1, dtype: a.dtype)
}

func prof<T>(_ name: String, _ body: () -> T, sync: (T) -> Void) -> T {
    guard VAEOptions.profile else { return body() }
    let base = Memory.activeMemory
    Memory.peakMemory = 0
    let t0 = Date()
    let r = body()
    sync(r)
    VAEOptions.profileTable[name, default: 0] += Date().timeIntervalSince(t0)
    VAEOptions.profilePeak[name] = max(VAEOptions.profilePeak[name] ?? 0, Double(Memory.peakMemory - base) / 1e9)
    return r
}

/// Causal-in-time 3D convolution on NDHWC tensors, with numz's `InflatedCausalConv3d` cache semantics.
///
/// numz keeps `temporal_padding * 2` replicated first frames at the start of a clip (no future
/// leakage) and, between temporal slices, the last `kt - st` input frames of the previous slice.
public final class CausalConv3d {
    public let weight: MLXArray        // [O, kt, kh, kw, I] (MLX layout)
    public let bias: MLXArray
    let kt: Int, kh: Int, kw: Int
    let st: Int, ss: Int
    let ph: Int, pw: Int
    let tPad: Int                      // numz temporal_padding (before the *2)
    let padRightBottom: Bool           // numz Downsample3D F.pad(x, (0,1,0,1))
    var memory: MLXArray?
    let name: String

    /// - Parameter weightPT: PyTorch layout [O, I, kt, kh, kw].
    init(name: String, weightPT: MLXArray, bias: MLXArray, stride: (Int, Int), padding: (Int, Int, Int),
         padRightBottom: Bool = false, dtype: DType) {
        let s = weightPT.shape
        self.name = name
        self.weight = contiguous(weightPT.transposed(0, 2, 3, 4, 1).asType(dtype))
        self.bias = contiguous(bias.asType(dtype))
        kt = s[2]; kh = s[3]; kw = s[4]
        st = stride.0; ss = stride.1
        tPad = padding.0; ph = padding.1; pw = padding.2
        self.padRightBottom = padRightBottom
    }

    public func resetMemory() { memory = nil }

    func callAsFunction(_ x: MLXArray, _ state: MemoryState) -> MLXArray {
        if state != .active { memory = nil }
        var full = x
        if let m = memory {
            full = concatenated([m, full], axis: 1)
        } else if tPad > 0 {
            full = concatenated([repeated(full[0..., 0 ..< 1], count: tPad * 2, axis: 1), full], axis: 1)
        }
        let cacheSize = kt - st
        if state != .disabled && cacheSize > 0 {
            let n = full.dim(1)
            let m = ownedCopy(full[0..., (n - cacheSize)...])
            asyncEval(m)       // materialise now: an unevaluated cache would pin the whole slice input
            memory = m
        }
        if padRightBottom {
            full = padded(full, widths: [IntOrPair(0), IntOrPair(0), IntOrPair((0, 1)), IntOrPair((0, 1)), IntOrPair(0)])
        }
        return conv(full)
    }

    private func conv(_ full: MLXArray) -> MLXArray {
        switch VAEOptions.convMode {
        case .conv3d:
            let y = conv3d(full, weight, stride: IntOrTriple((st, ss, ss)), padding: IntOrTriple((0, ph, pw)))
            return y + bias
        case .perTap2D:
            let n = full.dim(0), tf = full.dim(1), h = full.dim(2), w = full.dim(3), c = full.dim(4)
            let to = (tf - kt) / st + 1
            var acc: MLXArray? = nil
            for dt in 0 ..< kt {
                let slab = full[0..., .stride(from: dt, to: dt + (to - 1) * st + 1, by: st)]            // [N, To, H, W, C]
                let y = conv2d(slab.reshaped(n * to, h, w, c), weight[0..., dt], stride: IntOrPair(ss), padding: IntOrPair((ph, pw)))
                acc = acc.map { $0 + y } ?? y
            }
            let ho = acc!.dim(1), wo = acc!.dim(2), o = acc!.dim(3)
            return (acc! + bias).reshaped(n, to, ho, wo, o)
        }
    }
}

/// 1x1x1 conv without any temporal state (the upsampler's `upscale_conv`, resnet shortcuts) = a matmul.
public final class PointwiseConv {
    let weight: MLXArray   // [O, I]
    let bias: MLXArray
    init(weightPT: MLXArray, bias: MLXArray, dtype: DType) {
        weight = weightPT.reshaped(weightPT.dim(0), weightPT.dim(1)).transposed().asType(dtype)   // [I, O]
        self.bias = bias.asType(dtype)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { matmul(x, weight) + bias }
}

/// numz GroupNorm: statistics per frame over (H, W, channels-in-group), computed in float32.
public struct FrameGroupNorm {
    let weight: MLXArray
    let bias: MLXArray
    let groups: Int
    let eps: Float
    let dtype: DType

    public init(weight: MLXArray, bias: MLXArray, groups: Int, eps: Float, dtype: DType) {
        self.weight = weight.asType(.float32); self.bias = bias.asType(.float32)
        self.groups = groups; self.eps = eps; self.dtype = dtype
    }

    /// x: [1, T, H, W, C]
    public func callAsFunction(_ x: MLXArray, silu: Bool = false) -> MLXArray {
        if VAEOptions.fusedNorm {
            return groupNormFused(x, weight: weight, bias: bias, groups: groups, eps: eps, silu: silu)
        }
        let t = x.dim(1), h = x.dim(2), w = x.dim(3), c = x.dim(4)
        let cg = c / groups
        let xf = x.reshaped(t, h * w, groups, cg).asType(.float32)
        let mean = xf.mean(axes: [1, 3], keepDims: true)
        let xc = xf - mean
        let v = (xc * xc).mean(axes: [1, 3], keepDims: true)
        let scale = rsqrt(v + eps) * weight.reshaped(1, 1, groups, cg)
        let y = (xc * scale + bias.reshaped(1, 1, groups, cg)).asType(dtype).reshaped(1, t, h, w, c)
        return silu ? MLXNNSilu(y) : y
    }
}

func MLXNNSilu(_ x: MLXArray) -> MLXArray { x * sigmoid(x) }

public func silu(_ x: MLXArray) -> MLXArray { x * sigmoid(x) }

final class ResnetBlock3D {
    let norm1: FrameGroupNorm, norm2: FrameGroupNorm
    let conv1: CausalConv3d, conv2: CausalConv3d
    let shortcut: PointwiseConv?
    let name: String

    init(_ p: String, cin: Int, cout: Int, cfg: VAEConfig, ws: WeightStore, dtype: DType) throws {
        name = p
        norm1 = FrameGroupNorm(weight: try ws.take("\(p).norm1.weight"), bias: try ws.take("\(p).norm1.bias"), groups: cfg.groups, eps: cfg.eps, dtype: dtype)
        norm2 = FrameGroupNorm(weight: try ws.take("\(p).norm2.weight"), bias: try ws.take("\(p).norm2.bias"), groups: cfg.groups, eps: cfg.eps, dtype: dtype)
        conv1 = CausalConv3d(name: "\(p).conv1", weightPT: try ws.take("\(p).conv1.weight", shape: [cout, cin, 3, 3, 3]), bias: try ws.take("\(p).conv1.bias"), stride: (1, 1), padding: (1, 1, 1), dtype: dtype)
        conv2 = CausalConv3d(name: "\(p).conv2", weightPT: try ws.take("\(p).conv2.weight", shape: [cout, cout, 3, 3, 3]), bias: try ws.take("\(p).conv2.bias"), stride: (1, 1), padding: (1, 1, 1), dtype: dtype)
        if cin != cout {
            shortcut = PointwiseConv(weightPT: try ws.take("\(p).conv_shortcut.weight", shape: [cout, cin, 1, 1, 1]), bias: try ws.take("\(p).conv_shortcut.bias"), dtype: dtype)
        } else { shortcut = nil }
    }

    func callAsFunction(_ x: MLXArray, _ state: MemoryState) -> MLXArray {
        var h = prof("\(name).norm1", { norm1(x, silu: true) }, sync: { eval($0) })
        h = prof("\(name).conv1", { conv1(h, state) }, sync: { eval($0) })
        h = prof("\(name).norm2", { norm2(h, silu: true) }, sync: { eval($0) })
        h = prof("\(name).conv2", { conv2(h, state) }, sync: { eval($0) })
        let s = shortcut.map { $0(x) } ?? x
        return s + h
    }

    var convs: [CausalConv3d] { [conv1, conv2] }
}

/// Spatial self-attention of the mid block: one head of width C, per frame, over H*W tokens.
final class MidAttention {
    let norm: FrameGroupNorm
    let wq: MLXArray, wk: MLXArray, wv: MLXArray, wo: MLXArray   // [I, O]
    let bq: MLXArray, bk: MLXArray, bv: MLXArray, bo: MLXArray
    /// Queries are processed in blocks so the score matrix stays small at large resolutions.
    var queryBlock = 4096

    init(_ p: String, c: Int, cfg: VAEConfig, ws: WeightStore, dtype: DType) throws {
        norm = FrameGroupNorm(weight: try ws.take("\(p).group_norm.weight"), bias: try ws.take("\(p).group_norm.bias"), groups: cfg.groups, eps: cfg.eps, dtype: dtype)
        func lin(_ n: String) throws -> (MLXArray, MLXArray) {
            (try ws.take("\(p).\(n).weight", shape: [c, c]).transposed().asType(dtype), try ws.take("\(p).\(n).bias").asType(dtype))
        }
        (wq, bq) = try lin("to_q"); (wk, bk) = try lin("to_k"); (wv, bv) = try lin("to_v"); (wo, bo) = try lin("to_out.0")
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let t = x.dim(1), h = x.dim(2), w = x.dim(3), c = x.dim(4)
        let n = norm(x).reshaped(t, h * w, c)
        let q = (matmul(n, wq) + bq).reshaped(t, 1, h * w, c)
        let k = (matmul(n, wk) + bk).reshaped(t, 1, h * w, c)
        let v = (matmul(n, wv) + bv).reshaped(t, 1, h * w, c)
        let scale = 1.0 / Float(c).squareRoot()
        var outs: [MLXArray] = []
        var s = 0
        while s < h * w {
            let e = min(s + queryBlock, h * w)
            outs.append(MLXFast.scaledDotProductAttention(queries: q[0..., 0..., s ..< e], keys: k, values: v, scale: scale, mask: nil))
            s = e
        }
        let a = (outs.count == 1 ? outs[0] : concatenated(outs, axis: 2)).reshaped(t, h * w, c)
        return x + (matmul(a, wo) + bo).reshaped(1, t, h, w, c)
    }
}

final class MidBlock3D {
    let res0: ResnetBlock3D, res1: ResnetBlock3D, attn: MidAttention
    init(_ p: String, c: Int, cfg: VAEConfig, ws: WeightStore, dtype: DType) throws {
        res0 = try ResnetBlock3D("\(p).resnets.0", cin: c, cout: c, cfg: cfg, ws: ws, dtype: dtype)
        attn = try MidAttention("\(p).attentions.0", c: c, cfg: cfg, ws: ws, dtype: dtype)
        res1 = try ResnetBlock3D("\(p).resnets.1", cin: c, cout: c, cfg: cfg, ws: ws, dtype: dtype)
    }
    func callAsFunction(_ x: MLXArray, _ state: MemoryState) -> MLXArray {
        var h = res0(x, state)
        h = prof("mid.attn", { attn(h) }, sync: { eval($0) })
        return res1(h, state)
    }
    var convs: [CausalConv3d] { res0.convs + res1.convs }
}

final class DownBlock3D {
    let resnets: [ResnetBlock3D]
    let down: CausalConv3d?
    init(_ i: Int, cin: Int, cout: Int, cfg: VAEConfig, ws: WeightStore, dtype: DType) throws {
        let p = "encoder.down_blocks.\(i)"
        var rs: [ResnetBlock3D] = []
        var c = cin
        for l in 0 ..< cfg.layersPerBlock {
            rs.append(try ResnetBlock3D("\(p).resnets.\(l)", cin: c, cout: cout, cfg: cfg, ws: ws, dtype: dtype)); c = cout
        }
        resnets = rs
        if i < cfg.blockOut.count - 1 {
            let temporal = cfg.temporalDownBlocks.contains(i)
            let kt = temporal ? 3 : 1
            down = CausalConv3d(name: "\(p).down", weightPT: try ws.take("\(p).downsamplers.0.conv.weight", shape: [cout, cout, kt, 3, 3]),
                                bias: try ws.take("\(p).downsamplers.0.conv.bias"), stride: (temporal ? 2 : 1, 2),
                                padding: (temporal ? 1 : 0, 0, 0), padRightBottom: true, dtype: dtype)
        } else { down = nil }
    }
    func resnetsOnly(_ x: MLXArray, _ state: MemoryState) -> MLXArray {
        var h = x
        for r in resnets { h = r(h, state); if !VAEOptions.profile { eval(h) } }
        return h
    }
    func callAsFunction(_ x: MLXArray, _ state: MemoryState) -> MLXArray {
        var h = resnetsOnly(x, state)
        if let d = down { h = prof(d.name, { d(h, state) }, sync: { eval($0) }) }
        return h
    }
    var convs: [CausalConv3d] { resnets.flatMap { $0.convs } + (down.map { [$0] } ?? []) }
}

final class UpBlock3D {
    let resnets: [ResnetBlock3D]
    let upscale: PointwiseConv?
    let conv: CausalConv3d?
    let temporalUp: Bool
    let channels: Int
    init(_ i: Int, cin: Int, cout: Int, cfg: VAEConfig, ws: WeightStore, dtype: DType) throws {
        let p = "decoder.up_blocks.\(i)"
        var rs: [ResnetBlock3D] = []
        var c = cin
        for l in 0 ..< cfg.layersPerBlock + 1 {
            rs.append(try ResnetBlock3D("\(p).resnets.\(l)", cin: c, cout: cout, cfg: cfg, ws: ws, dtype: dtype)); c = cout
        }
        resnets = rs
        channels = cout
        temporalUp = cfg.temporalUpBlocks.contains(i)
        if i < cfg.blockOut.count - 1 {
            let ratio = temporalUp ? 8 : 4
            upscale = PointwiseConv(weightPT: try ws.take("\(p).upsamplers.0.upscale_conv.weight", shape: [cout * ratio, cout, 1, 1, 1]),
                                    bias: try ws.take("\(p).upsamplers.0.upscale_conv.bias"), dtype: dtype)
            conv = CausalConv3d(name: "\(p).up", weightPT: try ws.take("\(p).upsamplers.0.conv.weight", shape: [cout, cout, 3, 3, 3]),
                                bias: try ws.take("\(p).upsamplers.0.conv.bias"), stride: (1, 1), padding: (1, 1, 1), dtype: dtype)
        } else { upscale = nil; conv = nil }
    }

    func resnetsOnly(_ x: MLXArray, _ state: MemoryState) -> MLXArray {
        var h = x
        for r in resnets { h = r(h, state); if !VAEOptions.profile { eval(h) } }
        return h
    }

    /// 1x1 channel expansion + pixel shuffle: [1, T, H, W, C] -> [1, T*z, 2H, 2W, C] (z = 2 when temporal).
    /// `dropHead`: numz remove_head (keep output frame 0, drop frame 1 of the first latent frame).
    func expand(_ h: MLXArray, dropHead: Bool) -> MLXArray {
        let t = h.dim(1), hh = h.dim(2), ww = h.dim(3)
        let z = temporalUp ? 2 : 1
        // channel index = (x, y, z, c), c fastest -> [T, z, H, x, W, y, c]
        var y = upscale!(h).reshaped(1, t, hh, ww, 2, 2, z, channels)
        y = y.transposed(0, 1, 6, 2, 4, 3, 5, 7)    // [1, T, z, H, x, W, y, c]
        y = y.reshaped(1, t * z, hh * 2, ww * 2, channels)
        if temporalUp && dropHead {
            y = concatenated([y[0..., 0 ..< 1], y[0..., 2...]], axis: 1)
        }
        return y
    }

    func callAsFunction(_ x: MLXArray, _ state: MemoryState) -> MLXArray {
        var h = resnetsOnly(x, state)
        guard let conv = conv else { return h }
        h = prof("\(conv.name).pixshuffle", { expand(h, dropHead: state != .active) }, sync: { eval($0) })
        return prof(conv.name, { conv(h, state) }, sync: { eval($0) })
    }
    var convs: [CausalConv3d] { resnets.flatMap { $0.convs } + (conv.map { [$0] } ?? []) }
}
