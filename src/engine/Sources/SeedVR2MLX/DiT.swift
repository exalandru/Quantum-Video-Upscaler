import Foundation
import MLX
import MLXFast
import MLXNN

/// Linear layer over weights `[out, in]`, dense or MLX affine-quantised (q8 / q6, packed U32 + scales + biases).
public final class DLinear {
    var weight: MLXArray
    var bias: MLXArray?
    var scales: MLXArray?
    var qbiases: MLXArray?
    var bits = 0, groupSize = 0

    init(weight: MLXArray, bias: MLXArray?) { self.weight = weight; self.bias = bias }

    public var isQuantized: Bool { scales != nil }

    public func quantize(bits: Int, groupSize: Int = 64) {
        let q = quantized(weight, groupSize: groupSize, bits: bits)
        weight = q.wq; scales = q.scales; qbiases = q.biases
        self.bits = bits; self.groupSize = groupSize
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var y: MLXArray
        if let s = scales {
            y = quantizedMM(x, weight, scales: s, biases: qbiases, transpose: true, groupSize: groupSize, bits: bits)
        } else {
            y = matmul(x, weight.transposed())
        }
        if let b = bias { y = y + b }
        return y
    }
}

/// vid / txt pair of weights (SeedVR2 "MM" modules).
struct MMLinear {
    let vid: DLinear, txt: DLinear
}

/// Per-stream AdaSingle parameters: learned shift/scale/gate added to the time-embedding projections.
struct AdaParams {
    let shift: [MLXArray]   // [attn, mlp] each [dim]
    let scale: [MLXArray]
    let gate: [MLXArray]
}

final class DiTBlock {
    let adaVid: AdaParams, adaTxt: AdaParams
    let qkv: MMLinear, out: MMLinear
    let normQ: (vid: MLXArray, txt: MLXArray), normK: (vid: MLXArray, txt: MLXArray)
    let mlpIn: MMLinear, mlpOut: MMLinear
    /// SwiGLU gate projection (3B only).
    let mlpGate: MMLinear?
    let layer: Int
    /// One weight set for both streams (3B layers >= mm_layers): vid and txt hold the same objects.
    let shared: Bool
    let ropeFreqs: MLXArray

    init(layer: Int, ws: WeightStore, cfg: DiTConfig, dtype: DType) throws {
        self.layer = layer
        let p = "blocks.\(layer)"
        let isShared = cfg.isShared(layer: layer)
        shared = isShared
        let sv = isShared ? "all" : "vid", st = isShared ? "all" : "txt"
        func ada(_ s: String) throws -> AdaParams {
            func v(_ n: String) throws -> MLXArray { try ws.take("\(p).ada.\(s).\(n)", shape: [cfg.dim]).asType(dtype) }
            return AdaParams(shift: [try v("attn_shift"), try v("mlp_shift")], scale: [try v("attn_scale"), try v("mlp_scale")],
                             gate: [try v("attn_gate"), try v("mlp_gate")])
        }
        adaVid = try ada(sv); adaTxt = isShared ? adaVid : try ada(st)
        func lin(_ name: String, _ o: Int, _ i: Int, bias: Bool) throws -> DLinear {
            let b = bias ? try ws.take("\(name).bias", shape: [o]).asType(dtype) : nil
            if ws.has("\(name).scales") {          // converted checkpoint (`qvu-engine convert`): packed weight + scales + biases
                let packed = try ws.take("\(name).weight")
                let l = DLinear(weight: packed, bias: b)
                l.scales = try ws.take("\(name).scales").asType(dtype)
                l.qbiases = try ws.take("\(name).biases").asType(dtype)
                l.bits = packed.dim(1) * 32 / i
                l.groupSize = i / l.scales!.dim(1)
                precondition(packed.dim(0) == o, "quantised weight rows \(packed.dim(0)) != \(o)")
                return l
            }
            return DLinear(weight: try ws.take("\(name).weight", shape: [o, i]).asType(dtype), bias: b)
        }
        /// vid / txt weights of one module (the same object twice when shared).
        func pair(_ path: String, _ o: Int, _ i: Int, bias: Bool) throws -> MMLinear {
            let v = try lin("\(p).\(path).\(sv)", o, i, bias: bias)
            return MMLinear(vid: v, txt: isShared ? v : try lin("\(p).\(path).\(st)", o, i, bias: bias))
        }
        let d = cfg.dim, inner = cfg.heads * cfg.headDim, hid = cfg.mlpHidden
        qkv = try pair("attn.proj_qkv", 3 * inner, d, bias: false)
        out = try pair("attn.proj_out", d, inner, bias: true)
        func norm(_ n: String) throws -> (MLXArray, MLXArray) {
            let v = try ws.take("\(p).attn.\(n).\(sv).weight", shape: [cfg.headDim]).asType(dtype)
            return (v, isShared ? v : try ws.take("\(p).attn.\(n).\(st).weight", shape: [cfg.headDim]).asType(dtype))
        }
        let nq = try norm("norm_q"), nk = try norm("norm_k")
        normQ = (nq.0, nq.1); normK = (nk.0, nk.1)
        mlpIn = try mlpPair("mlp", hid, d, bias: !cfg.swiglu, name: "proj_in", lin: lin, shared: isShared, sv: sv, st: st, p: p)
        mlpGate = cfg.swiglu ? try mlpPair("mlp", hid, d, bias: false, name: "proj_in_gate", lin: lin, shared: isShared, sv: sv, st: st, p: p) : nil
        mlpOut = try mlpPair("mlp", d, hid, bias: !cfg.swiglu, name: "proj_out", lin: lin, shared: isShared, sv: sv, st: st, p: p)
        ropeFreqs = try ws.take("\(p).attn.rope.rope.freqs")    // 7B: recomputed (and checked) in Rope3D; 3B: used as is (RopeMM)
    }

    /// Distinct Linear objects (a shared layer lists each once, so quantisation never runs twice on the same weight).
    var linears: [DLinear] {
        var seen = Set<ObjectIdentifier>(), out: [DLinear] = []
        for l in [qkv.vid, qkv.txt, self.out.vid, self.out.txt, mlpIn.vid, mlpIn.txt, mlpGate?.vid, mlpGate?.txt, mlpOut.vid, mlpOut.txt].compactMap({ $0 }) where seen.insert(ObjectIdentifier(l)).inserted { out.append(l) }
        return out
    }
}

private func mlpPair(_ path: String, _ o: Int, _ i: Int, bias: Bool, name: String, lin: (String, Int, Int, Bool) throws -> DLinear,
                  shared: Bool, sv: String, st: String, p: String) throws -> MMLinear {
    let v = try lin("\(p).\(path).\(sv).\(name)", o, i, bias)
    return MMLinear(vid: v, txt: shared ? v : try lin("\(p).\(path).\(st).\(name)", o, i, bias))
}

public final class SeedVR2DiT {
    public let cfg: DiTConfig
    let dtype: DType
    public var computeDType: DType { dtype }
    let blocks: [DiTBlock]
    let vidIn: DLinear, txtIn: DLinear, vidOut: DLinear
    let embIn: [DLinear]
    let rope: Rope3D
    /// 3B only: rotary embedding with text positions (`cfg.ropeOnText`).
    let ropeMM: RopeMM?
    /// 3B only: output RMSNorm weight and AdaSingle 'out' shift / scale.
    let outNorm: (weight: MLXArray, shift: MLXArray, scale: MLXArray)?
    var plans: [String: WindowPlan] = [:]
    var ropeTables: [String: (MLXArray, MLXArray)] = [:]
    var txtRopeTables: [Int: (MLXArray, MLXArray)] = [:]
    /// Called after each block with (index, count).
    public var onBlock: ((Int, Int) throws -> Void)?

    /// - Parameter ropeAngleDType: `.bfloat16` reproduces numz exactly (it holds the RoPE frequency buffer in
    ///   bf16 on MPS and so rounds positions, angles, cos and sin to bf16); `.float32` is exact RoPE math.
    public init(weights ws: WeightStore, config: DiTConfig = DiTConfig(), dtype: DType = .bfloat16, ropeAngleDType: DType = .bfloat16) throws {
        cfg = config; self.dtype = dtype
        func lin(_ n: String, _ o: Int, _ i: Int) throws -> DLinear {
            DLinear(weight: try ws.take("\(n).weight", shape: [o, i]).asType(dtype), bias: try ws.take("\(n).bias", shape: [o]).asType(dtype))
        }
        let d = config.dim
        vidIn = try lin("vid_in.proj", d, config.vidInChannels * config.patch.0 * config.patch.1 * config.patch.2)
        txtIn = try lin("txt_in", d, config.txtInDim)
        vidOut = try lin("vid_out.proj", config.vidOutChannels * config.patch.0 * config.patch.1 * config.patch.2, d)
        embIn = [try lin("emb_in.proj_in", d, 256), try lin("emb_in.proj_hid", d, d), try lin("emb_in.proj_out", config.embDim, d)]
        var bs: [DiTBlock] = []
        for l in 0 ..< config.layers { bs.append(try DiTBlock(layer: l, ws: ws, cfg: config, dtype: dtype)) }
        blocks = bs
        rope = Rope3D(headDim: config.headDim, angleDType: ropeAngleDType)
        ropeMM = config.ropeOnText ? RopeMM(freqs: bs[0].ropeFreqs, angleDType: ropeAngleDType) : nil
        if config.outputNorm {
            outNorm = (try ws.take("vid_out_norm.weight", shape: [d]).asType(dtype), try ws.take("vid_out_ada.out_shift", shape: [d]).asType(dtype),
                       try ws.take("vid_out_ada.out_scale", shape: [d]).asType(dtype))
        } else { outNorm = nil }
        try ws.finish()
    }

    public static func load(from url: URL, config: DiTConfig = DiTConfig(), dtype: DType = .bfloat16, ropeAngleDType: DType = .bfloat16) throws -> SeedVR2DiT {
        try SeedVR2DiT(weights: try WeightStore(safetensors: url), config: config, dtype: dtype, ropeAngleDType: ropeAngleDType)
    }

    /// Quantise every block Linear (not the embeddings / patch layers) to `bits` (8 or 4), group size 64.
    public func quantizeBlocks(bits: Int, groupSize: Int = 64) {
        for b in blocks { for l in b.linears { l.quantize(bits: bits, groupSize: groupSize) } }
    }

    // MARK: pieces (internal, individually tested)

    func timeEmbedding(_ t: Float) -> MLXArray {
        let half = 128
        let exponent = (0 ..< half).map { -Float(log(10000.0)) * Float($0) / Float(half) }
        let freqs = exp(MLXArray(exponent))
        let args = MLXArray([t]).expandedDimensions(axis: 1) * freqs.expandedDimensions(axis: 0)
        var e = concatenated([sin(args), cos(args)], axis: -1).asType(dtype)        // [1, 256]  (flip_sin_to_cos = False)
        e = silu(embIn[0](e))
        e = silu(embIn[1](e))
        return embIn[2](e)                                                           // [1, 6 * dim]
    }

    func windowPlan(t: Int, h: Int, w: Int, shifted: Bool) -> WindowPlan {
        let key = "\(t)x\(h)x\(w)-\(shifted)"
        if let p = plans[key] { return p }
        let p = makeWindowPlan(t: t, h: h, w: w, window: cfg.window, shifted: shifted)
        plans[key] = p
        return p
    }

    func ropeFor(_ shape: (t: Int, h: Int, w: Int), txtLen: Int) -> (MLXArray, MLXArray) {
        let key = "\(shape.t)x\(shape.h)x\(shape.w)|\(txtLen)"
        if let r = ropeTables[key] { return r }
        let r = ropeMM.map { $0.vidTables(t: shape.t, h: shape.h, w: shape.w, txtLen: txtLen) } ?? rope.tables(t: shape.t, h: shape.h, w: shape.w)
        ropeTables[key] = r
        return r
    }

    func txtRope(_ L: Int) -> (MLXArray, MLXArray) {
        if let r = txtRopeTables[L] { return r }
        let r = ropeMM!.txtTables(length: L)
        txtRopeTables[L] = r
        return r
    }

    func applyRope(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray { ropeMM?.apply(x, cos: cos, sin: sin) ?? rope.apply(x, cos: cos, sin: sin) }

    func rms(_ x: MLXArray, _ weight: MLXArray? = nil) -> MLXArray {
        MLXFast.rmsNorm(x, weight: weight ?? MLXArray.ones([x.dim(-1)], dtype: x.dtype), eps: cfg.eps)
    }

    func attention(vid: MLXArray, txt: MLXArray, block b: DiTBlock, plan: WindowPlan) -> (MLXArray, MLXArray) {
        let H = cfg.heads, D = cfg.headDim, L = txt.dim(0)
        let qkvVid = b.qkv.vid(vid)                                    // [N, 3*inner]
        let qkvTxt = b.qkv.txt(txt).reshaped(L, 3, H, D)
        var txtQ = rms(qkvTxt[0..., 0], b.normQ.txt), txtK = rms(qkvTxt[0..., 1], b.normK.txt)
        let txtV = qkvTxt[0..., 2]
        if cfg.ropeOnText {      // 3B: text tokens carry positions 0 ..< L
            let (tc, ts) = txtRope(L)
            txtQ = applyRope(txtQ.expandedDimensions(axis: 0), cos: tc, sin: ts)[0]
            txtK = applyRope(txtK.expandedDimensions(axis: 0), cos: tc, sin: ts)[0]
        }
        let tq = txtQ.transposed(1, 0, 2), tk = txtK.transposed(1, 0, 2), tv = txtV.transposed(1, 0, 2)    // [H, L, D]
        var vidOuts: [MLXArray] = []
        var txtAcc: MLXArray? = nil
        let scale = 1 / Float(D).squareRoot()
        for g in plan.groups {
            let Lg = g.length, W = g.count
            let x = take(qkvVid, g.tokenIndex, axis: 0).reshaped(W, Lg, 3, H, D)
            var q = rms(x[0..., 0..., 0], b.normQ.vid), k = rms(x[0..., 0..., 1], b.normK.vid)
            let v = x[0..., 0..., 2]
            let (cs, sn) = ropeFor(g.shape, txtLen: L)
            q = applyRope(q, cos: cs, sin: sn); k = applyRope(k, cos: cs, sin: sn)
            func withTxt(_ a: MLXArray, _ t: MLXArray) -> MLXArray {      // a: [W, Lg, H, D] -> [W, H, Lg+L, D]
                concatenated([a.transposed(0, 2, 1, 3), broadcast(t.expandedDimensions(axis: 0), to: [W, H, L, D])], axis: 2)
            }
            let o = MLXFast.scaledDotProductAttention(queries: withTxt(q, tq), keys: withTxt(k, tk), values: withTxt(v, tv), scale: scale, mask: nil)
            // o: [W, H, Lg+L, D]
            vidOuts.append(o[0..., 0..., 0 ..< Lg].transposed(0, 2, 1, 3).reshaped(W * Lg, H * D))
            let tpart = o[0..., 0..., Lg...].asType(.float32).sum(axis: 0)                    // [H, L, D]
            txtAcc = txtAcc.map { $0 + tpart } ?? tpart
        }
        let merged = vidOuts.count == 1 ? vidOuts[0] : concatenated(vidOuts, axis: 0)
        let vidAttn = take(merged, plan.inverse, axis: 0)
        let txtAttn = (txtAcc! / Float(plan.totalWindows)).asType(dtype).transposed(1, 0, 2).reshaped(L, H * D)
        return (b.out.vid(vidAttn), b.out.txt(txtAttn))
    }

    func block(_ b: DiTBlock, vid: MLXArray, txt: MLXArray, emb: MLXArray, plan: WindowPlan) -> (MLXArray, MLXArray) {
        let d = cfg.dim
        let e = emb.reshaped(d, 2, 3)                                  // "b (d l g) -> b d l g"
        func adaA(_ layer: Int) -> (shift: MLXArray, scale: MLXArray, gate: MLXArray) {
            (e[0..., layer, 0], e[0..., layer, 1], e[0..., layer, 2])
        }
        func adaIn(_ x: MLXArray, _ p: AdaParams, _ l: Int) -> MLXArray {
            let a = adaA(l)
            return x * (a.scale + p.scale[l]) + (a.shift + p.shift[l])
        }
        func adaOut(_ x: MLXArray, _ p: AdaParams, _ l: Int) -> MLXArray { x * (adaA(l).gate + p.gate[l]) }

        // 3B last block (numz `is_last_layer` -> `vid_only` on mlp_norm / mlp / ada): the text stream gets NO AdaSingle modulation
        // (neither in the attention nor in the MLP, which it skips), so its keys / values in that block are the plain RMS-normed text.
        let vidOnly = cfg.lastLayerVideoOnly && b.layer == cfg.layers - 1
        let vN = adaIn(rms(vid), b.adaVid, 0), tN = vidOnly ? rms(txt) : adaIn(rms(txt), b.adaTxt, 0)
        var (va, ta) = attention(vid: vN, txt: tN, block: b, plan: plan)
        va = adaOut(va, b.adaVid, 0) + vid
        ta = (vidOnly ? ta : adaOut(ta, b.adaTxt, 0)) + txt
        let vM = adaIn(rms(va), b.adaVid, 1)
        func mlp(_ x: MLXArray, _ i: DLinear, _ g: DLinear?, _ o: DLinear) -> MLXArray {
            if let g { return o(silu(g(x)) * i(x)) }                      // SwiGLU (3B)
            return o(geluApproximate(i(x)))
        }
        let vm = mlp(vM, b.mlpIn.vid, b.mlpGate?.vid, b.mlpOut.vid)
        if vidOnly {            // numz returns (txt_mlp + txt_attn) with txt_mlp = txt_attn: twice the residual; never used afterwards
            return (adaOut(vm, b.adaVid, 1) + va, ta + ta)
        }
        let tM = adaIn(rms(ta), b.adaTxt, 1)
        let tm = mlp(tM, b.mlpIn.txt, b.mlpGate?.txt, b.mlpOut.txt)
        return (adaOut(vm, b.adaVid, 1) + va, adaOut(tm, b.adaTxt, 1) + ta)
    }

    // MARK: forward

    /// Embedding stage: patch-in, text projection, time embedding. vid: [N, 33] latent tokens (T*H*W).
    public func embed(vid vidIn0: MLXArray, shape: (t: Int, h: Int, w: Int), txt txtIn0: MLXArray, timestep: Float)
        -> (vid: MLXArray, txt: MLXArray, emb: MLXArray) {
        let (T, Hh, Ww) = shape
        let (pt, ph, pw) = cfg.patch
        precondition(pt == 1 && Hh % ph == 0 && Ww % pw == 0)
        let H2 = Hh / ph, W2 = Ww / pw
        // patch-in: (T t)(H h)(W w) c -> T H W (t h w c)
        var vid = vidIn0.asType(dtype).reshaped(T, H2, ph, W2, pw, cfg.vidInChannels).transposed(0, 1, 3, 2, 4, 5)
            .reshaped(T * H2 * W2, ph * pw * cfg.vidInChannels)
        vid = self.vidIn(vid)
        let txt = txtIn(txtIn0.asType(dtype))
        let emb = timeEmbedding(timestep)
        eval(vid, txt, emb)
        return (vid, txt, emb)
    }

    /// One transformer block on patched tokens (`shape` is the *latent* grid, as for `embed`).
    public func runBlock(_ i: Int, vid: MLXArray, txt: MLXArray, emb: MLXArray, shape: (t: Int, h: Int, w: Int)) -> (vid: MLXArray, txt: MLXArray) {
        let plan = windowPlan(t: shape.t, h: shape.h / cfg.patch.1, w: shape.w / cfg.patch.2, shifted: cfg.shifted(layer: i))
        let r = block(blocks[i], vid: vid, txt: txt, emb: emb, plan: plan)
        eval(r.0, r.1)
        return (r.0, r.1)
    }

    /// Velocity prediction [N, 16] from the last block output.
    public func finish(vid: MLXArray, shape: (t: Int, h: Int, w: Int), emb: MLXArray? = nil) -> MLXArray {
        var v = vid
        if let on = outNorm {
            // 3B: RMSNorm(weight) then AdaSingle 'out' (mode in): the embedding is read as (dim, 2, 3) and its first layer is used
            // (checked against numz: 3e-3 relL2, bf16 noise).
            guard let emb else { preconditionFailure("the 3B output norm needs the time embedding") }
            let e = emb.reshaped(cfg.dim, 2, 3)
            v = rms(v, on.weight) * (e[0..., 0, 1] + on.scale) + (e[0..., 0, 0] + on.shift)
        }
        return unpatch(v, t: shape.t, h2: shape.h / cfg.patch.1, w2: shape.w / cfg.patch.2)
    }

    /// vid: [N, 33] = noise(16) ++ condition(17), N = T*H*W latent tokens (T, H, W = `shape`); txt: [L, 5120].
    /// Returns the velocity prediction [N, 16] in the same token order.
    public func forward(vid vidIn0: MLXArray, shape: (t: Int, h: Int, w: Int), txt txtIn0: MLXArray, timestep: Float) throws -> MLXArray {
        var (vid, txt, emb) = embed(vid: vidIn0, shape: shape, txt: txtIn0, timestep: timestep)
        for i in 0 ..< blocks.count {
            (vid, txt) = runBlock(i, vid: vid, txt: txt, emb: emb, shape: shape)
            try onBlock?(i + 1, blocks.count)
        }
        return finish(vid: vid, shape: shape, emb: emb)
    }

    func unpatch(_ vid: MLXArray, t T: Int, h2 H2: Int, w2 W2: Int) -> MLXArray {
        let (_, ph, pw) = cfg.patch
        let o = vidOut(vid)                                            // [N2, ph*pw*16]
        return o.reshaped(T, H2, W2, ph, pw, cfg.vidOutChannels).transposed(0, 1, 3, 2, 4, 5).reshaped(T * H2 * ph * W2 * pw, cfg.vidOutChannels)
    }

    /// One-step Euler of numz (`prediction_type v_lerp`, schedule lerp T=1000, t=1000 -> 0): x0 = x_T - v.
    public func denoiseOneStep(noise: MLXArray, condition: MLXArray, shape: (t: Int, h: Int, w: Int), txt: MLXArray) throws -> MLXArray {
        let v = try forward(vid: concatenated([noise, condition], axis: -1), shape: shape, txt: txt, timestep: 1000)
        return noise.asType(v.dtype) - v
    }
}
