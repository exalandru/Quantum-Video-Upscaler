import Foundation

/// NaDiT (SeedVR2 7B / 3B) hyper-parameters. Defaults are the 7B ones (`configs_7b/main.yaml`); `DiTConfig.b3` is `configs_3b/main.yaml`.
public struct DiTConfig: Sendable {
    public var dim = 3072
    public var heads = 24
    public var headDim = 128
    public var layers = 36
    public var mlpRatio = 4
    public var txtInDim = 5120
    public var vidInChannels = 33          // 16 noise + 16 condition + 1 mask
    public var vidOutChannels = 16
    public var patch = (1, 2, 2)
    public var window = (4, 3, 3)
    /// Layers `< mmLayers` have separate video / text weights, the rest one shared set (`.all.`).
    public var mmLayers = 36
    /// 3B: SwiGLU MLP (proj_in_gate, proj_in, proj_out, no biases), hidden = 256 * ceil(int(2 * dim * ratio / 3) / 256).
    public var swiglu = false
    /// 3B (`rope_type: mmrope3d`): the text tokens are rotated as well and the video time axis is offset by the text length;
    /// 'lang' frequencies (theta 10000) with integer positions instead of the 7B's 'pixel' frequencies on [-1, 1].
    public var ropeOnText = false
    /// 3B (`vid_out_norm: fusedrms` + AdaSingle 'out'): RMSNorm with weight and shift/scale modulation before the output projection.
    public var outputNorm = false
    /// 3B: the last block does not process the text stream (its text output is never used).
    public var lastLayerVideoOnly = false
    public var eps: Float = 1e-5
    public var embDim: Int { 6 * dim }
    public var mlpHidden: Int {
        if !swiglu { return dim * mlpRatio }
        let h = Int(Double(2 * dim * mlpRatio) / 3)
        return 256 * ((h + 255) / 256)
    }
    public func isShared(layer: Int) -> Bool { layer >= mmLayers }
    /// Even layers use plain 720p-relative windows, odd layers the half-window-shifted ones.
    public func shifted(layer: Int) -> Bool { layer % 2 == 1 }
    public init() {}

    public static let b7 = DiTConfig()
    /// SeedVR2 3B (numz `configs_3b/main.yaml`).
    public static let b3: DiTConfig = {
        var c = DiTConfig()
        c.dim = 2560; c.heads = 20; c.layers = 32; c.mmLayers = 10
        c.swiglu = true; c.ropeOnText = true; c.outputNorm = true; c.lastLayerVideoOnly = true
        return c
    }()
    /// Config of a model name as used in stage jobs: "3b", "7b", "7b_sharp".
    public static func forModel(_ name: String) -> DiTConfig { name == "3b" ? .b3 : .b7 }
}

/// Every checkpoint key the DiT consumes (PyTorch naming): 1128 for the 7B, 635 for the 3B.
public func ditExpectedKeys(_ c: DiTConfig = DiTConfig()) -> [String] {
    var ks: [String] = []
    for l in 0 ..< c.layers {
        let p = "blocks.\(l)"
        for s in (c.isShared(layer: l) ? ["all"] : ["vid", "txt"]) {
            for n in ["attn_gate", "attn_scale", "attn_shift", "mlp_gate", "mlp_scale", "mlp_shift"] { ks.append("\(p).ada.\(s).\(n)") }
            ks.append("\(p).attn.norm_k.\(s).weight")
            ks.append("\(p).attn.norm_q.\(s).weight")
            ks += ["\(p).attn.proj_out.\(s).bias", "\(p).attn.proj_out.\(s).weight", "\(p).attn.proj_qkv.\(s).weight"]
            if c.swiglu {
                ks += ["\(p).mlp.\(s).proj_in.weight", "\(p).mlp.\(s).proj_in_gate.weight", "\(p).mlp.\(s).proj_out.weight"]
            } else {
                ks += ["\(p).mlp.\(s).proj_in.bias", "\(p).mlp.\(s).proj_in.weight", "\(p).mlp.\(s).proj_out.bias", "\(p).mlp.\(s).proj_out.weight"]
            }
        }
        ks.append("\(p).attn.rope.rope.freqs")
    }
    for n in ["emb_in.proj_hid", "emb_in.proj_in", "emb_in.proj_out", "txt_in", "vid_in.proj", "vid_out.proj"] {
        ks += ["\(n).bias", "\(n).weight"]
    }
    if c.outputNorm { ks += ["vid_out_ada.out_scale", "vid_out_ada.out_shift", "vid_out_norm.weight"] }
    return ks
}
