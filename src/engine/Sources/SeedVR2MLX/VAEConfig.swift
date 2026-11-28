/// SeedVR2 video VAE (numz `video_vae_v3`, s8_c16_t4): 8x spatial, 4x temporal, 16 latent channels.
public struct VAEConfig: Sendable {
    public var blockOut: [Int] = [128, 256, 512, 512]
    public var inChannels = 3
    public var latentChannels = 16
    public var layersPerBlock = 2          // encoder; decoder uses layersPerBlock + 1
    public var groups = 32
    public var eps: Float = 1e-6
    public var temporalScaleNum = 2        // number of temporal 2x stages
    public var scalingFactor: Float = 0.9152
    public var shiftingFactor: Float = 0.0
    /// numz slicing: first slice = 1 + sliceFrames frames, then sliceFrames frames per slice.
    public var sliceFrames = 4
    public init() {}

    public var temporalDownBlocks: Set<Int> {   // encoder blocks whose downsampler halves time
        Set((0 ..< blockOut.count - 1).filter { $0 >= blockOut.count - temporalScaleNum - 1 })
    }
    public var temporalUpBlocks: Set<Int> {     // decoder blocks whose upsampler doubles time
        Set((0 ..< blockOut.count - 1).filter { $0 < temporalScaleNum })
    }
}

/// Every checkpoint key the VAE consumes, in PyTorch naming. The loader asserts the checkpoint holds
/// exactly this set (see VAEWeightKeysTests).
public func vaeExpectedKeys(_ c: VAEConfig = VAEConfig()) -> [String] {
    var ks: [String] = []
    func conv(_ p: String) { ks += ["\(p).weight", "\(p).bias"] }
    func norm(_ p: String) { ks += ["\(p).weight", "\(p).bias"] }
    func resnet(_ p: String, cin: Int, cout: Int) {
        norm("\(p).norm1"); conv("\(p).conv1"); norm("\(p).norm2"); conv("\(p).conv2")
        if cin != cout { conv("\(p).conv_shortcut") }
    }
    func mid(_ p: String) {
        resnet("\(p).resnets.0", cin: c.blockOut.last!, cout: c.blockOut.last!)
        resnet("\(p).resnets.1", cin: c.blockOut.last!, cout: c.blockOut.last!)
        let a = "\(p).attentions.0"
        norm("\(a).group_norm")
        for n in ["to_q", "to_k", "to_v", "to_out.0"] { ks += ["\(a).\(n).weight", "\(a).\(n).bias"] }
    }
    conv("encoder.conv_in")
    var ch = c.blockOut[0]
    for (i, out) in c.blockOut.enumerated() {
        var cin = ch
        for l in 0 ..< c.layersPerBlock {
            resnet("encoder.down_blocks.\(i).resnets.\(l)", cin: cin, cout: out); cin = out
        }
        if i < c.blockOut.count - 1 { conv("encoder.down_blocks.\(i).downsamplers.0.conv") }
        ch = out
    }
    mid("encoder.mid_block")
    norm("encoder.conv_norm_out"); conv("encoder.conv_out")

    conv("decoder.conv_in")
    mid("decoder.mid_block")
    let rev = Array(c.blockOut.reversed())
    ch = rev[0]
    for (i, out) in rev.enumerated() {
        var cin = ch
        for l in 0 ..< c.layersPerBlock + 1 {
            resnet("decoder.up_blocks.\(i).resnets.\(l)", cin: cin, cout: out); cin = out
        }
        if i < rev.count - 1 {
            conv("decoder.up_blocks.\(i).upsamplers.0.conv")
            conv("decoder.up_blocks.\(i).upsamplers.0.upscale_conv")
        }
        ch = out
    }
    norm("decoder.conv_norm_out"); conv("decoder.conv_out")
    return ks
}
