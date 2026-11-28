import Foundation
import MLX
import MLXRandom

/// SeedVR2 one-step video restoration on already prepared frames:
/// VAE encode -> condition -> one DiT step (x0 = noise - v) -> VAE decode.
///
/// Input/output frames are channels-last [1, T, H, W, 3] in [-1, 1]; H and W are multiples of 16 and
/// T = 4n+1 (numz pads to those before this point). Colour correction and resizing stay outside.
public final class SeedVR2Pipeline {
    public struct Stats {
        public var encodeSeconds = 0.0, ditSeconds = 0.0, decodeSeconds = 0.0
        public var encodePeakGB = 0.0, ditPeakGB = 0.0, decodePeakGB = 0.0
    }
    public let vae: SeedVR2VAE
    public let dit: SeedVR2DiT
    public var tile: TileConfig? = TileConfig()
    public var stats = Stats()

    public init(vae: SeedVR2VAE, dit: SeedVR2DiT) { self.vae = vae; self.dit = dit }

    static func gb(_ b: Int) -> Double { Double(b) / 1e9 }

    /// - Parameters:
    ///   - noise: the DiT's initial noise [T'*h*w, 16] (pass numz's for like-for-like parity); when nil it is drawn
    ///     from MLX's RNG with `seed` (not bit-identical to torch's).
    ///   - txt: positive text embedding [L, 5120] (numz `pos_emb.pt`).
    public func run(video x: MLXArray, txt: MLXArray, noise: MLXArray? = nil, seed: UInt64 = 42) throws -> MLXArray {
        // 1. encode
        Memory.peakMemory = 0
        var t0 = Date()
        let z = try vae.encode(x, tile: tile)                            // [1, T', h, w, 16] raw
        let lat = vae.scaleLatent(z)
        eval(lat)
        stats.encodeSeconds = Date().timeIntervalSince(t0); stats.encodePeakGB = Self.gb(Memory.peakMemory)
        Memory.clearCache()

        // 2. DiT
        Memory.peakMemory = 0
        t0 = Date()
        let (tt, hh, ww) = (lat.dim(1), lat.dim(2), lat.dim(3))
        let n = tt * hh * ww
        let latTok = lat.reshaped(n, vae.cfg.latentChannels)
        let nz: MLXArray
        if let given = noise { nz = given.asType(dit.computeDType) } else {
            MLXRandom.seed(seed)
            nz = MLXRandom.normal([n, vae.cfg.latentChannels], dtype: dit.computeDType)
        }
        let cond = concatenated([latTok.asType(dit.computeDType), MLXArray.ones([n, 1], dtype: dit.computeDType)], axis: -1)
        let outTok = try dit.denoiseOneStep(noise: nz, condition: cond, shape: (tt, hh, ww), txt: txt)
        eval(outTok)
        stats.ditSeconds = Date().timeIntervalSince(t0); stats.ditPeakGB = Self.gb(Memory.peakMemory)
        Memory.clearCache()

        // 3. decode
        Memory.peakMemory = 0
        t0 = Date()
        let zOut = vae.unscaleLatent(outTok.reshaped(1, tt, hh, ww, vae.cfg.latentChannels))
        let y = try vae.decode(zOut, tile: tile)
        eval(y)
        stats.decodeSeconds = Date().timeIntervalSince(t0); stats.decodePeakGB = Self.gb(Memory.peakMemory)
        Memory.clearCache()
        return y
    }
}
