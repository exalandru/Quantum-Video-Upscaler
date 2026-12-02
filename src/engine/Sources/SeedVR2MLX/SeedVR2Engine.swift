import Foundation
import MLX
import MLXRandom

/// The SeedVR2 stage on MLX: reads a `StageJob`, runs numz's batching (4n+1 padding, temporal overlap with Hann blending,
/// per-batch colour correction) with the MLX VAE + DiT, and writes the ProRes 4444 XQ intermediate.
///
/// Phase order mirrors numz (all VAE encodes, all DiT steps, all decodes) so each model is resident only while needed:
/// the VAE encoder is dropped after the last encode and the DiT before the first decode (unless `keepModelsLoaded`,
/// used by `--serve`, where the models stay for the next preview).
public final class SeedVR2Engine {
    public struct Summary {
        public var frames = 0, width = 0, height = 0
        public var seconds = 0.0, peakGB = 0.0
        public var batch = 0, overlap = 0
        public var encodeSeconds = 0.0, ditSeconds = 0.0, decodeSeconds = 0.0
        public var modelLoadSeconds = 0.0
        public var decodePhaseStartGB = 0.0
        public var encodePeakGB = 0.0, ditPeakGB = 0.0, decodePeakGB = 0.0
    }

    public var keepModelsLoaded = false
    /// Drop the DiT weights before the first VAE decode (default). Off only to measure what that saves (`QVU_MLX_KEEP_DIT=1`).
    public var freeDiTBeforeDecode = ProcessInfo.processInfo.environment["QVU_MLX_KEEP_DIT"] == nil
    public var tile: TileConfig? = TileConfig()
    public let events: EventSink
    public let cancel: CancelToken

    private var loadedKey: String?
    private var vae: SeedVR2VAE?
    private var dit: SeedVR2DiT?
    private var txt: MLXArray?

    /// Must run before the first MLX convolution: Winograd conv3d silently reserves 40-75 GB (not visible in MLX's peak counter).
    public static func configureMLX() {
        setenv("MLX_CONV_WINOGRAD", "0", 1)
    }

    /// Where frames come from: AVFoundation in production; the parity tests inject the golden decoded frames.
    public var source: FrameSource = MediaIO.source

    public init(events: EventSink, cancel: CancelToken = CancelToken()) {
        Self.configureMLX()
        self.events = events; self.cancel = cancel
        Memory.cacheLimit = 4 * 1024 * 1024 * 1024
    }

    public var modelsLoaded: Bool { vae != nil || dit != nil }

    public func unloadModels() {
        vae = nil; dit = nil; txt = nil; loadedKey = nil
        Memory.clearCache()
    }

    // MARK: run

    @discardableResult
    public func run(_ job: StageJob) throws -> Summary {
        guard job.stage == "seedvr2" else { throw EngineError("SeedVR2Engine runs the seedvr2 stage only (got \(job.stage))") }
        let started = Date()
        var sum = Summary()
        let files = try SeedWeights.resolve(job: job)
        try files.checkSizes()
        let precision = files.ditBits().map { "q\($0)" } ?? job.precision
        // The file identities (inode, size, modification time) are in the key: a model removed and installed again at the
        // same path must not run on the weights still in memory.
        func identity(_ u: URL) -> String {
            let a = try? FileManager.default.attributesOfItem(atPath: u.path)
            let mtime = (a?[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
            return "\(u.path)#\((a?[.systemFileNumber] as? NSNumber)?.uint64Value ?? 0)/\((a?[.size] as? NSNumber)?.int64Value ?? 0)/\(mtime)"
        }
        let key = [files.dit, files.vae, files.textPos].map(identity).joined(separator: "|")
        if let k = loadedKey, k != key { unloadModels() }

        let monitor = FootprintMonitor(events: events)
        monitor.start()
        var peak = 0.0
        defer { if peak == 0 { _ = monitor.finish() } }

        // 1. decode
        events.progress("decode", 0, 1)
        let info = try source.probe(job.input)
        var src: [Data] = []
        let expect = job.rangeCount > 0 ? job.rangeCount : info.frames
        try source.readFrames(job.input, info: info, start: job.rangeStart, count: job.rangeCount) { f in
            src.append(f)
            events.progress("decode", min(src.count, expect), expect)
            try cancel.check()
        }
        let T = src.count
        guard T > 0 else { throw EngineError("no frames decoded") }
        if job.rangeCount > 0 && T != job.rangeCount { throw EngineError("decoded \(T) frames, expected \(job.rangeCount)") }
        events.progress("decode", T, T)

        // 2. plan
        let short = SeedPlan.shortSide(spec: job.outputSpec, width: info.width, height: info.height)
        let rs = SeedPlan.resizeSize(width: info.width, height: info.height, short: short)
        let (tw, th) = (rs.w / 2 * 2, rs.h / 2 * 2)
        let (PW, PH) = (ImageOps.pad16(rs.w), ImageOps.pad16(rs.h))
        let want = SeedPlan.resolveBatch(choice: job.batch, frames: T, short: short)
        let plan = SeedPlan.batches(total: T, batch: want.batch, overlap: want.overlap)
        let ranges = plan.ranges, overlap = plan.overlap
        sum.batch = want.batch; sum.overlap = overlap
        let method = ColourCorrection.Method(rawValue: job.colour) ?? .lab
        // Overlapping batches process more frames than the shot has; progress is scaled so it ends at exactly T.
        let batchFrames = max(1, ranges.reduce(0) { $0 + $1.count })
        func scaled(_ n: Int) -> Int { min(T, n * T / batchFrames) }
        FileHandle.standardError.write(Data("engine: \(T) frames \(info.width)x\(info.height) -> \(tw)x\(th) (model input \(PW)x\(PH)), \(ranges.count) batch(es) of \(want.batch), overlap \(overlap), \(precision), colour \(job.colour), seed \(job.seed)\n".utf8))

        func modelFrames(_ idx: [Int], crop: Bool) -> MLXArray {
            var list: [MLXArray] = []
            list.reserveCapacity(idx.count)
            for i in idx {
                var f = ImageOps.modelFrame(rgb48: src[i], width: info.width, height: info.height, resized: (rs.w, rs.h), dtype: .float16)
                if crop && (PH != th || PW != tw) { f = f[0 ..< th, 0 ..< tw, 0...] }
                eval(f)
                list.append(f)
            }
            return stacked(list, axis: 0)
        }

        // models
        var t = Date()
        if vae == nil {
            vae = try SeedVR2VAE.load(from: files.vae, dtype: .float16)
            loadedKey = key
        }
        sum.modelLoadSeconds += Date().timeIntervalSince(t)
        let vae = self.vae!
        let tileEnc = SeedVR2VAE.tileCount(height: PH, width: PW, tile: tile, encode: true)

        // 3. VAE encode (all batches)
        t = Date()
        var latents: [MLXArray] = []
        var done = 0
        events.progress("vae_encode", 0, T)
        for r in ranges {
            try cancel.check()
            let idx = SeedPlan.paddedIndices(t: r.count).map { r.lowerBound + $0 }
            let x = modelFrames(idx, crop: false).expandedDimensions(axis: 0)
            var tilesDone = 0
            let before = done, count = r.count
            vae.onTile = { [self] _ in tilesDone += 1; try cancel.check() }
            vae.onSlice = { [self] _, i, n in
                try cancel.check()
                let frac = (Double(tilesDone) + Double(i) / Double(max(n, 1))) / Double(tileEnc)
                events.progress("vae_encode", scaled(before + Int(frac * Double(count))), T)
            }
            let z = try vae.encode(x, tile: tile)
            let lat = vae.scaleLatent(z)
            eval(lat)
            latents.append(lat)
            done += count
            events.progress("vae_encode", scaled(done), T)
            Memory.clearCache()
        }
        vae.onSlice = nil; vae.onTile = nil
        if !keepModelsLoaded { vae.releaseEncoder() }
        sum.encodeSeconds = Date().timeIntervalSince(t)
        sum.encodePeakGB = monitor.takePhasePeak()

        // 4. DiT (all batches)
        var outToks: [MLXArray] = []
        do {   // scope: the local `dit` / `txt` references must end before the weights are released
            t = Date()
            if self.dit == nil {
                self.dit = try SeedVR2DiT.load(from: files.dit, config: DiTConfig.forModel(job.model), dtype: .bfloat16)
                let arrays = try loadArrays(url: files.textPos)
                guard var e = arrays["emb"] else { throw EngineError("text_pos.safetensors has no \"emb\" tensor") }
                if e.ndim == 3 { e = e[0] }
                self.txt = e
                loadedKey = key
            }
            sum.modelLoadSeconds += Date().timeIntervalSince(t)
            let dit = self.dit!, txt = self.txt!
            t = Date()
            done = 0
            events.progress("dit", 0, T)
            for (bi, r) in ranges.enumerated() {
                try cancel.check()
                let lat = latents[bi]
                let (tt, hh, ww) = (lat.dim(1), lat.dim(2), lat.dim(3))
                let n = tt * hh * ww
                let latTok = lat.reshaped(n, 16)
                var aug: MLXArray? = nil
                MLXRandom.seed(UInt64(truncatingIfNeeded: job.seed))
                let nz = MLXRandom.normal([n, 16], dtype: .bfloat16)
                if job.softness > 0 { aug = nz * 0.1 + MLXRandom.normal([n, 16], dtype: .bfloat16) * 0.05 }
                var blur = latTok.asType(.bfloat16)
                if let a = aug {
                    let ts = SeedPlan.shiftedNoiseTimestep(scale: job.softness, latent: (tt, hh, ww, 16))
                    let f = Float(ts / 1000.0)
                    blur = (blur * (1 - f) + a * f).asType(.bfloat16)
                }
                let cond = concatenated([blur, MLXArray.ones([n, 1], dtype: .bfloat16)], axis: -1)
                let before = done, count = r.count
                dit.onBlock = { [self] i, nb in
                    try cancel.check()
                    events.progress("dit", scaled(before + count * i / max(nb, 1)), T)
                }
                let tok = try dit.denoiseOneStep(noise: nz, condition: cond, shape: (tt, hh, ww), txt: txt)
                eval(tok)
                outToks.append(tok)
                latents[bi] = MLXArray.zeros([1])
                done += count
                events.progress("dit", scaled(done), T)
                Memory.clearCache()
            }
            dit.onBlock = nil
            sum.ditSeconds = Date().timeIntervalSince(t)

        }
        sum.ditPeakGB = monitor.takePhasePeak()
        latents = []
        if !keepModelsLoaded && freeDiTBeforeDecode {
            self.dit = nil; self.txt = nil
            Memory.clearCache()
        }
        sum.decodePhaseStartGB = Footprint.read().current

        // 5. VAE decode + overlap blend + colour correction + encode (streamed slice by slice)
        t = Date()
        let enc = try MediaIO.Encoder(path: job.output, width: tw, height: th, fps: info.fps, kind: .intermediate)
        var failed = true
        defer { if failed { enc.abort() } }
        var written = 0
        func finalise(start: Int, frames: MLXArray) throws {
            let n = frames.dim(0)
            let style: MLXArray? = method == .none ? nil : modelFrames(Array(start ..< (start + n)), crop: true)
            let out = ColourCorrection.apply(method, content: frames, style: style)
            eval(out)
            for i in 0 ..< n {
                try cancel.check()
                try enc.write(ImageOps.rgb48Data(fromSigned: out[i]))
            }
            written += n
            Memory.clearCache()
        }
        // Assembly as numz: frames are written to a growing timeline; a batch's first `overlap` frames are blended into the
        // last `overlap` frames already on the timeline (Hann weights) and only its remaining frames are appended. Colour correction
        // runs per slice = the new frames a batch appended (numz `decode_batch_info`), after any later blend has touched them, so a
        // slice is finalised once it lies entirely before the last `overlap` frames of the timeline.
        var pending: MLXArray? = nil           // timeline frames not yet finalised
        var pendingStart = 0                   // timeline index of pending[0]
        var writeEnd = 0                       // timeline length
        var slices: [(start: Int, end: Int)] = []
        let weights = SeedPlan.blendWeights(overlap: overlap)
        func finaliseReady(final: Bool) throws {
            while let sl = slices.first, final || sl.end <= writeEnd - overlap {
                let frames = pending![(sl.start - pendingStart) ..< (sl.end - pendingStart)]
                try finalise(start: sl.start, frames: frames)
                slices.removeFirst()
                if slices.isEmpty { pending = nil; pendingStart = sl.end }
                else { pending = pending![(sl.end - pendingStart)...]; eval(pending!); pendingStart = sl.end }
            }
        }
        let tileDec = SeedVR2VAE.tileCount(height: PH / 8, width: PW / 8, tile: tile, encode: false)
        done = 0
        events.progress("vae_decode", 0, T)
        for (bi, r) in ranges.enumerated() {
            try cancel.check()
            let tok = outToks[bi]
            let (lh, lw) = (PH / 8, PW / 8)
            let tt = tok.dim(0) / (lh * lw)
            let z = vae.unscaleLatent(tok.reshaped(1, tt, lh, lw, 16))
            var tilesDone = 0
            let before = done, count = r.count
            vae.onTile = { [self] _ in tilesDone += 1; try cancel.check() }
            vae.onSlice = { [self] _, i, n in
                try cancel.check()
                let frac = (Double(tilesDone) + Double(i) / Double(max(n, 1))) / Double(tileDec)
                events.progress("vae_decode", scaled(before + Int(frac * Double(count))), T)
            }
            let y = try vae.decode(z, tile: tile)
            var sample = y[0, 0 ..< count, 0 ..< th, 0 ..< tw, 0...]
            eval(sample)
            outToks[bi] = MLXArray.zeros([1])
            Memory.clearCache()
            done += count
            events.progress("vae_decode", scaled(done), T)
            if bi > 0, overlap > 0, overlap < sample.dim(0), writeEnd >= overlap, let cur = pending {
                let tailStart = writeEnd - overlap - pendingStart
                let w = MLXArray(weights).reshaped(overlap, 1, 1, 1).asType(.float32)
                let a = cur[tailStart...].asType(.float32), b = sample[0 ..< overlap].asType(.float32)
                let blended = (a * w + b * (1 - w)).asType(.float16)
                pending = tailStart > 0 ? concatenated([cur[0 ..< tailStart], blended], axis: 0) : blended
                sample = sample[overlap...]
            }
            eval(sample)
            pending = pending.map { concatenated([$0, sample], axis: 0) } ?? sample
            eval(pending!)
            slices.append((writeEnd, writeEnd + sample.dim(0)))
            writeEnd += sample.dim(0)
            try finaliseReady(final: false)
        }
        vae.onSlice = nil; vae.onTile = nil
        events.progress("encode", written, T)
        try finaliseReady(final: true)
        guard written == T else { throw EngineError("engine produced \(written) frames for \(T)") }
        events.progress("encode", T, T)
        try enc.close()
        failed = false
        sum.decodeSeconds = Date().timeIntervalSince(t)
        sum.decodePeakGB = monitor.takePhasePeak()
        if !keepModelsLoaded { self.vae = nil; self.dit = nil; self.txt = nil; loadedKey = nil }
        Memory.clearCache()

        peak = monitor.finish()
        sum.frames = T; sum.width = tw; sum.height = th; sum.peakGB = peak
        sum.seconds = Date().timeIntervalSince(started)
        events.done(frames: T, width: tw, height: th, seconds: sum.seconds, peakGB: peak,
                    extra: ["batch": sum.batch, "overlap": sum.overlap, "runtime": "mlx", "precision": precision,
                            "encode_s": (sum.encodeSeconds * 10).rounded() / 10, "dit_s": (sum.ditSeconds * 10).rounded() / 10,
                            "decode_s": (sum.decodeSeconds * 10).rounded() / 10, "load_s": (sum.modelLoadSeconds * 10).rounded() / 10,
                            "decode_start_gb": (sum.decodePhaseStartGB * 10).rounded() / 10,
                            "encode_peak_gb": (sum.encodePeakGB * 10).rounded() / 10, "dit_peak_gb": (sum.ditPeakGB * 10).rounded() / 10,
                            "decode_peak_gb": (sum.decodePeakGB * 10).rounded() / 10])
        FileHandle.standardError.write(Data(String(format: "engine: done %d frames in %.1f s (load %.1f, encode %.1f, DiT %.1f, decode+colour+write %.1f); footprint peak %.1f GB (phases %.1f / %.1f / %.1f, decode start %.1f)\n",
                                                   T, sum.seconds, sum.modelLoadSeconds, sum.encodeSeconds, sum.ditSeconds, sum.decodeSeconds, peak,
                                                   sum.encodePeakGB, sum.ditPeakGB, sum.decodePeakGB, sum.decodePhaseStartGB).utf8))
        return sum
    }
}
