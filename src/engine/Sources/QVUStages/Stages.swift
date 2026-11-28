import Foundation
import os
import MLX
import SeedVR2MLX

/// The Hone stage (port of the former worker's hone module, frozen goldens/hone): Real-ESRGAN x4 (MLX fp16, tiled like torch) -> torch-style antialiased bicubic to
/// the cover size -> centred crop -> details / sharpen / recover (Lanczos of the input) / grain (numpy's RNG stream, bit-exact) ->
/// ProRes 4444 XQ stage file. Same events as the reference: progress analyze / enhance / encode, estimates, memory, done.
/// With `stabilise` on (reference default) and more than one frame, the finished frames (before grain) go through the streaming
/// temporal stabiliser (stab_radius, default 4; stab_band, default fine) and the grain is added to its output.
public final class HoneStage {
    let events: EventSink
    let cancel: CancelToken?
    /// Test hook: every rgb48le frame handed to the encoder.
    public var frameTap: ((Data) -> Void)?
    /// Test / bench hook: per-frame wall time of the enhance loop.
    public var frameTimes: [Double] = []
    public private(set) var peakGB = 0.0

    /// Where frames come from: AVFoundation in production; the parity tests inject the golden decoded frames.
    public var source: FrameSource = MediaIO.source

    public init(events: EventSink, cancel: CancelToken? = nil) { self.events = events; self.cancel = cancel }

    /// hone.sample_indices(total, 5): rounded (half to even) points of linspace(0, total - 1, min(5, total)), unique, sorted.
    public static func sampleIndices(_ total: Int, k: Int = 5) -> [Int] {
        let num = min(k, total)
        guard num > 0 else { return [] }
        if num == 1 { return [0] }
        let step = Double(total - 1) / Double(num - 1)
        var s = Set<Int>()
        for i in 0 ..< num { s.insert(i == num - 1 ? total - 1 : Int((Double(i) * step).rounded(.toNearestOrEven))) }
        return s.sorted()
    }

    public func run(_ job: StageSpec) throws {
        let t0 = Date()
        let info = try source.probe(job.input)
        let start = job.rangeStart, count = job.rangeCount
        let total = count > 0 ? count : info.frames - start
        let w = info.width, h = info.height
        let (tw, th) = try HoneMath.targetSize(job.string("scale", "3840x2160"), inW: w, inH: h)
        let g = MediaGeometry.coverGeometry(w: w, h: h, tw: tw, th: th)

        // pass 1: estimates on sampled frames
        events.progress("analyze", 0, 1)
        let wanted = HoneStage.sampleIndices(total)
        var samples: [[Float]] = []
        var i = 0
        do {
            try source.readFrames(job.input, info: info, start: start, count: count) { data in
                if wanted.contains(i) {
                    samples.append(data.withUnsafeBytes { $0.bindMemory(to: UInt16.self).map { Float($0) / 65535 } })
                }
                if i >= (wanted.last ?? 0) { throw StopDecoding() }
                i += 1
            }
        } catch is StopDecoding {}
        let est = HoneMath.estimate(frames: samples, width: w, height: h)
        samples = []
        let values = try HoneMath.resolveValues(mode: job.string("mode", "auto"), params: job.params, auto: est.auto)
        events.progress("analyze", 1, 1)
        events.emit(["event": "estimates", "auto": est.auto.json, "raw": ["sigma": est.sigma, "laplacian_var": est.laplacianVar], "values": values.json])

        // 4K float temporaries are ~100 MB each. Measured (480p -> 4K, 24 frames): an 8 GB buffer cache runs 0.22 s/frame at a
        // 6.2 GB peak footprint, a 1 GB cache 0.29 s/frame at 3.4 GB (Metal buffer churn). QVU_HONE_CACHE_GB overrides.
        let previousCacheLimit = Memory.cacheLimit
        defer { Memory.cacheLimit = previousCacheLimit; Memory.clearCache() }    // serve mode: SeedVR2 keeps its own limit
        Memory.cacheLimit = Int((Double(ProcessInfo.processInfo.environment["QVU_HONE_CACHE_GB"] ?? "") ?? 8.0) * 1e9)
        let net = try HoneNet(dniWeight: HoneMath.dniWeight(noise: values.noise),
                              dir: (job.params["weights"] as? String).map { URL(fileURLWithPath: $0) } ?? HoneNet.environmentDir)
        let monitor = FootprintMonitor(events: events)
        monitor.start()
        let enc = try ProResEncoder(path: job.output, width: tw, height: th, fps: info.fps, kind: .intermediate)
        let grain = job.double("grain", 0), grainSize = job.double("grain_size", 1), recover = job.double("recover", 0.2)
        let seed0 = job.int("seed", 42)
        // the grain's normals (CPU, ~8 M draws per 4K frame) are drawn on a background queue for the next frame
        let rngQueue = DispatchQueue(label: "qvu.hone.grain")
        @Sendable func drawNormals(_ idx: Int) -> [Float]? {
            guard grain > 0 else { return nil }
            var rng = NumpyRNG(seed: UInt64(max(0, seed0 * 100003 + idx)))
            return rng.standardNormalFloat32(count: tw * th)
        }
        let pending = OSAllocatedUnfairLock<[Float]?>(initialState: nil)   // written on rngQueue, read after group.wait()
        let group = DispatchGroup()
        func prefetch(_ idx: Int) {
            group.enter()
            rngQueue.async { let n = drawNormals(idx); pending.withLock { $0 = n }; group.leave() }
        }
        prefetch(0)
        var normalsIndex = 0
        /// The grain normals of output frame `idx` (frames are emitted in order), prefetching the next frame's.
        func takeNormals(_ idx: Int) -> MLXArray? {
            precondition(idx == normalsIndex)
            group.wait()
            let normals = pending.withLock { $0 }.map { MLXArray($0, [th, tw]) }
            normalsIndex += 1
            if normalsIndex < total { prefetch(normalsIndex) }
            return normals
        }
        // streaming stabiliser (StreamStabiliser): the stage's own frames, strength 1, `stab_band` split at the output height
        let stab: StabiliserWindow?
        if job.bool("stabilise", true) && total > 1 {
            let band = (job.params["stab_band"] as? String) ?? (job.params["stab_band"] == nil ? "fine" : "medium")
            stab = StabiliserWindow(total: total, radius: max(1, job.int("stab_radius", Stabiliser.defaultRadius)), strength: 1.0,
                                    sigma: Stabiliser.splitSigma(height: th, band: band), width: tw, height: th)
        } else {
            stab = nil
        }
        let prof = PhaseProfile()
        var n = 0, written = 0, nextSubmit = 0
        var pendingFrame: MLXArray? = nil
        func writePending() throws {
            guard let p = pendingFrame else { return }
            pendingFrame = nil
            let bytes = MediaGeometry.data(p)
            prof.mark("to_rgb48", nil)
            frameTap?(bytes)
            try enc.write(bytes)
            prof.mark("encoder_write", nil)
            written += 1
            if stab == nil { events.progress("enhance", written, total) }
        }
        /// Stabilised frame -> + grain -> clip -> encoder (frame n written while the GPU works on the next one).
        func emitStabilised() throws {
            let (t, frame) = stab!.next()
            var x = frame
            if grain > 0, let nz = takeNormals(t) {
                x = x + HoneMath.grainFromNormals(nz, amount: grain, size: grainSize).expandedDimensions(axis: -1)
            } else { _ = takeNormals(t) }
            let q = MediaGeometry.quantise(clip(x, min: 0, max: 1))
            asyncEval(q)
            try writePending()
            pendingFrame = q
        }
        func submitStabiliser(eof: Bool) throws {
            guard let st = stab else { return }
            while nextSubmit < n && (eof || nextSubmit + st.radius < n) {
                st.submit(nextSubmit)
                nextSubmit += 1
                if st.pendingCount > 2 { try emitStabilised() }
            }
            st.evict(before: st.firstNeeded(nextSubmit: nextSubmit))
        }
        defer { prof.report() }
        do {
            try source.readFrames(job.input, info: info, start: start, count: count) { data in
                try cancel?.check()
                prof.mark("decode", nil)
                let tf = Date()
                let rgb = MediaGeometry.floatFrame(rgb48: data, width: w, height: h)
                let lan = (tw, th) == (w, h) ? rgb
                    : CV.resize(rgb, width: g.rw, height: g.rh, .lanczos4)[g.y0 ..< g.y0 + th, g.x0 ..< g.x0 + tw]
                prof.mark("lanczos", lan)
                let x4 = net.srX4(rgb)
                prof.mark("sr_x4", x4)
                var sr = CV.torchResizeBicubicAA(x4, width: g.rw, height: g.rh)
                if (tw, th) != (g.rw, g.rh) { sr = sr[g.y0 ..< g.y0 + th, g.x0 ..< g.x0 + tw] }
                prof.mark("resize_to", sr)
                if let st = stab {
                    // the stabiliser keeps the finished frame without grain as uint16 (StreamStabiliser.push)
                    let out = HoneMath.postprocess(sr: sr, lanczos: lan, values: values, recover: recover, grain: 0, grainSize: grainSize, normals: nil)
                    let q = MediaGeometry.quantise(out)
                    eval(q)
                    prof.mark("postprocess", nil)
                    let host = q.asArray(UInt16.self)
                    host.withUnsafeBufferPointer { st.add(n, gpu: q, cpu: $0.baseAddress!) }
                    n += 1
                    events.progress("enhance", n, total)
                    try submitStabiliser(eof: n == total)
                    prof.mark("stabilise", nil)
                } else {
                    let normals = takeNormals(n)
                    prof.mark("grain_wait", normals)
                    let out = HoneMath.postprocess(sr: sr, lanczos: lan, values: values, recover: recover, grain: grain, grainSize: grainSize, normals: normals)
                    prof.mark("postprocess", out)
                    // frame n runs on the GPU while frame n - 1 goes to the encoder
                    let q = MediaGeometry.quantise(out)
                    asyncEval(q)
                    try writePending()
                    pendingFrame = q
                    n += 1
                }
                frameTimes.append(Date().timeIntervalSince(tf))
                if n % 8 == 0 { Memory.clearCache() }
            }
            if let st = stab {
                try submitStabiliser(eof: true)
                while st.pendingCount > 0 { try cancel?.check(); try emitStabilised() }
            }
            try writePending()
        } catch {
            group.wait()
            enc.abort()
            _ = monitor.finish()
            throw error
        }
        group.wait()
        if n != total || written != n { enc.abort(); _ = monitor.finish(); throw EngineError("decoded \(n) frames, expected \(total)") }
        events.progress("encode", 0, 1)
        try enc.close()
        events.progress("encode", 1, 1)
        peakGB = monitor.finish()
        events.done(frames: n, width: tw, height: th, seconds: Date().timeIntervalSince(t0), peakGB: peakGB,
                    extra: ["estimates": est.auto.json, "values": values.json])
    }
}

/// The final stage (port of the former worker's final module, frozen goldens/final): last stage output -> fitted to the output size -> flat / log / Rec.709 ->
/// ProRes 422 HQ with the audio cut to the processed frames, or (still) one 16-bit PNG.
public final class FinalStage {
    let events: EventSink
    let cancel: CancelToken?
    public var frameTap: ((Data) -> Void)?

    /// Where frames come from: AVFoundation in production; the parity tests inject the golden decoded frames.
    public var source: FrameSource = MediaIO.source

    public init(events: EventSink, cancel: CancelToken? = nil) { self.events = events; self.cancel = cancel }

    public func run(_ job: StageSpec) throws {
        let t0 = Date()
        let info = try source.probe(job.input)
        let start = job.rangeStart, count = job.rangeCount
        let total = count > 0 ? count : info.frames - start
        let w = info.width, h = info.height
        let hasSize = job.bool("width", false)
        let tw = hasSize ? job.int("width", w) : w, th = hasSize ? job.int("height", h) : h
        let colour = job.string("colour", "flat")

        func treat(_ data: Data) -> Data {
            let rgb = MediaGeometry.resizeFit(MediaGeometry.floatFrame(rgb48: data, width: w, height: h), tw: tw, th: th)
            return MediaGeometry.rgb48(ColourOut.apply(rgb, colour: colour))
        }

        if job.bool("still", false) {
            var wrote = false
            do {
                try source.readFrames(job.input, info: info, start: start, count: 1) { data in
                    let f = treat(data)
                    frameTap?(f)
                    try MediaIO.writePNG16(path: job.output, frame: f, width: tw, height: th)
                    wrote = true
                    throw StopDecoding()
                }
            } catch is StopDecoding {}
            guard wrote else { throw EngineError("no frame to write") }
            events.progress("encode", 1, 1)
            events.done(frames: 1, width: tw, height: th, seconds: Date().timeIntervalSince(t0), peakGB: 0)
            return
        }

        let audio = job.bool("audio", true) ? job.audioFrom : nil
        let aStart = job.int("audio_start", 0), aCount = job.int("audio_count", total)
        let enc = try ProResEncoder(path: job.output, width: tw, height: th, fps: info.fps, kind: .final, audioFrom: audio,
                                    audioRange: (aStart, aCount), colour: colour)
        var n = 0
        do {
            try source.readFrames(job.input, info: info, start: start, count: count) { data in
                try cancel?.check()
                let f = treat(data)
                frameTap?(f)
                try enc.write(f)
                n += 1
                events.progress("encode", n, total)
            }
        } catch {
            enc.abort()
            throw error
        }
        if n != total { enc.abort(); throw EngineError("decoded \(n) frames, expected \(total)") }
        try enc.close()
        events.done(frames: n, width: tw, height: th, seconds: Date().timeIntervalSince(t0), peakGB: 0)
    }
}

/// QVU_PROFILE=1: per-phase wall time of the Hone loop (each mark evaluates its array, so phases do not overlap), to stderr.
final class PhaseProfile {
    let on = ProcessInfo.processInfo.environment["QVU_PROFILE"] == "1"
    var last = Date()
    var sums: [String: Double] = [:]
    var order: [String] = []
    var frames = 0

    func mark(_ phase: String, _ a: MLXArray?) {
        guard on else { return }
        if let a { eval(a) }
        let now = Date()
        if sums[phase] == nil { order.append(phase) }
        sums[phase, default: 0] += now.timeIntervalSince(last)
        last = now
        if phase == "decode" { frames += 1 }
    }

    func report() {
        guard on, frames > 0 else { return }
        let parts = order.map { String(format: "%@ %.3f", $0, sums[$0]! / Double(frames)) }
        FileHandle.standardError.write(Data("[profile] per frame (s): \(parts.joined(separator: ", "))\n".utf8))
    }
}
