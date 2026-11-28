@preconcurrency import AVFoundation
import Foundation
@testable import QVUCore

/// Installs fake weights the way the installer lays them out (tiny files, real SHA-256 manifests): the DiT of `model` at each
/// precision plus the shared VAE.
func makeWeights(models: InstalledModels, model: SeedModel, precisions: [SeedPrecision]) throws {
    func folder(_ dir: URL, _ name: String, kind: String, bits: Int? = nil) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let d = Data((kind + name + String(repeating: "x", count: 4096)).utf8)
        try d.write(to: dir.appendingPathComponent(name))
        let m = ModelManifest(formatVersion: 1, kind: kind, model: bits == nil ? nil : model.rawValue, bits: bits, groupSize: bits == nil ? nil : 64,
                              source: nil, files: [.init(path: name, bytes: Int64(d.count), sha256: try WeightVerifier.sha256(of: dir.appendingPathComponent(name)))],
                              totalBytes: Int64(d.count), licence: "Apache-2.0")
        try m.write(folder: dir)
    }
    if !models.vaeInstalled { try folder(models.vaeFolder, InstalledModels.vaeName, kind: "seedvr2-vae") }
    for p in precisions { try folder(models.ditFolder(model, p), InstalledModels.ditName, kind: "seedvr2-dit", bits: p.bits) }
}

/// Fake Hone weights in `<models>/hone` (the files the catalogue names, a manifest).
func makeHone(models: InstalledModels) throws {
    let dir = models.honeFolder
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    var files: [ModelManifest.File] = []
    for f in ModelCatalogue.honeFiles {
        let d = Data(f.path.utf8)
        try d.write(to: dir.appendingPathComponent(f.path))
        files.append(.init(path: f.path, bytes: Int64(d.count), sha256: try WeightVerifier.sha256(of: dir.appendingPathComponent(f.path))))
    }
    try ModelManifest(formatVersion: 1, kind: "hone", model: nil, bits: nil, groupSize: nil, source: nil, files: files, totalBytes: nil, licence: "BSD-3-Clause").write(folder: dir)
}

/// A queue that can start a SeedVR2 step: 7B sharp q8 weights under `paths.home` and an executable standing in for the engine.
func installFakeSeedVR2(into paths: inout Paths) throws {
    try makeWeights(models: paths.models, model: .b7sharp, precisions: [.q8])
    paths.mlxEngine = URL(fileURLWithPath: "/usr/bin/true")
}

extension Paths {
    /// The real tools and engine, with every folder (renders included) under `home`, so a test never writes outside it.
    static func testing(home: URL) -> Paths {
        var p = Paths.standard()
        p.home = home
        p.presetsDir = home.appendingPathComponent("presets")
        p.rendersDir = home.appendingPathComponent("renders", isDirectory: true)
        return p
    }
}

/// Synthetic ProRes clips for the tests (AVAssetWriter; the queue and probe tests need real files, nothing external generates them).
enum TestClips {
    static func write(_ path: String, width: Int, height: Int, frames: Int, fps: Int32 = 24, audioSeconds: Double = 0) throws {
        try? FileManager.default.removeItem(atPath: path)
        let wr = try AVAssetWriter(outputURL: URL(fileURLWithPath: path), fileType: .mov)
        let vin = AVAssetWriterInput(mediaType: .video, outputSettings: [AVVideoCodecKey: AVVideoCodecType.proRes422, AVVideoWidthKey: width, AVVideoHeightKey: height,
            AVVideoColorPropertiesKey: [AVVideoColorPrimariesKey: AVVideoColorPrimaries_SMPTE_C, AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                                        AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_601_4]])
        let ad = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: vin, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA, kCVPixelBufferWidthKey as String: width, kCVPixelBufferHeightKey as String: height])
        wr.add(vin)
        var ain: AVAssetWriterInput?
        if audioSeconds > 0 {
            let a = AVAssetWriterInput(mediaType: .audio, outputSettings: [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 48000, AVNumberOfChannelsKey: 2,
                AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false, AVLinearPCMIsNonInterleaved: false])
            wr.add(a); ain = a
        }
        guard wr.startWriting() else { throw wr.error ?? NSError(domain: "TestClips", code: 1) }
        wr.startSession(atSourceTime: .zero)
        for i in 0 ..< frames {
            while !vin.isReadyForMoreMediaData { usleep(500) }
            var pb: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(nil, ad.pixelBufferPool!, &pb)
            CVPixelBufferLockBaseAddress(pb!, [])
            let base = CVPixelBufferGetBaseAddress(pb!)!.assumingMemoryBound(to: UInt8.self), stride = CVPixelBufferGetBytesPerRow(pb!)
            for y in 0 ..< height { for x in 0 ..< width { let o = y * stride + x * 4
                base[o] = UInt8((x * 4 + i * 9) & 255); base[o + 1] = UInt8((y * 6) & 255); base[o + 2] = UInt8((x + y + i * 5) & 255); base[o + 3] = 255 } }
            CVPixelBufferUnlockBaseAddress(pb!, [])
            ad.append(pb!, withPresentationTime: CMTime(value: CMTimeValue(i), timescale: fps))
        }
        vin.markAsFinished()
        if let ain {
            let n = Int(audioSeconds * 48000)
            var asbd = AudioStreamBasicDescription(mSampleRate: 48000, mFormatID: kAudioFormatLinearPCM, mFormatFlags: kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked,
                                                   mBytesPerPacket: 4, mFramesPerPacket: 1, mBytesPerFrame: 4, mChannelsPerFrame: 2, mBitsPerChannel: 16, mReserved: 0)
            var fmt: CMAudioFormatDescription?
            CMAudioFormatDescriptionCreate(allocator: nil, asbd: &asbd, layoutSize: 0, layout: nil, magicCookieSize: 0, magicCookie: nil, extensions: nil, formatDescriptionOut: &fmt)
            var bb: CMBlockBuffer?
            CMBlockBufferCreateWithMemoryBlock(allocator: nil, memoryBlock: nil, blockLength: n * 4, blockAllocator: nil, customBlockSource: nil, offsetToData: 0, dataLength: n * 4,
                                               flags: kCMBlockBufferAssureMemoryNowFlag, blockBufferOut: &bb)
            CMBlockBufferFillDataBytes(with: 0, blockBuffer: bb!, offsetIntoDestination: 0, dataLength: n * 4)
            var sb: CMSampleBuffer?
            CMAudioSampleBufferCreateReadyWithPacketDescriptions(allocator: nil, dataBuffer: bb!, formatDescription: fmt!, sampleCount: n, presentationTimeStamp: .zero, packetDescriptions: nil, sampleBufferOut: &sb)
            while !ain.isReadyForMoreMediaData { usleep(500) }
            ain.append(sb!); ain.markAsFinished()
        }
        let sem = DispatchSemaphore(value: 0)
        wr.finishWriting { sem.signal() }
        sem.wait()
        guard wr.status == .completed else { throw wr.error ?? NSError(domain: "TestClips", code: 2) }
    }
}
