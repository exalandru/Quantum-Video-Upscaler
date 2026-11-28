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
