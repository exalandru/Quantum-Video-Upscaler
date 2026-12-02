import CryptoKit
import Foundation
import MLX

/// Conversion of an official SeedVR2 DiT checkpoint (re-saved as bf16 safetensors by tools/pth_to_safetensors.py) into the
/// MLX file the engine loads: every block Linear weight (attn.proj_qkv, attn.proj_out, mlp.*) MLX-affine quantised to `bits` (8 or 6) with
/// group size 64 (packed U32 weight + BF16 scales + BF16 biases), every other tensor bf16 (the DiT runs in bf16: fp16
/// overflows to NaN in this network). Run by `qvu-engine convert` from tools/publish-seedvr2-weights.sh, which builds the
/// Hugging Face repositories the app installs from.
///
/// Output folder layout (written to `<out>.partial/`, renamed to `<out>` only when complete):
///   dit.safetensors   deterministic safetensors (names sorted, sorted JSON header, 8-byte aligned)
///   qvu-model.json    manifest: kind, model, bits, group size, source (repo, revision, file, SHA-256) and the SHA-256 + size of dit.safetensors
///
/// Memory: tensors are produced, written and released one at a time (the source arrays are lazy, memory-mapped reads),
/// so the conversion needs about one tensor of RAM, not the checkpoint size.
public enum SeedVR2Converter {
    public static let groupSize = 64
    public static let allowedBits = [8, 6]
    public static let ditFile = "dit.safetensors"
    public static let manifestFile = "qvu-model.json"
    public static let formatVersion = 1

    public struct Source: Sendable {
        public var repo: String, revision: String, file: String, sha256: String?
        public init(repo: String = "", revision: String = "", file: String, sha256: String? = nil) {
            self.repo = repo; self.revision = revision; self.file = file; self.sha256 = sha256
        }
    }

    public struct Result: Sendable {
        public var directory: URL
        public var bytes: Int64
        public var sha256: String
        public var quantised: Int
        public var tensors: Int
    }

    /// Block Linear weights are quantised; embeddings, norms, ada, rope, biases and the in/out projections stay bf16.
    public static func quantisable(_ k: String) -> Bool {
        k.hasPrefix("blocks.") && k.hasSuffix(".weight") && (k.contains(".proj_qkv.") || k.contains(".proj_out.") || k.contains(".mlp."))
    }

    /// Converts `source` (bf16 or fp16 safetensors) for `model` ("3b" | "7b" | "7b_sharp") into `out`. `progress(done, total)` per written
    /// tensor; `cancel` is checked between tensors. A checkpoint whose key set differs from the model's key table is refused.
    @discardableResult
    public static func convertDiT(sourceURL: URL, model: String, bits: Int, out: URL, source: Source,
                                  expectedKeys: Set<String>? = nil,
                                  progress: ((Int, Int) -> Void)? = nil, cancel: CancelToken? = nil) throws -> Result {
        guard allowedBits.contains(bits) else { throw EngineError("convert: bits must be 8 or 6 (got \(bits))") }
        guard ["3b", "7b", "7b_sharp"].contains(model) else { throw EngineError("convert: unknown model '\(model)' (3b, 7b, 7b_sharp)") }
        let fm = FileManager.default
        guard fm.fileExists(atPath: sourceURL.path) else { throw EngineError("convert: source checkpoint missing: \(sourceURL.path)") }
        var src = try loadArrays(url: sourceURL)
        let expected = expectedKeys ?? Set(ditExpectedKeys(DiTConfig.forModel(model)))
        guard Set(src.keys) == expected else {
            let missing = expected.subtracting(src.keys).sorted().prefix(5), extra = Set(src.keys).subtracting(expected).sorted().prefix(5)
            throw EngineError("convert: checkpoint keys differ from the \(model) key table (\(expected.count) expected, \(src.count) found). missing: \(Array(missing)) unexpected: \(Array(extra))")
        }

        let partial = URL(fileURLWithPath: out.path + ".partial", isDirectory: true)
        try? fm.removeItem(at: partial)
        try fm.createDirectory(at: partial, withIntermediateDirectories: true)
        var ok = false
        defer { if !ok { try? fm.removeItem(at: partial) } }

        // The output tensors of one source key (lazy; evaluated only when written).
        func outputs(_ k: String, _ v: MLXArray) -> [(String, MLXArray)] {
            let b = v.asType(.bfloat16)
            guard quantisable(k) else { return [(k, b)] }
            let r = quantized(b, groupSize: groupSize, bits: bits)
            return [(k, r.wq), (k.replacingOccurrences(of: ".weight", with: ".scales"), r.scales),
                    (k.replacingOccurrences(of: ".weight", with: ".biases"), r.biases!)]
        }
        // Pass 1: names, dtypes and shapes from the lazy graph (nothing is read from disk).
        var plan: [String: (source: String, dtype: DType, shape: [Int])] = [:]
        var quantisedCount = 0
        for (k, v) in src {
            if quantisable(k) { quantisedCount += 1 }
            for (n, a) in outputs(k, v) { plan[n] = (k, a.dtype, a.shape) }
        }
        let names = plan.keys.sorted()
        // Same metadata as the earlier offline converter, so a q8 file is byte-identical to its former dit_int8.safetensors.
        let metadata = ["format": "seedvr2-mlx", "dtype": "bfloat16", "quantization": "affine", "bits": "\(bits)",
                        "group_size": "\(groupSize)", "source": source.file]
        let ditURL = partial.appendingPathComponent(ditFile)
        var hasher = SHA256()
        var bytes: Int64 = 0
        // The last output name (in write order) of every source key: the source tensor is released after it is written.
        var lastOutput: [String: String] = [:]
        for n in names { lastOutput[plan[n]!.source] = n }
        // Outputs of the source key being written (a quantised weight gives three tensors, computed and evaluated once).
        var current: (key: String, arrays: [String: MLXArray])?
        try SafetensorsWriter.write(names: names, dtype: { plan[$0]!.dtype }, shape: { plan[$0]!.shape }, metadata: metadata, to: ditURL,
                                    onBytes: { d in hasher.update(data: d); bytes += Int64(d.count) }) { name in
            try cancel?.check()
            let k = plan[name]!.source
            if current?.key != k {
                guard let v = src[k] else { throw EngineError("convert: internal error, \(k) already released") }
                let outs = outputs(k, v)
                eval(outs.map(\.1))
                current = (k, Dictionary(uniqueKeysWithValues: outs))
            }
            return current!.arrays[name]!
        } released: { name in
            let k = plan[name]!.source
            current?.arrays[name] = nil
            if lastOutput[k] == name { src[k] = nil; if current?.key == k { current = nil } }
        } progress: { i, n in progress?(i, n) }
        let sha = hasher.finalize().map { String(format: "%02x", $0) }.joined()

        var sourceObj: [String: Any] = ["repo": source.repo, "revision": source.revision, "file": source.file]
        if let s = source.sha256 { sourceObj["sha256"] = s }
        let manifest: [String: Any] = [
            "formatVersion": formatVersion, "kind": "seedvr2-dit", "model": model, "bits": bits, "groupSize": groupSize,
            "quantization": "affine", "quantizedTensors": quantisedCount, "tensors": names.count,
            "source": sourceObj, "converter": "qvu-engine convert", "licence": "Apache-2.0",
            "files": [["path": ditFile, "bytes": bytes, "sha256": sha]], "totalBytes": bytes,
        ]
        try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
            .write(to: partial.appendingPathComponent(manifestFile), options: .atomic)
        if fm.fileExists(atPath: out.path) { try fm.removeItem(at: out) }
        try fm.createDirectory(at: out.deletingLastPathComponent(), withIntermediateDirectories: true)
        try fm.moveItem(at: partial, to: out)
        ok = true
        return Result(directory: out, bytes: bytes, sha256: sha, quantised: quantisedCount, tensors: names.count)
    }
}

/// Deterministic safetensors writer: tensors sorted by name, JSON header with sorted keys, 8-byte aligned, written tensor by
/// tensor (each lazy array is evaluated, written and released, so memory stays at about one tensor). MLX's own `save`
/// orders the header by hash-map iteration order, which changes between processes; this makes two conversions of the same
/// checkpoint byte-identical.
public enum SafetensorsWriter {
    static func dtypeName(_ d: DType) throws -> String {
        switch d {
        case .bfloat16: return "BF16"; case .float16: return "F16"; case .float32: return "F32"
        case .uint32: return "U32"; case .int32: return "I32"; case .uint8: return "U8"
        default: throw EngineError("safetensors: dtype \(d) not supported")
        }
    }

    static func itemSize(_ d: DType) -> Int {
        switch d { case .bfloat16, .float16: return 2; case .uint8: return 1; default: return 4 }
    }

    /// Writes a dictionary of (lazy) arrays.
    public static func write(_ arrays: [String: MLXArray], metadata: [String: String], to url: URL) throws {
        let names = arrays.keys.sorted()
        try write(names: names, dtype: { arrays[$0]!.dtype }, shape: { arrays[$0]!.shape }, metadata: metadata, to: url,
                  onBytes: { _ in }, produce: { arrays[$0]! }, released: { _ in }, progress: { _, _ in })
    }

    /// Streaming form: the header comes from `dtype` / `shape`, each tensor from `produce(name)` in `names` order.
    public static func write(names: [String], dtype: (String) -> DType, shape: (String) -> [Int], metadata: [String: String], to url: URL,
                             onBytes: (Data) -> Void, produce: (String) throws -> MLXArray, released: (String) -> Void,
                             progress: (Int, Int) -> Void) throws {
        var header: [String: Any] = ["__metadata__": metadata]
        var offset = 0
        for n in names {
            let s = shape(n), d = dtype(n)
            let bytes = s.reduce(1, *) * itemSize(d)
            header[n] = ["dtype": try dtypeName(d), "shape": s, "data_offsets": [offset, offset + bytes]] as [String: Any]
            offset += bytes
        }
        var json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys, .withoutEscapingSlashes])
        while (json.count % 8) != 0 { json.append(0x20) }
        FileManager.default.createFile(atPath: url.path, contents: nil)
        let h = try FileHandle(forWritingTo: url)
        defer { try? h.close() }
        var n8 = UInt64(json.count).littleEndian
        let lead = Data(bytes: &n8, count: 8)
        try h.write(contentsOf: lead); onBytes(lead)
        try h.write(contentsOf: json); onBytes(json)
        for (i, n) in names.enumerated() {
            let a = try produce(n)
            guard a.dtype == dtype(n), a.shape == shape(n) else { throw EngineError("safetensors: \(n) changed shape or dtype while writing") }
            eval(a)
            let d = a.asData(access: .copy).data
            try h.write(contentsOf: d); onBytes(d)
            released(n)
            Memory.clearCache()
            progress(i + 1, names.count)
        }
    }
}
