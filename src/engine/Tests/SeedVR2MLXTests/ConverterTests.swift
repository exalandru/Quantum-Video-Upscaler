import Foundation
import MLX
import MLXRandom
import XCTest
@testable import SeedVR2MLX

/// `qvu-engine convert` (SeedVR2Converter) on a tiny synthetic checkpoint: deterministic output, the q8 / q6 layout the DiT
/// loader reads, the manifest, refusal of a wrong key set, no output left behind on failure. No weights needed.
final class ConverterTests: XCTestCase {
    let keys = ["blocks.0.attn.proj_qkv.vid.weight", "blocks.0.attn.proj_out.vid.weight", "blocks.0.attn.proj_out.vid.bias",
                "blocks.0.mlp.vid.proj_in.weight", "vid_in.proj.weight"]

    func fixture(_ dir: URL) throws -> URL {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        MLXRandom.seed(0)
        var tiny: [String: MLXArray] = [:]
        for k in keys { tiny[k] = MLXRandom.normal(k.hasSuffix("weight") ? [128, 256] : [64]).asType(.float16) }
        let url = dir.appendingPathComponent("tiny_fp16.safetensors")
        try SafetensorsWriter.write(tiny, metadata: [:], to: url)
        return url
    }

    func testConvertsDeterministicallyToQ8AndQ6() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-convert-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let src = try fixture(dir)
        let source = SeedVR2Converter.Source(repo: "numz/SeedVR2_comfyUI", revision: "rev", file: "tiny_fp16.safetensors", sha256: "abc")
        for bits in [8, 6] {
            let a = dir.appendingPathComponent("a\(bits)"), b = dir.appendingPathComponent("b\(bits)")
            var ticks = 0
            let ra = try SeedVR2Converter.convertDiT(sourceURL: src, model: "3b", bits: bits, out: a, source: source, expectedKeys: Set(keys)) { _, _ in ticks += 1 }
            let rb = try SeedVR2Converter.convertDiT(sourceURL: src, model: "3b", bits: bits, out: b, source: source, expectedKeys: Set(keys))
            XCTAssertEqual(ra.sha256, rb.sha256, "two conversions are byte-identical (q\(bits))")
            XCTAssertEqual(try Data(contentsOf: a.appendingPathComponent("dit.safetensors")), try Data(contentsOf: b.appendingPathComponent("dit.safetensors")))
            XCTAssertEqual(ra.quantised, 3); XCTAssertEqual(ra.tensors, 3 * 3 + 2); XCTAssertEqual(ticks, ra.tensors)
            XCTAssertFalse(FileManager.default.fileExists(atPath: a.path + ".partial"))

            // layout read by DiT.swift: packed U32 [o, i*bits/32], bf16 scales/biases [o, i/64]; bits recovered from the shape
            let t = try loadArrays(url: a.appendingPathComponent("dit.safetensors"))
            let w = t["blocks.0.mlp.vid.proj_in.weight"]!, s = t["blocks.0.mlp.vid.proj_in.scales"]!, z = t["blocks.0.mlp.vid.proj_in.biases"]!
            XCTAssertEqual(w.dtype, .uint32); XCTAssertEqual(w.shape, [128, 256 * bits / 32]); XCTAssertEqual(w.dim(1) * 32 / 256, bits)
            XCTAssertEqual(s.dtype, .bfloat16); XCTAssertEqual(s.shape, [128, 4]); XCTAssertEqual(z.shape, [128, 4])
            XCTAssertEqual(t["vid_in.proj.weight"]!.dtype, .bfloat16)           // not a block Linear: kept bf16
            XCTAssertEqual(t["blocks.0.attn.proj_out.vid.bias"]!.dtype, .bfloat16)
            // dequantised weights are close to the source (q6 coarser than q8, both far from broken)
            let orig = try loadArrays(url: src)["blocks.0.mlp.vid.proj_in.weight"]!.asType(.float32)
            let deq = dequantized(w, scales: s, biases: z, groupSize: 64, bits: bits).asType(.float32)
            let rel = (sqrt(sum((deq - orig) * (deq - orig))) / sqrt(sum(orig * orig))).item(Float.self)
            print("[convert] q\(bits) weight relL2 vs fp16 source: \(rel)")
            XCTAssertLessThan(rel, bits == 8 ? 0.01 : 0.04)

            let m = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: a.appendingPathComponent("qvu-model.json"))) as? [String: Any])
            XCTAssertEqual(m["kind"] as? String, "seedvr2-dit"); XCTAssertEqual(m["bits"] as? Int, bits); XCTAssertEqual(m["groupSize"] as? Int, 64)
            XCTAssertEqual(m["model"] as? String, "3b"); XCTAssertEqual((m["source"] as? [String: Any])?["sha256"] as? String, "abc")
            let files = try XCTUnwrap(m["files"] as? [[String: Any]])
            XCTAssertEqual(files.first?["sha256"] as? String, ra.sha256); XCTAssertEqual((files.first?["bytes"] as? NSNumber)?.int64Value, ra.bytes)
            XCTAssertEqual(SeedWeights(dit: a.appendingPathComponent("dit.safetensors"), vae: src, textPos: src).ditBits(), bits)
        }
    }

    func testRefusesAWrongKeySetAndUnsupportedBits() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-convert-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let src = try fixture(dir)
        let out = dir.appendingPathComponent("out")
        let source = SeedVR2Converter.Source(file: "tiny_fp16.safetensors")
        XCTAssertThrowsError(try SeedVR2Converter.convertDiT(sourceURL: src, model: "3b", bits: 6, out: out, source: source)) {
            XCTAssertTrue("\($0)".contains("key table"), "\($0)")          // the real 3B table has 635 keys
        }
        XCTAssertThrowsError(try SeedVR2Converter.convertDiT(sourceURL: src, model: "3b", bits: 4, out: out, source: source, expectedKeys: Set(keys)))
        XCTAssertThrowsError(try SeedVR2Converter.convertDiT(sourceURL: src, model: "13b", bits: 8, out: out, source: source, expectedKeys: Set(keys)))
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path + ".partial"))
        // a cancelled conversion leaves nothing behind
        let cancel = CancelToken(); cancel.cancel()
        XCTAssertThrowsError(try SeedVR2Converter.convertDiT(sourceURL: src, model: "3b", bits: 8, out: out, source: source, expectedKeys: Set(keys), cancel: cancel))
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path + ".partial"))
    }
}
