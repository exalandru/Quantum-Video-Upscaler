import XCTest
@testable import QVUStages

/// numpy Generator streams reproduced bit-exactly (the base of Hone's grain).
final class NumpyRandomTests: XCTestCase {
    func testStandardNormalBitExact() throws {
        let meta = try Goldens.meta("hone_math")
        let normals = meta["normals"] as! [String: [String: Any]]
        XCTAssertFalse(normals.isEmpty)
        for (seed, entry) in normals {
            let gold = try Goldens.npy("hone_math", entry["standard_normal_f64"] as! String).doubles()
            var first = NumpyRNG(seed: UInt64(seed)!)
            XCTAssertEqual(first.nextUInt64(), (entry["first_uint64_after"] as! NSNumber).uint64Value, "first raw uint64, seed \(seed)")
            var rng = NumpyRNG(seed: UInt64(seed)!)
            var mismatches = 0
            for i in 0 ..< gold.count where rng.standardNormal().bitPattern != gold[i].bitPattern { mismatches += 1 }
            print("[parity] numpy standard_normal seed \(seed): \(gold.count) draws, \(mismatches) not bit-identical (threshold 0)")
            XCTAssertEqual(mismatches, 0, "seed \(seed)")
        }
    }
}
