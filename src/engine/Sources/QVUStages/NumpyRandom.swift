import Foundation

/// Bit-exact port of `numpy.random.default_rng(seed).standard_normal(n)` (numpy >= 1.17 Generator):
/// SeedSequence(seed) -> PCG64 (128-bit LCG, XSL-RR output) -> 256-layer ziggurat (`random_standard_normal`).
/// Hone's grain draws `default_rng(seed * 100003 + frame)`, so the Swift stage reproduces the reference grain exactly.
/// Witness: NumpyRandomTests against goldens/hone_math/normals (numpy 2.5.4).
public struct NumpyRNG {
    var hi: UInt64, lo: UInt64          // state
    let incHi: UInt64, incLo: UInt64    // increment (odd)

    static let mulHi: UInt64 = 2549297995355413924
    static let mulLo: UInt64 = 4865540595714422341

    /// `default_rng(seed)` for a non-negative integer seed.
    public init(seed: UInt64) {
        let s = NumpyRNG.seedSequenceState(entropy: seed, words64: 4)
        // pcg64_set_seed: initstate = (s0 << 64) | s1, initseq = (s2 << 64) | s3
        let initHi = s[0], initLo = s[1], seqHi = s[2], seqLo = s[3]
        incHi = (seqHi << 1) | (seqLo >> 63)
        incLo = (seqLo << 1) | 1
        hi = 0; lo = 0
        step()
        let (l, c) = lo.addingReportingOverflow(initLo)
        lo = l; hi = hi &+ initHi &+ (c ? 1 : 0)
        step()
    }

    @inline(__always) mutating func step() {
        // state = state * MUL + inc (mod 2^128)
        let p = lo.multipliedFullWidth(by: NumpyRNG.mulLo)
        var h = p.high &+ lo &* NumpyRNG.mulHi &+ hi &* NumpyRNG.mulLo
        let (l, c) = p.low.addingReportingOverflow(incLo)
        h = h &+ incHi &+ (c ? 1 : 0)
        hi = h; lo = l
    }

    /// `next_uint64`: advance, then XSL-RR of the new state.
    @inline(__always) public mutating func nextUInt64() -> UInt64 {
        step()
        let x = hi ^ lo
        let rot = hi >> 58
        return (x >> rot) | (x << ((64 &- rot) & 63))
    }

    @inline(__always) mutating func nextDouble() -> Double { Double(nextUInt64() >> 11) * (1.0 / 9007199254740992.0) }

    /// numpy `random_standard_normal`.
    @inline(__always) public mutating func standardNormal() -> Double {
        while true {
            var r = nextUInt64()
            let idx = Int(r & 0xFF)
            r >>= 8
            let sign = r & 1
            let rabs = (r >> 1) & 0x000F_FFFF_FFFF_FFFF
            var x = Double(rabs) * NumpyZiggurat.wi[idx]
            if sign & 1 == 1 { x = -x }
            if rabs < NumpyZiggurat.ki[idx] { return x }
            if idx == 0 {
                while true {
                    let xx = -NumpyZiggurat.invR * log1p(-nextDouble())
                    let yy = -log1p(-nextDouble())
                    if yy + yy > xx * xx { return (rabs >> 8) & 1 == 1 ? -(NumpyZiggurat.r + xx) : NumpyZiggurat.r + xx }
                }
            } else {
                if (NumpyZiggurat.fi[idx - 1] - NumpyZiggurat.fi[idx]) * nextDouble() + NumpyZiggurat.fi[idx] < exp(-0.5 * x * x) { return x }
            }
        }
    }

    /// `standard_normal(n).astype(np.float32)`.
    public mutating func standardNormalFloat32(count: Int) -> [Float] {
        var out = [Float](repeating: 0, count: count)
        out.withUnsafeMutableBufferPointer { p in for i in 0 ..< count { p[i] = Float(standardNormal()) } }
        return out
    }

    // ---------------------------------------------------------------- SeedSequence
    static let initA: UInt32 = 0x43b0_d7e5, multA: UInt32 = 0x931e_8875
    static let initB: UInt32 = 0x8b51_f9dd, multB: UInt32 = 0x58f3_8ded
    static let mixMultL: UInt32 = 0xca01_f9dd, mixMultR: UInt32 = 0x4973_f715
    static let poolSize = 4

    /// `SeedSequence(entropy).generate_state(words64, np.uint64)`.
    static func seedSequenceState(entropy: UInt64, words64: Int) -> [UInt64] {
        // _int_to_uint32_array: little-endian 32-bit words, [0] for 0
        var ent: [UInt32] = []
        var n = entropy
        if n == 0 { ent = [0] }
        while n > 0 { ent.append(UInt32(truncatingIfNeeded: n)); n >>= 32 }
        var hashConst = initA
        func hashmix(_ v: UInt32) -> UInt32 {
            var value = v ^ hashConst
            hashConst = hashConst &* multA
            value = value &* hashConst
            return value ^ (value >> 16)
        }
        func mix(_ x: UInt32, _ y: UInt32) -> UInt32 {
            let r = mixMultL &* x &- mixMultR &* y
            return r ^ (r >> 16)
        }
        var pool = [UInt32](repeating: 0, count: poolSize)
        for i in 0 ..< poolSize { pool[i] = hashmix(i < ent.count ? ent[i] : 0) }
        for s in 0 ..< poolSize { for d in 0 ..< poolSize where s != d { pool[d] = mix(pool[d], hashmix(pool[s])) } }
        if ent.count > poolSize { for s in poolSize ..< ent.count { for d in 0 ..< poolSize { pool[d] = mix(pool[d], hashmix(ent[s])) } } }
        var hc = initB
        var words32: [UInt32] = []
        for i in 0 ..< words64 * 2 {
            var v = pool[i % poolSize] ^ hc
            hc = hc &* multB
            v = v &* hc
            words32.append(v ^ (v >> 16))
        }
        return (0 ..< words64).map { UInt64(words32[2 * $0]) | UInt64(words32[2 * $0 + 1]) << 32 }
    }
}
