import Foundation
import MLX
import SeedVR2MLX

/// Minimal NumPy `.npy` (v1.0 / v2.0) reader and writer: little endian, C order, dtypes `<f2 <f4 <f8 <u2 <i2 |u1`.
/// This is the format of the frozen goldens (`$QVU_GOLDENS`, test-only), not regenerable.
public struct NPYArray {
    public enum Kind: String { case f16 = "<f2", f32 = "<f4", f64 = "<f8", u16 = "<u2", i16 = "<i2", u8 = "|u1" }
    public let kind: Kind
    public let shape: [Int]
    public let data: Data                       // raw little-endian element bytes

    public var count: Int { shape.reduce(1, *) }

    public init(kind: Kind, shape: [Int], data: Data) {
        self.kind = kind; self.shape = shape; self.data = data
    }

    public static func load(_ url: URL) throws -> NPYArray {
        let d = try Data(contentsOf: url, options: .alwaysMapped)
        guard d.count >= 10, d.prefix(6) == Data([0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59]) else { throw EngineError("not a .npy file: \(url.path)") }
        let major = d[d.startIndex + 6]
        let headerLen: Int, start: Int
        if major == 1 {
            headerLen = Int(d[d.startIndex + 8]) | Int(d[d.startIndex + 9]) << 8; start = 10
        } else {
            headerLen = (0 ..< 4).reduce(0) { $0 | Int(d[d.startIndex + 8 + $1]) << (8 * $1) }; start = 12
        }
        guard let header = String(data: d.subdata(in: start ..< start + headerLen), encoding: .ascii) else { throw EngineError("bad .npy header: \(url.path)") }
        func field(_ key: String) -> String? {
            guard let r = header.range(of: "'\(key)':") else { return nil }
            return String(header[r.upperBound...]).trimmingCharacters(in: .whitespaces)
        }
        guard let descrField = field("descr"), let q1 = descrField.firstIndex(of: "'"),
              let q2 = descrField[descrField.index(after: q1)...].firstIndex(of: "'"),
              let kind = Kind(rawValue: String(descrField[descrField.index(after: q1) ..< q2])) else {
            throw EngineError("unsupported .npy dtype in \(url.path): \(header)")
        }
        if let f = field("fortran_order"), f.hasPrefix("True") { throw EngineError("fortran-order .npy not supported: \(url.path)") }
        guard let s = field("shape"), let o = s.firstIndex(of: "("), let c = s.firstIndex(of: ")") else { throw EngineError("bad .npy shape: \(url.path)") }
        let shape = s[s.index(after: o) ..< c].split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        let a = NPYArray(kind: kind, shape: shape, data: Data())
        let bytes = a.count * kind.size
        let off = start + headerLen
        guard d.count >= off + bytes else { throw EngineError(".npy truncated: \(url.path)") }
        return NPYArray(kind: kind, shape: shape, data: d.subdata(in: off ..< off + bytes))
    }

    /// Elements as Double (any dtype).
    public func doubles() -> [Double] {
        data.withUnsafeBytes { raw -> [Double] in
            switch kind {
            case .f16: return raw.bindMemory(to: Float16.self).map { Double($0) }
            case .f32: return raw.bindMemory(to: Float.self).map { Double($0) }
            case .f64: return Array(raw.bindMemory(to: Double.self))
            case .u16: return raw.bindMemory(to: UInt16.self).map { Double($0) }
            case .i16: return raw.bindMemory(to: Int16.self).map { Double($0) }
            case .u8: return raw.bindMemory(to: UInt8.self).map { Double($0) }
            }
        }
    }

    public func floats() -> [Float] {
        if kind == .f32 { return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) } }
        return doubles().map { Float($0) }
    }

    /// As an MLX array of the stored dtype (float64 becomes float32: MLX has no float64 on the GPU).
    public func mlx() -> MLXArray {
        data.withUnsafeBytes { raw -> MLXArray in
            switch kind {
            case .f16: return MLXArray(raw.bindMemory(to: Float16.self), shape)
            case .f32: return MLXArray(raw.bindMemory(to: Float.self), shape)
            case .f64: return MLXArray(raw.bindMemory(to: Double.self).map { Float($0) }, shape)
            case .u16: return MLXArray(raw.bindMemory(to: UInt16.self), shape)
            case .i16: return MLXArray(raw.bindMemory(to: Int16.self), shape)
            case .u8: return MLXArray(raw.bindMemory(to: UInt8.self), shape)
            }
        }
    }
}

extension NPYArray.Kind {
    public var size: Int { switch self { case .f16, .u16, .i16: 2; case .f32: 4; case .f64: 8; case .u8: 1 } }
}
