import Foundation
import MLX

public enum WeightError: Error, CustomStringConvertible {
    case missing(String)
    case unused([String])
    case shape(key: String, expected: [Int], got: [Int])

    public var description: String {
        switch self {
        case .missing(let k): return "weight key missing in checkpoint: \(k)"
        case .unused(let ks): return "\(ks.count) checkpoint keys not consumed by the model, first: \(ks.prefix(5))"
        case .shape(let k, let e, let g): return "shape mismatch for \(k): expected \(e), got \(g)"
        }
    }
}

/// A checkpoint held as name -> array, where every consumer must `take` its keys. `finish()` fails if
/// anything is left over, so a silently ignored weight cannot happen.
public final class WeightStore {
    public private(set) var tensors: [String: MLXArray]
    private var used = Set<String>()

    public init(tensors: [String: MLXArray]) { self.tensors = tensors }

    public convenience init(safetensors url: URL) throws {
        try self.init(tensors: loadArrays(url: url))
    }

    public var keys: [String] { tensors.keys.sorted() }

    public func has(_ key: String) -> Bool { tensors[key] != nil }

    public func take(_ key: String, shape: [Int]? = nil) throws -> MLXArray {
        guard let a = tensors[key] else { throw WeightError.missing(key) }
        if let s = shape, a.shape != s { throw WeightError.shape(key: key, expected: s, got: a.shape) }
        used.insert(key)
        return a
    }

    public func finish() throws {
        let left = tensors.keys.filter { !used.contains($0) }.sorted()
        if !left.isEmpty { throw WeightError.unused(left) }
    }
}
