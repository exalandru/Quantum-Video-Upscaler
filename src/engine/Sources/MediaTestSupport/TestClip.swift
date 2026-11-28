import Foundation
import SeedVR2MLX

/// Deterministic synthetic clips for the tests (replaces the external test-pattern generator the suites used before): a colour gradient with a moving bar and a
/// frame counter in the blue channel, written through the engine's own ProRes encoder.
public enum TestClip {
    /// rgb48le frame `i` of the pattern.
    public static func frame(_ i: Int, width: Int, height: Int) -> Data {
        var px = [UInt16](repeating: 0, count: width * height * 3)
        for y in 0 ..< height {
            for x in 0 ..< width {
                let o = (y * width + x) * 3
                let bar = abs(x - (i * 5) % width) < max(2, width / 16)
                px[o] = bar ? 60000 : UInt16(truncatingIfNeeded: x * 65535 / max(width - 1, 1))
                px[o + 1] = bar ? 60000 : UInt16(truncatingIfNeeded: y * 65535 / max(height - 1, 1))
                px[o + 2] = UInt16(truncatingIfNeeded: (i * 2500 + (x + y) * 200) % 65535)
            }
        }
        return px.withUnsafeBufferPointer { Data(buffer: $0) }
    }

    @discardableResult
    public static func write(_ path: String, width: Int = 96, height: Int = 64, frames: Int = 9, fps: String = "24/1", kind: MediaIO.Encoder.Kind = .final) throws -> [Data] {
        let enc = try MediaIO.Encoder(path: path, width: width, height: height, fps: fps, kind: kind)
        var all: [Data] = []
        for i in 0 ..< frames { let f = frame(i, width: width, height: height); all.append(f); try enc.write(f) }
        try enc.close()
        return all
    }
}
