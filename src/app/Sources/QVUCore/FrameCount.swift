import Foundation

public struct FrameCountMismatch: Error, LocalizedError, Equatable {
    public let expected: Int
    public let actual: Int
    public let file: String
    public var errorDescription: String? { "frame count mismatch in \(file): expected \(expected), found \(actual)" }
}

public enum FrameCountAssertion {
    /// A mismatch is a job failure: an encode must never silently drop or add frames.
    public static func check(expected: Int, actual: Int, file: String) throws {
        if expected != actual { throw FrameCountMismatch(expected: expected, actual: actual, file: file) }
    }
}
