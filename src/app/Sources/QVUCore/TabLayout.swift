import Foundation

/// Layout rules of the file-tab bar (pure, unit-tested): tabs first compact, then the bar scrolls.
public enum TabLayout {
    public static let minWidth: Double = 120
    public static let spacing: Double = 2

    public struct Result: Equatable, Sendable {
        public var widths: [Double]
        /// Even the compact tabs do not fit: the bar scrolls horizontally.
        public var scrolls: Bool
        /// Some tab is narrower than its natural width (compacted or scrolling).
        public var compact: Bool
        public var total: Double { widths.reduce(0, +) + spacing * Double(max(0, widths.count - 1)) }
    }

    /// Tab widths for `natural` widths (the width each tab wants) in `available` points.
    /// 1. everything fits: natural widths. 2. else tabs wider than the fair share shrink to it (water-filling; none below
    /// `minWidth`). 3. else every tab is `minWidth` and the bar scrolls.
    public static func widths(natural: [Double], available: Double, minWidth: Double = TabLayout.minWidth, spacing: Double = TabLayout.spacing) -> Result {
        let n = natural.count
        guard n > 0 else { return Result(widths: [], scrolls: false, compact: false) }
        let room = available - spacing * Double(n - 1)
        let nat = natural.map { max($0, minWidth) }
        if nat.reduce(0, +) <= room { return Result(widths: nat, scrolls: false, compact: false) }
        if minWidth * Double(n) > room { return Result(widths: Array(repeating: minWidth, count: n), scrolls: true, compact: true) }
        // water level L: sum(min(nat_i, L)) == room
        var lo = minWidth, hi = nat.max()!
        for _ in 0..<40 { let mid = (lo + hi) / 2; if nat.reduce(0, { $0 + min($1, mid) }) > room { hi = mid } else { lo = mid } }
        return Result(widths: nat.map { min($0, lo) }, scrolls: false, compact: true)
    }

    /// Scroll offset that shows tab `index` completely (the smallest move from `current`), clamped to the scrollable range.
    public static func offset(toReveal index: Int, widths: [Double], viewport: Double, current: Double, spacing: Double = TabLayout.spacing) -> Double {
        guard widths.indices.contains(index) else { return clamp(current, widths: widths, viewport: viewport, spacing: spacing) }
        let start = widths[..<index].reduce(0, +) + spacing * Double(index)
        let end = start + widths[index]
        var o = current
        if start < o { o = start } else if end > o + viewport { o = end - viewport }
        return clamp(o, widths: widths, viewport: viewport, spacing: spacing)
    }

    public static func clamp(_ offset: Double, widths: [Double], viewport: Double, spacing: Double = TabLayout.spacing) -> Double {
        let total = widths.reduce(0, +) + spacing * Double(max(0, widths.count - 1))
        return min(max(0, offset), max(0, total - viewport))
    }
}
