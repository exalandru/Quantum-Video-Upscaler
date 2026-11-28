import Foundation

/// Edits of the processed range. Handles cannot cross; everything clamps to the shot.
public enum RangeEdit {
    public static func full(total: Int) -> FrameRange { FrameRange(start: 0, count: max(1, total)) }

    public static func clamp(_ r: FrameRange, total: Int) -> FrameRange {
        let t = max(1, total)
        let s = min(max(0, r.start), t - 1)
        return FrameRange(start: s, count: min(max(1, r.count), t - s))
    }
    /// Move the In handle (the Out frame stays).
    public static func setStart(_ r: FrameRange, to s: Int, total: Int) -> FrameRange {
        let c = clamp(r, total: total)
        let ns = min(max(0, s), c.end)
        return FrameRange(start: ns, count: c.end - ns + 1)
    }
    /// Move the Out handle; `e` is the last processed frame, inclusive.
    public static func setEnd(_ r: FrameRange, to e: Int, total: Int) -> FrameRange {
        let c = clamp(r, total: total)
        let ne = min(max(c.start, e), max(1, total) - 1)
        return FrameRange(start: c.start, count: ne - c.start + 1)
    }
    /// Slide the whole range by `delta` frames; the length stays, it stops at the shot ends.
    public static func slide(_ r: FrameRange, by delta: Int, total: Int) -> FrameRange {
        let c = clamp(r, total: total)
        let ns = min(max(0, c.start + delta), max(1, total) - c.count)
        return FrameRange(start: ns, count: c.count)
    }
    /// nil when the range covers the whole shot (stored as Full shot).
    public static func normalized(_ r: FrameRange, total: Int) -> FrameRange? {
        let c = clamp(r, total: total)
        return c.start == 0 && c.count == total ? nil : c
    }
}

/// Geometry of the bottom strip.
public enum StripPlan {
    /// Thumbnails so that, at the strip height and the video aspect, the cells fill the width (the last one may be a bit narrower than natural).
    public static func thumbnailCount(width: Double, height: Double, aspect: Double) -> Int {
        guard width > 0, height > 0, aspect > 0 else { return 1 }
        return max(1, Int((width / (height * aspect)).rounded(.up)))
    }
    /// Distinct frames spread evenly over the shot: the centre of each of `count` equal segments.
    public static func frameIndices(count: Int, frames: Int) -> [Int] {
        guard count > 0, frames > 0 else { return [] }
        return (0..<count).map { min(frames - 1, Int(Double(frames) * (Double($0) + 0.5) / Double(count))) }
    }
    /// Integer pixel edges of `count` cells in `width` (no seams between cells).
    public static func cellEdges(count: Int, width: Double) -> [Double] {
        (0...count).map { (Double($0) * width / Double(max(count, 1))).rounded() }
    }
    public static func frame(forX x: Double, width: Double, total: Int) -> Int {
        guard width > 0 else { return 0 }
        return min(max(0, Int((x / width * Double(total)).rounded(.down))), total - 1)
    }
    public static func x(forFrame f: Int, width: Double, total: Int) -> Double { width * Double(f) / Double(max(total, 1)) }
}
