import Foundation

/// A/B synchronisation rules of the compare viewer (pure, no AVFoundation).
///
/// Rule: both sides always show the same *source frame index* = the playhead. A side's file may start mid-shot (a job over a
/// range, a preview still), so its player time is `playhead - startFrame`.
///
/// Cause of the v4 desync: a new `AVPlayerItem` starts at time 0 and `syncViewer()` only seeked when the playhead was outside the
/// common domain. After app launch / tab switch / changing a track the item sat at its own frame 0 while the playhead said N:
/// side A showed source frame 0, side B (a job starting at frame 40, or the preview still of frame N) another frame.
/// A preview still of an older frame also stayed visible while the playhead had moved on.
public enum ViewerSync {
    public struct Side: Equatable, Sendable {
        public var url: String
        public var startFrame: Int
        public var frames: Int
        public var isStill: Bool
        public init(url: String, startFrame: Int, frames: Int, isStill: Bool = false) {
            self.url = url; self.startFrame = startFrame; self.frames = frames; self.isStill = isStill
        }
    }

    /// A player item has to be replaced when the file or its first source frame changed.
    public static func needsNewItem(old: Side?, new: Side?) -> Bool {
        old?.url != new?.url || old?.startFrame != new?.startFrame
    }

    /// Player time (seconds) of a side for a playhead frame. Slightly inside the frame so frame-exact seeks do not land on the previous one.
    public static func seekSeconds(frame: Int, side: Side, fps: Double) -> Double {
        (Double(max(0, min(frame - side.startFrame, max(side.frames - 1, 0)))) + 0.01) / max(fps, 1)
    }

    public struct Plan: Equatable, Sendable {
        public var replaceA: Bool
        public var replaceB: Bool
        public var seekA: Double?
        public var seekB: Double?
    }

    /// What to do when the tracks (re)configured: every replaced item is seeked to the playhead at once. (Before: never, unless the
    /// playhead was outside the common domain.)
    public static func plan(frame: Int, fps: Double, oldA: Side?, newA: Side?, oldB: Side?, newB: Side?) -> Plan {
        let ra = needsNewItem(old: oldA, new: newA), rb = needsNewItem(old: oldB, new: newB)
        return Plan(replaceA: ra, replaceB: rb,
                    seekA: ra ? newA.map { seekSeconds(frame: frame, side: $0, fps: fps) } : nil,
                    seekB: rb ? (newB.flatMap { $0.isStill ? nil : seekSeconds(frame: frame, side: $0, fps: fps) }) : nil)
    }

    /// Source frames both sides have: A's frames, intersected with B's when B is a movie (a still has no range of its own).
    public static func domain(a: Side?, b: Side?) -> ClosedRange<Int>? {
        guard let a else { return nil }
        let ar = a.startFrame...(a.startFrame + a.frames - 1)
        guard let b, !b.isStill else { return ar }
        let lo = max(ar.lowerBound, b.startFrame), hi = min(ar.upperBound, b.startFrame + b.frames - 1)
        return lo <= hi ? lo...hi : nil
    }

    /// A preview still is shown only while it is the playhead's frame; otherwise side B is empty ("rendering…"), never a stale frame.
    public static func stillIsCurrent(stillFrame: Int, playhead: Int) -> Bool { stillFrame == playhead }

    /// The playhead after the domain changed (clamped into it).
    public static func clamp(frame: Int, to domain: ClosedRange<Int>?) -> Int {
        guard let d = domain else { return frame }
        return min(max(frame, d.lowerBound), d.upperBound)
    }
}
