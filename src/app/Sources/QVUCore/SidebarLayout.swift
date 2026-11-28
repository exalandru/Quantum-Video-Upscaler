import Foundation

/// Widths of the two resizable side panels (pure, unit-tested). The viewer in between never gets narrower than `minViewer`.
public enum SidebarLayout {
    public static let leftDefault: Double = 372, rightDefault: Double = 320
    public static let leftMin: Double = 300, rightMin: Double = 260
    public static let minViewer: Double = 480
    /// Width of the draggable divider between a panel and the viewer.
    public static let dividerWidth: Double = 1

    /// The widest a panel may be given `total` window width and the `other` panel's current width.
    public static func maxWidth(total: Double, other: Double, minimum: Double) -> Double {
        max(minimum, total - other - minViewer - 2 * dividerWidth)
    }

    public static func clamp(_ w: Double, minimum: Double, total: Double, other: Double) -> Double {
        min(max(w, minimum), maxWidth(total: total, other: other, minimum: minimum))
    }
}
