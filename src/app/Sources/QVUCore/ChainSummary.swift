import Foundation

/// One-line description of a pipeline for the queue cards and the viewer pickers: "SeedVR2 7B sharp ×4 → Hone 4K".
public enum ChainSummary {
    public struct Part: Equatable, Sendable {
        public var kind: StageKind
        public var text: String        // "SeedVR2 7B sharp ×4"
    }

    public static func scaleLabel(_ s: HoneScale) -> String {
        switch s {
        case .size(3840, 2160), .custom(3840, 2160): return "4K"
        case .size(let w, let h), .custom(let w, let h): return "\(w)×\(h)"
        default: return s.label
        }
    }

    public static func parts(_ stages: [Stage]) -> [Part] {
        stages.filter(\.enabled).map { st in
            switch st.kind {
            case .seedvr2: return Part(kind: .seedvr2, text: "SeedVR2 \(st.seedvr2.model.label) \(st.seedvr2.output.label)")
            case .hone: return Part(kind: .hone, text: "Hone \(scaleLabel(st.hone.scale))")
            }
        }
    }

    /// "SeedVR2 7B sharp ×4 → Hone 4K", "Hone 4K only", "no stages".
    public static func text(_ stages: [Stage]) -> String {
        let p = parts(stages)
        if p.isEmpty { return "no stages" }
        return p.map(\.text).joined(separator: " → ") + (p.count == 1 ? " only" : "")
    }

    /// "0–144 · 6.0 s" (inclusive frame range and its duration).
    public static func rangeText(_ r: FrameRange, fps: Double) -> String {
        let secs = Double(r.count) / max(fps, 1)
        return "\(r.start)–\(r.end) · " + (secs >= 10 ? "\(Int(secs.rounded())) s" : String(format: "%.1f s", secs))
    }
}
