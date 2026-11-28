import Foundation

/// Output file name template (v6). Tokens: `{name}` source base name, `{preset}`, `{chain}` short chain (`7Bs-x4_stab_H4K`),
/// `{size}` (`3840x2160`), `{seed}` (fixed seed or `auto`), `{date}` (`yyyyMMdd-HHmmss`), `{n}` counter (first free number).
/// The name is resolved once, when the job is added to the render queue; a file that already exists is never overwritten
/// (`_2`, `_3`, ... is appended).
public enum OutputNaming {
    public static let defaultTemplate = "{name}_{chain}_{size}_{date}"
    public static let tokens = ["{name}", "{preset}", "{chain}", "{size}", "{seed}", "{date}", "{n}"]

    public struct Context: Sendable {
        public var name: String
        public var preset: String?
        public var stages: [Stage]
        public var size: Size
        public var date: Date
        public init(name: String, preset: String?, stages: [Stage], size: Size, date: Date = Date()) {
            self.name = name; self.preset = preset; self.stages = stages; self.size = size; self.date = date
        }
    }

    public static func dateString(_ d: Date) -> String {
        let f = DateFormatter(); f.dateFormat = "yyyyMMdd-HHmmss"; f.locale = Locale(identifier: "en_US_POSIX")
        return f.string(from: d)
    }

    /// `7Bs-x4_stab_H4K`: SeedVR2 model + factor, `stab` when its temporal stabilisation runs, Hone + target.
    public static func chain(_ stages: [Stage]) -> String {
        var parts: [String] = []
        for st in stages where st.enabled {
            switch st.kind {
            case .seedvr2:
                let m: String
                switch st.seedvr2.model { case .b3: m = "3B"; case .b7: m = "7B"; case .b7sharp: m = "7Bs" }
                let o: String
                o = st.seedvr2.output.spec
                parts.append("\(m)-\(o)")
                if st.seedvr2.stabilises { parts.append("stab") }
            case .hone:
                switch st.hone.scale {
                case .x1, .x2, .x4: parts.append("Hx" + st.hone.scale.spec.dropLast())
                case .size(let w, let h), .custom(let w, let h):
                    parts.append(w == 3840 && h == 2160 ? "H4K" : "H\(h)p")
                }
            }
        }
        return parts.isEmpty ? "none" : parts.joined(separator: "_")
    }

    /// Characters that cannot be in a file name (`/`, `:`, control characters) are replaced; the result never starts with a dot.
    public static func sanitise(_ s: String) -> String {
        var out = String(s.unicodeScalars.map { ($0 == "/" || $0 == ":" || $0.value < 32) ? "-" : Character($0) })
        out = out.trimmingCharacters(in: .whitespaces)
        while out.hasPrefix(".") { out.removeFirst() }
        return out
    }

    /// The template with the tokens replaced (`{n}` -> `n`). An empty result falls back to `{name}`.
    public static func resolve(_ template: String, _ c: Context, n: Int = 1) -> String {
        let t = template.trimmingCharacters(in: .whitespaces)
        let seed: String = {
            for st in c.stages where st.enabled && st.kind == .seedvr2 { return st.seedvr2.seedAuto ? "auto" : String(st.seedvr2.seed) }
            return "none"
        }()
        var s = t.isEmpty ? defaultTemplate : t
        let map: [(String, String)] = [("{name}", c.name), ("{preset}", sanitise(c.preset ?? "custom").replacingOccurrences(of: " ", with: "-")),
                                       ("{chain}", chain(c.stages)), ("{size}", "\(c.size.w)x\(c.size.h)"), ("{seed}", seed),
                                       ("{date}", dateString(c.date)), ("{n}", String(n))]
        for (k, v) in map { s = s.replacingOccurrences(of: k, with: v) }
        s = sanitise(s)
        return s.isEmpty ? sanitise(c.name) : s
    }

    /// `base` -> `base`, `base_2`, `base_3` ... the first one for which `isTaken` is false. With a `{n}` token the counter is the
    /// first free number instead (`clip_1`, `clip_2`), and `_2` suffixes are only a last resort.
    public static func unique(template: String, _ c: Context, isTaken: (String) -> Bool) -> String {
        if template.contains("{n}") {
            for n in 1...9999 {
                let cand = resolve(template, c, n: n)
                if !isTaken(cand) { return cand }
            }
        }
        let base = resolve(template, c)
        return unique(base: base, isTaken: isTaken)
    }

    public static func unique(base: String, isTaken: (String) -> Bool) -> String {
        if !isTaken(base) { return base }
        var n = 2
        while isTaken("\(base)_\(n)") { n += 1 }
        return "\(base)_\(n)"
    }

    /// The Flat -> Rec.709 LUT next to a final file follows its (collision-free) name.
    public static func lutName(forFinal url: URL) -> String { url.deletingPathExtension().lastPathComponent + "_flat_to_709.cube" }

    /// File name (with colour suffix and extension) for a frozen base name.
    public static func fileName(base: String, colour: ColourMode) -> String { base + colour.fileSuffix + ".mov" }
}
