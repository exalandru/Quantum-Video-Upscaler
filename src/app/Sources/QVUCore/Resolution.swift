import Foundation

public struct Size: Codable, Equatable, Hashable, Sendable {
    public var w: Int
    public var h: Int
    public init(_ w: Int, _ h: Int) { self.w = w; self.h = h }
    public var label: String { "\(w)×\(h)" }
    public var pixels: Int { w * h }
}

public enum Resolution {
    public static let uhd = Size(3840, 2160)

    /// Largest size fitting 3840x2160 with the source aspect; snaps to exactly UHD when within 4 px (aspect remainder).
    public static func fit(_ s: Size, into box: Size = uhd) -> Size {
        let k = min(Double(box.w) / Double(s.w), Double(box.h) / Double(s.h))
        let w = Int((Double(s.w) * k).rounded()), h = Int((Double(s.h) * k).rounded())
        if abs(w - box.w) <= 4 && abs(h - box.h) <= 4 { return box }
        return Size(w - w % 2, h - h % 2)
    }

    /// numz: short side resized to `shortOut`, long side truncated, then cropped to even (854x480 -> 3842x2160).
    public static func seedvr2Output(_ s: Size, shortOut: Int) -> Size {
        if s.w >= s.h { return Size(Int(Double(shortOut) * Double(s.w) / Double(s.h)) / 2 * 2, shortOut) }
        return Size(shortOut, Int(Double(shortOut) * Double(s.h) / Double(s.w)) / 2 * 2)
    }

    public static func seedvr2ShortOut(_ o: SeedOutput, input: Size) -> Int {
        min(input.w, input.h) * o.factor
    }

    public static func output(of stage: Stage, input: Size) -> Size {
        guard stage.enabled else { return input }
        switch stage.kind {
        case .seedvr2: return seedvr2Output(input, shortOut: seedvr2ShortOut(stage.seedvr2.output, input: input))
        case .hone:
            return honeTarget(input: input, scale: stage.hone.scale)
        }
    }

    /// Size a Hone stage produces from `input`.
    public static func honeTarget(input: Size, scale: HoneScale) -> Size {
        switch scale {
        case .x1: return input
        case .x2: return Size(input.w * 2, input.h * 2)
        case .x4: return Size(input.w * 4, input.h * 4)
        case .size(let w, let h), .custom(let w, let h): return target(input: input, box: Size(w, h))
        }
    }

    /// `box` exactly when the input aspect matches it within 0.5 % (the remainder is cropped centred); otherwise the largest
    /// even size with the input aspect that fits inside the box (never stretched).
    public static func target(input: Size, box: Size) -> Size {
        aspectMatches(input, box) ? box : fit(input, into: box)
    }

    public static func aspectMatches(_ a: Size, _ b: Size, tolerance: Double = 0.005) -> Bool {
        guard a.w > 0, a.h > 0, b.w > 0, b.h > 0 else { return false }
        return abs((Double(a.w) / Double(a.h)) / (Double(b.w) / Double(b.h)) - 1) <= tolerance
    }

    public struct Link: Equatable, Sendable {
        public var stageID: UUID
        public var size: Size
        public var bypassed: Bool
        /// The stage makes the picture smaller than the previous one (orange warning in the UI).
        public var downscales: Bool
    }

    /// Size after every stage, with the downscale warning (bypassed stages never warn).
    public static func chain(source: Size, stages: [Stage]) -> [Link] {
        var cur = source
        return stages.map { st in
            let out = output(of: st, input: cur)
            let link = Link(stageID: st.id, size: out, bypassed: !st.enabled, downscales: st.enabled && out.h < cur.h)
            cur = out
            return link
        }
    }

    public static func finalSize(source: Size, stages: [Stage], output o: OutputSettings, lastStageSize: Size? = nil) -> Size {
        let last = lastStageSize ?? chain(source: source, stages: stages).last?.size ?? source
        switch o.size {
        case .uhd: return fit(last)
        case .lastStage: return Size(last.w - last.w % 2, last.h - last.h % 2)
        case .custom, .standard: return Size(o.customWidth, o.customHeight)
        }
    }
}

// MARK: - Standard sizes

/// Standard aspect ratios and the sizes offered for them (Hone Scale, Output Size).
public enum StandardSizes {
    public struct Aspect: Equatable, Sendable {
        public var name: String
        public var ratio: Double
        public var sizes: [Size]
    }

    public static func even(_ x: Double) -> Int { Int((x / 2).rounded()) * 2 }
    /// Short sides of the output size list: 720p, 1080p, 1440p, 4K, 5K, 6K, 7K, 8K.
    public static let heights = [720, 1080, 1440, 2160, 2880, 3456, 3780, 4320]
    public static func derived(_ ratio: Double) -> [Size] { heights.map { Size(even(Double($0) * ratio), $0) } }
    static func rotated(_ s: [Size]) -> [Size] { s.map { Size($0.h, $0.w) } }

    static let hd16x9 = derived(16.0 / 9)
    static let sd4x3 = derived(4.0 / 3)

    public static let aspects: [Aspect] = [
        Aspect(name: "16:9", ratio: 16.0 / 9, sizes: hd16x9),
        Aspect(name: "9:16", ratio: 9.0 / 16, sizes: rotated(hd16x9)),
        Aspect(name: "4:3", ratio: 4.0 / 3, sizes: sd4x3),
        Aspect(name: "3:4", ratio: 3.0 / 4, sizes: rotated(sd4x3)),
        Aspect(name: "1:1", ratio: 1, sizes: derived(1)),
        Aspect(name: "1.85:1", ratio: 1.85, sizes: derived(1.85)),
        Aspect(name: "2.39:1", ratio: 2.39, sizes: derived(2.39)),
        Aspect(name: "21:9", ratio: 64.0 / 27, sizes: derived(64.0 / 27)),
    ]

    /// The standard aspect `s` belongs to (within 0.5 %), closest one first.
    public static func aspect(of s: Size) -> Aspect? {
        guard s.w > 0, s.h > 0 else { return nil }
        let r = Double(s.w) / Double(s.h)
        return aspects.map { ($0, abs(r / $0.ratio - 1)) }.filter { $0.1 <= 0.005 }.min { $0.1 < $1.1 }?.0
    }

    /// Standard sizes for this input; empty for a non-standard aspect (then only factors and Custom are offered).
    public static func sizes(for input: Size) -> [Size] { aspect(of: input)?.sizes ?? [] }

    /// Friendly names of the standard sizes, by short side (so 4:3 2880x2160 is the \"4K\" equivalent).
    public static func name(of s: Size) -> String? {
        guard sizes(for: s).contains(s) else { return nil }
        switch min(s.w, s.h) {
        case 720: return "720p"; case 1080: return "1080p"; case 1440: return "1440p"; case 2160: return "4K"
        case 2880: return "5K"; case 3456: return "6K"; case 3780: return "7K"; case 4320: return "8K"; default: return nil
        }
    }

    /// Sizes for the final Output Size menu: the standard sizes of the aspect, or (non-standard aspect) the same short sides at the picture's own aspect.
    public static func outputSizes(for last: Size) -> [Size] {
        let s = sizes(for: last)
        if !s.isEmpty || last.w <= 0 || last.h <= 0 { return s }
        let r = Double(last.w) / Double(last.h)
        return last.w >= last.h ? derived(r) : derived(1 / r).map { Size($0.h, $0.w) }
    }
}
