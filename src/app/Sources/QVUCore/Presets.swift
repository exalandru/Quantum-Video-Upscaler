import Foundation

public struct Preset: Codable, Equatable, Identifiable, Sendable {
    public var name: String
    public var stages: [Stage]
    public var builtIn: Bool = false
    public var id: String { name }
    public init(name: String, stages: [Stage], builtIn: Bool = false) { self.name = name; self.stages = stages; self.builtIn = builtIn }

    enum CodingKeys: String, CodingKey { case name, stages }
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        name = try c.decode(String.self, forKey: .name); stages = try c.decode([Stage].self, forKey: .stages)
    }
    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(name, forKey: .name); try c.encode(stages, forKey: .stages)
    }
}

/// The output resolutions a preset can aim at (by short side, so portrait shots work too).
public struct PresetTarget: Equatable, Hashable, Sendable {
    public var shortSide: Int
    /// "720p HD", "1080p FHD", "2160p 4K UHD", "6K", "8K": the first part of the preset name.
    public var title: String
    /// Menu heading, e.g. "2160p · 4K UHD".
    public var heading: String
    public static let all: [PresetTarget] = [
        PresetTarget(shortSide: 720, title: "720p HD", heading: "720p · HD"),
        PresetTarget(shortSide: 1080, title: "1080p FHD", heading: "1080p · FHD"),
        PresetTarget(shortSide: 2160, title: "2160p 4K UHD", heading: "2160p · 4K UHD"),
        PresetTarget(shortSide: 3456, title: "6K", heading: "6K · 6144×3456"),
        PresetTarget(shortSide: 4320, title: "8K", heading: "8K · 4320p"),
    ]
}

public enum PresetTier: String, CaseIterable, Codable, Sendable {
    case fast = "Fast", balanced = "Balanced", detail = "Detail", detailStable = "Detail Stable"
    public var label: String { rawValue }
    /// The CLI spelling (`qvu-cli run detail-stable@2160 …`).
    public var token: String { rawValue.lowercased().replacingOccurrences(of: " ", with: "-") }
    /// One line for the menu / tooltip.
    public var blurb: String {
        switch self {
        case .fast: "Hone 1.0 only"
        case .balanced: "SeedVR2 3B + Hone 1.0"
        case .detail: "SeedVR2 7B sharp + Hone 1.0"
        case .detailStable: "SeedVR2 7B sharp + stabilise + Hone 1.0"
        }
    }
}

/// One entry of the preset menu for a given source: a preset plus why it is unavailable (output smaller than the input).
public struct PresetEntry: Equatable, Identifiable, Sendable {
    public var target: PresetTarget
    public var tier: PresetTier
    public var preset: Preset
    public var size: Size
    public var disabledReason: String?
    public var id: String { preset.name }
    public var isEnabled: Bool { disabledReason == nil }
}

public enum PresetPlanner {
    public static func name(_ t: PresetTarget, _ tier: PresetTier) -> String { "\(t.title) · \(tier.label)" }

    /// The exact output size of a target for this source: the target short side, the long side from the source aspect
    /// (the standard aspect it belongs to, else its own), even.
    public static func targetSize(_ t: PresetTarget, for source: Size) -> Size {
        let ratio = StandardSizes.aspect(of: source)?.ratio ?? Double(source.w) / Double(max(source.h, 1))
        if source.w >= source.h {
            if StandardSizes.aspect(of: source)?.name == "16:9" { return Size(StandardSizes.even(Double(t.shortSide) * 16.0 / 9), t.shortSide) }
            return Size(StandardSizes.even(Double(t.shortSide) * ratio), t.shortSide)
        }
        return Size(t.shortSide, StandardSizes.even(Double(t.shortSide) / ratio))
    }

    /// SeedVR2 factor (v7): the largest integer factor 2...6 whose output short side stays <= the target; if even ×2
    /// overshoots, ×2 anyway (Hone, or the final size, brings it down to the exact target). Presets never pick ×1.
    public static func seedvr2Output(inputShort s: Int, targetShort t: Int) -> SeedOutput {
        for f in stride(from: 6, through: 2, by: -1) where s * f <= t { return .factor(f) }
        return .x2
    }

    /// Why a preset is not offered for this source (nil = available). Equal size is fine; smaller is greyed.
    public static func disabledReason(_ t: PresetTarget, for source: Size) -> String? {
        let s = min(source.w, source.h)
        guard t.shortSide < s else { return nil }
        let out = targetSize(t, for: source)
        return "Output \(out.label) is smaller than the \(source.label) input"
    }

    public static func stages(tier: PresetTier, target: PresetTarget, source: Size) -> [Stage] {
        let size = targetSize(target, for: source)
        let finish = Stage.hone(.init(mode: .auto, scale: .size(size.w, size.h)))
        let out = seedvr2Output(inputShort: min(source.w, source.h), targetShort: target.shortSide)
        switch tier {
        case .fast: return [finish]
        case .balanced: return [.seedvr2(.init(model: .b3, output: out, precision: .q8)), finish]
        case .detail: return [.seedvr2(.init(model: .b7sharp, output: out, precision: .q8)), finish]
        // Detail with SeedVR2's temporal stabiliser on (default strength / radius / band) against fine-detail boiling.
        case .detailStable: return [.seedvr2(.init(model: .b7sharp, output: out, precision: .q8, stabilise: true)), finish]
        }
    }

    public static func catalog(for source: Size) -> [PresetEntry] {
        PresetTarget.all.flatMap { t in
            PresetTier.allCases.map { tier in
                PresetEntry(target: t, tier: tier,
                            preset: Preset(name: name(t, tier), stages: stages(tier: tier, target: t, source: source), builtIn: true),
                            size: targetSize(t, for: source), disabledReason: disabledReason(t, for: source))
            }
        }
    }

    /// The preset a new tab starts with: Detail at 2160p, or the next target up when the source is taller.
    public static func defaultEntry(for source: Size) -> PresetEntry {
        let c = catalog(for: source)
        return c.first { $0.tier == .detail && $0.target.shortSide >= max(2160, min(source.w, source.h)) } ?? c.first { $0.tier == .detail }!
    }
}

public enum Presets {
    /// Built-in presets for this source (output-resolution presets, sized to the shot).
    public static func builtIn(for source: Size) -> [Preset] { PresetPlanner.catalog(for: source).map(\.preset) }
    public static func all(user: [Preset], source: Size) -> [Preset] { builtIn(for: source) + user }
    public static func builtInNames() -> Set<String> { Set(PresetTarget.all.flatMap { t in PresetTier.allCases.map { PresetPlanner.name(t, $0) } }) }

    /// Stages with fresh identities (a preset is a template; every shot owns its own stage ids).
    public static func instantiate(_ preset: Preset) -> [Stage] {
        preset.stages.map { var s = $0; s.id = UUID(); return s }
    }

    /// A preset's "4K" Hone size becomes the best standard size of the shot's aspect (4:3 -> 2880x2160, 1:1 -> 2160x2160);
    /// non-standard aspects keep the 3840x2160 box (fitted with the aspect kept).
    public static func adapt(_ stages: [Stage], to source: Size) -> [Stage] {
        let sizes = StandardSizes.sizes(for: source)
        guard let best = sizes.last(where: { $0.h <= 2160 && $0.w <= 3840 }) ?? sizes.last else { return stages }
        return stages.map { st in
            var s = st
            if s.kind == .hone, s.hone.scale == .uhd { s.hone.scale = .size(best.w, best.h) }
            return s
        }
    }

    /// The preset a shot of this size starts with.
    public static func defaultPreset(for info: ShotInfo) -> Preset { PresetPlanner.defaultEntry(for: Size(info.width, info.height)).preset }

    /// Apply a pipeline to jobs that can still change (ready); returns the ids changed.
    @discardableResult
    public static func apply(stages: [Stage], to jobs: inout [Job], ids: Set<String>) -> [String] {
        var changed: [String] = []
        for i in jobs.indices where ids.contains(jobs[i].id) && jobs[i].state == .ready {
            jobs[i].pipeline = adapt(stages, to: Size(jobs[i].info.width, jobs[i].info.height)).map { var s = $0; s.id = UUID(); return s }
            jobs[i].records = []
            changed.append(jobs[i].id)
        }
        return changed
    }

    /// Does the pipeline still equal a preset (ignoring stage identity)?
    public static func matching(_ stages: [Stage], in presets: [Preset], source: Size? = nil) -> Preset? {
        func norm(_ s: [Stage]) -> [Stage] {
            s.map { var x = $0; x.id = UUID(uuidString: "00000000-0000-0000-0000-000000000000")!
                // the seed value is irrelevant while Auto is on
                if x.seedvr2.seedAuto { x.seedvr2.seed = 42 }
                return x }
        }
        return presets.first { p in norm(source.map { adapt(p.stages, to: $0) } ?? p.stages) == norm(stages) }
    }

    // MARK: user presets (<QVU home>/presets/<name>.json, a few hundred bytes each)
    public static func loadUser(from dir: URL) -> [Preset] {
        let files = (try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? []
        return files.filter { $0.pathExtension == "json" }.compactMap { try? JobStore.decoder().decode(Preset.self, from: Data(contentsOf: $0)) }
            .sorted { $0.name < $1.name }
    }
    public static func saveUser(_ preset: Preset, to dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let safe = preset.name.replacingOccurrences(of: "/", with: "-")
        try JobStore.atomicWrite(JobStore.encoder().encode(preset), to: dir.appendingPathComponent(safe + ".json"))
    }
}
