import Foundation
import Observation

/// One open file. It owns its settings (pipeline, preset, range, output); queued jobs are frozen copies of them.
public struct DocTab: Codable, Equatable, Identifiable, Sendable {
    public var id: UUID
    public var shotPath: String
    public var name: String
    public var info: ShotInfo
    public var presetName: String?
    public var pipeline: [Stage]
    public var range: FrameRange?            // nil = full shot
    public var output: OutputSettings
    /// Viewer state that belongs to the file.
    public var frame: Int = 0
    public var previewOn: Bool = false
    /// Hone Auto values measured by the last preview, keyed by the stage's 1-based position among active stages.
    public var autoEstimates: [String: [String: Double]]?

    public init(id: UUID = UUID(), shotPath: String, info: ShotInfo, presetName: String? = nil, pipeline: [Stage], range: FrameRange? = nil, output: OutputSettings = .init()) {
        self.id = id; self.shotPath = shotPath; self.info = info; self.presetName = presetName; self.pipeline = pipeline
        self.range = range; self.output = output
        self.name = URL(fileURLWithPath: shotPath).deletingPathExtension().lastPathComponent
    }

    public var activeStages: [Stage] { pipeline.filter(\.enabled) }
    public var processedRange: FrameRange { range ?? FrameRange(start: 0, count: info.frames) }
    public var frameCount: Int { processedRange.count }
    public var isFullShot: Bool { range == nil }

    /// A new tab for a file: the preset suited to its size, adapted to its aspect.
    public static func fresh(path: String, info: ShotInfo) -> DocTab {
        let preset = Presets.defaultPreset(for: info)
        var output = OutputSettings(); output.size = .lastStage       // built-in presets end at the exact target size
        return DocTab(shotPath: path, info: info, presetName: preset.name,
                      pipeline: Presets.instantiate(preset), output: output)
    }

    /// The job 'Add to render queue' creates: a deep copy of the settings (fresh stage identities), independent of later edits of the tab.
    public func snapshot(order: Int = 0) -> Job {
        var j = Job(shotPath: shotPath, info: info, pipeline: pipeline.map { var s = $0; s.id = UUID(); return s }, output: output, order: order)
        j.range = range
        j.presetName = presetName
        return j
    }

    /// Replace the settings with those of a queued job ('Load these settings into the tab').
    public mutating func load(settingsOf job: Job, fixedSeeds: [Int: Int] = [:]) {
        pipeline = job.pipeline.map { var s = $0; s.id = UUID(); return s }
        for (i, seed) in fixedSeeds where i < pipeline.count && pipeline[i].kind == .seedvr2 { pipeline[i].seedvr2.seedAuto = false; pipeline[i].seedvr2.seed = seed }
        output = job.output
        range = job.range
        presetName = nil
        autoEstimates = nil
    }
}

struct TabsFile: Codable {
    var version = 1
    var activeID: UUID?
    var tabs: [DocTab]
}

/// Open tabs and the active one, persisted to `tabs.json` (small) after every change.
@MainActor
@Observable
public final class TabsModel {
    public private(set) var tabs: [DocTab] = []
    public var activeID: UUID?
    @ObservationIgnored public let file: URL?
    @ObservationIgnored public let thumbsDir: URL?
    /// User presets (the built-in ones depend on the shot and come from `Presets.builtIn(for:)`).
    @ObservationIgnored public var presets: () -> [Preset] = { [] }
    /// Reads a file's properties; replaced in tests.
    @ObservationIgnored public var probe: (URL) throws -> ShotInfo
    @ObservationIgnored public var makeThumbnail: (DocTab, URL) -> Void = { _, _ in }
    /// Called after every mutation (the app uses it to re-run the preview).
    @ObservationIgnored public var onChange: ((DocTab?) -> Void)?

    public init(file: URL?, thumbsDir: URL? = nil, probe: @escaping (URL) throws -> ShotInfo) {
        self.file = file; self.thumbsDir = thumbsDir; self.probe = probe
    }

    public var active: DocTab? { activeID.flatMap { tab($0) } }
    public func tab(_ id: UUID) -> DocTab? { tabs.first { $0.id == id } }
    public func tab(forPath path: String) -> DocTab? { tabs.first { $0.shotPath == path } }
    public func thumbnailURL(_ id: UUID) -> URL? { thumbsDir?.appendingPathComponent("\(id.uuidString).jpg") }

    // MARK: persistence
    public func save() {
        guard let file else { return }
        try? FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        if let d = try? JobStore.encoder().encode(TabsFile(activeID: activeID, tabs: tabs)) { try? JobStore.atomicWrite(d, to: file) }
    }

    /// Restores the tabs; files that no longer exist are dropped.
    public func load(fileExists: (String) -> Bool = { FileManager.default.fileExists(atPath: $0) }) {
        guard let file, let d = try? Data(contentsOf: file), let f = try? JobStore.decoder().decode(TabsFile.self, from: d) else { return }
        tabs = f.tabs.filter { fileExists($0.shotPath) }
        activeID = tabs.contains { $0.id == f.activeID } ? f.activeID : tabs.first?.id
    }

    // MARK: open / close
    /// Opens a file in a new tab, or activates the tab it is already open in.
    @discardableResult
    public func open(_ url: URL) throws -> DocTab {
        if let t = tab(forPath: url.path) { activate(t.id); return t }
        let t = DocTab.fresh(path: url.path, info: try probe(url))
        return add(t)
    }

    @discardableResult
    func add(_ t: DocTab) -> DocTab {
        tabs.append(t); activeID = t.id
        if let u = thumbnailURL(t.id) { makeThumbnail(t, u) }
        save(); onChange?(t)
        return t
    }

    public func activate(_ id: UUID) {
        guard tab(id) != nil, activeID != id else { return }
        activeID = id; save(); onChange?(active)
    }

    /// Closing a tab never touches jobs. The neighbour becomes active.
    public func close(_ id: UUID) {
        guard let i = tabs.firstIndex(where: { $0.id == id }) else { return }
        tabs.remove(at: i)
        if let u = thumbnailURL(id) { try? FileManager.default.removeItem(at: u) }
        if activeID == id { activeID = tabs.isEmpty ? nil : tabs[min(i, tabs.count - 1)].id }
        save(); onChange?(active)
    }

    /// Which tabs a bulk close removes, relative to `anchor` (the tab that was right-clicked).
    public enum CloseScope: Sendable { case others, toTheRight, toTheLeft, all }

    /// Tabs a bulk close would remove, in bar order. Empty when `anchor` is unknown (except for `.all`).
    public func tabs(toClose scope: CloseScope, relativeTo anchor: UUID) -> [UUID] {
        if scope == .all { return tabs.map(\.id) }
        guard let i = tabs.firstIndex(where: { $0.id == anchor }) else { return [] }
        switch scope {
        case .others: return tabs.indices.filter { $0 != i }.map { tabs[$0].id }
        case .toTheRight: return tabs[(i + 1)...].map(\.id)
        case .toTheLeft: return tabs[..<i].map(\.id)
        case .all: return []
        }
    }

    /// Closes several tabs at once (one save, one `onChange`). If the active tab goes, `anchor` becomes active when it survives,
    /// otherwise the nearest survivor. Never touches jobs.
    public func close(_ ids: [UUID], activating anchor: UUID? = nil) {
        let doomed = Set(ids)
        guard tabs.contains(where: { doomed.contains($0.id) }) else { return }
        let oldIndex = tabs.firstIndex { $0.id == activeID } ?? 0
        tabs.removeAll { doomed.contains($0.id) }
        for id in doomed { if let u = thumbnailURL(id) { try? FileManager.default.removeItem(at: u) } }
        if let a = activeID, doomed.contains(a) {
            if let anchor, tabs.contains(where: { $0.id == anchor }) { activeID = anchor }
            else { activeID = tabs.isEmpty ? nil : tabs[min(oldIndex, tabs.count - 1)].id }
        }
        save(); onChange?(active)
    }

    // MARK: edits
    public func update(_ id: UUID, notify: Bool = true, persist: Bool = true, _ body: (inout DocTab) -> Void) {
        guard let i = tabs.firstIndex(where: { $0.id == id }) else { return }
        let before = tabs[i]
        body(&tabs[i])
        guard tabs[i] != before else { return }
        if tabs[i].pipeline != before.pipeline { tabs[i].presetName = Presets.matching(tabs[i].pipeline, in: Presets.all(user: presets(), source: Size(tabs[i].info.width, tabs[i].info.height)), source: Size(tabs[i].info.width, tabs[i].info.height))?.name }
        if persist { save() }
        if notify { onChange?(tabs[i]) }
    }

    public func setRange(_ id: UUID, _ r: FrameRange?) {
        update(id) { t in t.range = r.flatMap { RangeEdit.normalized($0, total: t.info.frames) } }
    }

    public func applyPreset(_ id: UUID, _ p: Preset) {
        update(id) { t in
            t.pipeline = Presets.adapt(Presets.instantiate(p), to: Size(t.info.width, t.info.height)); t.autoEstimates = nil
            if p.builtIn { t.output.size = .lastStage }       // a built-in preset ends at its exact target size
        }
        update(id, notify: false) { $0.presetName = p.name }
    }

    /// 'Load these settings into the tab': opens (or activates) the file's tab and replaces its settings with the job's.
    @discardableResult
    public func loadSettings(of job: Job, fixedSeeds: [Int: Int] = [:]) -> DocTab {
        var t = tab(forPath: job.shotPath) ?? DocTab.fresh(path: job.shotPath, info: job.info)
        let isNew = tab(forPath: job.shotPath) == nil
        t.load(settingsOf: job, fixedSeeds: fixedSeeds)
        t.presetName = Presets.matching(t.pipeline, in: Presets.all(user: presets(), source: Size(t.info.width, t.info.height)), source: Size(t.info.width, t.info.height))?.name
        if isNew { return add(t) }
        update(t.id) { $0 = t }
        activate(t.id)
        return tab(t.id)!
    }
}
