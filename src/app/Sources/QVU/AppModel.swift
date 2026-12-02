import SwiftUI
import AppKit
import AVFoundation
import UserNotifications
import QVUCore

/// Small image cache for tab and job thumbnails (JPEGs of a few tens of KB).
@MainActor
enum ThumbCache {
    private static var cache: [String: NSImage] = [:]
    static func image(_ url: URL?) -> NSImage? {
        guard let url else { return nil }
        if let c = cache[url.path] { return c }
        guard let img = NSImage(contentsOf: url) else { return nil }
        if cache.count > 200 { cache.removeAll() }
        cache[url.path] = img
        return img
    }
}

@MainActor
@Observable
final class AppModel: JobNotifier {
    static let shared = AppModel()
    let queue: QueueController
    let tabs: TabsModel
    let lane: PreviewLane
    let player = PlayerController()
    /// Warm MLX engine of the preview lane; stopped when the queue needs the GPU, after 5 min idle and on quit.
    let mlxServer: MLXServer

    /// The queue card that is highlighted (clicking one also activates the file's tab when it is open).
    var selectedJobID: String?

    // presets
    var userPresets: [Preset] = []

    // status bar
    var modelStatus: [SystemInfo.ModelStatus] = []
    var scratchFreeGB = 0.0

    // viewer
    var viewerMode: ViewerMode = .split { didSet { if viewerMode != .ab { abShowsB = true } } }
    var trackAID: String? = "source"
    var trackBID: String?
    var split = 0.5
    var zoom: ZoomMode = .fit
    var pan: CGPoint = .zero
    var abShowsB = true
    var frame = 0
    var stageSize: CGSize = CGSize(width: 800, height: 450)
    /// Thumbnails of the bottom strip (aspect-filled, edge to edge); the count follows the strip width.
    var stripThumbs: [CGImage] = []
    private var thumbCache: [String: [CGImage]] = [:]
    private var thumbTask: Task<Void, Never>?
    private var stillCache: [String: CGImage] = [:]
    var isPlaying = false
    var showSettings = false

    // model installs (install sheet)
    var installSheetModel: SeedModel?
    var installSheetPrecision: SeedPrecision?
    var installProgress: InstallProgress?
    var installError: String?
    var installing: Bool { installTask != nil }
    private var installTask: Task<Void, Never>?
    /// The installed model the user asked to remove (the confirmation alert is up).
    var modelPendingRemove: InstallTarget?
    var toast: String?
    private var toastTask: Task<Void, Never>?
    private var shownTabID: UUID?

    /// Built-in presets are sized to the shot; user presets are stored as saved.
    func presets(for source: Size) -> [Preset] { Presets.all(user: userPresets, source: source) }

    init(queue: QueueController? = nil) {
        let queue = queue ?? QueueController()
        self.queue = queue
        let paths = queue.paths
        var cfg = MLXServer.Config(executable: paths.mlxEngine, logURL: paths.previewsDir.appendingPathComponent("mlx-server.log"))
        let server = MLXServer(config: cfg)
        self.mlxServer = server
        queue.willUseGPU = { [server] in server.stop() }
        self.tabs = TabsModel(file: paths.tabsFile, thumbsDir: paths.thumbsDir, probe: { try MediaProbe.probe($0) })
        self.lane = PreviewLane()
        queue.notifier = self
        queue.loadFromDisk()
        queue.ensureCalibrationFile()
        userPresets = Presets.loadUser(from: paths.presetsDir)

        tabs.presets = { [weak self] in self?.userPresets ?? [] }
        tabs.makeThumbnail = { tab, url in try? MediaProbe.thumbnail(of: URL(fileURLWithPath: tab.shotPath), info: tab.info, to: url) }
        tabs.load()
        tabs.onChange = { [weak self] t in MainActor.assumeIsolated { self?.tabChanged(t) } }

        let renderer = PreviewRenderer(paths: paths, server: server, installer: queue.installer)
        lane.use(renderer)
        lane.gpuBusy = { [weak queue] in MainActor.assumeIsolated { queue?.running ?? false } }
        lane.onResult = { [weak self] r in MainActor.assumeIsolated { self?.previewArrived(r) } }

        player.onFrame = { [weak self] f in self?.playerTick(f) }
        refreshStatus()
        shownTabID = tabs.activeID
        if let t = tabs.active { frame = t.frame }
        resetTracks()
        syncViewer()
        if let t = tabs.active, t.previewOn { lane.request(tab: t) }
    }

    // MARK: derived
    var tab: DocTab? { tabs.active }

    var tracks: [ViewerTrack] {
        guard let t = tab else { return [] }
        _ = lane.revision
        return TrackBuilder.tracks(for: t, jobs: queue.visibleJobs, preview: lane.results[t.id])
    }
    var trackA: ViewerTrack? { tracks.first { $0.id == trackAID } ?? tracks.first }
    var trackB: ViewerTrack? { tracks.first { $0.id == trackBID } }
    var playerDomain: ClosedRange<Int>? { player.domain }

    var previewState: PreviewState? { tab.map { _ = lane.revision; return lane.state(tab: $0) } }

    /// A preview still as an image (16-bit PNG), cached by path.
    func stillImage(_ url: URL) -> CGImage? {
        if let c = stillCache[url.path] { return c }
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil), let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
        if stillCache.count > 4 { stillCache.removeAll() }
        stillCache[url.path] = img
        return img
    }

    // MARK: lifecycle / status
    func refreshStatus() {
        modelStatus = SystemInfo.modelStatus(paths: queue.paths)
        scratchFreeGB = SystemInfo.freeDiskGB(at: queue.paths.home)
    }

    nonisolated func notify(title: String, body: String) {
        guard Bundle.main.bundleIdentifier != nil else { return }
        let c = UNMutableNotificationContent(); c.title = title; c.body = body; c.sound = .default
        UNUserNotificationCenter.current().add(UNNotificationRequest(identifier: UUID().uuidString, content: c, trigger: nil))
    }

    func requestNotificationAuth() {
        guard Bundle.main.bundleIdentifier != nil else { return }
        UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { _, _ in }
    }

    // MARK: tabs
    func openFiles(_ urls: [URL]) {
        for u in urls where ["mov", "mp4", "m4v"].contains(u.pathExtension.lowercased()) {
            do { _ = try tabs.open(u) } catch { queue.lastMessage = error.localizedDescription }
        }
    }

    func openPanel() {
        let p = NSOpenPanel()
        p.allowsMultipleSelection = true; p.canChooseDirectories = false
        p.allowedContentTypes = [.movie, .mpeg4Movie, .quickTimeMovie]
        p.prompt = "Open"
        if p.runModal() == .OK { openFiles(p.urls) }
    }

    func closeTab(_ id: UUID? = nil) {
        guard let id = id ?? tabs.activeID else { return }
        lane.cancel(tab: id, forget: true)
        tabs.close(id)
    }

    /// Tab context menu: close the other tabs / those to the right / to the left / all of them.
    func closeTabs(_ scope: TabsModel.CloseScope, relativeTo anchor: UUID) {
        let ids = tabs.tabs(toClose: scope, relativeTo: anchor)
        for id in ids { lane.cancel(tab: id, forget: true) }
        tabs.close(ids, activating: anchor)
    }

    /// Render queue: remove every finished job.
    func clearFinishedJobs() {
        let ids = Set(queue.finishedJobIDs)
        queue.clearFinished()
        if let s = selectedJobID, ids.contains(s) { selectedJobID = nil }
        syncViewer()
    }

    /// The active tab changed or one of its settings did.
    private func tabChanged(_ t: DocTab?) {
        if t?.id != shownTabID {
            // switched tab: park the playhead of the old one, restore the new one's
            if let old = shownTabID, tabs.tab(old) != nil { tabs.update(old, notify: false) { $0.frame = frame } }
            shownTabID = t?.id
            stripThumbs = []
            frame = t?.frame ?? 0
            resetTracks()
            syncViewer()
        }
        if let t, t.id == tabs.activeID, t.previewOn, !isPlaying { lane.request(tab: t) }
    }

    private func resetTracks() {
        trackAID = "source"
        if let t = tab, t.previewOn { trackBID = "preview" }
        else { trackBID = tracks.last(where: { $0.id.hasPrefix("job:") })?.id }
    }

    private func previewArrived(_ r: PreviewResult) {
        if let t = tab, t.id == r.tabID, !r.autoEstimates.isEmpty { tabs.update(t.id, notify: false) { $0.autoEstimates = r.autoEstimates } }
        syncViewer()
    }

    // MARK: settings of the active tab
    func editPipeline(_ body: (inout [Stage]) -> Void) {
        guard let t = tab else { return }
        tabs.update(t.id) { body(&$0.pipeline) }
    }
    func editOutput(_ body: (inout OutputSettings) -> Void) {
        guard let t = tab else { return }
        tabs.update(t.id) { body(&$0.output) }
    }
    func applyPreset(_ p: Preset) {
        guard let t = tab else { return }
        tabs.applyPreset(t.id, p)
    }

    // MARK: model installs
    /// Opens the install sheet for a SeedVR2 model (default: the active stage's model, else 7B sharp).
    func openInstallSheet(model: SeedModel? = nil, precision: SeedPrecision? = nil) {
        installSheetModel = model ?? installProgress.flatMap { if case .seedvr2(let m, _) = $0.target { m } else { nil } } ?? .b7sharp
        installSheetPrecision = precision
        if !installing { installError = nil }
    }
    func closeInstallSheet() { installSheetModel = nil }

    func startInstall(_ target: InstallTarget) {
        guard installTask == nil else { return }
        installError = nil
        installProgress = InstallProgress(target: target, phase: .checkingDisk)
        let installer = queue.installer
        installTask = Task { [weak self] in
            do {
                try await installer.install(target) { p in Task { @MainActor in self?.installProgress = p } }
            } catch {
                await MainActor.run { self?.installError = error.localizedDescription }
            }
            await MainActor.run {
                self?.installTask = nil
                self?.refreshStatus()
                if let p = self?.installProgress, p.phase == .completed, target == .hone { self?.showToast("Hone installed") }
            }
        }
    }
    func cancelInstall() { queue.installer.cancel() }

    /// Why an installed model cannot be removed right now (a render or a preview may be reading its weights), else nil.
    var removeBlockedReason: String? {
        if installing { return "An install is running" }
        if queue.running { return "A render is running: wait for it or pause the queue" }
        if lane.scheduler.running != nil { return "A preview is rendering" }
        return nil
    }
    func confirmRemove(_ target: InstallTarget) {
        if let r = removeBlockedReason { installError = "Cannot remove \(target.title) now: \(r)."; return }
        installError = nil
        modelPendingRemove = target
    }
    /// Deletes the model's files. The warm preview engine is stopped first, so the removed weights leave the memory too.
    func performRemove(_ target: InstallTarget) {
        modelPendingRemove = nil
        if let r = removeBlockedReason { installError = "Cannot remove \(target.title) now: \(r)."; return }
        let models = queue.paths.models
        let freed = models.bytesFreed(by: target)
        mlxServer.stop()
        do {
            try models.remove(target)
            showToast(String(format: "Removed %@ · %.1f GB freed", target.title, Double(freed) / 1e9))
        } catch {
            installError = "Could not remove \(target.title): \(error.localizedDescription)"
        }
        refreshStatus()
    }

    /// Settings: the default folder of finished renders (a job's own folder wins).
    func chooseDefaultOutputFolder() {
        let p = NSOpenPanel(); p.canChooseDirectories = true; p.canChooseFiles = false; p.canCreateDirectories = true; p.prompt = "Choose"
        p.directoryURL = queue.outputFolderURL
        if p.runModal() == .OK, let u = p.url { queue.settings.outputFolder = u.path }
    }

    func chooseOutputFolder() {
        guard tab != nil else { return }
        let p = NSOpenPanel(); p.canChooseDirectories = true; p.canChooseFiles = false; p.canCreateDirectories = true; p.prompt = "Choose"
        if p.runModal() == .OK, let u = p.url { editOutput { $0.folder = u.path } }
    }

    func saveCurrentAsPreset() {
        guard let t = tab else { return }
        let alert = NSAlert()
        alert.messageText = "Save pipeline as preset"
        alert.informativeText = "Stored as a small JSON file in \(queue.paths.presetsDir.path)."
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 260, height: 24))
        field.placeholderString = "Preset name"
        alert.accessoryView = field
        alert.addButton(withTitle: "Save"); alert.addButton(withTitle: "Cancel")
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        let name = field.stringValue.trimmingCharacters(in: .whitespaces)
        guard !name.isEmpty, !Presets.builtInNames().contains(name) else { return }
        do {
            try Presets.saveUser(Preset(name: name, stages: t.pipeline), to: queue.paths.presetsDir)
            userPresets = Presets.loadUser(from: queue.paths.presetsDir)
            tabs.update(t.id, notify: false) { $0.presetName = name }
        } catch { queue.lastMessage = "Cannot save preset: \(error.localizedDescription)" }
    }

    // MARK: render queue
    /// 'Add to render queue': a frozen copy of the active tab's settings goes to the end of the queue.
    func addToQueue() {
        guard let t = tab else { return }
        _ = queue.enqueue(t.snapshot(), thumbnail: tabs.thumbnailURL(t.id))
        showToast("Added to render queue")
    }

    func showToast(_ text: String) {
        toast = text
        toastTask?.cancel()
        toastTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 1_400_000_000)
            if !Task.isCancelled { self?.toast = nil }
        }
    }

    /// 'Load these settings into the tab' (also opens the file's tab when it was closed).
    func loadSettings(of job: Job, keepSeed: Bool = false) {
        tabs.loadSettings(of: job, fixedSeeds: keepSeed ? queue.usedSeeds(of: job.id) : [:])
        selectedJobID = job.id
    }

    func selectJob(_ job: Job) {
        selectedJobID = job.id
        if let t = tabs.tab(forPath: job.shotPath) { tabs.activate(t.id) }
    }

    func removeJob(_ id: String) {
        queue.remove(id)
        if selectedJobID == id { selectedJobID = nil }
        syncViewer()
    }

    // MARK: Preview frame switch
    func setPreview(_ on: Bool) {
        guard let t = tab else { return }
        tabs.update(t.id, notify: false) { $0.previewOn = on; $0.frame = frame }
        if on {
            trackBID = "preview"
            if viewerMode == .ab { abShowsB = true }
            lane.request(tab: tabs.tab(t.id)!)
        } else {
            lane.cancel(tab: t.id)
        }
        syncViewer()
    }

    // MARK: viewer
    func syncViewer() {
        let t = tracks
        if trackAID == nil || !t.contains(where: { $0.id == trackAID }) { trackAID = "source" }
        if trackBID == nil || !t.contains(where: { $0.id == trackBID }) {
            // B keeps pointing at the preview while it is switched on (its still arrives later)
            if let tb = tab, tb.previewOn { trackBID = "preview" }
            else { trackBID = t.last(where: { $0.id != "source" })?.id }
        }
        // Both sides are (re)positioned on the playhead whenever a track changes; the playhead only moves when the common domain excludes it.
        let wanted = frame
        let clamped = ViewerSync.clamp(frame: wanted, to: ViewerSync.domain(a: syncSide(trackA), b: syncSide(trackB)))
        frame = clamped
        player.set(a: trackA, b: trackB, fps: tab?.info.fpsValue ?? 24, frame: clamped)
        if clamped != wanted, let t = tab { player.seek(frame: clamped); tabs.update(t.id, notify: false) { $0.frame = clamped } }
    }

    private func syncSide(_ t: ViewerTrack?) -> ViewerSync.Side? {
        t.map { ViewerSync.Side(url: $0.url.path, startFrame: $0.startFrame, frames: $0.frames, isStill: $0.isStill) }
    }

    func playerTick(_ f: Int) {
        if player.isPlaying { frame = f }
        isPlaying = player.isPlaying
    }

    func scrub(to f: Int) {
        guard let t = tab else { return }
        var v = min(max(f, 0), t.info.frames - 1)
        if let d = player.domain { v = min(max(v, d.lowerBound), d.upperBound) }
        frame = v
        player.pause(); isPlaying = false
        player.seek(frame: frame)
        tabs.update(t.id) { $0.frame = v }       // the preview follows the playhead once it stops (debounced in the lane)
    }

    func togglePlay() {
        if player.isPlaying {
            player.pause(); isPlaying = false
            if let t = tab { tabs.update(t.id) { $0.frame = frame } }
        } else {
            if let d = player.domain, frame >= d.upperBound { frame = d.lowerBound }
            player.play(from: frame); isPlaying = true
        }
    }

    func setZoom(_ z: ZoomMode) { zoom = z; if z == .fit { pan = .zero } }

    /// Layer scale for the current zoom: Fit = 1; 1:1 = one video pixel per device pixel of the larger of A/B.
    func zoomScale(viewSize: CGSize) -> Double {
        guard zoom != .fit else { return 1 }
        let sizes = [trackA?.size, trackB?.size].compactMap { $0 }
        guard let big = sizes.max(by: { $0.w < $1.w }) else { return 1 }
        let vw = viewerMode == .sideBySide ? viewSize.width / 2 : viewSize.width
        let fitted = min(vw / Double(big.w), viewSize.height / Double(big.h)) * Double(big.w)
        let scale = NSScreen.main?.backingScaleFactor ?? 2
        return max(1, (Double(big.w) / fitted) / scale) * zoom.multiplier
    }

    // MARK: processed range (In / Out) of the active tab
    var currentRange: FrameRange? {
        guard let t = tab else { return nil }
        return t.range ?? RangeEdit.full(total: t.info.frames)
    }
    func setRange(_ r: FrameRange?) {
        guard let t = tab else { return }
        tabs.setRange(t.id, r)
    }
    func setIn(_ f: Int) { if let t = tab, let r = currentRange { setRange(RangeEdit.setStart(r, to: f, total: t.info.frames)) } }
    func setOut(_ f: Int) { if let t = tab, let r = currentRange { setRange(RangeEdit.setEnd(r, to: f, total: t.info.frames)) } }

    // MARK: strip thumbnails
    /// Make the strip's thumbnails for this width: count = ceil(width / natural cell width), one distinct frame per cell spread evenly
    /// over the shot, generated at the pixel size they are drawn at, cached per shot / count / height.
    func requestThumbs(width: Double, height: Double) {
        guard let t = tab, width > 20, height > 4 else { return }
        let scale = Double(NSScreen.main?.backingScaleFactor ?? 2)
        let aspect = Double(t.info.width) / Double(max(t.info.height, 1))
        let count = StripPlan.thumbnailCount(width: width, height: height, aspect: aspect)
        let pxH = Int((height * scale).rounded())
        let key = "\(t.shotPath)|\(count)|\(pxH)"
        if let hit = thumbCache[key] { stripThumbs = hit; return }
        thumbTask?.cancel()
        let url = URL(fileURLWithPath: t.shotPath), fps = t.info.fpsValue
        let indices = StripPlan.frameIndices(count: count, frames: t.info.frames)
        thumbTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 150_000_000)      // debounce live resizing
            if Task.isCancelled { return }
            let imgs: [CGImage] = await Task.detached(priority: .userInitiated) {
                let gen = AVAssetImageGenerator(asset: AVURLAsset(url: url))
                gen.maximumSize = CGSize(width: Double(pxH) * aspect, height: Double(pxH)); gen.appliesPreferredTrackTransform = true
                gen.requestedTimeToleranceBefore = .positiveInfinity; gen.requestedTimeToleranceAfter = .positiveInfinity
                var out: [CGImage] = []
                for f in indices {
                    if Task.isCancelled { return [] }
                    if let cg = try? gen.copyCGImage(at: CMTime(seconds: Double(f) / fps, preferredTimescale: 600), actualTime: nil) { out.append(cg) }
                    else if let last = out.last { out.append(last) }
                }
                return out
            }.value
            guard !Task.isCancelled, imgs.count == count, let self else { return }
            if self.thumbCache.count > 12 { self.thumbCache.removeAll() }
            self.thumbCache[key] = imgs
            if self.tab?.shotPath == t.shotPath { self.stripThumbs = imgs }
        }
    }
}
