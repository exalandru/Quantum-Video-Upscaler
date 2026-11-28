import SwiftUI
import AVFoundation
import AppKit
import QVUCore

// MARK: - Tracks

/// One thing the compare viewer can show: the source, the output of a stage, or the final file.
struct ViewerTrack: Identifiable, Equatable {
    var id: String               // "source", "stage:<uuid>", "final"
    var label: String            // "Source 854×480"
    var shortLabel: String       // "Source"
    var url: URL
    var startFrame: Int          // source-frame index of this file's first frame (previews start mid-shot)
    var frames: Int
    var size: Size
    var isPreview: Bool
    /// A single-frame preview: a 16-bit PNG, shown as a still against the source frame at `startFrame`.
    var isStill = false
}

enum ViewerMode: String, CaseIterable { case split = "Split", sideBySide = "Side by side", ab = "A / B" }
enum ZoomMode: String, CaseIterable {
    case fit = "Fit", one = "1:1", two = "2×", four = "4×"
    var multiplier: Double { switch self { case .fit: 0; case .one: 1; case .two: 2; case .four: 4 } }
}

enum TrackBuilder {
    static let clock: DateFormatter = { let f = DateFormatter(); f.dateFormat = "HH:mm"; return f }()

    /// Source, the tab's preview still (when one was rendered) and the final file of every finished job of this file.
    static func tracks(for tab: DocTab, jobs: [Job], preview: PreviewResult?) -> [ViewerTrack] {
        var out = [ViewerTrack(id: "source", label: "Source \(tab.info.width)×\(tab.info.height)", shortLabel: "Source",
                               url: URL(fileURLWithPath: tab.shotPath), startFrame: 0, frames: tab.info.frames,
                               size: Size(tab.info.width, tab.info.height), isPreview: false)]
        if let r = preview, FileManager.default.fileExists(atPath: r.file.path) {
            out.append(ViewerTrack(id: "preview", label: "Preview · frame \(r.frame)", shortLabel: "Preview · frame \(r.frame)", url: r.file,
                                   startFrame: r.frame, frames: 1, size: Size(r.width, r.height), isPreview: true, isStill: true))
        }
        for j in jobs where j.shotPath == tab.shotPath && j.state == .done {
            guard let r = j.record(for: "final"), FileManager.default.fileExists(atPath: r.file) else { continue }
            let chain = ChainSummary.text(j.pipeline)
            let when = j.finishedAt.map { " · " + clock.string(from: $0) } ?? ""
            out.append(ViewerTrack(id: "job:\(j.id)", label: "Job · \(chain)\(when)", shortLabel: "Job · \(chain)", url: URL(fileURLWithPath: r.file),
                                   startFrame: j.range?.start ?? 0, frames: r.frames, size: Size(r.width, r.height), isPreview: false))
        }
        return out
    }
}

// MARK: - Player controller (two AVPlayers on one timeline)

@MainActor
final class PlayerController {
    let playerA = AVPlayer()
    let playerB = AVPlayer()
    private(set) var trackA: ViewerTrack?
    private(set) var trackB: ViewerTrack?
    var fps: Double = 24
    var onFrame: ((Int) -> Void)?
    private var observer: Any?
    private(set) var isPlaying = false

    init() {
        for p in [playerA, playerB] { p.isMuted = true; p.actionAtItemEnd = .pause; p.automaticallyWaitsToMinimizeStalling = false }
        observer = playerA.addPeriodicTimeObserver(forInterval: CMTime(value: 1, timescale: 60), queue: .main) { [weak self] t in
            MainActor.assumeIsolated { self?.tick(t) }
        }
    }

    private func tick(_ t: CMTime) {
        guard let a = trackA else { return }
        let f = a.startFrame + Int((t.seconds * fps).rounded())
        onFrame?(f)
        if isPlaying, let item = playerA.currentItem, t >= item.duration - CMTime(value: 1, timescale: Int32(fps * 2)) { pause() }
    }

    private func side(_ t: ViewerTrack?) -> ViewerSync.Side? {
        t.map { ViewerSync.Side(url: $0.url.path, startFrame: $0.startFrame, frames: $0.frames, isStill: $0.isStill) }
    }

    /// (Re)configure the tracks. A replaced item always gets seeked to the playhead `frame` (a new item starts at its own frame 0 -
    /// that was the A/B desync, see `ViewerSync`).
    func set(a: ViewerTrack?, b: ViewerTrack?, fps: Double, frame: Int) {
        self.fps = fps
        let plan = ViewerSync.plan(frame: frame, fps: fps, oldA: side(trackA), newA: side(a), oldB: side(trackB), newB: side(b))
        if plan.replaceA { playerA.replaceCurrentItem(with: a.map { AVPlayerItem(url: $0.url) }) }
        if plan.replaceB { playerB.replaceCurrentItem(with: (b?.isStill ?? true) ? nil : AVPlayerItem(url: b!.url)) }
        trackA = a; trackB = b
        if let t = plan.seekA { playerA.seek(to: CMTime(seconds: t, preferredTimescale: 6000), toleranceBefore: .zero, toleranceAfter: .zero) }
        if let t = plan.seekB { playerB.seek(to: CMTime(seconds: t, preferredTimescale: 6000), toleranceBefore: .zero, toleranceAfter: .zero) }
    }

    /// Frames both tracks have in common (source-frame coordinates).
    var domain: ClosedRange<Int>? { ViewerSync.domain(a: side(trackA), b: side(trackB)) }

    private func time(_ track: ViewerTrack, frame: Int) -> CMTime {
        CMTime(seconds: ViewerSync.seekSeconds(frame: frame, side: side(track)!, fps: fps), preferredTimescale: 6000)
    }

    func seek(frame: Int) {
        if let a = trackA { playerA.seek(to: time(a, frame: frame), toleranceBefore: .zero, toleranceAfter: .zero) }
        if let b = trackB, !b.isStill { playerB.seek(to: time(b, frame: frame), toleranceBefore: .zero, toleranceAfter: .zero) }
    }

    func play(from frame: Int) {
        guard trackA != nil || trackB != nil else { return }
        isPlaying = true
        let host = CMTimeAdd(CMClockGetTime(CMClockGetHostTimeClock()), CMTime(value: 1, timescale: 10))
        if let a = trackA { playerA.setRate(1, time: time(a, frame: frame), atHostTime: host) }
        if let b = trackB, !b.isStill { playerB.setRate(1, time: time(b, frame: frame), atHostTime: host) }
    }

    func pause() {
        isPlaying = false
        playerA.pause(); playerB.pause()
    }
}

// MARK: - Layer-backed compare view

/// One side of the compare view: a video layer, or (single-frame preview) a still image layer.
final class SideLayer: CALayer {
    let player = AVPlayerLayer()
    let still = CALayer()
    override init() {
        super.init()
        player.videoGravity = .resizeAspect; player.magnificationFilter = .nearest
        still.contentsGravity = .resizeAspect; still.magnificationFilter = .nearest; still.isHidden = true
        addSublayer(player); addSublayer(still)
    }
    override init(layer: Any) { super.init(layer: layer) }
    required init?(coder: NSCoder) { fatalError() }
    func fill() { player.frame = bounds; still.frame = bounds }
    func show(image: CGImage?) {
        if still.contents as AnyObject? !== image as AnyObject? { still.contents = image }
        still.isHidden = image == nil; player.isHidden = image != nil
    }
}

final class CompareNSView: NSView {
    let clipA = CALayer(), clipB = CALayer()
    let layerA = SideLayer(), layerB = SideLayer()
    var mode: ViewerMode = .split { didSet { relayout() } }
    var split: Double = 0.5 { didSet { relayout() } }
    var zoom: Double = 1 { didSet { relayout() } }
    var pan: CGPoint = .zero { didSet { relayout() } }
    var showB = true { didSet { relayout() } }
    var onPan: ((CGPoint) -> Void)?
    var onClick: (() -> Void)?
    private var dragged = false

    override init(frame: NSRect) {
        super.init(frame: frame)
        wantsLayer = true
        layer?.backgroundColor = NSColor.black.cgColor
        for (clip, content) in [(clipA, layerA), (clipB, layerB)] {
            clip.masksToBounds = true
            clip.addSublayer(content)
            layer?.addSublayer(clip)
        }
    }
    required init?(coder: NSCoder) { fatalError() }

    override func layout() { super.layout(); relayout() }
    /// The window is movable by its background: a drag here must pan the image, not drag the window.
    override var mouseDownCanMoveWindow: Bool { false }

    func relayout() {
        CATransaction.begin(); CATransaction.setDisableActions(true)
        defer { CATransaction.commit() }
        let b = bounds
        // Setting `frame` while a transform is active rewrites bounds; reset first.
        layerA.transform = CATransform3DIdentity; layerB.transform = CATransform3DIdentity
        switch mode {
        case .split:
            let x = b.width * split
            clipA.isHidden = false; clipB.isHidden = false
            clipA.frame = b; layerA.frame = CGRect(origin: .zero, size: b.size)
            clipB.frame = CGRect(x: x, y: 0, width: b.width - x, height: b.height)
            layerB.frame = CGRect(x: -x, y: 0, width: b.width, height: b.height)
        case .sideBySide:
            let h = b.width / 2
            clipA.isHidden = false; clipB.isHidden = false
            clipA.frame = CGRect(x: 0, y: 0, width: h, height: b.height); layerA.frame = CGRect(x: 0, y: 0, width: h, height: b.height)
            clipB.frame = CGRect(x: h, y: 0, width: h, height: b.height); layerB.frame = CGRect(x: 0, y: 0, width: h, height: b.height)
        case .ab:
            clipA.isHidden = showB; clipB.isHidden = !showB
            clipA.frame = b; layerA.frame = CGRect(origin: .zero, size: b.size)
            clipB.frame = b; layerB.frame = CGRect(origin: .zero, size: b.size)
        }
        layerA.fill(); layerB.fill()
        var t = CATransform3DMakeTranslation(pan.x, pan.y, 0)
        t = CATransform3DScale(t, zoom, zoom, 1)
        layerA.transform = t; layerB.transform = t
    }

    override func mouseDown(with event: NSEvent) { dragged = false }
    override func mouseDragged(with event: NSEvent) {
        dragged = true
        onPan?(CGPoint(x: pan.x + event.deltaX, y: pan.y - event.deltaY))
    }
    override func mouseUp(with event: NSEvent) { if !dragged { onClick?() } }
    override func scrollWheel(with event: NSEvent) {
        onPan?(CGPoint(x: pan.x + event.scrollingDeltaX, y: pan.y - event.scrollingDeltaY))
    }
}

struct CompareRepresentable: NSViewRepresentable {
    let controller: PlayerController
    var mode: ViewerMode
    var split: Double
    var zoom: Double
    @Binding var pan: CGPoint
    @Binding var showB: Bool
    var stillA: CGImage?
    var stillB: CGImage?

    func makeNSView(context: Context) -> CompareNSView {
        let v = CompareNSView(frame: .zero)
        v.layerA.player.player = controller.playerA
        v.layerB.player.player = controller.playerB
        return v
    }
    func updateNSView(_ v: CompareNSView, context: Context) {
        v.onPan = { p in DispatchQueue.main.async { pan = p } }
        v.onClick = { if mode == .ab { DispatchQueue.main.async { showB.toggle() } } }
        v.layerA.show(image: stillA); v.layerB.show(image: stillB)
        v.mode = mode; v.split = split; v.zoom = zoom; v.pan = pan; v.showB = showB
    }
}

// MARK: - Viewer view

struct ViewerView: View {
    @Bindable var app: AppModel
    @State private var hoverStage = false
    @State private var dragSplitStart: Double?

    var body: some View {
        VStack(spacing: Theme.s3) {
            bar
            stage
            timeline
        }
        .padding(Theme.s3)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Theme.bg)
    }

    // MARK: bar
    var bar: some View {
        HStack(spacing: Theme.s2) {
            SegmentedPill(options: ViewerMode.allCases, label: { $0.rawValue }, selection: $app.viewerMode)
            SelectMenu(title: "A · " + (app.trackA?.shortLabel ?? "—"), maxWidth: 200) {
                ForEach(app.tracks) { t in Button("A · \(t.label)") { app.trackAID = t.id } }
            }
            Text("vs").foregroundStyle(Theme.faint).font(Theme.fontMD())
            SelectMenu(title: "B · " + (app.trackB.map { $0.isPreview ? "Preview" : $0.shortLabel } ?? (app.tab?.previewOn == true ? "Preview" : "—")), maxWidth: 220) {
                ForEach(app.tracks) { t in Button("B · \(t.label)") { app.trackBID = t.id } }
            }
            Spacer()
            if app.tab?.previewOn == true, app.tab?.pipeline.contains(where: { $0.kind == .seedvr2 && $0.enabled && $0.seedvr2.stabilises }) == true {
                Tag(text: "stabilisation not in preview").help("The preview renders one frame; temporal stabilisation needs the neighbouring frames and runs in the real render only.")
            }
            previewSwitch
        }
    }

    /// The 'Preview frame' switch: on = the frame under the playhead is rendered through the tab's pipeline automatically.
    var previewSwitch: some View {
        let on = app.tab?.previewOn ?? false
        return HStack(spacing: 8) {
            Text("Preview frame").font(Theme.fontSM()).lineLimit(1).fixedSize()
            QVUSwitch(isOn: Binding(get: { on }, set: { app.setPreview($0) }))
        }
        .padding(.leading, 12).padding(.trailing, 8).frame(height: Theme.controlH)
        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(on ? Theme.accentTint : Theme.sunken))
        .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(on ? Theme.accentLine : Theme.line, lineWidth: 1))
        .opacity(app.tab == nil ? 0.4 : 1).disabled(app.tab == nil)
    }

    // MARK: stage
    var stage: some View {
        GeometryReader { geo in
            ZStack {
                Color.black
                if app.tracks.count > 0 {
                    CompareRepresentable(controller: app.player, mode: app.viewerMode, split: app.split,
                                         zoom: app.zoomScale(viewSize: geo.size), pan: $app.pan, showB: $app.abShowsB,
                                         stillA: app.trackA.flatMap { $0.isStill ? app.stillImage($0.url) : nil },
                                         stillB: app.trackB.flatMap { $0.isStill && ViewerSync.stillIsCurrent(stillFrame: $0.startFrame, playhead: app.frame) ? app.stillImage($0.url) : nil })
                }
                if app.viewerMode == .split, app.trackB != nil { splitHandle(geo.size) }
                labels
                if app.trackB == nil || app.trackA == nil || app.tracks.count < 2 {
                    Text(app.tab == nil ? "Open a video (⌘O) or drop it here." : "Turn on Preview frame, or finish a job of this file, to compare on side B.")
                        .font(Theme.fontXS()).foregroundStyle(Theme.muted)
                        .padding(.horizontal, 14).padding(.vertical, 8)
                        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.bg.opacity(0.78)))
                        .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, style: StrokeStyle(lineWidth: 1, dash: [4, 3])))
                        .frame(maxHeight: .infinity, alignment: .bottom).padding(.bottom, 18)
                }
                zoomCluster
                if let t = app.toast {
                    Text(t).font(Theme.fontSM()).foregroundStyle(Theme.live)
                        .padding(.horizontal, 14).padding(.vertical, 7)
                        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(.ultraThinMaterial).overlay(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.liveTint)))
                        .frame(maxHeight: .infinity, alignment: .top).padding(.top, 14)
                        .transition(.opacity).allowsHitTesting(false)
                }
            }
            .animation(.easeOut(duration: 0.2), value: app.toast)
            .clipShape(RoundedRectangle(cornerRadius: Theme.radiusXl))
            .shadow(color: .black.opacity(0.6), radius: 12, y: 8)
            .onHover { hoverStage = $0 }
            .onChange(of: geo.size) { _, s in app.stageSize = s }
            .onAppear { app.stageSize = geo.size }
        }
    }

    func splitHandle(_ size: CGSize) -> some View {
        let x = size.width * app.split
        return ZStack {
            Rectangle().fill(Theme.text).frame(width: 2).shadow(color: .black.opacity(0.4), radius: 0.5)
            Image(systemName: "arrow.left.and.right").font(.system(size: 13)).foregroundStyle(Theme.text)
                .frame(width: 34, height: 34)
                .background(Circle().fill(.ultraThinMaterial).overlay(Circle().fill(Theme.bg.opacity(0.55))))
                .overlay(Circle().stroke(Theme.text.opacity(0.3), lineWidth: 1))
        }
        .frame(width: 34, height: size.height)
        .contentShape(Rectangle())
        .position(x: x, y: size.height / 2)
        .gesture(DragGesture(minimumDistance: 0, coordinateSpace: .named("stage")).onChanged { g in
            if dragSplitStart == nil { dragSplitStart = app.split }
            app.split = min(1, max(0, (g.location.x) / size.width))
        }.onEnded { _ in dragSplitStart = nil })
        .onHover { inside in if inside { NSCursor.resizeLeftRight.push() } else { NSCursor.pop() } }
        .coordinateSpace(name: "stage")
    }

    var labels: some View {
        ZStack(alignment: .top) {
            HStack {
                if app.viewerMode != .ab || !app.abShowsB { label("A", app.trackA?.shortLabel ?? "—", app.trackA) }
                Spacer()
                if app.viewerMode != .ab || app.abShowsB { labelB }
            }
            .padding(14)
        }
        .frame(maxHeight: .infinity, alignment: .top)
        .allowsHitTesting(false)
    }

    func label(_ side: String, _ name: String, _ t: ViewerTrack?) -> some View {
        HStack(spacing: 4) {
            Text(side).fontWeight(.semibold).foregroundStyle(Theme.text)
            Text("· \(name)" + (t.map { $0.isPreview || $0.isStill ? "" : ($0.frames < (app.tab?.info.frames ?? 0) ? " · \($0.frames) f" : (side == "A" && $0.id == "source" ? " · frame \(app.frame)" : "")) } ?? "")).foregroundStyle(Theme.muted)
        }
        .font(Theme.fontXS())
        .padding(.horizontal, 10).padding(.vertical, 5)
        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.bg.opacity(0.7)))
    }

    /// Side B: the preview label follows the lane (spinner while rendering, the measured time when done).
    @ViewBuilder var labelB: some View {
        if app.trackBID == "preview", let st = app.previewState {
            HStack(spacing: 8) {
                switch st {
                case .rendering(let f): Spinner(); previewText("Preview · frame \(f) · rendering…")
                case .waitingForJob(let f): Spinner(); previewText("Preview · frame \(f) · Preview waits for the running job")
                case .done(let f, let secs): previewText("Preview · frame \(f) · \(PreviewLabel.time(secs))")
                case .failed(let m): previewText("Preview failed · \(String(m.split(separator: "\n").first ?? "").prefix(80))", failed: true)
                case .off: previewText("Preview off")
                case .idle: previewText("Preview")
                }
            }
            .font(Theme.fontXS())
            .padding(.horizontal, 10).padding(.vertical, 5)
            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.bg.opacity(0.7)))
        } else {
            label("B", app.trackB?.shortLabel ?? "—", app.trackB)
        }
    }

    func previewText(_ t: String, failed: Bool = false) -> some View {
        HStack(spacing: 4) {
            Text("B").fontWeight(.semibold).foregroundStyle(Theme.text)
            Text("· " + t).foregroundStyle(failed ? Theme.down : Theme.muted)
        }
    }

    var zoomCluster: some View {
        HStack(spacing: 6) {
            IconButton(symbol: app.isPlaying ? "pause.fill" : "play.fill", help: app.isPlaying ? "Pause" : "Play both sides in sync") { app.togglePlay() }
            ForEach(ZoomMode.allCases, id: \.self) { z in
                TextIconButton(text: z.rawValue, help: z == .fit ? "Fit the frame" : "Zoom \(z.rawValue) (both sides, synchronized pan)") { app.setZoom(z) }
                    .overlay(RoundedRectangle(cornerRadius: 7).stroke(app.zoom == z ? Theme.accent : .clear, lineWidth: 1))
            }
        }
        .opacity(hoverStage ? 1 : 0).animation(.easeOut(duration: 0.15), value: hoverStage)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomTrailing).padding(14)
    }

    // MARK: timeline
    var timeline: some View {
        let tab = app.tab
        let total = max(tab?.info.frames ?? 1, 1)
        let range = app.currentRange ?? FrameRange(start: 0, count: total)
        let fps = tab?.info.fpsValue ?? 24
        let disabled = tab == nil
        return VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: Theme.s2) {
                HeaderLabel(text: "Range")
                FrameField(title: "In", value: range.start, range: 0...max(0, range.end), disabled: disabled) { app.setIn($0) }
                FrameField(title: "Out", value: range.end, range: range.start...(total - 1), disabled: disabled) { app.setOut($0) }
                Tag(text: "\(range.count) f · " + String(format: "%.2f s", Double(range.count) / max(fps, 1)), mono: true)
                Button { app.setRange(nil) } label: { Text("Full shot").lineLimit(1).fixedSize() }
                    .buttonStyle(QVUButtonStyle(kind: .normal, height: 28))
                    .disabled(disabled || tab?.isFullShot == true)
                    .help("Process the whole shot")
                Spacer(minLength: 0)
                Tag(text: "▶ \(app.frame) / \(total)", mono: true).help("The playhead; Preview frame renders this frame")
            }
            RangeStrip(app: app).frame(height: 52)
        }
        .padding(.horizontal, Theme.s3).padding(.top, Theme.s2).padding(.bottom, Theme.s3)
        .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(Theme.panel))
        .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.lineSoft, lineWidth: 1))
    }
}

/// Small spinning ring ('rendering…').
struct Spinner: View {
    @State private var spin = false
    var body: some View {
        Circle().trim(from: 0, to: 0.75).stroke(Theme.accent, lineWidth: 2).frame(width: 12, height: 12)
            .rotationEffect(.degrees(spin ? 360 : 0))
            .animation(.linear(duration: 0.8).repeatForever(autoreverses: false), value: spin)
            .onAppear { spin = true }
    }
}

enum PreviewLabel {
    /// Measured time: "3.4 s", "34 s", "2 min 05".
    static func time(_ s: Double) -> String {
        if s < 10 { return String(format: "%.1f s", s) }
        if s < 60 { return "\(Int(s.rounded())) s" }
        return "\(Int(s) / 60) min " + String(format: "%02d", Int(s) % 60)
    }
}

// MARK: - Frame field (editable, arrow keys and scroll nudge)

/// Scroll-wheel nudge for the view it is the background of (only while the pointer is over it).
struct ScrollNudge: NSViewRepresentable {
    var onStep: (Int) -> Void
    func makeNSView(context: Context) -> NudgeView { let v = NudgeView(); v.onStep = onStep; return v }
    func updateNSView(_ v: NudgeView, context: Context) { v.onStep = onStep }

    final class NudgeView: NSView {
        var onStep: (Int) -> Void = { _ in }
        // nonisolated(unsafe): set/cleared only on the main thread (viewDidMoveToWindow); deinit is the last, exclusive access.
        nonisolated(unsafe) private var monitor: Any?
        private var acc: CGFloat = 0
        override func viewDidMoveToWindow() {
            if let m = monitor { NSEvent.removeMonitor(m); monitor = nil }
            guard window != nil else { return }
            monitor = NSEvent.addLocalMonitorForEvents(matching: .scrollWheel) { [weak self] e in
                guard let self, let w = self.window, e.window === w else { return e }
                let p = self.convert(e.locationInWindow, from: nil)
                guard self.bounds.contains(p) else { return e }
                self.acc += e.hasPreciseScrollingDeltas ? e.scrollingDeltaY / 6 : e.scrollingDeltaY
                let steps = Int(self.acc)
                if steps != 0 { self.acc -= CGFloat(steps); self.onStep(steps * (e.modifierFlags.contains(.shift) ? 10 : 1)) }
                return nil
            }
        }
        deinit { if let m = monitor { NSEvent.removeMonitor(m) } }
    }
}

struct FrameField: View {
    let title: String
    let value: Int
    let range: ClosedRange<Int>
    var disabled = false
    let commit: (Int) -> Void
    @State private var text = ""
    @FocusState private var focused: Bool

    var body: some View {
        HStack(spacing: 6) {
            Text(title).font(Theme.fontXS()).foregroundStyle(Theme.muted)
            TextField("", text: $text)
                .textFieldStyle(.roundedBorder).font(Theme.mono).frame(width: 64)
                .focused($focused)
                .onSubmit { apply() }
                .onChange(of: focused) { _, f in if !f { apply() } }
                .onKeyPress(.upArrow) { nudge(1); return .handled }
                .onKeyPress(.downArrow) { nudge(-1); return .handled }
                .background(ScrollNudge { nudge($0) })
                .disabled(disabled)
                .help("Type a frame, or use ↑ ↓ / scroll to nudge (⇧ = 10)")
        }
        .onAppear { text = String(value) }
        .onChange(of: value) { _, v in text = String(v) }
    }
    func apply() {
        if let n = Int(text.trimmingCharacters(in: .whitespaces)) { commit(n) }
        text = String(value)
        DispatchQueue.main.async { text = String(value) }
    }
    func nudge(_ d: Int) {
        guard !disabled else { return }
        commit(value + d)
        text = String(min(max(value + d, range.lowerBound), range.upperBound))
    }
}

// MARK: - Strip: thumbnails edge to edge, In / Out handles, playhead

struct RangeStrip: View {
    @Bindable var app: AppModel
    var locked: Bool { app.tab == nil }
    @State private var dragBase: FrameRange?
    @State private var bodyBase: FrameRange?
    @State private var bodyMoved = false
    @State private var scrubbing = false
    @FocusState private var focused: Bool

    var body: some View {
        GeometryReader { g in
            let job = app.tab
            let total = max(job?.info.frames ?? 1, 1)
            let w = g.size.width, h = g.size.height
            let range = app.currentRange ?? FrameRange(start: 0, count: total)
            let x1 = StripPlan.x(forFrame: range.start, width: w, total: total).rounded()
            let x2 = StripPlan.x(forFrame: range.end + 1, width: w, total: total).rounded()
            ZStack(alignment: .topLeading) {
                thumbs(w: w, h: h)
                // outside the range: dimmed
                Rectangle().fill(Theme.bg.opacity(0.66)).frame(width: max(0, x1), height: h)
                Rectangle().fill(Theme.bg.opacity(0.66)).frame(width: max(0, w - x2), height: h).offset(x: x2)
                // range frame
                Rectangle().fill(Theme.accent).frame(width: max(0, x2 - x1), height: 2).offset(x: x1)
                Rectangle().fill(Theme.accent).frame(width: max(0, x2 - x1), height: 2).offset(x: x1, y: h - 2)
                // the frame the preview shows
                if let pf = previewMarkFrame {
                    let px = StripPlan.x(forFrame: pf, width: w, total: total), nx = StripPlan.x(forFrame: pf + 1, width: w, total: total)
                    Rectangle().fill(Theme.seed.opacity(0.4)).frame(width: max(3, nx - px), height: h).offset(x: px)
                        .overlay(Rectangle().stroke(Theme.seed, lineWidth: 1).frame(width: max(3, nx - px), height: h).offset(x: px), alignment: .topLeading)
                        .allowsHitTesting(false)
                }
                // playhead
                Rectangle().fill(Theme.text).frame(width: 2, height: h).shadow(color: .black.opacity(0.6), radius: 1)
                    .offset(x: min(max(0, StripPlan.x(forFrame: app.frame, width: w, total: total)), w - 2))
                    .allowsHitTesting(false)
                rangeBody(x1: x1, x2: x2, w: w, h: h, total: total, range: range)
                handle(isIn: true, x: x1, h: h, w: w, total: total, range: range)
                handle(isIn: false, x: x2, h: h, w: w, total: total, range: range)
            }
            .frame(width: w, height: h)
            .clipShape(RoundedRectangle(cornerRadius: 8))
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(focused ? Theme.accent : Theme.line, lineWidth: focused ? 2 : 1))
            .contentShape(Rectangle())
            .coordinateSpace(name: "strip")
            .focusable(!locked).focused($focused).focusEffectDisabled()
            .onKeyPress(keys: [.leftArrow, .rightArrow], phases: [.down, .repeat]) { press in
                // range focused: ← → move the whole range by 1 frame, ⇧ by 10 (length stays, stops at the shot ends)
                guard !locked, let t = app.tab, let r = app.currentRange else { return .ignored }
                let step = (press.modifiers.contains(.shift) ? 10 : 1) * (press.key == .leftArrow ? -1 : 1)
                app.setRange(RangeEdit.slide(r, by: step, total: t.info.frames))
                return .handled
            }
            .gesture(DragGesture(minimumDistance: 0, coordinateSpace: .named("strip")).onChanged { v in
                app.scrub(to: StripPlan.frame(forX: v.location.x, width: w, total: total))
            })
            .onAppear { app.requestThumbs(width: w, height: h) }
            .onChange(of: w) { _, nw in app.requestThumbs(width: nw, height: h) }
            .onChange(of: job?.shotPath) { _, _ in app.requestThumbs(width: w, height: h) }
        }
    }

    var previewMarkFrame: Int? {
        guard let t = app.tab, t.previewOn else { return nil }
        if let r = app.lane.results[t.id] { return r.frame }
        return t.frame
    }

    /// All cells in one canvas, drawn on whole-pixel edges: aspect-fill (cropped), no gaps, no bars.
    func thumbs(w: CGFloat, h: CGFloat) -> some View {
        let imgs = app.stripThumbs
        return Canvas { ctx, size in
            ctx.fill(Path(CGRect(origin: .zero, size: size)), with: .color(Theme.sunken))
            guard !imgs.isEmpty else { return }
            let edges = StripPlan.cellEdges(count: imgs.count, width: size.width)
            for (i, cg) in imgs.enumerated() {
                let cell = CGRect(x: edges[i], y: 0, width: edges[i + 1] - edges[i], height: size.height)
                let k = max(cell.width / CGFloat(cg.width), cell.height / CGFloat(cg.height))
                let dw = CGFloat(cg.width) * k, dh = CGFloat(cg.height) * k
                let r = CGRect(x: cell.midX - dw / 2, y: cell.midY - dh / 2, width: dw, height: dh)
                ctx.drawLayer { l in
                    l.clip(to: Path(cell))
                    l.draw(Image(decorative: cg, scale: 1), in: r)
                }
            }
        }
        .frame(width: w, height: h)
    }

    /// The body of the range: drag it to slide the whole range (length constant, clamped at the shot ends); a click scrubs and focuses it.
    func rangeBody(x1: CGFloat, x2: CGFloat, w: CGFloat, h: CGFloat, total: Int, range: FrameRange) -> some View {
        Color.clear
            .frame(width: max(0, x2 - x1), height: h)
            .contentShape(Rectangle())
            .offset(x: x1)
            .gesture(DragGesture(minimumDistance: 0, coordinateSpace: .named("strip")).onChanged { v in
                focused = true
                guard !locked else { return }
                if range.count >= total { app.scrub(to: StripPlan.frame(forX: v.location.x, width: w, total: total)); bodyMoved = true; return }   // nothing to slide: scrub as before
                if bodyBase == nil { bodyBase = range; bodyMoved = false }
                if !bodyMoved && abs(v.translation.width) < 3 { return }
                bodyMoved = true
                let df = Int((v.translation.width / w * Double(total)).rounded())
                app.setRange(RangeEdit.slide(bodyBase ?? range, by: df, total: total))
            }.onEnded { v in
                if !bodyMoved { app.scrub(to: StripPlan.frame(forX: v.location.x, width: w, total: total)) }
                bodyBase = nil; bodyMoved = false
            })
            .onHover { inside in if inside && !locked { NSCursor.openHand.push() } else { NSCursor.pop() } }
            .help("Drag to slide the whole range (← → move it by 1 frame, ⇧ by 10)")
    }

    func handle(isIn: Bool, x: CGFloat, h: CGFloat, w: CGFloat, total: Int, range: FrameRange) -> some View {
        let hw: CGFloat = 12, pad: CGFloat = 6                  // visible bar and the extra hit area on each side
        let left = isIn ? x : x - hw
        let hitX = min(max(0, left - pad), w - hw - 2 * pad)    // never negative: keeps the whole hit area inside the strip
        let inset = left - hitX
        return ZStack(alignment: .leading) {
            Color.clear
            ZStack {
                RoundedRectangle(cornerRadius: 3).fill(locked ? Theme.faint : Theme.accent)
                VStack(spacing: 3) { ForEach(0..<3, id: \.self) { _ in Capsule().fill(Theme.bg.opacity(0.7)).frame(width: 6, height: 1.5) } }
            }
            .frame(width: hw, height: h)
            .padding(.leading, inset)
        }
        .frame(width: hw + 2 * pad, height: h, alignment: .leading)
        .contentShape(Rectangle())
        .gesture(DragGesture(minimumDistance: 0, coordinateSpace: .named("strip")).onChanged { v in
            guard !locked else { return }
            if dragBase == nil { dragBase = range }
            let base = dragBase ?? range
            let df = Int((v.translation.width / w * Double(total)).rounded())
            if isIn { app.setIn(base.start + df) } else { app.setOut(base.end + df) }
        }.onEnded { _ in dragBase = nil })
        .onHover { inside in if inside && !locked { NSCursor.resizeLeftRight.push() } else { NSCursor.pop() } }
        .help(isIn ? "In: first processed frame" : "Out: last processed frame")
        .position(x: hitX + (hw + 2 * pad) / 2, y: h / 2)     // after the gesture: `position` fills the parent, the hit area must not
    }
}
