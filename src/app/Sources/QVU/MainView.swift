import SwiftUI
import AppKit
import Combine
import os
import UniformTypeIdentifiers
import QVUCore

// MARK: - Window chrome

struct WindowConfigurator: NSViewRepresentable {
    func makeNSView(context: Context) -> NSView {
        let v = NSView()
        DispatchQueue.main.async {
            guard let w = v.window else { return }
            w.titlebarAppearsTransparent = true
            w.titleVisibility = .hidden
            w.isMovableByWindowBackground = true
            w.backgroundColor = NSColor(Theme.bg)
            w.appearance = NSAppearance(named: .darkAqua)
            w.title = "Quantum Video Upscaler"
            Self.centreLights(w)
            NotificationCenter.default.addObserver(forName: NSWindow.didResizeNotification, object: w, queue: .main) { _ in MainActor.assumeIsolated { Self.centreLights(w) } }   // queue: .main
            NotificationCenter.default.addObserver(forName: NSWindow.didExitFullScreenNotification, object: w, queue: .main) { _ in MainActor.assumeIsolated { Self.centreLights(w) } }
        }
        return v
    }

    /// The toolbar is 46 pt high and extends under the title bar: put the traffic lights on its centre line.
    @MainActor static func centreLights(_ w: NSWindow) {
        guard let close = w.standardWindowButton(.closeButton), let bar = close.superview else { return }
        let target = bar.bounds.height - 23            // y (AppKit, from the bottom of the title bar container) of the lights' centre
        for kind in [NSWindow.ButtonType.closeButton, .miniaturizeButton, .zoomButton] {
            guard let b = w.standardWindowButton(kind) else { continue }
            b.setFrameOrigin(NSPoint(x: b.frame.origin.x, y: target - b.frame.height / 2))
        }
    }
    func updateNSView(_ nsView: NSView, context: Context) {}
}

/// The title bar is hidden and replaced by our toolbar, so AppKit no longer sees double-clicks on it: handle them here, honouring
/// the system setting (System Settings > Desktop & Dock > "Double-click a window's title bar to": Zoom / Minimize / nothing).
struct TitleBarDoubleClick: NSViewRepresentable {
    func makeNSView(context: Context) -> NSView { DoubleClickView() }
    func updateNSView(_ nsView: NSView, context: Context) {}

    final class DoubleClickView: NSView {
        override func mouseDown(with event: NSEvent) {
            guard event.clickCount == 2, let w = window else { return super.mouseDown(with: event) }
            switch UserDefaults.standard.string(forKey: "AppleActionOnDoubleClick") {
            case "None": break
            case "Minimize": w.miniaturize(nil)
            default: w.zoom(nil)
            }
        }
    }
}

struct MainView: View {
    @Bindable var app: AppModel
    @State private var statusTimer = Timer.publish(every: 5, on: .main, in: .common).autoconnect()
    @State private var dropTargeted = false
    @AppStorage("sidebar.left.width") private var leftWidth: Double = SidebarLayout.leftDefault
    @AppStorage("sidebar.right.width") private var rightWidth: Double = SidebarLayout.rightDefault

    var body: some View {
        VStack(spacing: 0) {
            ToolbarView(app: app)
            TabBarView(app: app)
            GeometryReader { geo in
                let total = Double(geo.size.width)
                let left = SidebarLayout.clamp(leftWidth, minimum: SidebarLayout.leftMin, total: total, other: rightWidth)
                let right = SidebarLayout.clamp(rightWidth, minimum: SidebarLayout.rightMin, total: total, other: left)
                HStack(spacing: 0) {
                    InspectorView(app: app).frame(width: left)       // settings on the left
                    SidebarDivider(width: $leftWidth, edge: .leading, minimum: SidebarLayout.leftMin, total: total, other: right, fallback: SidebarLayout.leftDefault)
                    ViewerView(app: app)
                    SidebarDivider(width: $rightWidth, edge: .trailing, minimum: SidebarLayout.rightMin, total: total, other: left, fallback: SidebarLayout.rightDefault)
                    QueueView(app: app).frame(width: right)          // render queue on the right
                }
            }
            StatusBarView(app: app)
        }
        .background(Theme.bg)
        .background(WindowConfigurator())
        .foregroundStyle(Theme.text)
        .preferredColorScheme(.dark)
        .overlay(dropTargeted ? RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.accent, lineWidth: 2).padding(4).allowsHitTesting(false) : nil)
        .onDrop(of: [.fileURL], isTargeted: $dropTargeted) { providers in
            let urls = OSAllocatedUnfairLock(initialState: [URL]())     // loadObject completions run concurrently on background queues
            let group = DispatchGroup()
            for p in providers {
                group.enter()
                _ = p.loadObject(ofClass: URL.self) { url, _ in if let url { urls.withLock { $0.append(url) } }; group.leave() }
            }
            group.notify(queue: .main) { app.openFiles(urls.withLock { $0 }) }
            return true
        }
        .ignoresSafeArea(.container, edges: .top)
        .overlay { if let m = app.installSheetModel { InstallModelSheet(app: app, initialModel: m, initialPrecision: app.installSheetPrecision) } }
        .onReceive(statusTimer) { _ in app.refreshStatus() }
        .onChange(of: app.tracks) { _, _ in app.syncViewer() }
        .onChange(of: app.trackAID) { _, _ in app.syncViewer() }
        .onChange(of: app.trackBID) { _, _ in app.syncViewer() }
        .onAppear { app.requestNotificationAuth() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
            if let t = app.tab { app.tabs.update(t.id, notify: false) { $0.frame = app.frame } }
            app.tabs.save()
        }
    }
}

/// The 1 pt line between a side panel and the viewer, with a wider invisible grip: drag to resize, double-click to reset.
struct SidebarDivider: View {
    @Binding var width: Double
    /// `.leading`: the panel is on the left of the divider (dragging right widens it); `.trailing`: on the right (dragging left widens it).
    let edge: HorizontalEdge
    let minimum: Double
    let total: Double
    let other: Double
    let fallback: Double
    @State private var base: Double?
    @State private var hover = false

    var body: some View {
        Rectangle().fill(hover || base != nil ? Theme.accentLine : Theme.line).frame(width: 1)
            .overlay(
                Color.clear.frame(width: 9).contentShape(Rectangle())
                    .onHover { inside in
                        hover = inside
                        if inside { NSCursor.resizeLeftRight.push() } else { NSCursor.pop() }
                    }
                    .gesture(DragGesture(minimumDistance: 1, coordinateSpace: .global).onChanged { g in
                        if base == nil { base = width }
                        let dx = Double(g.translation.width) * (edge == .leading ? 1 : -1)
                        width = SidebarLayout.clamp((base ?? width) + dx, minimum: minimum, total: total, other: other)
                    }.onEnded { _ in base = nil })
                    .onTapGesture(count: 2) { width = SidebarLayout.clamp(fallback, minimum: minimum, total: total, other: other) }
                    .help("Drag to resize — double-click to reset")
            )
    }
}

// MARK: - Toolbar

struct ToolbarView: View {
    @Bindable var app: AppModel
    var q: QueueController { app.queue }

    var body: some View {
        HStack(spacing: Theme.s3) {
            Color.clear.frame(width: 62)   // native traffic lights sit here
            Text("Quantum Video Upscaler").font(Theme.fontSM(.semibold)).foregroundStyle(Theme.muted)
            Spacer(minLength: 0)
            HStack(spacing: Theme.s2) {
                Tag(text: "\(q.waitingJobs.count) waiting")
                if q.running || !q.waitingJobs.isEmpty {
                    let rem = q.queueRemainingSeconds
                    Tag(text: "est. \(Estimate.format(rem))")
                    Tag(text: "done ≈ \(Self.clock.string(from: Date().addingTimeInterval(rem)))", style: .acc)
                }
                HStack(spacing: 8) {
                    QVUSwitch(isOn: Binding(get: { q.keepAwake }, set: { q.keepAwake = $0 }))
                    Text("Keep Mac awake").font(Theme.fontSM()).foregroundStyle(Theme.muted)
                }
                if q.running {
                    Button { q.requestPauseAfterCurrent() } label: { Text(q.pauseAfterCurrent ? "Pausing after current…" : "⏸ Pause after current") }
                        .buttonStyle(QVUButtonStyle()).disabled(q.pauseAfterCurrent)
                } else {
                    Button { q.start() } label: { Text("▶ Start queue") }
                        .buttonStyle(QVUButtonStyle(kind: .primary)).disabled(q.waitingJobs.isEmpty)
                }
                Button { app.showSettings.toggle() } label: { Image(systemName: "gearshape") }
                    .buttonStyle(QVUButtonStyle(kind: .ghost)).help("Folders and queue settings")
                    .popover(isPresented: $app.showSettings, arrowEdge: .bottom) { SettingsPopover(app: app) }
            }
        }
        .padding(.horizontal, Theme.s3)
        .frame(height: 46)
        .background(Theme.panel)
        .background(TitleBarDoubleClick())
    }

    static let clock: DateFormatter = { let f = DateFormatter(); f.dateFormat = "HH:mm"; return f }()
}

// MARK: - File tabs

struct TabBarView: View {
    @Bindable var app: AppModel
    @State private var offset: Double = 0

    static let font = NSFont.systemFont(ofSize: 13)
    /// Chrome around the name: padding, thumbnail, gaps, close button.
    static let chrome: Double = 74
    static func natural(_ t: DocTab) -> Double {
        chrome + min(190, ceil(((t.name as NSString).size(withAttributes: [.font: font])).width))
    }

    /// Space for the tabs: the bar minus its padding, the + button and (when needed) the overflow button.
    func layout(reserveOverflow: Bool, barWidth: Double) -> TabLayout.Result {
        let avail = barWidth - 2 * Theme.s3 - 34 - (reserveOverflow ? 32 : 0)
        return TabLayout.widths(natural: app.tabs.tabs.map(Self.natural), available: avail)
    }

    var body: some View {
        GeometryReader { g in bar(width: Double(g.size.width)) }
            .frame(height: 40)
    }

    @ViewBuilder func bar(width barWidth: Double) -> some View {
        let plain = layout(reserveOverflow: false, barWidth: barWidth)
        let lay = plain.compact ? layout(reserveOverflow: true, barWidth: barWidth) : plain
        let viewport = barWidth - 2 * Theme.s3 - 34 - (lay.compact ? 32 : 0)
        let ids = app.tabs.tabs.map(\.id)
        HStack(alignment: .bottom, spacing: 0) {
            HStack(alignment: .bottom, spacing: TabLayout.spacing) {
                ForEach(Array(app.tabs.tabs.enumerated()), id: \.element.id) { i, t in
                    FileTab(app: app, tab: t, width: lay.widths.indices.contains(i) ? lay.widths[i] : nil)
                }
            }
            .fixedSize()
            .offset(x: -TabLayout.clamp(offset, widths: lay.widths, viewport: viewport))
            .frame(width: lay.scrolls ? max(1, viewport) : nil, alignment: .leading)
            .clipped()
            .background(ScrollWheelCatcher { dx, dy in
                guard lay.scrolls else { return false }
                offset = TabLayout.clamp(offset - (abs(dx) > abs(dy) ? dx : dy), widths: lay.widths, viewport: viewport)
                return true
            })
            Button { app.openPanel() } label: { Text("＋").font(.system(size: 16)).foregroundStyle(Theme.muted).frame(width: 30, height: 30) }
                .buttonStyle(.plain).help("Open video (⌘O) — or drop files here")
                .padding(.leading, 4).padding(.bottom, 2)
            Spacer(minLength: 0)
            if lay.compact {
                Menu {
                    ForEach(app.tabs.tabs) { t in
                        Button { app.tabs.activate(t.id) } label: { Text((t.id == app.tabs.activeID ? "✓ " : "    ") + t.name) }
                    }
                } label: { Image(systemName: "chevron.down").font(.system(size: 11, weight: .semibold)).foregroundStyle(Theme.muted).frame(width: 26, height: 28) }
                    .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize().padding(.bottom, 9).padding(.leading, 4)
                    .help("All open tabs (\(app.tabs.tabs.count))")
            }
        }
        .padding(.horizontal, Theme.s3)
        .frame(height: 40, alignment: .bottom)
        .background(Theme.panel)
        .overlay(Rectangle().fill(Theme.line).frame(height: 1), alignment: .bottom)
        .onChange(of: app.tabs.activeID) { _, _ in reveal(lay, viewport: viewport, animated: true) }
        .onChange(of: ids) { _, _ in reveal(lay, viewport: viewport, animated: true) }
        .onChange(of: viewport) { _, _ in reveal(lay, viewport: viewport, animated: false) }
        .onAppear { reveal(lay, viewport: viewport, animated: false) }
    }

    func reveal(_ lay: TabLayout.Result, viewport: Double, animated: Bool) {
        guard lay.scrolls, let id = app.tabs.activeID, let i = app.tabs.tabs.firstIndex(where: { $0.id == id }) else { offset = 0; return }
        let o = TabLayout.offset(toReveal: i, widths: lay.widths, viewport: viewport, current: offset)
        if animated { withAnimation(.easeOut(duration: 0.18)) { offset = o } } else { offset = o }
    }
}

/// Turns scroll-wheel / trackpad events over the tab bar into horizontal scrolling (handler returns true when it used the event).
struct ScrollWheelCatcher: NSViewRepresentable {
    var onScroll: (Double, Double) -> Bool
    func makeNSView(context: Context) -> CatcherView { CatcherView() }
    func updateNSView(_ v: CatcherView, context: Context) { v.onScroll = onScroll }
    final class CatcherView: NSView {
        var onScroll: ((Double, Double) -> Bool)?
        // nonisolated(unsafe): set/cleared only on the main thread (viewDidMoveToWindow); deinit is the last, exclusive access.
        nonisolated(unsafe) private var monitor: Any?
        override func hitTest(_ point: NSPoint) -> NSView? { nil }
        override func viewDidMoveToWindow() {
            if let m = monitor { NSEvent.removeMonitor(m); monitor = nil }
            guard window != nil else { return }
            monitor = NSEvent.addLocalMonitorForEvents(matching: .scrollWheel) { [weak self] e in
                guard let self, let w = self.window, e.window === w else { return e }
                guard self.bounds.contains(self.convert(e.locationInWindow, from: nil)) else { return e }
                let k = e.hasPreciseScrollingDeltas ? 1.0 : 10.0
                return (self.onScroll?(Double(e.scrollingDeltaX) * k, Double(e.scrollingDeltaY) * k) ?? false) ? nil : e
            }
        }
        deinit { if let m = monitor { NSEvent.removeMonitor(m) } }
    }
}

struct FileTab: View {
    @Bindable var app: AppModel
    let tab: DocTab
    var width: Double? = nil
    @State private var hover = false
    var active: Bool { app.tabs.activeID == tab.id }

    var body: some View {
        HStack(spacing: 7) {
            Group {
                if let img = ThumbCache.image(app.tabs.thumbnailURL(tab.id)) { Image(nsImage: img).resizable().scaledToFill() }
                else { Theme.raised }
            }
            .frame(width: 28, height: 18).clipShape(RoundedRectangle(cornerRadius: 4))
            Text(tab.name).font(Theme.fontSM()).lineLimit(1).truncationMode(.middle).frame(maxWidth: .infinity, alignment: .leading)
            Image(systemName: "xmark").font(.system(size: 9, weight: .semibold)).foregroundStyle(Theme.faint)
                .frame(width: 16, height: 18)
                .background(RoundedRectangle(cornerRadius: 5).fill(closeHover ? Theme.fieldset : .clear))
                .onHover { closeHover = $0 }
                .onTapGesture { app.closeTab(tab.id) }
                .opacity(hover || active ? 1 : 0)
                .help("Close tab (⌘W)")
        }
        .padding(.leading, 10).padding(.trailing, 6)
        .frame(width: width.map { CGFloat($0) }, height: active ? 35 : 34)
        .foregroundStyle(active ? Theme.text : Theme.muted)
        .background(UnevenRoundedRectangle(topLeadingRadius: 9, bottomLeadingRadius: 0, bottomTrailingRadius: 0, topTrailingRadius: 9)
            .fill(active ? Theme.bg : (hover ? Theme.raised : .clear)))
        .overlay(UnevenRoundedRectangle(topLeadingRadius: 9, bottomLeadingRadius: 0, bottomTrailingRadius: 0, topTrailingRadius: 9)
            .stroke(active ? Theme.line : .clear, lineWidth: 1))
        .padding(.bottom, active ? -1 : 0)
        .contentShape(Rectangle())
        .onHover { hover = $0 }
        .onTapGesture { app.tabs.activate(tab.id) }
        .help(tab.shotPath)
        .contextMenu {
            Button("Close") { app.closeTab(tab.id) }
            Divider()
            Button("Close Other Tabs") { app.closeTabs(.others, relativeTo: tab.id) }.disabled(app.tabs.tabs.count < 2)
            Button("Close Tabs to the Right") { app.closeTabs(.toTheRight, relativeTo: tab.id) }.disabled(app.tabs.tabs(toClose: .toTheRight, relativeTo: tab.id).isEmpty)
            Button("Close Tabs to the Left") { app.closeTabs(.toTheLeft, relativeTo: tab.id) }.disabled(app.tabs.tabs(toClose: .toTheLeft, relativeTo: tab.id).isEmpty)
            Divider()
            Button("Close All Tabs") { app.closeTabs(.all, relativeTo: tab.id) }
        }
    }
    @State private var closeHover = false
}

struct SettingsPopover: View {
    @Bindable var app: AppModel
    var body: some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
            HeaderLabel(text: "Folders")
            Hint(text: "Renders (default; a job's Output folder wins): \(app.queue.outputFolderURL.path)", mono: true)
            HStack {
                Button("Choose…") { app.chooseDefaultOutputFolder() }.buttonStyle(QVUButtonStyle())
                if app.queue.settings.outputFolder != nil {
                    Button("Reset to ~/Movies/QVU") { app.queue.settings.outputFolder = nil }.buttonStyle(QVUButtonStyle(kind: .ghost))
                }
                Button("Show") {
                    try? FileManager.default.createDirectory(at: app.queue.outputFolderURL, withIntermediateDirectories: true)
                    NSWorkspace.shared.open(app.queue.outputFolderURL)
                }.buttonStyle(QVUButtonStyle(kind: .ghost))
            }
            Hint(text: "Models, jobs and app data: \(app.queue.paths.home.path)", mono: true)
            HStack {
                Button("Show jobs folder") { NSWorkspace.shared.open(app.queue.paths.jobsDir) }.buttonStyle(QVUButtonStyle())
                Button("Show models folder") {
                    try? FileManager.default.createDirectory(at: app.queue.paths.modelsDir, withIntermediateDirectories: true)
                    NSWorkspace.shared.open(app.queue.paths.modelsDir)
                }.buttonStyle(QVUButtonStyle())
            }
            Divider().overlay(Theme.line)
            HeaderLabel(text: "Models")
            HStack {
                Button("SeedVR2 models…") { app.showSettings = false; app.openInstallSheet() }.buttonStyle(QVUButtonStyle())
                if app.queue.paths.models.honeInstalled {
                    Tag(text: "Hone installed", style: .live)
                } else {
                    Button("Install Hone (5 MB)") { app.startInstall(.hone) }.buttonStyle(QVUButtonStyle()).disabled(app.installing)
                }
            }
            Hint(text: "Hone also installs by itself the first time a Hone stage runs.")
            Divider().overlay(Theme.line)
            HeaderLabel(text: "SeedVR2 memory gate")
            Hint(text: "A SeedVR2 stage waits until free + inactive memory >= its estimated peak + the headroom below (capped at 90 % of the RAM). The estimate is refined in calibration.json after every SeedVR2 stage.")
            Stepper(value: Binding(get: { app.queue.memoryHeadroomGB }, set: { app.queue.memoryHeadroomGB = $0 }), in: 0...30, step: 2) { Text("headroom \(Int(app.queue.memoryHeadroomGB)) GB").font(Theme.fontSM()) }
        }
        .padding(Theme.s3).frame(width: 340).background(Theme.panel).foregroundStyle(Theme.text)
    }
}

// MARK: - Render queue

struct QueueView: View {
    @Bindable var app: AppModel

    var body: some View {
        let active = app.queue.visibleJobs.filter { $0.state != .done }
        let done = app.queue.visibleJobs.filter { $0.state == .done }
        VStack(spacing: 0) {
            HStack { HeaderLabel(text: "Render queue"); Spacer() }
                .padding(.init(top: Theme.s3, leading: Theme.s3, bottom: Theme.s2, trailing: Theme.s3))
            ScrollView {
                LazyVStack(spacing: Theme.s2) {
                    if app.queue.visibleJobs.isEmpty {
                        VStack(spacing: 6) {
                            Text("Nothing queued").font(Theme.fontMD(.medium)).foregroundStyle(Theme.muted)
                            Hint(text: "Add to render queue puts a copy of the open tab's settings here")
                        }
                        .frame(maxWidth: .infinity, minHeight: 120)
                        .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.line, style: StrokeStyle(lineWidth: 1, dash: [5, 4])))
                    }
                    ForEach(active) { j in JobCard(app: app, job: j) }
                    if !done.isEmpty {
                        HStack {
                            HeaderLabel(text: "Done")
                            Spacer()
                            Button { app.clearFinishedJobs() } label: { Text("Clear").font(Theme.fontXS(.medium)).foregroundStyle(Theme.muted) }
                                .buttonStyle(.plain).help("Remove the finished jobs from the queue (the rendered files stay on disk)")
                        }
                        .padding(.init(top: Theme.s3, leading: Theme.s1, bottom: Theme.s1, trailing: Theme.s1))
                        ForEach(done) { j in JobCard(app: app, job: j) }
                    }
                }
                .padding(.horizontal, Theme.s2).padding(.bottom, Theme.s3)
            }
        }
        .background(Theme.panel)
    }
}

/// A queued job: a frozen snapshot of a tab's settings. Thumbnail on the left, name / chain / tags on the right.
struct JobCard: View {
    @Bindable var app: AppModel
    let job: Job
    @State private var hover = false
    var q: QueueController { app.queue }
    var selected: Bool { app.selectedJobID == job.id }
    var progress: RunProgress? { q.progress?.jobID == job.id ? q.progress : nil }

    var body: some View {
        HStack(spacing: 0) {
            Group {
                if let img = ThumbCache.image(q.thumbnailURL(job.id)) { Image(nsImage: img).resizable().scaledToFill().saturation(job.state == .done ? 0.8 : 1) }
                else { Theme.raised }
            }
            .frame(width: 112).frame(maxHeight: .infinity).clipped()
            VStack(alignment: .leading, spacing: 6) {
                Text(job.displayTitle).font(Theme.fontSM(.semibold)).lineLimit(2).truncationMode(.middle).help(job.displayTitle)
                Text(job.name).font(Theme.fontXS()).foregroundStyle(Theme.faint).lineLimit(1).truncationMode(.middle)
                chain
                tags
            }
            .padding(.init(top: 10, leading: 12, bottom: 10, trailing: 12))
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .frame(minHeight: 92)
        .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(Theme.sunken))
        .overlay(alignment: .topTrailing) {
            HStack(spacing: 4) { hoverButtons }.padding(6).opacity(hover ? 1 : 0).animation(.easeOut(duration: 0.15), value: hover)
        }
        .clipShape(RoundedRectangle(cornerRadius: Theme.radiusLg))
        .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(selected ? Theme.accentLine : (hover ? Theme.line : .clear), lineWidth: 1))
        .overlay(selected ? RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.accentLine, lineWidth: 1).padding(-1) : nil)
        .contentShape(RoundedRectangle(cornerRadius: Theme.radiusLg))
        .onHover { hover = $0 }
        .onTapGesture { app.selectJob(job) }
        .modifier(ReorderModifier(app: app, job: job))
        .contextMenu {
            Button("Load these settings into the tab") { app.loadSettings(of: job) }
            if job.state == .done, !q.usedSeeds(of: job.id).isEmpty { Button("Load settings with this seed") { app.loadSettings(of: job, keepSeed: true) } }
            if job.state != .running { Button("Duplicate") { q.duplicate(job.id) } }
            if job.state == .done, let p = job.outputPath { Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: p)]) } }
            if job.state == .failed || job.state == .cancelled { Button("Show log") { NSWorkspace.shared.open(q.store.dir(job.id).appendingPathComponent("engine.log")) } }
            Button("Remove", role: .destructive) { app.removeJob(job.id) }.disabled(job.state == .running)
        }
    }

    @ViewBuilder var hoverButtons: some View {
        switch job.state {
        case .running:
            IconButton(symbol: "pause.fill", help: "Pause after this job") { q.requestPauseAfterCurrent() }
            IconButton(symbol: "xmark", help: "Cancel", danger: true) { q.cancelCurrent() }
        case .ready:
            IconButton(symbol: "arrow.uturn.backward", help: "Load these settings into the tab") { app.loadSettings(of: job) }
            IconButton(symbol: "square.on.square", help: "Duplicate") { q.duplicate(job.id) }
            IconButton(symbol: "xmark", help: "Remove", danger: true) { app.removeJob(job.id) }
        case .failed, .cancelled:
            IconButton(symbol: "arrow.clockwise", help: "Retry from the unfinished stage") { q.retry(job.id) }
            IconButton(symbol: "arrow.uturn.backward", help: "Load these settings into the tab") { app.loadSettings(of: job) }
            IconButton(symbol: "xmark", help: "Remove", danger: true) { app.removeJob(job.id) }
        case .done:
            IconButton(symbol: "magnifyingglass", help: "Show in Finder") {
                if let p = job.outputPath { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: p)]) }
            }
            IconButton(symbol: "arrow.uturn.backward", help: "Load these settings into the tab") { app.loadSettings(of: job) }
            IconButton(symbol: "xmark", help: "Remove", danger: true) { app.removeJob(job.id) }
        }
    }

    var chain: some View {
        let parts = ChainSummary.parts(job.pipeline)
        var t = Text("")
        for (i, p) in parts.enumerated() {
            if i > 0 { t = t + Text("  →  ").foregroundColor(Theme.faint) }
            t = t + Text("■ ").foregroundColor(p.kind == .seedvr2 ? Theme.seed : Theme.prot) + Text(p.text).foregroundColor(Theme.muted)
        }
        if parts.count == 1 { t = t + Text(" only").foregroundColor(Theme.muted) }
        if parts.isEmpty { t = Text("no stages").foregroundColor(Theme.muted) }
        return t.font(Theme.fontXS()).lineLimit(2).fixedSize(horizontal: false, vertical: true)
    }

    @ViewBuilder var tags: some View {
        FlowTags {
            switch job.state {
            case .running:
                runningMeta
            case .ready:
                rangeTag
                let e = q.estimate(job)
                Tag(text: (e.measured ? "" : "est. ") + Estimate.format(e.seconds))
                colourTag
            case .failed:
                Text(failureText).font(Theme.fontXS()).foregroundStyle(Theme.down).lineLimit(3).fixedSize(horizontal: false, vertical: true)
                    .help(job.error ?? "")
            case .cancelled:
                Tag(text: "Cancelled")
                rangeTag
            case .done:
                let secs = job.records.reduce(0) { $0 + $1.seconds }
                Tag(text: "done · \(Estimate.format(secs))", style: .live)
                if let s = q.usedSeeds(of: job.id).sorted(by: { $0.key < $1.key }).first { Tag(text: "seed \(s.value)", mono: true) }
                colourTag
                if let at = job.finishedAt { Tag(text: TrackBuilder.clock.string(from: at)) }
            }
        }
    }

    var rangeTag: some View { Tag(text: ChainSummary.rangeText(job.processedRange, fps: job.info.fpsValue), mono: true) }
    @ViewBuilder var colourTag: some View { if job.output.colour != .flat { Tag(text: job.output.colour.label) } }

    /// The honest failure label from the engine (signal / out of memory / error line), first lines only.
    var failureText: String {
        let lines = (job.error ?? "failed").split(separator: "\n").prefix(2).joined(separator: " · ")
        return lines.count > 140 ? String(lines.prefix(140)) + "…" : lines
    }

    @ViewBuilder var runningMeta: some View {
        if let p = progress {
            let est = q.estimate(job)
            let rem = max(0, est.seconds * (1 - q.overallFraction(job, p)))
            ProgressBars(segments: runSegments(p))
            if p.waitingForMemory { Tag(text: "Waiting for memory", style: .warn) }
            else { Tag(text: phaseText(p), style: .acc) }
            Tag(text: Estimate.format(rem) + " left")
        } else {
            Tag(text: "Starting…", style: .acc)
        }
    }

    func runSegments(_ p: RunProgress) -> [(Double, Color)] {
        let steps = Steps.steps(for: job)
        var weights: [Double] = []
        var cur = Size(job.info.width, job.info.height)
        for s in steps {
            switch s {
            case .stage(_, let st): weights.append(Estimate.stage(st, input: cur, frames: job.frameCount, history: q.history).seconds); cur = Resolution.output(of: st, input: cur)
            case .final: weights.append(max(1, Estimate.finalSecondsPerPixel * Double(cur.pixels) * Double(job.frameCount)))
            }
        }
        let total = max(weights.reduce(0, +), 1)
        return steps.enumerated().map { i, s in
            let share = weights[i] / total
            let frac = i + 1 < p.stepNumber ? 1.0 : (i + 1 == p.stepNumber ? p.fraction : 0)
            let color: Color = { if case .stage(_, let st) = s { return st.kind == .seedvr2 ? Theme.seed : Theme.prot } else { return Theme.accent } }()
            return (share * frac, color)
        }
    }

    func phaseText(_ p: RunProgress) -> String {
        let name = p.kind?.title ?? "Encode"
        switch p.phase {
        case "vae_encode": return "\(name) · VAE encode"
        case "dit": return "\(name) · diffusion"
        case "vae_decode": return "\(name) · VAE decode"
        case "enhance": return "\(name) · frame \(p.done) / \(p.total)"
        case "download": return "\(name) · downloading \(p.done) / \(p.total) MB"
        case "encode": return p.kind == nil ? "Final · frame \(p.done) / \(p.total)" : "\(name) · writing"
        default: return name
        }
    }
}

/// Ready jobs can be dragged to reorder; done and running ones stay where they are.
struct ReorderModifier: ViewModifier {
    let app: AppModel
    let job: Job
    func body(content: Content) -> some View {
        if job.state == .ready {
            content
                .draggable(job.id)
                .dropDestination(for: String.self) { items, _ in
                    guard let id = items.first, id != job.id, app.queue.job(id)?.state == .ready else { return false }
                    app.queue.moveJob(id, before: job.id); return true
                }
        } else { content }
    }
}

/// Wrapping row of tags/chain (tags wrap to the next line like flex-wrap).
struct FlowTags<Content: View>: View {
    @ViewBuilder let content: () -> Content
    var body: some View { WrapLayout(spacing: 6) { content() } }
}

struct WrapLayout: Layout {
    var spacing: CGFloat = 6
    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        arrange(width: proposal.width ?? 300, subviews: subviews).size
    }
    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let r = arrange(width: bounds.width, subviews: subviews)
        for (i, f) in r.frames.enumerated() { subviews[i].place(at: CGPoint(x: bounds.minX + f.minX, y: bounds.minY + f.minY), proposal: .init(f.size)) }
    }
    private func arrange(width: CGFloat, subviews: Subviews) -> (size: CGSize, frames: [CGRect]) {
        var x: CGFloat = 0, y: CGFloat = 0, rowH: CGFloat = 0, maxW: CGFloat = 0
        var frames: [CGRect] = []
        for s in subviews {
            var sz = s.sizeThatFits(.init(width: width, height: nil))
            sz.width = min(sz.width, width)
            // full-width items (progress bar, chain) take their own row
            let wide = sz.width >= width - 1 || s.sizeThatFits(.unspecified).width > width
            if (x > 0 && x + sz.width > width) || (wide && x > 0) { x = 0; y += rowH + spacing; rowH = 0 }
            frames.append(CGRect(x: x, y: y, width: wide ? width : sz.width, height: sz.height))
            x += sz.width + spacing; rowH = max(rowH, sz.height); maxW = max(maxW, x)
            if wide { x = width + 1 }
        }
        return (CGSize(width: width, height: y + rowH), frames)
    }
}

// MARK: - Status bar

struct StatusBarView: View {
    @Bindable var app: AppModel
    var body: some View {
        HStack(spacing: Theme.s2) {
            ForEach(app.modelStatus) { m in
                HStack(spacing: 4) {
                    Circle().fill(m.present ? Theme.live : Theme.warn).frame(width: 6, height: 6)
                    Text("\(m.name) · \(m.detail ?? "")\(m.present ? " · " + SystemInfo.formatBytes(m.bytes) : "")")
                }
            }
            Button(app.installing ? "Installing \(Int((app.installProgress?.overallFraction ?? 0) * 100)) %…" : "Models…") { app.openInstallSheet() }
                .buttonStyle(.plain).foregroundStyle(Theme.accent)
            Text("·")
            Text("Data \(app.queue.paths.home.path) · \(Int(app.scratchFreeGB)) GB free")
            Spacer()
            if let m = app.queue.lastMessage { Tag(text: m, style: .warn) }
        }
        .font(Theme.fontXS()).foregroundStyle(Theme.faint).lineLimit(1)
        .padding(.horizontal, Theme.s3).frame(height: 34)
        .background(Theme.panel).overlay(Rectangle().fill(Theme.line).frame(height: 1), alignment: .top)
    }
}
