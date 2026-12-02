import AppKit
import QVUCore
import SwiftUI

/// Install sheet (the design of Quantum Image Studio's InstallModelSheet): pick a SeedVR2 model and a precision (q8 / q6, the
/// one that fits this Mac's RAM is recommended), see the disk needed, the licences, then download -> verify with progress,
/// cancel and resume; an installed precision can be removed (confirmation first). Hone is listed below (5 MB, also installed by itself the first time a Hone stage runs).
struct InstallModelSheet: View {
    @Bindable var app: AppModel
    let initialModel: SeedModel
    let initialPrecision: SeedPrecision?

    @State private var model: SeedModel = .b7sharp
    @State private var precision: SeedPrecision = .q8
    @State private var ready = false

    private var models: InstalledModels { app.queue.paths.models }
    private var ramGB: Double { MemoryModel.physicalMemoryGB }
    private var recommendation: InstallRecommendation { InstallRecommendation.evaluate(model: model, ramGB: ramGB, memory: app.queue.memoryModels) }
    private var target: InstallTarget { .seedvr2(model, precision) }
    private var disk: InstallDiskCheck { InstallDiskCheck.evaluate(target, models: models) }
    private var activeProgress: InstallProgress? {
        guard app.installing, let p = app.installProgress else { return nil }
        return p
    }

    var body: some View {
        ZStack(alignment: .top) {
            Color(hex: 0x05070a, opacity: 0.62).ignoresSafeArea()
                .onTapGesture { if !app.installing { app.closeInstallSheet() } }
            VStack(alignment: .leading, spacing: Theme.s3) {
                header
                if let p = activeProgress {
                    progressSection(p)
                } else {
                    modelPicker
                    precisionSection
                    diskSection
                }
                licenceSection
                if let e = app.installError { note(e, color: Theme.down, tint: Theme.downTint) }
                footer
            }
            .padding(Theme.s4)
            .frame(width: 600)
            .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(Theme.panel).shadow(color: .black.opacity(0.75), radius: 32, y: 12))
            .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.line, lineWidth: 1))
            .padding(.top, 64)
        }
        .onAppear {
            guard !ready else { return }
            ready = true
            if let p = app.installProgress, app.installing, case .seedvr2(let m, let q) = p.target { model = m; precision = q; return }
            model = initialModel
            precision = initialPrecision ?? recommendation.recommended
        }
        .onChange(of: model) { _, _ in if initialPrecision == nil || model != initialModel { precision = recommendation.recommended } }
        .alert(app.modelPendingRemove.map { "Remove \($0.title)?" } ?? "",
               isPresented: Binding(get: { app.modelPendingRemove != nil }, set: { if !$0 { app.modelPendingRemove = nil } }),
               presenting: app.modelPendingRemove) { t in
            Button("Remove", role: .destructive) { app.performRemove(t) }
            Button("Cancel", role: .cancel) { app.modelPendingRemove = nil }
        } message: { t in
            Text(removeMessage(t))
        }
    }

    private func removeMessage(_ t: InstallTarget) -> String {
        let freed = gb(models.bytesFreed(by: t))
        switch t {
        case .hone: return "This frees \(freed). Hone installs again by itself the next time a Hone stage runs."
        case .seedvr2(let m, let p):
            let lastOne = models.bytesFreed(by: t) > InstalledModels.folderBytes(models.ditFolder(m, p))
            return "This frees \(freed)\(lastOne ? ", the shared VAE included (no other SeedVR2 model is installed)" : ""). Jobs that use \(m.label) \(p.label) need it installed again (\(gb(ModelCatalogue.ditBytes(m, p))) download)."
        }
    }

    // MARK: header

    private var header: some View {
        HStack(alignment: .center, spacing: Theme.s3) {
            ZStack {
                RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.seed).frame(width: 40, height: 40)
                Text("S").font(.system(size: 17, weight: .bold)).foregroundStyle(Theme.bg)
            }
            VStack(alignment: .leading, spacing: 2) {
                Text(activeProgress.map { "Installing \($0.target.title)" } ?? "Install SeedVR2 \(model.label)")
                    .font(.system(size: 17, weight: .semibold)).foregroundStyle(Theme.text)
                Text("Downloads the MLX weights (converted from ByteDance's official checkpoints) from Hugging Face. Nothing is uploaded.")
                    .font(Theme.fontSM()).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            if activeProgress == nil {
                Tag(text: target.isInstalled(models) ? "Installed" : "\(gb(disk.downloadBytes)) to download", style: target.isInstalled(models) ? .live : .plain, mono: true)
            }
        }
    }

    // MARK: choices

    private var modelPicker: some View {
        VStack(alignment: .leading, spacing: Theme.s1) {
            HeaderLabel(text: "Model")
            SegmentedPill(options: SeedModel.allCases, label: { m in
                let have = models.precisions(for: m)
                return have.isEmpty ? m.label : "\(m.label) ✓"
            }, selection: $model, height: 30, fontSize: 13)
            Hint(text: model == .b3 ? "3B: faster DiT, the Balanced presets." : (model == .b7sharp ? "7B sharp: the most detail, the Detail presets." : "7B: the 7B without the sharpening fine-tune."))
        }
    }

    private var precisionSection: some View {
        VStack(alignment: .leading, spacing: Theme.s1) {
            HeaderLabel(text: "Precision")
            VStack(spacing: Theme.s2) {
                ForEach(recommendation.options) { o in precisionRow(o) }
            }
            Text(String(format: "This Mac has %.0f GB of RAM. Precision sets the size of the DiT weights, so it changes the DiT phase of a job; a ×2 job of a 480p shot peaks at about %.0f GB with either precision (the VAE decode).", ramGB, recommendation.options.map(\.jobPeakGB).max() ?? 0))
                .font(Theme.fontXS()).foregroundStyle(Theme.faint).fixedSize(horizontal: false, vertical: true)
            if !recommendation.fits, let need = recommendation.minimumMacGB {
                note("SeedVR2 \(model.label) needs a Mac with at least \(need) GB of RAM for comfortable use. q6 can still be installed; keep jobs short (small batches).", color: Theme.warn, tint: Theme.warnTint)
            }
        }
    }

    private func precisionRow(_ o: InstallRecommendation.Option) -> some View {
        let selected = precision == o.precision
        let installed = models.ditInstalled(model, o.precision) && models.vaeInstalled
        return Button { precision = o.precision } label: {
            HStack(alignment: .top, spacing: Theme.s2) {
                Circle().strokeBorder(selected ? Theme.accent : Theme.muted, lineWidth: selected ? 5 : 1.5).frame(width: 16, height: 16).padding(.top, 2)
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: Theme.s1) {
                        Text(o.precision == .q8 ? "q8 · 8-bit" : "q6 · 6-bit").font(Theme.fontMD(.semibold)).foregroundStyle(Theme.text)
                        if installed { Tag(text: "Installed", style: .live) }
                        if o.recommended { Tag(text: "Recommended for this Mac", style: .acc) }
                        else if !o.fits { Tag(text: "Too heavy for this Mac", style: .warn) }
                    }
                    Text(String(format: "DiT phase ≈ %.1f GB · %@ on disk · %@", o.ditPeakGB, gb(o.diskBytes),
                                o.precision == .q8 ? "closest to the original weights" : "within ≈ 50 dB PSNR of q8, smaller DiT phase and file"))
                        .font(Theme.fontXS()).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                }
                .padding(.trailing, installed ? 84 : 0)          // room for the Remove button
                Spacer(minLength: 0)
            }
            .padding(Theme.s2)
            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(selected ? Theme.accentTint : Theme.sunken))
            .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(selected ? Theme.accentLine : Theme.lineSoft, lineWidth: 1))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .overlay(alignment: .trailing) {
            if installed {
                Button("Remove") { app.confirmRemove(.seedvr2(model, o.precision)) }
                    .buttonStyle(QVUButtonStyle(kind: .danger, height: 24))
                    .help("Delete \(model.label) \(o.precision.label) from this Mac")
                    .padding(.trailing, Theme.s2)
            }
        }
    }

    private var diskSection: some View {
        let d = disk
        return VStack(alignment: .leading, spacing: Theme.s1) {
            HeaderLabel(text: "Disk")
            Grid(alignment: .leading, horizontalSpacing: Theme.s3, verticalSpacing: 4) {
                GridRow { label("Download"); value(models.vaeInstalled ? gb(d.downloadBytes) : "\(gb(d.downloadBytes)) (incl. the shared VAE, \(gb(ModelCatalogue.vaeBytes)), once)") }
                GridRow { label("Installed size"); value(gb(d.resultBytes)) }
                GridRow { label("Free on \(d.volumeName)"); value(gb(d.freeBytes)).foregroundStyle(d.hasEnoughSpace ? Theme.text : Theme.down) }
            }
            if !d.hasEnoughSpace { note("Not enough space: \(gb(d.shortfallBytes)) more needed.", color: Theme.down, tint: Theme.downTint) }
            let resumable = target.downloads(models).reduce(0) { $0 + $1.bytes } - d.downloadBytes
            if resumable > 0 && !target.isInstalled(models) { Hint(text: "\(gb(resumable)) already downloaded: the install resumes there.", color: Theme.live) }
            Hint(text: "Models folder: \(models.root.path)", mono: true).lineLimit(1).truncationMode(.middle)
        }
    }

    // MARK: progress

    private func progressSection(_ p: InstallProgress) -> some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
            ProgressView(value: p.overallFraction).tint(Theme.accent)
            step(1, "Download", done: [.verifying, .cleaningUp, .completed].contains(p.phase),
                 active: p.phase == .downloading || p.phase == .checkingDisk,
                 detail: String(format: "%.0f / %.0f MB%@", Double(p.downloadedBytes) / 1e6, Double(p.downloadTotalBytes) / 1e6,
                                p.phase == .downloading && p.bytesPerSecond > 0 ? String(format: " · %.1f MB/s · %@", p.bytesPerSecond / 1e6, p.currentFile) : ""))
            step(2, "Verify (SHA-256)", done: p.phase == .completed, active: p.phase == .verifying || p.phase == .cleaningUp,
                 detail: p.phase == .verifying ? "\(Int(p.verifyFraction * 100)) %" : "")
            Hint(text: "Cancel keeps the downloaded part: the next install resumes there.")
        }
    }

    private func step(_ n: Int, _ title: String, done: Bool, active: Bool, detail: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: Theme.s2) {
            ZStack {
                Circle().fill(done ? Theme.live : (active ? Theme.accent : Theme.raised)).frame(width: 20, height: 20)
                if done { Image(systemName: "checkmark").font(.system(size: 10, weight: .bold)).foregroundStyle(Theme.bg) }
                else { Text("\(n)").font(.system(size: 11, weight: .semibold)).foregroundStyle(active ? Theme.bg : Theme.muted) }
            }
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(Theme.fontSM(active ? .semibold : .regular)).foregroundStyle(active || done ? Theme.text : Theme.muted)
                if !detail.isEmpty { Text(detail).font(Theme.mono).foregroundStyle(Theme.muted).lineLimit(1).truncationMode(.middle) }
            }
        }
    }

    // MARK: licences, footer

    private var licenceSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            HeaderLabel(text: "Licences")
            Text("SeedVR2 © ByteDance Seed, Apache-2.0 · MLX conversion of the official weights by exalandru (huggingface.co/\(target.source.repo))")
                .font(Theme.fontXS()).foregroundStyle(Theme.muted)
            HStack(spacing: Theme.s1) {
                Text("Hone 1.0: Real-ESRGAN © Xintao Wang, BSD-3-Clause · MLX weights by mlx-community")
                    .font(Theme.fontXS()).foregroundStyle(Theme.muted)
                Spacer(minLength: 0)
                if models.honeInstalled {
                    Tag(text: "Hone installed", style: .live)
                    Button("Remove") { app.confirmRemove(.hone) }.buttonStyle(QVUButtonStyle(kind: .danger, height: 24))
                        .help("Delete Hone from this Mac")
                }
                else if !app.installing { Button("Install Hone (5 MB)") { app.startInstall(.hone) }.buttonStyle(QVUButtonStyle(height: 24)) }
            }
            Button("Third-party notices…") { NSWorkspace.shared.open(BundledResources.thirdPartyNotices) }
                .buttonStyle(.plain).font(Theme.fontXS()).foregroundStyle(Theme.accent)
        }
    }

    private var footer: some View {
        HStack {
            Spacer()
            if app.installing {
                Button("Cancel install") { app.cancelInstall() }.buttonStyle(QVUButtonStyle(kind: .danger))
                Button("Hide") { app.closeInstallSheet() }.buttonStyle(QVUButtonStyle())
            } else {
                Button("Close") { app.closeInstallSheet() }.buttonStyle(QVUButtonStyle())
                if !target.isInstalled(models) {
                    let resumable = target.downloads(models).reduce(0) { $0 + $1.bytes } > disk.downloadBytes
                    Button(resumable ? "Resume install \(precision.label)" : "Install \(model.label) \(precision.label)") { app.startInstall(target) }
                        .buttonStyle(QVUButtonStyle(kind: .primary))
                        .disabled(!disk.hasEnoughSpace)
                }
            }
        }
    }

    // MARK: helpers

    private func note(_ text: String, color: Color, tint: Color) -> some View {
        Text(text).font(Theme.fontXS()).foregroundStyle(color).fixedSize(horizontal: false, vertical: true)
            .padding(Theme.s2).frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(tint))
    }
    private func label(_ s: String) -> some View { Text(s).font(Theme.fontXS()).foregroundStyle(Theme.faint) }
    private func value(_ s: String) -> Text { Text(s).font(Theme.fontXS()) }
    private func gb(_ b: Int64) -> String { b >= 1_000_000_000 ? String(format: "%.2f GB", Double(b) / 1e9) : String(format: "%.0f MB", Double(b) / 1e6) }
}
