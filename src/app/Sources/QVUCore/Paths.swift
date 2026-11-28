import Foundation

/// Where QVU keeps its data. Everything lives under one per-user folder, `~/Library/Application Support/com.exalandru.qvu/`
/// (`$QVU_HOME` overrides it for tests and development):
///
///     models/      installed weights (see `InstalledModels`) and models/.downloads/ (resumable downloads, deleted after install)
///     jobs/        one folder per render job (job.json, step files, stage movies, engine.log, thumb.jpg)
///     previews/    Preview-frame stills per tab;  thumbs/  tab thumbnails;  tmp/  engine scratch
///     presets/     user presets;  settings.json, tabs.json, calibration.json, timings.json, weights-verified.json
///
/// Finished renders go to the output folder of the job, else `AppSettings.outputFolder`, else `rendersDir` (`~/Movies/QVU`).
public struct Paths: Sendable {
    public static let bundleIdentifier = "com.exalandru.qvu"

    public var home: URL
    public var ffmpeg: String
    public var ffprobe: String
    public var presetsDir: URL
    /// `qvu-engine` (runs every step and converts models): `$QVU_MLX_ENGINE`, else bundled next to the app executable, else the
    /// SwiftPM release build of this checkout.
    public var mlxEngine: URL
    /// The SeedVR2 positive text embedding (bundled with the app).
    public var textPos: URL
    /// Default folder of finished renders: `~/Movies/QVU` for the app; `<home>/renders` for a `Paths` built around another home
    /// (tests), so nothing outside that home is ever written.
    public var rendersDir: URL

    public var jobsDir: URL { home.appendingPathComponent("jobs") }
    public var modelsDir: URL { home.appendingPathComponent("models") }
    public var models: InstalledModels { InstalledModels(root: modelsDir) }
    public var mlxEngineAvailable: Bool { FileManager.default.isExecutableFile(atPath: mlxEngine.path) }
    public var weightsVerifiedFile: URL { home.appendingPathComponent("weights-verified.json") }
    public var calibrationFile: URL { home.appendingPathComponent("calibration.json") }
    public var tabsFile: URL { home.appendingPathComponent("tabs.json") }
    public var settingsFile: URL { home.appendingPathComponent("settings.json") }
    public var thumbsDir: URL { home.appendingPathComponent("thumbs") }
    public var previewsDir: URL { home.appendingPathComponent("previews") }
    public var tmpDir: URL { home.appendingPathComponent("tmp") }
    public var timingsFile: URL { home.appendingPathComponent("timings.json") }

    public init(home: URL, ffmpeg: String, ffprobe: String, presetsDir: URL? = nil, mlxEngine: URL? = nil, textPos: URL? = nil,
                rendersDir: URL? = nil) {
        self.home = home
        self.ffmpeg = ffmpeg; self.ffprobe = ffprobe
        self.presetsDir = presetsDir ?? home.appendingPathComponent("presets")
        self.mlxEngine = mlxEngine ?? Paths.devEngine
        self.textPos = textPos ?? BundledResources.url("text_pos", "safetensors")
        self.rendersDir = rendersDir ?? home.appendingPathComponent("renders", isDirectory: true)
    }

    /// `~/Movies/QVU`.
    public static var moviesRendersDir: URL {
        (FileManager.default.urls(for: .moviesDirectory, in: .userDomainMask).first
            ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Movies")).appendingPathComponent("QVU", isDirectory: true)
    }

    /// `~/Library/Application Support/com.exalandru.qvu`, or `$QVU_HOME`.
    public static func defaultHome(env: [String: String] = ProcessInfo.processInfo.environment) -> URL {
        if let h = env["QVU_HOME"], !h.isEmpty { return URL(fileURLWithPath: (h as NSString).expandingTildeInPath, isDirectory: true) }
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support")
        return support.appendingPathComponent(bundleIdentifier, isDirectory: true)
    }

    static func locateEngine(env: [String: String]) -> URL {
        if let e = env["QVU_MLX_ENGINE"] { return URL(fileURLWithPath: e) }
        if let exe = Bundle.main.executableURL?.deletingLastPathComponent().appendingPathComponent(engineName),
           FileManager.default.isExecutableFile(atPath: exe.path) { return exe }
        return devEngine
    }

    /// The engine executable's name (SwiftPM product of src/engine, bundled as Contents/MacOS/qvu-engine).
    public static let engineName = "qvu-engine"
    /// Development fallback: the engine built in the checkout this file was compiled from (src/engine/.build/release).
    static var devEngine: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().appendingPathComponent("engine/.build/release/\(engineName)")
    }

    public static func standard() -> Paths {
        let env = ProcessInfo.processInfo.environment
        return Paths(home: defaultHome(env: env), ffmpeg: locateFFmpegTool("ffmpeg", env: env), ffprobe: locateFFmpegTool("ffprobe", env: env),
                     mlxEngine: locateEngine(env: env), rendersDir: moviesRendersDir)
    }

    /// The LGPL FFmpeg built by tools/ffmpeg/build.sh, never a system or Homebrew one: `$QVU_FFMPEG` / `$QVU_FFPROBE` (tests and
    /// development), else bundled next to the app executable (QVU.app/Contents/MacOS), else the repo build of this checkout
    /// (`<repo>/build/ffmpeg/bin`, for `swift run` / `swift test`). A missing binary is reported by `MediaProbe` / the engine.
    static func locateFFmpegTool(_ name: String, env: [String: String]) -> String {
        if let e = env[name == "ffmpeg" ? "QVU_FFMPEG" : "QVU_FFPROBE"], !e.isEmpty { return e }
        if let dir = Bundle.main.executableURL?.resolvingSymlinksInPath().deletingLastPathComponent() {
            let exe = dir.appendingPathComponent(name).path
            // inside QVU.app the bundled copy is the only candidate (a missing one is reported, never replaced)
            if FileManager.default.isExecutableFile(atPath: exe) || dir.path.hasSuffix(".app/Contents/MacOS") { return exe }
        }
        return devFFmpegDir.appendingPathComponent(name).path
    }

    /// Development fallback: `<repo>/build/ffmpeg/bin` of the checkout this file was compiled from.
    static var devFFmpegDir: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("build/ffmpeg/bin", isDirectory: true)
    }

    public func jobDir(_ id: String) -> URL { jobsDir.appendingPathComponent(id) }
}

/// Files shipped inside the app: the SeedVR2 text embeddings and the third-party notice. In `QVU.app` they sit in
/// Contents/Resources (the Makefile copies them); in a SwiftPM build (tests, `swift run`) they come from QVUCore's resource bundle.
public enum BundledResources {
    public static func url(_ name: String, _ ext: String) -> URL {
        if let u = Bundle.main.url(forResource: name, withExtension: ext) { return u }
        return Bundle.module.url(forResource: name, withExtension: ext, subdirectory: "Resources")
            ?? Bundle.module.bundleURL.appendingPathComponent("Resources/\(name).\(ext)")
    }
    public static var thirdPartyNotices: URL { url("THIRD-PARTY-NOTICES", "md") }
}

/// User settings stored in `settings.json`.
public struct AppSettings: Codable, Equatable, Sendable {
    /// Default folder of finished renders (nil = `Paths.rendersDir`, ~/Movies/QVU). A job's own folder (Output box) wins.
    public var outputFolder: String?

    public init(outputFolder: String? = nil) { self.outputFolder = outputFolder }


    public static func load(from url: URL) -> AppSettings {
        guard let d = try? Data(contentsOf: url), let s = try? JSONDecoder().decode(AppSettings.self, from: d) else { return AppSettings() }
        return s
    }
    public func save(to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let e = JSONEncoder(); e.outputFormatting = [.prettyPrinted, .sortedKeys]
        try JobStore.atomicWrite(e.encode(self), to: url)
    }
}
