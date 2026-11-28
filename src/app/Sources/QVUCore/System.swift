import Foundation

public enum SystemInfo {
    /// Free + inactive memory in GB (host_statistics64), the figure the SeedVR2 memory gate uses.
    public static func availableMemoryGB() -> Double {
        var stats = vm_statistics64()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.stride / MemoryLayout<integer_t>.stride)
        let kr = withUnsafeMutablePointer(to: &stats) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count) }
        }
        guard kr == KERN_SUCCESS else { return 0 }
        let page = Double(sysconf(_SC_PAGESIZE))
        return (Double(stats.free_count) + Double(stats.inactive_count)) * page / 1e9
    }

    /// Does the unified log hold a jetsam/memorystatus kill entry mentioning this pid since `since`? Best effort (20 s cap).
    public static func jetsamLogMentions(pid: Int32, since: Date) -> Bool {
        let f = DateFormatter(); f.dateFormat = "yyyy-MM-dd HH:mm:ss"; f.locale = Locale(identifier: "en_US_POSIX")
        let pred = "(eventMessage CONTAINS[c] \"jetsam\" OR eventMessage CONTAINS[c] \"memorystatus\") AND eventMessage CONTAINS[c] \"kill\" AND eventMessage CONTAINS \"\(pid)\""
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/log")
        p.arguments = ["show", "--start", f.string(from: since.addingTimeInterval(-10)), "--predicate", pred, "--style", "compact"]
        let out = Pipe(); p.standardOutput = out; p.standardError = Pipe()
        guard (try? p.run()) != nil else { return false }
        let killer = DispatchWorkItem { if p.isRunning { p.terminate() } }
        DispatchQueue.global().asyncAfter(deadline: .now() + 20, execute: killer)
        let data = out.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit(); killer.cancel()
        return String(decoding: data, as: UTF8.self).split(separator: "\n").contains { !$0.hasPrefix("Timestamp") && !$0.hasPrefix("Filtering") }
    }

    public static func freeDiskGB(at url: URL) -> Double {
        var path = url
        while !FileManager.default.fileExists(atPath: path.path), path.pathComponents.count > 1 { path = path.deletingLastPathComponent() }
        if let v = try? path.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]), let c = v.volumeAvailableCapacityForImportantUsage {
            return Double(c) / 1e9
        }
        return 0
    }

    public struct ModelStatus: Equatable, Sendable, Identifiable {
        public var id: String { name }
        public var name: String
        public var present: Bool
        public var bytes: Int64
        /// Replaces the default "size / not downloaded" text of the status bar.
        public var detail: String? = nil
    }

    /// The status bar's model entry: installed SeedVR2 models with their precisions, and Hone. Missing models point to the
    /// install sheet (Models…), which downloads the official weights and converts them on this Mac.
    public static func modelStatus(paths: Paths) -> [ModelStatus] {
        let m = paths.models
        var parts = m.available.map { "\($0.model.label) \($0.precisions.map(\.label).joined(separator: "+"))" }
        if m.honeInstalled { parts.append("Hone") }
        if parts.isEmpty { return [ModelStatus(name: "Models", present: false, bytes: 0, detail: "none installed · open Models… to install")] }
        return [ModelStatus(name: "Models", present: true, bytes: m.totalBytes, detail: parts.joined(separator: ", "))]
    }

    public static func formatBytes(_ b: Int64) -> String {
        b >= 1_000_000_000 ? String(format: "%.1f GB", Double(b) / 1e9) : String(format: "%.0f MB", Double(b) / 1e6)
    }
}
