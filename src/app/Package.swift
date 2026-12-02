// swift-tools-version: 6.0
import PackageDescription

// SwiftPM executable + library, same layout as QFM's menubar package: QVUCore holds everything testable without a
// window (models, pipeline maths, queue, job store, engine runner); QVU is SwiftUI views only; QVUCLI is a headless
// driver of the same queue (used for end-to-end verification and overnight scripting).
// Swift 6 language mode (the tools-version default): the queue is a main-actor object plus a couple of helper threads whose
// shared state sits behind locks (OSAllocatedUnfairLock / NSLock in synchronous helpers).
let package = Package(
    name: "QVU",
    platforms: [.macOS(.v14)],
    targets: [
        // Resources: the SeedVR2 text embeddings (bf16 safetensors, 1.2 MB, Apache-2.0) and the third-party notice. The app bundle carries
        // them in Contents/Resources (Makefile); SwiftPM builds (tests, swift run) read them from the resource bundle.
        .target(name: "QVUCore", path: "Sources/QVUCore", resources: [.copy("Resources")]),
        .executableTarget(name: "QVU", dependencies: ["QVUCore"], path: "Sources/QVU"),
        .executableTarget(name: "QVUCLI", dependencies: ["QVUCore"], path: "Sources/QVUCLI"),
        .testTarget(name: "QVUCoreTests", dependencies: ["QVUCore"], path: "Tests/QVUCoreTests"),
    ]
)
