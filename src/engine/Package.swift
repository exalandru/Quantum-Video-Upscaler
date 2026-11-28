// swift-tools-version: 6.0
//
// QVU engine — SeedVR2 (video super-resolution) on MLX Swift plus the Hone, stabilise and final stages, for QVU.
// Ground truth: numz/ComfyUI-SeedVR2_VideoUpscaler @ 4490bd1 (PyTorch); the Python worker for the other stages. Parity tests
// compare against frozen goldens ($QVU_GOLDENS).
import PackageDescription

let package = Package(
    name: "SeedVR2MLX",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "SeedVR2MLX", targets: ["SeedVR2MLX"]),
        .library(name: "QVUStages", targets: ["QVUStages"]),
        .executable(name: "qvu-engine", targets: ["QVUEngine"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.0"),
    ],
    targets: [
        .target(
            name: "SeedVR2MLX",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ]
        ),
        // The non-SeedVR2 stages (Hone, stabilise, final), native ports of the former Python worker.
        // Optimised in debug builds too: the CPU optical flow (DISFlow.swift) is ~20x slower at -Onone, which made the
        // stabiliser parity tests take tens of minutes.
        .target(
            name: "QVUStages",
            dependencies: [
                "SeedVR2MLX",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
            ],
            swiftSettings: [.unsafeFlags(["-O"], .when(configuration: .debug))]
        ),
        // Test-only helpers (synthetic clips, an independent QuickTime atom reader); not a product.
        .target(name: "MediaTestSupport", dependencies: ["SeedVR2MLX"]),
        .executableTarget(
            name: "QVUEngine",
            dependencies: ["SeedVR2MLX", "QVUStages", .product(name: "MLX", package: "mlx-swift")]
        ),
        .testTarget(
            name: "SeedVR2MLXTests",
            dependencies: ["SeedVR2MLX", "MediaTestSupport", .product(name: "MLX", package: "mlx-swift")],
            exclude: ["Fixtures"]           // key tables, read through #filePath
        ),
        .testTarget(
            name: "QVUStagesTests",
            dependencies: ["QVUStages", "SeedVR2MLX", "MediaTestSupport", .product(name: "MLX", package: "mlx-swift")]
        ),
    ]
)
