import Foundation

/// Which executable runs a step: the native engine (`qvu-engine`) runs every step (SeedVR2, its temporal `stabilise`
/// sub-step, Hone with or without its stabiliser, and the final encode). There is no other runner: without the engine
/// executable every step fails with `RuntimeSelection.Unavailable.noEngine` before anything is spawned.
public enum StepRouting {
    /// The engine executable for any step, or the "engine not found" error.
    public static func engine(paths: Paths) throws -> URL {
        guard paths.mlxEngineAvailable else { throw RuntimeSelection.Unavailable.noEngine }
        return paths.mlxEngine
    }
}
