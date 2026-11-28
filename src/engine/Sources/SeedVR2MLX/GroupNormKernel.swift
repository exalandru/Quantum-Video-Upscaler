import Foundation
import MLX
import MLXFast

/// Fused GroupNorm (+ optional SiLU) for [1, T, H, W, C] activations, statistics per frame in float32.
///
/// The plain-ops version materialises several float32 copies of the activation (6x its size);
/// at 3416x1920 that is the peak-memory problem. These kernels read the activation twice (statistics,
/// then normalise) and write it once, in its own dtype.
enum GroupNormKernels {
    // Partial sums: grid (chunks * 256, G, T), threadgroup 256. Each threadgroup reduces `PCH` positions
    // of one (frame, group). Sums are taken relative to the first element of the (frame, group) so that
    // E[x^2] - E[x]^2 does not cancel catastrophically.
    static let stats = MLXFast.metalKernel(
        name: "qvu_gn_stats",
        inputNames: ["x", "dims"],           // dims = [HW, C, G, PCH]
        outputNames: ["out"],
        source: """
            uint lid = thread_position_in_threadgroup.x;
            uint chunk = threadgroup_position_in_grid.x;
            uint g = threadgroup_position_in_grid.y;
            uint t = threadgroup_position_in_grid.z;
            int HW = dims[0], C = dims[1], G = dims[2], PCH = dims[3];
            int Cg = C / G;
            int nchunks = (HW + PCH - 1) / PCH;
            long p0 = (long)chunk * PCH;
            long p1 = min((long)HW, p0 + PCH);
            long base = ((long)t * HW) * C + (long)g * Cg;
            float shift = (float)x[base];
            float s = 0.0f, s2 = 0.0f;
            long n = (p1 - p0) * Cg;
            for (long i = lid; i < n; i += 256) {
                long p = p0 + i / Cg;
                int c = (int)(i % Cg);
                float v = (float)x[base + p * C + c] - shift;
                s += v;
                s2 += v * v;
            }
            float ss = simd_sum(s);
            float ss2 = simd_sum(s2);
            threadgroup float sh[16];
            uint sg = lid / 32;
            if ((lid % 32) == 0) { sh[sg] = ss; sh[8 + sg] = ss2; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lid == 0) {
                float a = 0.0f, b = 0.0f;
                for (int k = 0; k < 8; k++) { a += sh[k]; b += sh[8 + k]; }
                long o = (((long)t * G + g) * nchunks + chunk) * 3;
                out[o] = a;
                out[o + 1] = b;
                out[o + 2] = shift;
            }
            """)

    // Apply: grid (HW * C, T), one element per thread.
    static let apply = MLXFast.metalKernel(
        name: "qvu_gn_apply",
        inputNames: ["x", "mean_rstd", "w", "b", "dims"],     // dims = [HW, C, G]
        outputNames: ["out"],
        source: """
            long i = thread_position_in_grid.x;
            uint t = thread_position_in_grid.y;
            int HW = dims[0], C = dims[1], G = dims[2];
            int Cg = C / G;
            int c = (int)(i % C);
            int g = c / Cg;
            long idx = (long)t * HW * C + i;
            float m = mean_rstd[(t * G + g) * 2];
            float r = mean_rstd[(t * G + g) * 2 + 1];
            float v = ((float)x[idx] - m) * r * w[c] + b[c];
            if (SILU) { v = v / (1.0f + metal::exp(-v)); }
            out[idx] = (T)v;
            """)
}

/// x: [1, T, H, W, C]; weight/bias float32 [C].
func groupNormFused(_ x: MLXArray, weight: MLXArray, bias: MLXArray, groups: Int, eps: Float, silu: Bool) -> MLXArray {
    let t = x.dim(1), hw = x.dim(2) * x.dim(3), c = x.dim(4)
    let pch = 2048
    let nchunks = (hw + pch - 1) / pch
    let dims = MLXArray([Int32(hw), Int32(c), Int32(groups), Int32(pch)])
    let partial = GroupNormKernels.stats(
        [x, dims], grid: (nchunks * 256, groups, t), threadGroup: (256, 1, 1),
        outputShapes: [[t, groups, nchunks, 3]], outputDTypes: [.float32])[0]
    let n = Float(hw * (c / groups))
    let sums = partial.sum(axis: 2)                       // [T, G, 3] (shift is summed nchunks times)
    let s = sums[0..., 0..., 0]
    let s2 = sums[0..., 0..., 1]
    let shift = partial[0..., 0..., 0, 2]
    let meanS = s / n
    let variance = maximum(s2 / n - meanS * meanS, 0)
    let mean = shift + meanS
    let rstd = rsqrt(variance + eps)
    let meanRstd = stacked([mean, rstd], axis: -1)        // [T, G, 2]
    let dims2 = MLXArray([Int32(hw), Int32(c), Int32(groups)])
    return GroupNormKernels.apply(
        [x, meanRstd, weight, bias, dims2], template: [("T", x.dtype), ("SILU", silu)],
        grid: (hw * c, t, 1), threadGroup: (256, 1, 1),
        outputShapes: [x.shape], outputDTypes: [x.dtype])[0]
}
