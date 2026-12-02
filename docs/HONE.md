# Hone 1.0 — Technical Specs

Hone 1.0 is the fast finishing stage of the QVU chain (internal kind `hone`, legacy `proteus`, chain token `H4K`). The *Fast* preset is Hone only; *Balanced* is SeedVR2 3B + Hone; *Detail* is SeedVR2 7B sharp + Hone; *Detail Stable* is *Detail* with SeedVR2's temporal stabiliser on. Hone finishes to the exact target size.

Sources: `src/engine/Sources/QVUStages/HoneNet.swift`, `HoneMath.swift`, `Stages.swift` (HoneStage), `src/app/Sources/QVUCore/Models.swift` (HoneParams / HoneScale / HoneMode), `src/app/Sources/QVUCore/ModelCatalogue.swift`, `src/engine/MODEL-FORMAT.md`.

## What it is

**Basé sur**: Real-ESRGAN `realesr-general-x4v3` (Xintao Wang, BSD-3-Clause), via the MLX port `mlx-community/Real-ESRGAN-general-x4v3` @ `e9a382fa779f227abf65ad49d4e5b90c1202d683`. No conversion: MLX fp16 weights, files copied unchanged.

| File | Bytes | SHA-256 (prefix) | Role |
|---|---|---|---|
| `model.safetensors` | 2 434 666 | `86f4714b…` | general model |
| `model_wdn.safetensors` | 2 434 666 | `f321fe29…` | denoise twin |

~5 MB total. Installed by the app by itself the first time a Hone step runs (render queue or Preview frame); the app verifies every file against the manifest before a run.

- Licence: BSD-3-Clause (Xintao Wang), MLX conversion by mlx-community.
- Engine: native Swift (QVUStages), MLX (Metal), fp16 on Apple Silicon. No third-party media tool.
- Port of the former Python worker's `hone` module, frozen goldens (`goldens/hone`).

## Network architecture — SRVGGNetCompact (x4)

- **34 convolutions 3×3** (stride 1, padding 1, bias on every layer):
  - k=0: 3 → 64
  - k=1…32: 64 → 64
  - k=33: 64 → 48
- **33 PReLU** (after every conv k=0…32, weights `body.2k+1.weight` [64])
- **PixelShuffle(4)**: 48 channels = 3 colors × 16 sub-pixels; channel `c*16 + i*4 + j` → pixel `(4y+i, 4x+j)` of color `c`
- **Residual**: nearest ×4 upsampled input added to the PixelShuffle output (scale = 4)
- Output fp16, unclamped

Weights layout: conv weights in MLX layout `[out, 3, 3, in]` (the file's layout), PReLU weights `[64]`, all fp16.

**DNI blend** (general + denoise twin): blended in float32 — `w * general + (1 - w) * wdn`, with `w = clamp((noise + 1) / 2, 0, 1)`. The `wdn` file is not even read when `w >= 0.999`.

**Tiling** (identical to the reference `hone.sr_x4`): 320 px input core tiles, 32 px replicate-padded overlap that is discarded; same-size tiles are batched. Each tile is clamped to 0..1 and rounded to fp16 as torch, then concatenated as float32.

## Stage pipeline

**Pass 1 — estimation** (≤5 frames sampled: `linspace` rounded half-to-even, unique, sorted):

- Luma: `0.2126r + 0.7152g + 0.0722b`
- Noise σ: Donoho MAD on the diagonal Haar band — `median(|HH|) / 0.6745`, where `HH = |(a - b - c + d) / 2|`
- Sharpness: variance of `cv2.Laplacian` (float64)
- Slider mapping:
  - `noise = clamp(σ / 0.0125 − 1, −1, 1)`
  - `sharpen = clamp((−2.5 − log10(v)) · 0.5, 0, 0.6)`
  - `details = clamp(0.5 · sharpen, 0, 0.5)`
- Values are resolved per run: `auto` / `relative` (auto + offsets, clamped −1..1) / `manual`. Estimates = median over the sampled frames.

**Pass 2 — per frame**: decode (AVFoundation, rgb48) → Lanczos4 on the cover geometry + centered crop (`lan`) → `srX4` (tiled) → torch-style antialiased bicubic resize → cover → crop → **details** (`low + (sr − low) · (1 + 0.8 · amount)`, `low` = gaussian σ=1.5) → **sharpen** (delta luma `(y − blur σ=1.2) · (amount · 1.5)`) → **recover** (`enhanced·(1 − amount) + lanczos·amount`, amount = 0.2 default) → **grain** (numpy standard normals, bit-exact stream, `seed·100003 + frame`, blurred to `size`, rescaled to std = amount) → uint16 quantise → ProRes 4444 XQ 12-bit (intermediate file).

**Optional temporal stabilisation** (`StabiliserWindow`, StreamStabiliser): radius 4, fine band, strength 1.0, sigma split at the output height. The finished frames (before grain) go through it; grain is added to its output. OFF by default in the app since v7 (engine default on).

**Output size** (`targetSize`): `1x` / `2x` / `4x` / box `WxH` (`fit4k` = 3840×2160). If the aspect matches (tolerance 0.5%) → exact size. Otherwise fitted inside the box (aspect kept), rounded half-to-even, and if ≤ 4 px off → exact box, else even dimensions.

**Events**: `progress` analyze / enhance / encode, `estimates` (auto + raw + resolved values), `done` (frames, width, height, seconds, peakGB, estimates, values).

## App / UX surface

- Mode: auto / relative / manual (`HoneMode`)
- Scale: standard sizes for the input's aspect + factors ×1/×2/×4 + custom (`HoneScale`)
- Sliders: Noise, Details, Sharpen (−1..1)
- Stabilisation: switch (fine band, ±4 frames; OFF by default)
- Advanced: Grain (0..0.1), Grain size (Fine 0.8 / Medium 1.5 / Coarse 2.5), Recover original (0..1, default 0.2)
- The chain token `stab` appears when stabilisation is on

## Performance / memory

Measured (480p → 4K, 24 frames): ~100 MB per 4K float temporary; 0.22 s/frame with 8 GB Metal cache (6.2 GB footprint), 0.29 s/frame with 1 GB. `QVU_HONE_CACHE_GB` overrides the cache limit. Grain: ~8 M CPU draws per 4K frame, prefetched in the background for the next frame (`NumpyRNG`).

## Architecture diagram

```mermaid
flowchart TD
    subgraph net["Network — SRVGGNetCompact (Real-ESRGAN realesr-general-x4v3)"]
        direction TB
        IN["Input RGB 3ch · H×W · fp16"] --> C0["Conv 3×3 : 3→64 + PReLU"]
        C0 --> C1["… ×32 convs 64→64 + PReLU"]
        C1 --> C2["Conv 3×3 : 64→48"]
        C2 --> PS["PixelShuffle ×4"]
        PS --> RES["+ input nearest ×4"]
        RES --> OUT["Output 3ch · 4H×4W · fp16"]
    end

    subgraph stage["Stage Hone — HoneStage.run"]
        direction TB
        A["Pass 1 : sampling ≤5 frames"] --> B["Estimators : σ MAD/0.6745 + var Laplacian"]
        B --> C["auto / relative / manual → values"]
        C --> D["Decode AVFoundation (rgb48)"]
        D --> E["Lanczos4 → cover + centered crop"]
        E --> F["HoneNet.srX4 — 320 px tiles + 32 px overlap"]
        F --> G["torch-style antialiased bicubic → cover → crop"]
        G --> H["Details → Sharpen → Recover (0.2)"]
        H --> I{"stabilise ?"}
        I -- yes --> J["StreamStabiliser — radius 4, fine band"]
        I -- no --> K
        J --> K["Grain — numpy RNG bit-exact, std = amount"]
        K --> L["uint16 quantise"]
        L --> M["ProRes 4444 XQ 12-bit"]
    end

    DNI["DNI blend : w·general + (1−w)·wdn (float32)<br/>w = clamp((noise+1)/2, 0, 1)"] -.-> F
    NET["Weights : mlx-community @ e9a382f<br/>model.safetensors + model_wdn.safetensors — fp16, ~5 MB"] -.-> net
```

## Notes

- The app-side mode (auto/relative/manual) is a **finishing-control** surface, not an architecture decision; the network itself is fixed at 34 convs / 33 PReLU / PixelShuffle(4).
- To go beyond x4 (different `num_feat` or depth), a new weight family would be needed.
