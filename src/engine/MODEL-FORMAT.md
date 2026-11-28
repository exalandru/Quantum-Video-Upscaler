# QVU model format and installer

QVU installs its models on the Mac it runs on. It downloads the official weights from Hugging Face at pinned revisions,
converts what needs converting with `qvu-engine convert`, verifies every installed file against a SHA-256 manifest and then
deletes the downloaded originals. Nothing is published or uploaded by QVU.

## Sources (pinned)

| Model | Repository @ revision | Files | Licence |
|---|---|---|---|
| SeedVR2 3B / 7B / 7B sharp | `numz/SeedVR2_comfyUI` @ `09ced71023636e9bc8cdf9cdecfb2625d1e691e8` | `seedvr2_ema_{3b,7b,7b_sharp}_fp16.safetensors`, `ema_vae_fp16.safetensors` | Apache-2.0 (ByteDance Seed; fp16 repack by numz) |
| Hone 1.0 (Real-ESRGAN general x4v3) | `mlx-community/Real-ESRGAN-general-x4v3` @ `e9a382fa779f227abf65ad49d4e5b90c1202d683` | `model.safetensors`, `model_wdn.safetensors` | BSD-3-Clause (Xintao Wang) |

The LFS SHA-256 and size of every file are part of the app (`QVUCore/ModelCatalogue.swift`); a download that does not match
is deleted. The SeedVR2 text embeddings (`text_pos.safetensors`, `text_neg.safetensors`, 1.2 MB, Apache-2.0) are bundled with
the app (`QVUCore/Resources`), as is `THIRD-PARTY-NOTICES.md`.

## Layout

`<models>` is `~/Library/Application Support/com.exalandru.qvu/models` (`$QVU_HOME/models`).

```text
<models>/
├── seedvr2-3b/q8/          dit.safetensors + qvu-model.json      (one folder per model and precision)
├── seedvr2-3b/q6/          …
├── seedvr2-7b/{q8,q6}/     …
├── seedvr2-7b-sharp/{q8,q6}/
├── seedvr2-vae/            vae.safetensors + qvu-model.json      (shared by all SeedVR2 models; fp16, unchanged)
├── hone/                   model.safetensors, model_wdn.safetensors + qvu-model.json   (MLX fp16, unchanged)
└── .downloads/<install>/   <file>.part while downloading, <file> when complete; deleted after a verified install
```

The VAE is one copy for all models (500 MB): it is downloaded with the first SeedVR2 install and removed when the last SeedVR2
model is removed.

## Converted DiT (`dit.safetensors`)

- Every block Linear weight (`blocks.*.attn.proj_qkv.*`, `blocks.*.attn.proj_out.*`, `blocks.*.mlp.*` `.weight`) is MLX affine
  quantised, `bits` 8 (q8) or 6 (q6), group size 64: `<name>.weight` U32 packed `[out, in·bits/32]`, `<name>.scales` and
  `<name>.biases` BF16 `[out, in/64]`. Every other tensor is BF16 (the DiT runs in bf16; fp16 overflows in this network).
- Keys: the checkpoint's own (numz / PyTorch naming). A checkpoint whose key set differs from the model's table (1128 keys for
  7B, 635 for 3B; `ditExpectedKeys`) is refused.
- Deterministic: tensors sorted by name, sorted JSON header, 8-byte aligned; header metadata `format`, `dtype`,
  `quantization`, `bits`, `group_size`, `source`. Two conversions are byte-identical; q8 is byte-identical to the former
  offline converter's `dit_int8.safetensors` (checked for 3B and 7B).
- The loader reads the bits from the packed shape (`in·32 / packed columns`), so q8 and q6 load through the same path
  (`quantizedMM`).
- Written to `<out>.partial/` and renamed to `<out>` when complete; streaming, about one tensor of RAM (measured: 0.6-0.7 GB
  footprint, 4-11 s for 3B-7B with a warm page cache).

Sizes: 3B q8 3.66 GB, q6 2.83 GB; 7B / 7B sharp q8 8.84 GB, q6 6.80 GB.

## `qvu-model.json`

```json
{
  "bits": 6,
  "converter": "qvu-engine convert",
  "files": [{ "bytes": 2828049400, "path": "dit.safetensors", "sha256": "…" }],
  "formatVersion": 1,
  "groupSize": 64,
  "kind": "seedvr2-dit",
  "licence": "Apache-2.0",
  "model": "3b",
  "quantization": "affine",
  "quantizedTensors": 210,
  "source": { "file": "seedvr2_ema_3b_fp16.safetensors", "repo": "numz/SeedVR2_comfyUI", "revision": "09ced71…", "sha256": "2fd0e03a…" },
  "tensors": 1055,
  "totalBytes": 2828049400
}
```

`kind` is `seedvr2-dit`, `seedvr2-vae` or `hone` (the last two are written by the installer: same `files` list, `source`
without `file`). The app verifies the files a run needs against this list before every SeedVR2 step (SHA-256 cached by path,
size and mtime in `weights-verified.json`); the engine checks the sizes again when it loads.

## Install flow (`ModelInstaller`, the design of Quantum Image Studio's installer)

1. Disk check on the models volume: still to download + installed size must be free (the originals are deleted only after
   the converted files are verified).
2. Download the missing files to `<models>/.downloads/<install>/` (HTTP `Range` resume of a `.part`; SHA-256 against the
   pinned value).
3. SeedVR2: move the VAE into `seedvr2-vae/` (first install only) and run
   `qvu-engine convert --model <3b|7b|7b_sharp> --bits <8|6> --dit <download> --out <models>/seedvr2-<model>/<q> --source-…`
   (JSON-line `progress` / `done` / `error` events). Hone: move both files into `hone/`.
4. Verify every file of the new folders against their `qvu-model.json` (SHA-256), and the DiT manifest's model and bits.
5. Delete `<models>/.downloads/<install>/`.

Cancel stops the download (the `.part` stays, the next install resumes) or the conversion (its partial output is removed).
One install runs at a time. Hone installs by itself the first time a Hone step runs (render queue or Preview frame).

## Precision recommendation

Precision changes the size of the DiT weights, so it changes the DiT phase of a job; the VAE phases, and with them the peak of
larger jobs, are the same for q8 and q6. The install sheet recommends the highest precision whose measured DiT-phase peak
(reference job: SeedVR2 ×2 of a 480p shot, 21 frames) plus 8 GB headroom fits in the Mac's RAM, and shows the whole-job peak
of the reference job from the memory model.

| Model | q8 DiT phase | q6 DiT phase | whole reference job (both) |
|---|---|---|---|
| 3B | 11.3 GB | 9.7 GB | 22.1 GB |
| 7B / 7B sharp | 16.4 GB | 13.8 GB | 22.1 GB |
