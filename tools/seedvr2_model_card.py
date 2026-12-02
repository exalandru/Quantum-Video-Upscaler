#!/usr/bin/env python3
"""Writes README.md (model card) and LICENSE of a QVU SeedVR2 weight repository from its qvu-model.json manifests.

usage: seedvr2_model_card.py <repo folder> <bits> <apache-2.0 licence text file>
Run by tools/publish-seedvr2-weights.sh after the conversion.
"""
import json
import os
import shutil
import sys

LABELS = {"seedvr2-3b": "SeedVR2 3B", "seedvr2-7b": "SeedVR2 7B", "seedvr2-7b-sharp": "SeedVR2 7B sharp"}


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    root, bits, licence = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    rows, sources = [], []
    for folder in ["seedvr2-3b", "seedvr2-7b", "seedvr2-7b-sharp", "seedvr2-vae"]:
        with open(os.path.join(root, folder, "qvu-model.json")) as f:
            m = json.load(f)
        w = m["files"][0]
        s = m["source"]
        label = LABELS.get(folder, "SeedVR2 VAE (fp16, shared by all models)")
        rows.append(f"| {label} | `{folder}/{w['path']}` | {w['bytes'] / 1e9:.2f} GB | `{w['sha256']}` |")
        sources.append(f"| `{folder}` | [{s['repo']}](https://huggingface.co/{s['repo']}/tree/{s['revision']}) "
                       f"`{s['revision'][:10]}` | `{s['file']}` | `{s['sha256']}` |")
    other = "6bit" if bits == 8 else "8bit"
    card = f"""---
license: apache-2.0
library_name: mlx
pipeline_tag: video-to-video
base_model:
- ByteDance-Seed/SeedVR2-3B
- ByteDance-Seed/SeedVR2-7B
tags:
- mlx
- video-super-resolution
- seedvr2
- apple-silicon
---

# SeedVR2 — MLX {bits}-bit

[SeedVR2](https://github.com/ByteDance-Seed/SeedVR) (ByteDance Seed, Apache-2.0) one-step video restoration / upscaling,
converted for [MLX](https://github.com/ml-explore/mlx) on Apple silicon. These are the weights
[Quantum Video Upscaler](https://github.com/exalandru/Quantum-Video-Upscaler) installs; the {"6" if bits == 8 else "8"}-bit set is
[exalandru/seedvr2-{other}-mlx](https://huggingface.co/exalandru/seedvr2-{other}-mlx).

## Files

| Model | File | Size | SHA-256 |
|---|---|---|---|
{chr(10).join(rows)}

Each folder also holds `qvu-model.json`: kind, model, bits, group size, the source checkpoint (repository, revision, file,
SHA-256) and the size and SHA-256 of the weights.

## Conversion

Made from the official PyTorch checkpoints (fp32), not from a third-party repack:

| Folder | Source repository (revision) | File | Source SHA-256 |
|---|---|---|---|
{chr(10).join(sources)}

- DiT: every transformer-block Linear weight (`attn.proj_qkv`, `attn.proj_out`, `mlp.*`) is MLX affine-quantised to
  **{bits} bits, group size 64** (packed `uint32` weight + `bfloat16` scales and biases). Every other tensor (embeddings,
  norms, adaptive modulation, biases, input/output projections) is `bfloat16`, cast once from the fp32 original. The DiT
  must run in bfloat16: fp16 overflows in this network.
- VAE: `float16`, cast once from the fp32 original.
- Tensor names are the official ones; files are deterministic safetensors (names sorted, 8-byte aligned).
- No training, fine-tuning or merging.

Reproduce with `tools/publish-seedvr2-weights.sh` (official `.pth` -> safetensors -> `qvu-engine convert`).

The text embeddings SeedVR2 conditions on (`pos_emb.pt`, `neg_emb.pt` in ByteDance-Seed/SeedVR2-3B) are not included.

## Licence

Apache License 2.0 (see `LICENSE`), the licence of the original weights. SeedVR2 is Copyright (c) 2025 ByteDance Ltd.
and/or its affiliates. Modified files (Apache-2.0 section 4(b)): every file here is a converted form of the checkpoint
named in its `qvu-model.json`, as described above.

## Citation

```bibtex
@article{{wang2025seedvr2,
  title={{SeedVR2: One-Step Video Restoration via Diffusion Adversarial Post-Training}},
  author={{Wang, Jianyi and Lin, Shanchuan and Lin, Zhijie and Ren, Yuxi and Wei, Meng and Yue, Zongsheng and Zhou, Shangchen and Chen, Hao and Zhao, Yang and Yang, Ceyuan and Xiao, Xuefeng and Loy, Chen Change and Jiang, Lu}},
  journal={{arXiv preprint arXiv:2506.05301}},
  year={{2025}}
}}
```
"""
    with open(os.path.join(root, "README.md"), "w") as f:
        f.write(card)
    shutil.copyfile(licence, os.path.join(root, "LICENSE"))
    print(f"{root}: README.md, LICENSE")


if __name__ == "__main__":
    main()
