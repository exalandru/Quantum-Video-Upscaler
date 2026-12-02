#!/usr/bin/env python3
"""Re-save an official SeedVR2 PyTorch checkpoint (.pth, fp32 state dict) as safetensors in one dtype.

Used by tools/publish-seedvr2-weights.sh only (publishing step, never by the app). The checkpoint is memory-mapped and
loaded with weights_only=True (no pickle code runs). Every tensor is cast once from the official fp32 values:
  bf16  the DiT, fed to `qvu-engine convert` (which casts to bf16 before quantising: the result is the same as from fp32)
  fp16  the VAE (the engine runs it in fp16)

usage: pth_to_safetensors.py <in.pth> <out.safetensors> bf16|fp16
"""
import sys

import torch
from safetensors.torch import save_file


def main() -> None:
    if len(sys.argv) != 4 or sys.argv[3] not in ("bf16", "fp16"):
        sys.exit(__doc__)
    src, dst, kind = sys.argv[1:]
    dtype = torch.bfloat16 if kind == "bf16" else torch.float16
    sd = torch.load(src, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(sd, dict) or not all(isinstance(v, torch.Tensor) for v in sd.values()):
        sys.exit(f"{src}: not a flat state dict of tensors")
    dtypes = sorted({str(v.dtype) for v in sd.values()})
    out = {k: v.to(dtype).contiguous() for k, v in sd.items()}
    save_file(out, dst, metadata={"source": src.rsplit("/", 1)[-1], "dtype": kind})
    print(f"{src}: {len(out)} tensors ({', '.join(dtypes)}) -> {dst} ({kind})")


if __name__ == "__main__":
    main()
