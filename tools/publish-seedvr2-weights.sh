#!/usr/bin/env bash
# Builds the two Hugging Face repositories QVU installs SeedVR2 from (exalandru/seedvr2-8bit-mlx, exalandru/seedvr2-6bit-mlx)
# from the official ByteDance checkpoints (ByteDance-Seed/SeedVR2-3B, ByteDance-Seed/SeedVR2-7B at pinned revisions).
#
#   tools/publish-seedvr2-weights.sh <work dir>
#
# Per model: download the official .pth (resumable, SHA-256 checked) -> bf16 safetensors (tools/pth_to_safetensors.py, needs
# torch + safetensors) -> `qvu-engine convert` to q8 and q6 -> delete the .pth and the bf16 file. The VAE is re-saved as fp16.
# Output: <work>/seedvr2-8bit-mlx/ and <work>/seedvr2-6bit-mlx/, each with seedvr2-3b/, seedvr2-7b/, seedvr2-7b-sharp/
# (dit.safetensors + qvu-model.json), seedvr2-vae/ (vae.safetensors + qvu-model.json), README.md (tools/seedvr2_model_card.py)
# and LICENSE. Upload each folder with `hf upload <repo> <folder> .`, then pin the new revisions and SHA-256 in
# src/app/Sources/QVUCore/ModelCatalogue.swift. Peak disk: about 75 GB (one 7B .pth + its bf16 copy + the outputs).
set -euo pipefail

WORK=${1:?usage: publish-seedvr2-weights.sh <work dir>}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ENGINE=${QVU_ENGINE:-$ROOT/src/engine/.build/release/qvu-engine}
PY=${PYTHON:-python3}
export MLX_CONV_WINOGRAD=0

REPO_3B=ByteDance-Seed/SeedVR2-3B;  REV_3B=37255ff8cccfb01071b87f635a5948ca8d53117c
REPO_7B=ByteDance-Seed/SeedVR2-7B;  REV_7B=eb0c4281d41ba3767d4f14370f0e37e9e9180c16
VAE_SHA=c7df8a67e68b7f9aca3d5d2153d2ce8ab4373687741a0f9ce87cb356ace51cac

mkdir -p "$WORK/official" "$WORK/tmp"
OUT8=$WORK/seedvr2-8bit-mlx; OUT6=$WORK/seedvr2-6bit-mlx

fetch() {   # repo revision file sha256
  local dst=$WORK/official/$3
  if [ -f "$dst" ] && [ "$(shasum -a 256 "$dst" | cut -d' ' -f1)" = "$4" ]; then return; fi
  echo "== download $1@$2 $3"
  curl -fSL --retry 10 --retry-delay 5 -C - -o "$dst" "https://huggingface.co/$1/resolve/$2/$3"
  local got; got=$(shasum -a 256 "$dst" | cut -d' ' -f1)
  [ "$got" = "$4" ] || { echo "SHA-256 mismatch for $3: $got (expected $4)"; exit 1; }
}

convert() {   # model folder repo revision file sha256
  local model=$1 folder=$2 repo=$3 rev=$4 file=$5 sha=$6
  if [ -f "$OUT8/$folder/qvu-model.json" ] && [ -f "$OUT6/$folder/qvu-model.json" ]; then echo "== $folder done"; return; fi
  fetch "$repo" "$rev" "$file" "$sha"
  local bf16=$WORK/tmp/${file%.pth}_bf16.safetensors
  [ -f "$bf16" ] || { "$PY" "$ROOT/tools/pth_to_safetensors.py" "$WORK/official/$file" "$bf16.partial" bf16; mv "$bf16.partial" "$bf16"; }
  for bits in 8 6; do
    local out; [ $bits = 8 ] && out=$OUT8 || out=$OUT6
    [ -f "$out/$folder/qvu-model.json" ] && continue
    echo "== convert $folder q$bits"
    "$ENGINE" convert --model "$model" --bits $bits --dit "$bf16" --out "$out/$folder" \
      --source-repo "$repo" --source-revision "$rev" --source-file "$file" --source-sha256 "$sha" | grep -v '"progress"'
  done
  rm -f "$bf16" "$WORK/official/$file"
}

vae() {
  if [ -f "$OUT8/seedvr2-vae/qvu-model.json" ] && [ -f "$OUT6/seedvr2-vae/qvu-model.json" ]; then echo "== vae done"; return; fi
  fetch "$REPO_3B" "$REV_3B" ema_vae.pth "$VAE_SHA"
  mkdir -p "$OUT8/seedvr2-vae"
  "$PY" "$ROOT/tools/pth_to_safetensors.py" "$WORK/official/ema_vae.pth" "$OUT8/seedvr2-vae/vae.safetensors" fp16
  "$PY" - "$OUT8/seedvr2-vae" "$REPO_3B" "$REV_3B" "$VAE_SHA" <<'EOF'
import hashlib, json, os, sys
folder, repo, rev, sha = sys.argv[1:]
p = os.path.join(folder, "vae.safetensors"); h = hashlib.sha256()
with open(p, "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
n = os.path.getsize(p)
m = {"formatVersion": 1, "kind": "seedvr2-vae", "dtype": "float16", "licence": "Apache-2.0",
     "source": {"repo": repo, "revision": rev, "file": "ema_vae.pth", "sha256": sha},
     "files": [{"path": "vae.safetensors", "bytes": n, "sha256": h.hexdigest()}], "totalBytes": n}
with open(os.path.join(folder, "qvu-model.json"), "w") as f: json.dump(m, f, indent=2, sort_keys=True); f.write("\n")
EOF
  rm -rf "$OUT6/seedvr2-vae"; mkdir -p "$OUT6"; cp -R "$OUT8/seedvr2-vae" "$OUT6/seedvr2-vae"
  rm -f "$WORK/official/ema_vae.pth"
}

[ -x "$ENGINE" ] || { echo "qvu-engine not found at $ENGINE (make -C src/app engine)"; exit 1; }
vae
convert 3b       seedvr2-3b       "$REPO_3B" "$REV_3B" seedvr2_ema_3b.pth       6bcc5ac59447e97b100477480aebb01be2ec724c8340bb83faae21f64848604b
convert 7b       seedvr2-7b       "$REPO_7B" "$REV_7B" seedvr2_ema_7b.pth       e1b2ae25505607e61f2a7dc7967ba778aaf3e3626d9969ce6e24c52d9ddebfcd
convert 7b_sharp seedvr2-7b-sharp "$REPO_7B" "$REV_7B" seedvr2_ema_7b_sharp.pth ced5706c976d5879efcab9e108349d67abcbd8a9b36a1f48bf0f19c24164a264
for b in 8 6; do "$PY" "$ROOT/tools/seedvr2_model_card.py" "$WORK/seedvr2-${b}bit-mlx" $b "$ROOT/LICENSE"; done
rm -rf "$WORK/tmp"; rmdir "$WORK/official" 2>/dev/null || true
echo "== all done"
find "$OUT8" "$OUT6" -type f -exec ls -l {} \;
