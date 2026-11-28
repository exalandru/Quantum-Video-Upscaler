#!/bin/bash
# Reproducible LGPL-only, static, arm64 build of FFmpeg (ffmpeg + ffprobe) for QVU.app.
#
#   tools/ffmpeg/build.sh            build into <repo>/build/ffmpeg (skips when the pinned build is already there)
#   tools/ffmpeg/build.sh --force    rebuild
#   QVU_FFMPEG_BUILD_DIR=<dir>       build somewhere else
#
# Output: <dir>/bin/ffmpeg, <dir>/bin/ffprobe, <dir>/BUILDINFO.txt (version, source URL, SHA-256, exact configure line).
# The source is the pinned release tarball from ffmpeg.org, verified against the SHA-256 below (and against the release
# signature when gpg is installed). No patches are applied: the binaries are unmodified FFmpeg.
#
# Licence: LGPL v2.1 or later only. No --enable-gpl, no --enable-nonfree, no --enable-version3, no external libraries
# (--disable-autodetect; only macOS itself is linked: libSystem, libz and the CoreFoundation/CoreMedia/CoreVideo frameworks
# that configure always links on Darwin). The enabled components are exactly what
# QVU's command lines need (see BUILD-NOTES / THIRD-PARTY-NOTICES) plus the decoders/demuxers a user's source commonly needs.
set -euo pipefail

FFMPEG_VERSION="9.0.2"
FFMPEG_URL="https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VERSION}.tar.xz"
FFMPEG_SHA256="8c3850283eb25fa026482078a04051e0be17347b09ef81a0849bec15a96e002e"
# FFmpeg release signing key (https://ffmpeg.org/download.html#releases, "FFmpeg release signing key").
FFMPEG_GPG_FPR="FCF986EA15E6E293A5644F10B4322F04D67658D8"
FFMPEG_GPG_KEY_URL="https://ffmpeg.org/ffmpeg-devel.asc"
# Must match `platforms: [.macOS(.v14)]` in src/app/Package.swift and src/engine/Package.swift.
MACOS_MIN="14.0"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${QVU_FFMPEG_BUILD_DIR:-$ROOT/build/ffmpeg}"
FORCE=0
[[ "${1:-}" == "--force" ]] && FORCE=1

[[ "$(uname -s)" == "Darwin" ]] || { echo "build.sh: macOS only" >&2; exit 1; }

# --- components -------------------------------------------------------------------------------------------------------
# QVU's own command lines (engine FFmpegIO / ProResEncoder, app Probe; tests generate clips with lavfi testsrc/testsrc2).
DECODERS=(
  # video a source commonly is (all native LGPL software decoders)
  h264 hevc prores dnxhd mpeg1video mpeg2video mpeg4 h263 vp8 vp9 mjpeg png dvvideo cfhd qtrle
  rawvideo v210 v210x r210 r10k
  # audio a source commonly carries (copied through as pcm_s24le by the final step)
  aac aac_latm alac ac3 eac3 dca truehd mp1 mp2 mp3 flac opus vorbis 'pcm_*'
  # frames from the lavfi input device (test sources)
  wrapped_avframe
)
ENCODERS=(prores_ks png mjpeg rawvideo pcm_s16le pcm_s24le)
DEMUXERS=(mov matroska avi mxf mpegts mpegps mpegvideo m4v h264 hevc dv image2 image_png_pipe rawvideo)
MUXERS=(mov mp4 image2 rawvideo null)
PARSERS=(h264 hevc mpegvideo mpeg4video h263 vp8 vp9 mjpeg png dnxhd prores dvd_nav aac aac_latm ac3 dca mlp mpegaudio flac opus vorbis)
FILTERS=(
  # QVU's graphs
  scale format setparams trim setpts select
  # auto-inserted by the ffmpeg CLI / format negotiation / -ss -t on inputs / autorotate
  aresample aformat null anull atrim asetpts apad crop transpose hflip vflip rotate
  # colour conversion kept available (LGPL); zscale needs libzimg and is not used by QVU
  colorspace
  # test sources (swift test generates its clips with -f lavfi)
  testsrc testsrc2 color nullsrc anullsrc sine
)
PROTOCOLS=(file pipe fd)   # "-" is fd: as an input, pipe: as an output
INDEVS=(lavfi)

join() { local IFS=,; echo "$*"; }

CONFIGURE_ARGS=(
  # nothing is installed (the two binaries are copied out of the build tree); a fixed, non-existent prefix keeps local
  # paths out of the binaries and the configure line identical on every machine
  --prefix=/var/empty/qvu-ffmpeg
  --arch=aarch64 --target-os=darwin --cc=clang
  --enable-static --disable-shared --enable-pic
  --disable-autodetect --enable-zlib
  --disable-everything
  --disable-doc --disable-htmlpages --disable-manpages --disable-podpages --disable-txtpages
  --disable-ffplay --enable-ffmpeg --enable-ffprobe
  --disable-network --disable-debug --enable-stripping
  --enable-avcodec --enable-avformat --enable-avfilter --enable-avdevice --enable-swscale --enable-swresample
  --enable-decoder="$(join "${DECODERS[@]}")"
  --enable-encoder="$(join "${ENCODERS[@]}")"
  --enable-demuxer="$(join "${DEMUXERS[@]}")"
  --enable-muxer="$(join "${MUXERS[@]}")"
  --enable-parser="$(join "${PARSERS[@]}")"
  --enable-filter="$(join "${FILTERS[@]}")"
  --enable-protocol="$(join "${PROTOCOLS[@]}")"
  --enable-indev="$(join "${INDEVS[@]}")"
  --extra-cflags="-arch arm64 -mmacosx-version-min=$MACOS_MIN"
  --extra-ldflags="-arch arm64 -mmacosx-version-min=$MACOS_MIN"
)
# shell-quoted (single quotes where needed), so the recorded line can be pasted as is
shq() { if [[ $1 =~ ^[A-Za-z0-9_=./,:+-]+$ ]]; then printf ' %s' "$1"; else printf " '%s'" "$1"; fi; }
CONFIGURE_LINE="./configure$(for a in "${CONFIGURE_ARGS[@]}"; do shq "$a"; done)"

STAMP="$OUT/BUILDINFO.txt"
STAMP_TEXT="FFmpeg $FFMPEG_VERSION (unmodified)
source: $FFMPEG_URL
sha256: $FFMPEG_SHA256
licence: LGPL v2.1 or later
built by: tools/ffmpeg/build.sh (static, arm64, macOS $MACOS_MIN+)
configure: $CONFIGURE_LINE"

if [[ $FORCE == 0 && -x "$OUT/bin/ffmpeg" && -x "$OUT/bin/ffprobe" && -f "$STAMP" ]] && [[ "$(cat "$STAMP")" == "$STAMP_TEXT" ]]; then
  echo "ffmpeg $FFMPEG_VERSION already built: $OUT/bin"
  exit 0
fi

# --- source -----------------------------------------------------------------------------------------------------------
mkdir -p "$OUT/src"
TARBALL="$OUT/src/ffmpeg-$FFMPEG_VERSION.tar.xz"
sha_ok() { [[ -f "$1" ]] && [[ "$(shasum -a 256 "$1" | cut -d' ' -f1)" == "$FFMPEG_SHA256" ]]; }
if ! sha_ok "$TARBALL"; then
  echo "downloading $FFMPEG_URL"
  curl -fL --retry 3 -o "$TARBALL.part" "$FFMPEG_URL"
  mv "$TARBALL.part" "$TARBALL"
fi
sha_ok "$TARBALL" || { echo "build.sh: SHA-256 mismatch for $TARBALL (expected $FFMPEG_SHA256)" >&2; rm -f "$TARBALL"; exit 1; }
echo "sha256 ok: $FFMPEG_SHA256"

if command -v gpg >/dev/null 2>&1; then
  curl -fsSL --retry 3 -o "$TARBALL.asc" "$FFMPEG_URL.asc"
  GNUPGHOME="$(mktemp -d)"; export GNUPGHOME
  curl -fsSL --retry 3 "$FFMPEG_GPG_KEY_URL" | gpg --batch --quiet --import
  gpg --batch --quiet --status-fd 1 --verify "$TARBALL.asc" "$TARBALL" | grep -q "VALIDSIG $FFMPEG_GPG_FPR" \
    || { echo "build.sh: GPG signature check failed (expected key $FFMPEG_GPG_FPR)" >&2; rm -rf "$GNUPGHOME"; exit 1; }
  rm -rf "$GNUPGHOME"; unset GNUPGHOME
  echo "gpg signature ok: $FFMPEG_GPG_FPR"
else
  echo "note: gpg not installed, release signature not checked (the pinned SHA-256 is)"
fi

# --- build ------------------------------------------------------------------------------------------------------------
WORK="$OUT/work"
rm -rf "$WORK" "$STAMP"
mkdir -p "$WORK"
tar -xf "$TARBALL" -C "$WORK"
cd "$WORK/ffmpeg-$FFMPEG_VERSION"
export MACOSX_DEPLOYMENT_TARGET="$MACOS_MIN"
# only the OS toolchain (Xcode clang via /usr/bin shims, make, tar): no Homebrew pkg-config or libraries can leak in
export PATH=/usr/bin:/bin:/usr/sbin:/sbin
unset PKG_CONFIG_PATH CPATH LIBRARY_PATH C_INCLUDE_PATH
./configure "${CONFIGURE_ARGS[@]}" > "$OUT/configure.log" 2>&1 || { tail -40 "$OUT/configure.log" >&2; exit 1; }
grep -qE '^License: LGPL version 2\.1 or later' "$OUT/configure.log" \
  || { echo "build.sh: configure did not select LGPL v2.1+:" >&2; grep -i '^License' "$OUT/configure.log" >&2; exit 1; }
make -j"$(sysctl -n hw.ncpu)" > "$OUT/make.log" 2>&1 || { tail -40 "$OUT/make.log" >&2; exit 1; }
# the stripped programs (ffmpeg_g / ffprobe_g are the unstripped ones), swapped in at once
rm -rf "$OUT/bin.new"; mkdir -p "$OUT/bin.new"
cp ffmpeg ffprobe "$OUT/bin.new/"
rm -rf "$OUT/bin"; mv "$OUT/bin.new" "$OUT/bin"
cp COPYING.LGPLv2.1 "$OUT/COPYING.LGPLv2.1"
cd "$OUT"
rm -rf "$WORK"

# --- checks -----------------------------------------------------------------------------------------------------------
for b in ffmpeg ffprobe; do
  "$OUT/bin/$b" -hide_banner -L | grep -q 'GNU Lesser General Public' || { echo "build.sh: $b is not LGPL" >&2; exit 1; }
  if "$OUT/bin/$b" -hide_banner -buildconf | grep -qE -- '--enable-(gpl|nonfree)'; then echo "build.sh: $b has gpl/nonfree" >&2; exit 1; fi
  if strings "$OUT/bin/$b" | grep -qF "$ROOT"; then echo "build.sh: $b embeds a local path" >&2; exit 1; fi
  if otool -L "$OUT/bin/$b" | tail -n +2 | grep -vE '^\s*/usr/lib/|^\s*/System/Library/'; then echo "build.sh: $b links outside the OS" >&2; exit 1; fi
done
printf '%s\n' "$STAMP_TEXT" > "$STAMP"
echo "built ffmpeg $FFMPEG_VERSION (LGPL): $OUT/bin"
