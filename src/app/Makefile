# Assembles dist/QVU.app. Called by the root Makefile (`make app`).
ROOT      := $(abspath ../..)
DIST      := $(ROOT)/dist
APP       ?= $(DIST)/QVU.app

.PHONY: engine ffmpeg app

# qvu-engine: the native stage engine (SeedVR2, Hone, stabilise, final) in its own process. MLX needs MLX_CONV_WINOGRAD=0;
# the engine also sets it itself.
ENGINEDIR := $(ROOT)/src/engine
engine:
	cd $(ENGINEDIR) && swift build -c release --product qvu-engine

# ffmpeg + ffprobe: LGPL-only static FFmpeg built from the pinned source tarball (idempotent: skips when built).
# swift test / swift run find it in build/ffmpeg/bin of this checkout (QVU_FFMPEG / QVU_FFPROBE override).
FFMPEGDIR := $(ROOT)/build/ffmpeg
ffmpeg:
	$(ROOT)/tools/ffmpeg/build.sh

# dist/QVU.app (or APP=dist/QVU-next.app while a job is rendering): release binary + CLI + engine + FFmpeg, ad-hoc signed.
# The app and the engine run only the bundled Contents/MacOS/ffmpeg and ffprobe.
# The engine finds its Metal library as mlx.metallib next to the executable. Resources: the SeedVR2 text embeddings and the
# third-party notice. No model weights are bundled: the app installs them (download + on-device conversion) on first use.
app: engine ffmpeg
	swift build -c release
	rm -rf $(APP)
	mkdir -p $(APP)/Contents/MacOS $(APP)/Contents/Resources
	BIN=$$(swift build -c release --show-bin-path); \
	  cp $$BIN/QVU $(APP)/Contents/MacOS/QVU; cp $$BIN/QVUCLI $(APP)/Contents/MacOS/qvu-cli
	ENGBIN=$$(cd $(ENGINEDIR) && swift build -c release --show-bin-path); \
	  cp $$ENGBIN/qvu-engine $(APP)/Contents/MacOS/qvu-engine; \
	  cp $$ENGBIN/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib $(APP)/Contents/MacOS/mlx.metallib
	cp $(FFMPEGDIR)/bin/ffmpeg $(FFMPEGDIR)/bin/ffprobe $(APP)/Contents/MacOS/
	cp Info.plist $(APP)/Contents/Info.plist
	cp Sources/QVUCore/Resources/text_pos.safetensors Sources/QVUCore/Resources/text_neg.safetensors \
	   Sources/QVUCore/Resources/THIRD-PARTY-NOTICES.md $(APP)/Contents/Resources/
	cp $(ROOT)/assets/icons/icon.icns $(APP)/Contents/Resources/AppIcon.icns
	codesign --force --deep -s - $(APP)
	@echo "built $(APP)"
