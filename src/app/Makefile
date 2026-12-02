# Assembles dist/Quantum Video Upscaler.app. Called by the root Makefile (`make app`).
ROOT      := $(abspath ../..)
DIST      := $(ROOT)/dist
APP       ?= $(DIST)/Quantum Video Upscaler.app

.PHONY: engine app

# qvu-engine: the native stage engine (SeedVR2, Hone, stabilise, final) in its own process. MLX needs MLX_CONV_WINOGRAD=0;
# the engine also sets it itself.
ENGINEDIR := $(ROOT)/src/engine
engine:
	cd $(ENGINEDIR) && swift build -c release --product qvu-engine

# The app bundle (or APP=dist/QVU-next.app while a job is rendering): release binary + CLI + engine, ad-hoc signed.
# All media I/O is AVFoundation / VideoToolbox / CoreVideo / ImageIO: no media tool is bundled.
# The engine finds its Metal library as mlx.metallib next to the executable. Resources: the SeedVR2 text embeddings and the
# third-party notice. No model weights are bundled: the app installs them (download + on-device conversion) on first use.
app: engine
	swift build -c release
	rm -rf "$(APP)"
	mkdir -p "$(APP)/Contents/MacOS" "$(APP)/Contents/Resources"
	BIN=$$(swift build -c release --show-bin-path); \
	  cp $$BIN/QVU "$(APP)/Contents/MacOS/QVU"; cp $$BIN/QVUCLI "$(APP)/Contents/MacOS/qvu-cli"
	ENGBIN=$$(cd $(ENGINEDIR) && swift build -c release --show-bin-path); \
	  cp $$ENGBIN/qvu-engine "$(APP)/Contents/MacOS/qvu-engine"; \
	  cp $$ENGBIN/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib "$(APP)/Contents/MacOS/mlx.metallib"
	cp Info.plist "$(APP)/Contents/Info.plist"
	cp Sources/QVUCore/Resources/text_pos.safetensors Sources/QVUCore/Resources/text_neg.safetensors \
	   Sources/QVUCore/Resources/THIRD-PARTY-NOTICES.md "$(APP)/Contents/Resources/"
	cp $(ROOT)/assets/icons/icon.icns "$(APP)/Contents/Resources/AppIcon.icns"
	codesign --force --deep -s - "$(APP)"
	@echo "built $(APP)"
