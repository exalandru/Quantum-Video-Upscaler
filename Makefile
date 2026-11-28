# Quantum Video Upscale (QVU) -- root entry point. The app's own build steps are in src/app/Makefile.
ROOT      := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
DIST      := $(ROOT)/dist
ENGINEDIR := $(ROOT)/src/engine
APPDIR    := $(ROOT)/src/app
APP       := $(DIST)/QVU.app

.PHONY: help build app ffmpeg test test-engine test-app install dmg run clean

help:
	@printf '%s\n' \
		'make app            Build dist/QVU.app (engine, bundled FFmpeg, ad-hoc signed)' \
		'make test           Run the engine and app test suites (several minutes)' \
		'make install        Copy dist/QVU.app to /Applications (refuses while QVU is running)' \
		'make dmg            Package dist/QVU.app into dist/Quantum-Video-Upscale-<version>.dmg' \
		'make run            Build and open the app' \
		'make ffmpeg         Build the LGPL FFmpeg from its pinned source (done by make app)' \
		'make clean          Remove dist/, build/ and the SwiftPM build directories'

build: app

app:
	$(MAKE) -C "$(APPDIR)" app

ffmpeg:
	"$(ROOT)/tools/ffmpeg/build.sh"

test: test-engine test-app

# The goldens were captured with MLX's Winograd convolution off; with it on, the conv-heavy parity tests drift.
test-engine: ffmpeg
	cd "$(ENGINEDIR)" && MLX_CONV_WINOGRAD=0 swift test

test-app: ffmpeg
	cd "$(APPDIR)" && swift test

install: app
	@if pgrep -x QVU >/dev/null; then echo "QVU is running: quit it first."; exit 1; fi
	rm -rf /Applications/QVU.app
	cp -R "$(APP)" /Applications/QVU.app
	@echo "installed /Applications/QVU.app"

dmg: app
	"$(ROOT)/tools/make-dmg.sh"

run: app
	open "$(APP)"

clean:
	rm -rf "$(DIST)" "$(ROOT)/build" "$(ENGINEDIR)/.build" "$(APPDIR)/.build"
