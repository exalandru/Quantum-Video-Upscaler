# Quantum Video Upscaler (QVU) -- root entry point. The app's own build steps are in src/app/Makefile.
ROOT      := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
DIST      := $(ROOT)/dist
ENGINEDIR := $(ROOT)/src/engine
APPDIR    := $(ROOT)/src/app
APPNAME   := Quantum Video Upscaler.app
APP       := $(DIST)/$(APPNAME)

.PHONY: help build app test test-engine test-app install dmg run clean

help:
	@printf '%s\n' \
		'make app            Build dist/Quantum Video Upscaler.app (engine + app, ad-hoc signed)' \
		'make test           Run the engine and app test suites (several minutes)' \
		'make install        Copy the app to /Applications (refuses while QVU is running)' \
		'make dmg            Package the app into dist/Quantum-Video-Upscaler-<version>.dmg' \
		'make run            Build and open the app' \
		'make clean          Remove dist/, build/ and the SwiftPM build directories'

build: app

app:
	$(MAKE) -C "$(APPDIR)" app APP="$(APP)"

test: test-engine test-app

# The goldens were captured with MLX's Winograd convolution off; with it on, the conv-heavy parity tests drift.
test-engine:
	cd "$(ENGINEDIR)" && MLX_CONV_WINOGRAD=0 swift test

test-app:
	cd "$(APPDIR)" && swift test

install: app
	@if pgrep -x QVU >/dev/null; then echo "QVU is running: quit it first."; exit 1; fi
	rm -rf "/Applications/$(APPNAME)" /Applications/QVU.app
	cp -R "$(APP)" "/Applications/$(APPNAME)"
	@echo "installed /Applications/$(APPNAME)"

dmg: app
	"$(ROOT)/tools/make-dmg.sh"

run: app
	open "$(APP)"

clean:
	rm -rf "$(DIST)" "$(ROOT)/build" "$(ENGINEDIR)/.build" "$(APPDIR)/.build"
