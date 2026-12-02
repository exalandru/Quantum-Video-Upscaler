#!/bin/bash
#
# Package dist/Quantum Video Upscaler.app into dist/Quantum-Video-Upscaler-<version>.dmg (drag-to-install layout).
#
# Three stages, because Finder's window settings (icon positions, window frame) live in a .DS_Store that only Finder writes,
# only on a mounted writable volume: create UDRW -> mount under /Volumes -> let Finder arrange it -> detach -> convert to UDZO.
# The version comes from the built bundle's Info.plist, so a stale app bundle cannot ship under a new number.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST="$ROOT/dist"
APPNAME="Quantum Video Upscaler.app"
APP="$DIST/$APPNAME"
ICON="$ROOT/assets/icons/icon.icns"

[ -d "$APP" ] || { echo "$APP is missing. Run 'make app' first."; exit 1; }
VERSION="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$APP/Contents/Info.plist")"

DMG="$DIST/Quantum-Video-Upscaler-$VERSION.dmg"
VOLUME="Quantum Video Upscaler $VERSION"
STAGE="$(mktemp -d)"
RWDIR="$(mktemp -d)"
RW="$RWDIR/rw.dmg"
MOUNTPOINT=""
cleanup() {
  if [ -n "$MOUNTPOINT" ] && [ -d "$MOUNTPOINT" ]; then hdiutil detach "$MOUNTPOINT" -force -quiet 2>/dev/null || true; fi
  rm -rf "$STAGE" "$RWDIR"
}
trap cleanup EXIT

echo "==> packaging $APPNAME $VERSION"
cp -R "$APP" "$STAGE/$APPNAME"
ln -s /Applications "$STAGE/Applications"
rm -f "$DMG"
hdiutil create -volname "$VOLUME" -srcfolder "$STAGE" -format UDRW -fs HFS+ -quiet "$RW"

# A leftover volume of the same name would make macOS rename the new mount and Finder would dress the stale one.
if [ -d "/Volumes/$VOLUME" ]; then
  hdiutil detach "/Volumes/$VOLUME" -force -quiet 2>/dev/null || { echo "/Volumes/$VOLUME is mounted; unmount it and retry."; exit 1; }
fi
# Mounted under /Volumes on purpose: Finder only resolves `disk "<name>"` there.
hdiutil attach "$RW" -nobrowse -noautoopen -quiet
MOUNTPOINT="/Volumes/$VOLUME"
[ -d "$MOUNTPOINT" ] || { echo "the image did not mount at $MOUNTPOINT"; exit 1; }

# The app on the left, Applications on the right, so the install drag runs left to right. A host without Apple Events
# permission still gets an installable (undressed) image.
osascript <<APPLESCRIPT >/dev/null 2>&1 || echo "warning: Finder would not arrange the window; the image is plain but valid"
tell application "Finder"
  tell disk "$VOLUME"
    open
    set current view of container window to icon view
    set toolbar visible of container window to false
    set statusbar visible of container window to false
    set sidebar width of container window to 0
    set the bounds of container window to {200, 140, 760, 468}
    set options to the icon view options of container window
    set arrangement of options to not arranged
    set icon size of options to 112
    set text size of options to 13
    set position of item "$APPNAME" of container window to {150, 150}
    set position of item "Applications" of container window to {410, 150}
    close
    open
    update without registering applications
    delay 2
    close
  end tell
end tell
APPLESCRIPT

# The volume icon goes in AFTER Finder's pass: Finder drops it while it rewrites the volume metadata.
cp "$ICON" "$MOUNTPOINT/.VolumeIcon.icns"
SetFile -a C "$MOUNTPOINT" 2>/dev/null || echo "warning: could not set the volume's custom-icon flag"

sync
hdiutil detach "$MOUNTPOINT" -quiet
MOUNTPOINT=""
hdiutil convert "$RW" -format UDZO -imagekey zlib-level=9 -quiet -o "$DMG"
codesign --force --sign - "$DMG" >/dev/null 2>&1 || echo "warning: ad-hoc signing the image failed; it still mounts"
hdiutil verify -quiet "$DMG"

echo "==> $DMG ($(du -h "$DMG" | cut -f1))"
