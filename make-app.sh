#!/bin/zsh
# Builds dist/ComfyUI-S.app and a DMG for drag-and-drop install, only from what is in this folder (Vendor/, Resources/) and
# Xcode.
#   ./make-app.sh                 build, signed with the local certificate "ComfyUI-Swift Local" (else ad-hoc)
#   SIGN_ID="Developer ID Application: …" ./make-app.sh   build and sign with that identity
set -e
cd "$(dirname "$0")"
VERSION=${VERSION:-$(cat VERSION)}
# Default: the local self-signed certificate "ComfyUI-Swift Local" in the login keychain, if it exists. Unlike ad-hoc
# signing it keeps the app's identity across builds, so macOS asks for folder/volume access only once. Else ad-hoc.
if [ -z "$SIGN_ID" ]; then
  LOCAL_ID=$(security find-identity -p codesigning 2>/dev/null | awk '/"ComfyUI-Swift Local"/ {print $2; exit}')
  SIGN_ID=${LOCAL_ID:--}
fi
# Apple's timestamp server and the hardened runtime only for a Developer ID. The hardened runtime loads only libraries of the
# same team, and other certificates have none, so the server would not find its Swift library.
TS=(--timestamp=none)
case "$SIGN_ID" in Developer\ ID*) TS=(--timestamp --options runtime) ;; esac

./build.sh
Tools/unpack-frontend.sh
P=.xcbuild/Build/Products/Release
APP=dist/ComfyUI-S.app
RES=$APP/Contents/Resources
rm -rf $APP && mkdir -p $APP/Contents/MacOS $APP/Contents/Frameworks $RES/workflows
cp $P/ComfyUI-S $P/comfyui-s-server $APP/Contents/MacOS/
# Part of macOS only since version 26: older ones need the copy
SPAN=$(find "$(xcode-select -p)/Toolchains/XcodeDefault.xctoolchain/usr/lib" /Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/lib \
  -path '*macosx/libswiftCompatibilitySpan.dylib' 2>/dev/null | head -1)
[ -n "$SPAN" ] || { echo "libswiftCompatibilitySpan.dylib missing from Xcode"; exit 1; }
cp "$SPAN" $APP/Contents/Frameworks/
strip -S $APP/Contents/MacOS/*
install_name_tool -add_rpath @executable_path/../Frameworks $APP/Contents/MacOS/comfyui-s-server
cp -R $P/mlx-swift_Cmlx.bundle $P/swift-nio_NIOPosix.bundle $P/swift-nio__NIOFileSystem.bundle $RES/
cp -R Resources/sdxl Resources/moss Resources/qwen21 Resources/vae_approx Resources/sdmlx-templates Resources/comfy-core-nodes.json \
  Resources/models.json Resources/AppIcon.icns web $RES/
cp "workflows/SDXL Text to Image.json" "$RES/workflows/SDXL Text to Image.json"
cp -R .xcbuild/frontend $RES/frontend
cp -R Vendor/node-packs Vendor/sdmlx-web $RES/
python3 -I Tools/patch-sdmlx-web.py $RES/sdmlx-web > /dev/null
python3 -I Tools/hide-build-path.py "$PWD" $APP/Contents/MacOS/* $(find $RES/mlx-swift_Cmlx.bundle -name '*.metallib')
# licence texts
cp LICENSE $RES/
# Ship the offline guide under its existing name. The GitHub landing page uses repository links and media.
sed 's@](GUIDE.md#@](README.md#@g' RELEASE_NOTES.md > "$RES/RELEASE_NOTES.md"
sed 's@](Tools/licenses/@](licenses/@g' GUIDE.md > "$RES/README.md"
mkdir -p $RES/media
cp media/guide-*.png $RES/media/
mkdir -p $RES/licenses/swift-packages
cp Tools/licenses/* Package.resolved $RES/licenses/
cp Vendor/comfyui-frontend/LICENSE $RES/licenses/ComfyUI-frontend-LICENSE.txt
cp Sources/SDXLEngine/LICENSE-mlx-swift-examples.txt $RES/licenses/
C=.xcbuild/SourcePackages/checkouts
for d in $C/*(/); do
  for f in $d/(LICENSE|NOTICE|ACKNOWLEDGMENTS)*(N.); do cp $f "$RES/licenses/swift-packages/${d:t}-${f:t}"; done
done
for f in $C/mlx-swift/Source/Cmlx/*/(LICENSE|ACKNOWLEDGMENTS)*(N.); do cp $f "$RES/licenses/swift-packages/mlx-swift-${f:h:t}-${f:t}"; done

cat > $APP/Contents/Info.plist <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleDevelopmentRegion</key><string>en</string>
  <key>CFBundleName</key><string>ComfyUI-S</string>
  <key>CFBundleDisplayName</key><string>ComfyUI-S</string>
  <key>CFBundleIdentifier</key><string>com.elef4nt.comfyui-s</string>
  <key>CFBundleExecutable</key><string>ComfyUI-S</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.graphics-design</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
</dict></plist>
PLIST

# Leave the updater off until a public release feed is configured.
if [[ -n "${UPDATE_REPO:-}" ]]; then
  [[ "$UPDATE_REPO" =~ '^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$' ]] || { echo "Invalid UPDATE_REPO"; exit 1; }
  plutil -insert ComfySwiftUpdateRepo -string "$UPDATE_REPO" "$APP/Contents/Info.plist"
fi

# Sign inner code first, then the app
codesign --force $TS -s "$SIGN_ID" $APP/Contents/Frameworks/*.dylib
codesign --force $TS -s "$SIGN_ID" $APP/Contents/MacOS/comfyui-s-server
codesign --force $TS -s "$SIGN_ID" $APP
codesign --verify --deep --strict $APP && echo "Signature verified ($SIGN_ID)"

# DMG with an Applications link for drag-and-drop install
rm -f dist/ComfyUI-S-$VERSION.dmg
stage=$(mktemp -d "$PWD/dist/dmg.XXXXXXXX")
# Master the release from file data only. Do not copy host-specific extended attributes.
mkdir "$stage/root" "$stage/mount"
mounted=0
cleanup_image() {
  if (( mounted )); then
    hdiutil detach "$stage/mount" >/dev/null || return 1
  fi
  rm -rf "$stage"
}
trap cleanup_image EXIT
cp -RX "$APP" "$stage/root/" && ln -s /Applications "$stage/root/Applications"
hdiutil makehybrid -hfs -hfs-volume-name ComfyUI-S -o "$stage/master.dmg" "$stage/root" >/dev/null
hdiutil attach -nobrowse -readwrite -mountpoint "$stage/mount" "$stage/master.dmg" >/dev/null
mounted=1
# HFS mastering sets Finder icon positions, which strict signature validation rejects.
bundle="$stage/mount/ComfyUI-S.app"
chmod -R u+w "$bundle"
xattr -rds com.apple.FinderInfo "$bundle"
codesign --verify --deep --strict "$bundle"
hdiutil detach "$stage/mount" >/dev/null
mounted=0
hdiutil convert "$stage/master.dmg" -format UDZO -o dist/ComfyUI-S-$VERSION.dmg -quiet
[ "$SIGN_ID" != "-" ] && codesign --force $TS -s "$SIGN_ID" dist/ComfyUI-S-$VERSION.dmg
du -sh $APP dist/ComfyUI-S-$VERSION.dmg
