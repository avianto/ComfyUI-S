#!/bin/zsh
# Package exactly the committed source tree, without Git history or a signing identity.
set -euo pipefail
cd "${0:A:h}"
[[ -z "$(git status --porcelain --untracked-files=normal)" ]] || { echo "Commit or set aside local changes first."; exit 1; }
tree=$(git rev-parse 'HEAD^{tree}')
version=$(cat VERSION)
[[ "$version" =~ '^[0-9]+\.[0-9]+\.[0-9]+$' ]] || { echo "Invalid VERSION"; exit 1; }
name="ComfyUI-S-$version"
SIGN_ID=- UPDATE_REPO='' VERSION="$version" ./make-app.sh
app=dist/ComfyUI-S.app
codesign --verify --deep --strict "$app"
for f in "$app" "$app"/Contents/MacOS/* "$app"/Contents/Frameworks/*.dylib; do
  details=$(codesign -dv --verbose=4 "$f" 2>&1)
  [[ "$details" == *"Signature=adhoc"* && "$details" != *"Authority="* ]] || { echo "Unexpected signing identity in $f"; exit 1; }
done
hdiutil verify "dist/$name.dmg" >/dev/null
[[ "$tree" == "$(git rev-parse 'HEAD^{tree}')" && -z "$(git status --porcelain --untracked-files=normal)" ]] || { echo "Source changed during build"; exit 1; }
mkdir -p dist/beta
# A tree archive has no commit header. Strip local timestamps from the gzip wrapper.
git archive --format=tar --prefix="$name/" "$tree" | gzip -n > "dist/beta/$name-source.tar.gz"
python3 -I Tools/release/check.py "dist/beta/$name-source.tar.gz"
cp "dist/$name.dmg" dist/beta/
cd dist/beta
shasum -a 256 "$name.dmg" "$name-source.tar.gz" > "$name-SHA256.txt"
shasum -a 256 -c "$name-SHA256.txt"
