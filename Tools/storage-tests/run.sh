#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
d="$(mktemp -d)"
trap 'rm -rf "$d"' EXIT
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
xcrun swiftc -emit-module -module-name ComfyStorage -emit-library Sources/ComfyStorage/*.swift -o "$d/libComfyStorage.dylib" -emit-module-path "$d/ComfyStorage.swiftmodule"
xcrun swiftc -I "$d" -L "$d" -lComfyStorage Sources/ComfySwiftApp/DataStore.swift Tools/storage-tests/main.swift -o "$d/check"
"$d/check" "$@"
