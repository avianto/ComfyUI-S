#!/bin/zsh
# Run after build.sh. Test LTX text encoding on the CPU with generated weights.
# Optionally pass absolute paths to a Gemma 3 directory and LTX 2.3 checkpoint for a Metal check.
set -eu
cd "$(dirname "$0")/../.."
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
p=.xcbuild/Build/Products/Release
c=.xcbuild/SourcePackages/checkouts
d="$(mktemp -d)"
trap 'rm -rf "$d"' EXIT
cp "$p/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib" "$d/mlx.metallib"
xcrun swiftc -target arm64-apple-macos14.0 -I "$p" -I "$c/mlx-swift/Source/Cmlx/include" \
    -I "$c/swift-numerics/Sources/_NumericsShims/include" \
    Tools/sampler-tests/ltx_dynamic_text.swift \
    $p/{ComfyStorage,SDXLEngine,MLX,MLXRandom,MLXNN,Cmlx,ComplexModule,Numerics,RealModule,_NumericsShims}.o \
    -lc++ -framework Metal -framework Accelerate -framework Foundation -o "$d/ltx-text-test"
"$d/ltx-text-test" "$@"
