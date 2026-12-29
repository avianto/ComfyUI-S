#!/bin/zsh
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
    -O Tools/gemma-int8/compare.swift \
    $p/{ComfyStorage,SDXLEngine,MLX,MLXRandom,MLXNN,Cmlx,ComplexModule,Numerics,RealModule,_NumericsShims}.o \
    -lc++ -framework Metal -framework Accelerate -framework Foundation -o "$d/gemma-compare"
COMFYSWIFT_INT8_GPU=all COMFYSWIFT_ANE=0 LTX_TIMING=1 "$d/gemma-compare" "$@"
