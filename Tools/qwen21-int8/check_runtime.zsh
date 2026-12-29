#!/bin/zsh
set -eu
if (( $# != 2 )); then
    echo "Usage: zsh Tools/qwen21-int8/check_runtime.zsh QWEN21_CHECKPOINT COMFY_TURBO_R256"
    exit 2
fi
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
p=.xcbuild/Build/Products/Release
c=.xcbuild/SourcePackages/checkouts
d=$(mktemp -d "$PWD/.xcbuild/qwen-runtime.XXXXXXXX")
trap 'rm -rf "$d"' EXIT
cp "$p/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib" "$d/mlx.metallib"
xcrun swiftc -target arm64-apple-macos14.0 -I "$p" -I "$c/mlx-swift/Source/Cmlx/include" \
    -I "$c/swift-numerics/Sources/_NumericsShims/include" Tools/qwen21-int8/check_runtime.swift \
    $p/{ComfyStorage,SDXLEngine,MLX,MLXRandom,MLXNN,Cmlx,ComplexModule,Numerics,RealModule,_NumericsShims}.o \
    -lc++ -framework Metal -framework Accelerate -framework Foundation -o "$d/check"
COMFYSWIFT_ANE=0 "$d/check" "$d" "$1" "$2"
