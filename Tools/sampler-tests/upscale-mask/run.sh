#!/bin/zsh
# Run after build.sh. Exercise the MLX mask math without loading an image model.
set -eu
cd "$(dirname "$0")/../../.."
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
p=.xcbuild/Build/Products/Release
c=.xcbuild/SourcePackages/checkouts
d="$(mktemp -d)"
trap 'rm -rf "$d"' EXIT
# Include the source under test to access internal helpers without a debug build.
(echo 'import SDXLEngine'; cat Sources/SDXLEngine/UpscaleDenoise.swift) > "$d/UpscaleDenoise.swift"
cp "$p/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib" "$d/mlx.metallib"
xcrun swiftc -target arm64-apple-macos14.0 -I "$p" -I "$c/mlx-swift/Source/Cmlx/include" \
    -I "$c/swift-numerics/Sources/_NumericsShims/include" \
    Tools/sampler-tests/upscale-mask/main.swift Tools/sampler-tests/detailer.swift "$d/UpscaleDenoise.swift" \
    $p/{ComfyStorage,SDXLEngine,MLX,MLXRandom,MLXNN,Cmlx,ComplexModule,Numerics,RealModule,_NumericsShims}.o \
    -lc++ -framework Metal -framework Accelerate -framework Foundation -o "$d/mask-test"
"$d/mask-test"
