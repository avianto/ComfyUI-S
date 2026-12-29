#!/bin/zsh
# After a release build, pass an absolute path to a Qwen 4 oQ4e MTP package.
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
    Tools/sampler-tests/qwen4_mtp.swift \
    $p/{ComfyStorage,SDXLEngine,MLX,MLXRandom,MLXNN,Cmlx,ComplexModule,Numerics,RealModule,_NumericsShims}.o \
    -lc++ -framework Metal -framework Accelerate -framework Foundation -o "$d/qwen-test"
export QWEN35_TIMING=1
for mode in 0 1; do
    COMFYSWIFT_QWEN4_MTP=$mode "$d/qwen-test" "${1:?Expected Qwen 4 model directory}" > "$d/$mode.txt" 2> "$d/$mode.log" || {
        cat "$d/$mode.log" >&2
        exit 1
    }
done
! grep -q 'Qwen 4 MTP:' "$d/0.log" || exit 1
grep -Eq 'Qwen 4 MTP: accepted [1-9]' "$d/1.log"
cmp "$d/0.txt" "$d/1.txt"
echo "Qwen 4 MTP matches ordinary decoding for text and captioning. Progress, cancellation and reuse passed."
