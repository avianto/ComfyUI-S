#!/bin/zsh
# Run from the repository root after a release build on an idle M5 or later.
set -eu
if (( $# != 5 )); then
    echo "Usage: zsh Tools/qwen21-int8/compare.zsh NEW_DIR BF16 TURBO_R128 TEXT_ENCODER VAE"
    exit 2
fi
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
export COMFYSWIFT_ANE=0
p=.xcbuild/Build/Products/Release
c=.xcbuild/SourcePackages/checkouts
d=${1:a}
tools=$PWD/Tools/qwen21-int8
map=$PWD/.xcbuild/Build/Intermediates.noindex/GeneratedModuleMaps/ConversionKernels.modulemap
mkdir "$d"
ln -s "${2:a}" "$d/model.safetensors"
ln -s "${3:a}" "$d/turbo.safetensors"
ln -s "${4:a}" "$d/encoder.safetensors"
ln -s "${5:a}" "$d/vae.safetensors"
ln -s "$PWD/Resources/qwen21/tokenizer" "$d/tokenizer"
cp "$p/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib" "$d/mlx.metallib"
xcrun swiftc -parse-as-library -target arm64-apple-macosx14.0 -I "$p" \
    -Xcc "-fmodule-map-file=$map" "$tools/check_conversion.swift" \
    "$p/ModelConversion.o" "$p/ConversionKernels.o" -framework Accelerate -o "$d/convert"
xcrun swiftc -target arm64-apple-macos14.0 -I "$p" -I "$c/mlx-swift/Source/Cmlx/include" \
    -I "$c/swift-numerics/Sources/_NumericsShims/include" "$tools/compare.swift" \
    $p/{ComfyStorage,SDXLEngine,MLX,MLXRandom,MLXNN,Cmlx,ComplexModule,Numerics,RealModule,_NumericsShims}.o \
    -lc++ -framework Metal -framework Accelerate -framework Foundation -o "$d/compare"
cd "$d"
./convert "$d/model.safetensors" "$d/turbo.safetensors" "$d"
python3 -B "$tools/verify_turbo.py" model.safetensors turbo.safetensors .
for tag in text A B C D D2 C2 B2 A2; do
    case "$tag" in
        A*|C*) export COMFYSWIFT_INT8_GPU=0 ;;
        B*) export COMFYSWIFT_INT8_GPU=all ;;
        D*|text) export COMFYSWIFT_INT8_GPU=1 ;;
    esac
    jobs=(fox fox tram portrait harbor)
    if [[ "$tag" = *2 ]]; then jobs=(fox harbor portrait tram fox); fi
    echo "$tag" $(date)
    /usr/bin/time -l ./compare "$PWD" "$tag" "${jobs[@]}" >"$tag.log" 2>&1 || { head "$tag.log"; exit 1; }
    grep -E '^run |^ready |peak memory footprint|8-bit GPU|^LoRA' "$tag.log"
done
python3 -B "$tools/report.py" . Qwen-2_1-Turbo-M5
