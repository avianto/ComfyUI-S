# Krea 2 converter checks

Run the numerical CPU checks on Apple Silicon with Xcode and NumPy.

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
python3 Tools/krea-int8/check_kernels.py
```

The test reconstructs the Hadamard matrix independently, searches 80 clipping
thresholds and checks the minimum error for both image projection widths.
It also checks merge arithmetic, sliced Kronecker products, BF16 rounding and
invalid values.

After `./build.sh`, run the Swift integration test with a Krea 2 Raw or Turbo
BF16 safetensors checkpoint and a compatible standard LoRA or two-factor LoKr.
The scratch volume must have enough space for INT8 output. The write is
cancelled after the first progress callback.

```sh
p=.xcbuild/Build/Products/Release
map=.xcbuild/Build/Intermediates.noindex/GeneratedModuleMaps/ConversionKernels.modulemap
xcrun swiftc -parse-as-library -target arm64-apple-macosx14.0 -I "$p" \
  -Xcc "-fmodule-map-file=$map" Tools/krea-int8/check_conversion.swift \
  "$p/ModelConversion.o" "$p/ConversionKernels.o" -framework Accelerate -o .xcbuild/check_krea
.xcbuild/check_krea "$original" "$adapter" "$scratch"
```

For a complete conversion, check that the 224 image projections are INT8
with FP32 row scales and ConvRot groups of 256. The 32 text-fusion projections
remain BF16 on disk. A merged output records the adapter and strength in the
header. Test the result in the Universal Loader with no additional adapter.
