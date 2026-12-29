# MOSS Image converter checks

Run from the repository root after a release build. Set `BF` to the MOSS
Image SFT BF16 transformer inside the SDMLX package, `DMD` to the 8-step
DMD Latest adapter and `TURBO` to the 12-step Turbo v9 adapter. The scratch
folder needs enough free space for the converter's destination check.

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
p=.xcbuild/Build/Products/Release
map=$PWD/.xcbuild/Build/Intermediates.noindex/GeneratedModuleMaps/ConversionKernels.modulemap
xcrun swiftc -parse-as-library -target arm64-apple-macosx14.0 -I "$p" \
  -Xcc "-fmodule-map-file=$map" Tools/moss-int8/check_conversion.swift \
  "$p/ModelConversion.o" "$p/ConversionKernels.o" -framework Accelerate -o .xcbuild/check_moss
.xcbuild/check_moss "$BF" "$DMD" "$TURBO" .xcbuild
```

To test the INT8 merge safeguard, append the transformer path of a BF16
package reconstructed from INT8 ConvRot (such as the original MOSS Image
Base ConvRot package) as a fifth argument. Use native SFT BF16 as the first
argument. The check compares both inputs without changing them.

For numerical checks, merge the same DMD at strength 1.0 into the original
BF16 or FP16 transformer twice. Select BF16 once and INT8 ConvRot MSE once. Set
`DENSE` and `INT8` to the respective output files. This NumPy test checks
all unchanged tensors, all row scales and six rows per adapter projection,
including both sides of streaming boundaries. It does not render images.

```sh
python3 Tools/moss-int8/verify_dmd.py "$BF" "$DMD" "$DENSE" "$INT8"
```

The INT8 test compares against the direct FP32 sum. For the live cache test,
build the app and run with a new output directory. The INT8 test requires an idle M5 or later. Set `TE` and
`VAE` to the MOSS text encoder and VAE.

```sh
python3 Tools/sampler-tests/moss_speed_cache.py --source "$BF" --merged "$INT8" \
  --lora "$DMD" --encoder "$TE" --vae "$VAE" --output "$SCRATCH/moss-cache"
```

For the BF16 path on any supported Mac, supply the permanent BF16 merge.
On M1–M4 also pass `--ane` to exercise the Neural Engine across patch changes.

```sh
python3 Tools/sampler-tests/moss_speed_cache.py --mode bf16 --source "$BF" --merged "$DENSE" \
  --lora "$DMD" --encoder "$TE" --vae "$VAE" --output "$SCRATCH/moss-cache-bf16"
```
