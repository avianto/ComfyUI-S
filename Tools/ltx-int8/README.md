# LTX 2.3 Distilled 1.1 INT8 experiment

The source is [Lightricks' 22B Distilled 1.1 checkpoint](https://huggingface.co/Lightricks/LTX-2.3/blob/c1521179de480464f366a98a9d9b2acc4cc097b9/ltx-2.3-22b-distilled-1.1.safetensors).
The SHA-256 digest for that revision is `b33b7fe4bbfe084f484be4aaf90b0f1d95dca20d403ac4c0e037eb8c4f0af7cc`.

Use an empty destination path that does not exist yet. Allow 87 GB for the outputs in addition to the 46.15 GB source. Conversion uses the CPU, Apple clang and Python 3. Verification needs NumPy and safetensors. The render harness also needs PyAV and the local release build of the Swift server.

```sh
python3 Tools/ltx-int8/test_convert.py
python3 Tools/ltx-int8/convert.py "$original" "$variants"
python3 Tools/ltx-int8/verify.py "$original" "$variants"
```

All three files retain the original text connector, VAEs, vocoder, small weights and metadata. The large projections use the engine's orthogonal 256-column rotation and one FP32 scale per output row. The three profiles differ in which original BF16 matrices they preserve.

| Profile | INT8 | BF16 | Selection |
| --- | ---: | ---: | --- |
| full | 1344 | 0 | All eligible projections |
| hq | 1232 | 112 | Keep blocks 0, 1, 46 and 47 in BF16 |
| adaptive | 1232 | 112 | Keep the largest relative reconstruction errors within each shape at the same BF16 budget as HQ |

The adaptive score is the Frobenius norm of the weight residual divided by the original norm. It measures weight reconstruction, not perceptual sensitivity. From 0.5.25 the loader honours `comfys_ltx_preserve_bf16` and also recognizes unmarked 48-block HQ files with 28 large projections per block, BF16 in the first and last two blocks and INT8 ConvRot in the rest. Earlier builds automatically quantize the retained BF16 weights again. To check a build on M5, run `python3 Tools/sampler-tests/ltx_int8.py --hq "$hq" --full "$full"`. Keep the variants outside the app's model directory for isolated tests.

## Render and compare

Use the Gemma 3 12B 4-bit package and the LTX 2.3 spatial x2 1.1 upscaler. Each job runs in a fresh process with a fixed seed per scene. Disk caches are shared by macOS. Reverse the order for the second scene to reduce ordering effects. An optional `auto` job uses the original checkpoint with normal on-load conversion. The optional `bf16` job keeps the original weights using the same attention settings and needs substantially more memory.

```sh
python3 Tools/ltx-int8/bench.py --original "$original" --variants "$variants" \
  --gemma "$gemma" --upscaler "$upscaler" --output "$results" \
  fox-full fox-hq fox-adaptive lake-adaptive lake-hq lake-full
python3 Tools/ltx-int8/report.py "$results"
```

The generated Vergleich.html can play the local videos together. Times include a model load for each generation. The denoising estimate subtracts the transformer load from the two sampling stages. Audio and video latents are checked for finite values, every video is decoded, and the logged runtime precision counts must match the requested profile.

## Additional BF16 checkpoints

To convert a compatible full 22B LTX 2.3 BF16 checkpoint to HQ in a single pass, use an unused directory.

```sh
python3 Tools/ltx-int8/convert.py --hq-only "$original" "$output"
python3 Tools/ltx-int8/verify.py "$original" "$output"
```

For a controlled LoRA run, pass `--checkpoint "$file" --lora "$lora" --label "$label"` to bench.py along with the normal arguments. Use a unique label and a job matching the expected runtime precision, e.g. `fox-hq` for the newly converted HQ file or `fox-auto` for automatic conversion. The test applies one LoRA at strength 1 and records match counts. It validates weights and geometry separately from image quality. Changing the source model, precision and LoRA simultaneously cannot establish the effect of quantization alone.

## Bake DMD Hybrid v2 into a compatible 2.3 BF16 checkpoint

Use the original BF16 file, the matching Hybrid v2 adapter and an unused destination path. Allow 57 GB of additional space. These CPU tools require NumPy, safetensors and Apple clang.

```sh
python3 Tools/ltx-int8/merge_hybrid.py "$original" "$adapter" "$destination"
python3 Tools/ltx-int8/verify_hybrid.py "$original" "$adapter" "$destination"
```

The merge applies all 1,660 adapter pairs once at strength 1 in FP32, with alpha divided by rank. It rounds the result to BF16 and writes full and HQ from the same weights. The manifest `merge.json` records output hashes and filenames. Verification checks the file hashes and layout, then independently recomputes one row per affected weight in double precision for both files.

Benchmark with `--checkpoint` and a unique `--label` per file. Use `fox-hq` for HQ and `fox-full` for full. Omit `--lora` for both. Applying Hybrid v2 again would add the adapter twice. Merging before quantization can change the video at a fixed seed.

## Test the app converter on Apple Silicon

After `./make-app.sh`, set `original` to an LTX 2.3 22B BF16 checkpoint,
`adapter` to a matching standard LoRA and `scratch` to a writable directory.
The test checks the three profiles, invalid inputs, overwrite protection and
cancellation. Free space must pass the HQ preflight check even though the
test cancels the write after the first progress callback.

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
p=.xcbuild/Build/Products/Release
map=.xcbuild/Build/Intermediates.noindex/GeneratedModuleMaps/ConversionKernels.modulemap
xcrun swiftc -parse-as-library -target arm64-apple-macosx14.0 -I "$p" \
  -Xcc "-fmodule-map-file=$map" Tools/ltx-int8/check_conversion.swift \
  "$p/ModelConversion.o" "$p/ConversionKernels.o" -framework Accelerate -o .xcbuild/check_conversion
.xcbuild/check_conversion "$original" "$adapter" "$scratch"
```
