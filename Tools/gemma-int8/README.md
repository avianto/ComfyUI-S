# LTX 2.3 · Gemma 3 12B ConvRot experiment

Use the original MLX Gemma 3 12B BF16 text encoder package as the input.
Run from the repo root on Apple Silicon with Xcode installed. Conversion
requires a new destination directory with about 40 GB available on its volume.

```sh
python3 Tools/gemma-int8/convert.py "$BF16_PACKAGE" "$NEW_DIRECTORY"
```

All three packages are for local use with the ComfyUI-S 0.5.34+ LTX loader.
The language stack uses 256-wide rotations, a scale per row, BF16 token
embeddings and BF16 normalization. Vision and the separate LM head are omitted.

- Full quantizes all 336 projections using the row maximum.
- MSE searches 80 clipping thresholds per row with an early exit.
- HQ keeps layers 0, 1, 46 and 47 in BF16 and uses the MSE weights elsewhere.

The package header identifies the profile. The loader checks projection and
scale shapes and rotation metadata before loading. Enable 8-bit mode on an M5
for the accelerated path. The MLX fallback also handles short token sequences.

## Reproducing the comparison

Build the app first. Provide the main models root, a distilled LTX 2.3
ConvRot Full checkpoint with 1,344 INT8 projections and a new output folder.
The script expects the three MLX reference packages (BF16, 8-bit and 4-bit) under SDMLX/text_encoders
and the 1.1 spatial 2× upscaler under latent_upscale_models.
Use a Python environment with av, numpy and safetensors.

```sh
python3 Tools/gemma-int8/bench.py "$MODELS" "$CHECKPOINT" "$OUTPUT" --converted "$NEW_DIRECTORY"
```

Use `--modes 4bit` to add both 4-bit clips to an existing five-encoder comparison. Existing clips are never overwritten.

Each clip starts a fresh process. Times include loading from disk and are
sensitive to the file cache. Each scene uses a fixed seed and prompt across
all six encoders. The separate Swift comparison accepts a checkpoint followed
by the encoder directories, with BF16 first. It measures the relative L2
distance between the final video and audio conditioning tensors for four
prompts. This is a numerical comparison. It does not measure perceptual quality.

```sh
Tools/gemma-int8/compare.sh "$CHECKPOINT" "$BF16_PACKAGE" "$MLX_8BIT_PACKAGE" "$MLX_4BIT_PACKAGE" "$NEW_DIRECTORY"/*.sdmlx
```
