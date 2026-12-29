# Qwen Image 2.1 Turbo r128

Run after a Release build with about 23 GB free. Use a Python environment
with NumPy, Pillow and safetensors. Supply the official BF16 transformer,
Turbo r128 adapter, Qwen3-VL 8B BF16 and Qwen Image 2.1 VAE as safetensors
files. The test only creates files in a new scratch folder.

```sh
zsh Tools/qwen21-int8/compare.zsh .xcbuild/qwen-bench "$BF" "$TURBO" "$TE" "$VAE"
```

The converter checks all 224 adapters and 192 stored matrices, the sampled
rows on both sides of each gate/up split, and that unchanged tensors match.
The benchmark compares BF16 and automatic INT8 with a separate adapter
(A, B) against merged BF16 and directly quantized INT8 ConvRot MSE (C, D).
Each process loads one model, warms it up and runs four fixed prompts.
Text embeddings are prepared once. Open the HTML report in the scratch
folder or use the CSV to inspect individual runs.

Use the same scratch folder to test the sampler through the built server
with a disposable model library and no changes to the installed app.

```sh
python3 -B Tools/qwen21-int8/test_sampler.py .xcbuild/qwen-bench
```

This checks that adding an already merged Turbo r128 as a speed patch or
a renamed LoRA gives the same pixels. The automatic Turbo curve must stay
off for partial denoise or custom step counts.

## Runtime LoRAs on Qwen Image 2.1

After a Release build, test the Comfy Turbo r256 adapter with a Qwen 2.1
checkpoint. Use a direct INT8 ConvRot checkpoint on M5 or later for the
first command. The second checks the dense fallback. The test uses small
synthetic inputs, with no text encoder or VAE. Model files are read-only.

```sh
COMFYSWIFT_INT8_GPU=1 zsh Tools/qwen21-int8/check_runtime.zsh "$INT8" "$TURBO_R256"
COMFYSWIFT_INT8_GPU=0 zsh Tools/qwen21-int8/check_runtime.zsh "$BF" "$TURBO_R256"
```

The r256 fixture has 200 projection targets plus two direct norm corrections.
The test covers text-to-image and edit predictions, mixed fused and separate
adapters, invalid corrections, schedules, zero strength and detaching LoRAs.
