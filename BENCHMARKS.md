# Performance on Apple silicon

[README](README.md) · [Desktop comparison](#comfyui-desktop-and-comfyui-s) · [Neural Engine](#neural-engine-on-m1-max) · [LoRA conversion](#merged-loras-on-m5-max)

## ComfyUI Desktop and ComfyUI-S

With the same FLUX 3 Klein Distilled BF16 checkpoint, ComfyUI-S took **36–49% less time on M1 Max** and **15–37% less time on M5 Max** than the ComfyUI Desktop Python backend. Each pair of runs used the same Mac.

The two BF16 columns use the same model file. The final column shows the fastest ComfyUI-S configuration tested for each image and the time it saved relative to Python BF16. BF16 was the fastest Python configuration in every M5 Max test and the only one tested on M1 Max.

| Mac | Image | Python BF16 | Swift BF16 | Fastest tested Swift · time saved vs Python |
|---|---|---:|---:|---:|
| M1 Max | Fox · 512² · first | 71.00 s | 36.48 s | **36.48 s** · BF16 · 49% |
| M1 Max | Harbor · 640 × 384 · first | 58.23 s | 31.21 s | **31.21 s** · BF16 · 46% |
| M1 Max | Tram · 512² | 48.25 s | 30.89 s | **30.89 s** · BF16 · 36% |
| M1 Max | Fox · 1024² | 199.17 s | 125.12 s | **125.12 s** · BF16 · 37% |
| M5 Max | Fox · 512² · first | 7.44 s | 4.71 s | **4.71 s** · BF16 · 37% |
| M5 Max | Tram · 512² | 5.64 s | 4.02 s | **2.71 s** · INT8 · 52% |
| M5 Max | Harbor · 640 × 384 | 6.09 s | 4.01 s | **2.83 s** · INT8 · 54% |
| M5 Max | Fox · 1024² | 22.07 s | 17.79 s | **12.99 s** · INT8 · 41% |
| M5 Max | Fox · 512² · median | 4.65 s | 3.96 s | **2.71 s** · INT8 · 42% |

Timing starts when the job begins and ends when the image is saved. It includes text encoding when needed and excludes app startup and display time. Rows marked **first** include model loading after a server restart. In the remaining runs the model was already in memory. The M1 Max tests ran those jobs in a different order on each backend.

Both Macs had 64 GB of memory. The ComfyUI 0.46.4 server ran directly with custom nodes disabled, using PyTorch 2.10.0 on MPS. The Swift versions were ComfyUI-S 0.5.21 on M1 Max and 0.5.22 on M5 Max. These results cover FLUX 3 Klein Distilled only.

### Image comparison

All three images used the same prompt and seed at 1024 × 1024 on M5 Max. Each thumbnail links to the full-resolution image.

| [![Fox rendered in ComfyUI Desktop with BF16](media/fox-comfy-bf16.png)](media/fox-comfy-bf16.png) | [![Fox rendered in ComfyUI-S with BF16](media/fox-swift-bf16.png)](media/fox-swift-bf16.png) | [![Fox rendered in ComfyUI-S with INT8](media/fox-swift-int8.png)](media/fox-swift-int8.png) |
|:---:|:---:|:---:|
| Python BF16 · 22.07 s | Swift BF16 · 17.79 s | Swift INT8 · 12.99 s |

### All M5 Max configurations

**On M5 Max, INT8 makes a real difference.** With the model already loaded, ComfyUI-S generated images in 41–54% less time than the fastest ComfyUI Desktop configuration tested. While the Python backend emulated INT8 operations, ComfyUI-S took advantage of the M5 GPU’s dedicated INT8 acceleration.

BF16 remained the fastest option for the first image after loading the model.

| Image | Python BF16 | Swift BF16 | Python INT8 | Swift INT8 | Swift INT8 without acceleration |
|---|---:|---:|---:|---:|---:|
| Fox · 512 × 512 · first run | 7.44 s | 4.71 s | 19.02 s | 7.91 s | 7.34 s |
| Tram · 512 × 512 | 5.64 s | 4.02 s | 14.46 s | 2.71 s | 4.55 s |
| Harbor · 640 × 384 | 6.09 s | 4.01 s | 15.59 s | 2.83 s | 4.59 s |
| Fox · 1024 × 1024 | 22.07 s | 17.79 s | 36.08 s | 12.99 s | 19.78 s |
| Fox · 512 × 512 · median | 4.65 s | 3.96 s | 13.44 s | 2.71 s | 4.63 s |

The 512 × 512 fox median covers three runs with seeds 12843, 12844 and 12845. All other entries are single runs. Both fox sizes used seed 12842, the tram used 7263 and the harbor used 43121.

## Neural Engine on M1 Max

On M1 Max, adding the Neural Engine to the GPU cut sampling and decoding time by **12–30%** across the configurations below. Peak memory use rose by 2.1–7.0 GB. Individual pixels can differ between the two runs.

Each comparison used the same model and settings in ComfyUI-S 0.5.37. The timings exclude warm-up and text encoding. Peak memory includes model loading and warm-up.

| 1024 × 1024 · M1 Max 64 GB | GPU | GPU + Neural Engine | Less time | Peak process memory |
|---|---:|---:|---:|---:|
| Krea 2 Turbo · INT8 | 221.8 s | 155.7 s | 30% | 16.8 → 23.8 GB |
| FLUX 2 Klein 4B · BF16 | 29.3 s | 25.7 s | 12% | 14.0 → 16.1 GB |
| FLUX 2 Klein 9B · BF16 | 60.3 s | 49.9 s | 17% | 24.4 → 28.5 GB |
| FLUX 3 Klein · BF16 | 125.8 s | 110.4 s | 12% | 16.0 → 18.7 GB |
| FLUX 3 Klein · INT8 | 163.5 s | 123.2 s | 25% | 11.4 → 14.3 GB |
| Qwen Image 2.1 · BF16 + Turbo r128 | 109.1 s | 84.6 s | 22% | 22.2 → 26.5 GB |
| MOSS Image · INT8 with DMD Latest merged | 78.7 s | 62.5 s | 21% | 17.2 → 20.1 GB |

The tests used four prompts and two passes, with four steps for FLUX 2, sixteen for FLUX 3 and eight for the other models. The GPU-only results for Qwen and MOSS each cover one pass. The MOSS baseline came from an earlier run with the same four prompts. The M1 Max had 24 GPU cores. No equivalent results are available here for M2 through M4.

For FLUX 3 with the Neural Engine enabled, BF16 finished 12.8 seconds sooner than INT8 (110.4 vs 123.2 s). INT8 used 4.4 GB less peak memory (14.3 vs 18.7 GB).

In a separate LTX 2.3 test, the Neural Engine cut total time including MP4 output by only 4% and raised peak memory from 32.2 to 38.0 GB. Automatic acceleration excludes this experimental LTX path.

[Automatic acceleration and memory thresholds](GUIDE.md#automatic-acceleration-for-krea-and-flux) · [Shared buffers and memory use](GUIDE.md#neural-engine-performance-on-m1-max)

## Merged LoRAs on M5 Max

Qwen Image 2.1 with Turbo r128 ran fastest with a saved INT8 merge at **10.87 s**, compared with **12.42 s** for automatic INT8 with a separate LoRA. In BF16, merging the LoRA reduced the time from **16.48 s** to **15.89 s**.

The two INT8 configurations also use different quantization methods, so the gap reflects both merging and quantization. Times are averages for sampling and decoding in ComfyUI-S 0.5.45 over four prompts and two passes at 1024 × 1024 and eight steps. They exclude one-time conversion, model loading and text encoding. [Model converter](GUIDE.md#model-converter)

## Merged LoRA on M1 Max

MOSS Image with DMD in ComfyUI-S 0.5.37, 1024 × 1024, eight steps, Neural Engine on. Average of four prompts in one pass, sampling and decoding only.

| BF16 + separate LoRA | BF16, merged | INT8, merged |
|---:|---:|---:|
| 79.8 s | 68.2 s | 67.4 s |

Merging the LoRA in BF16 saved 11.6 seconds per image. INT8 saved another 0.8 seconds and reduced the model file from 10.2 to 5.4 GB.

## Automatic and Low Memory on M5 Max

Low Memory reduced peak memory use by **2.6–7.8 GB** and added **0.8–2.0 seconds** per image. Both modes produced identical images.

Each mode ran ten different prompts per model at 1024 × 1024 in ComfyUI-S 0.5.58 RC3. Peak memory is the highest value macOS reported for the server process. Times include saving the image and are averages for images 2 through 10. Krea and Qwen ran in INT8, FLUX in BF16.

| | Peak, Automatic | Peak, Low Memory | Time, Automatic | Time, Low Memory |
|---|---:|---:|---:|---:|
| Krea 2 Turbo | 26.7 GB | 24.1 GB | 16.6 s | 17.6 s |
| Qwen Image 2.1 with Turbo | 32.6 GB | 24.8 GB | 10.4 s | 12.4 s |
| FLUX 3 Klein | 25.8 GB | 19.0 GB | 17.4 s | 18.2 s |

[README](README.md)
