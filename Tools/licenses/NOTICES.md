# ComfyUI-S third-party notices

ComfyUI-S is distributed under the GNU General Public License, version 3. See `LICENSE` at the source root or in the app’s `Contents/Resources` folder. This notice is in `Tools/licenses` in the source and `licenses` in the app. Files named without a directory below are next to this notice.

## Editor and extensions

The matching source archive accompanies the disk image. It includes the Swift source, build scripts, web extensions, vendored editor build and the changes applied to it. For the uncompiled editor, use the [exact frontend source](https://github.com/Comfy-Org/ComfyUI_frontend/tree/c336d1027c1cf999c68c6b97874847f8a70e6b65) or [download that revision](https://github.com/Comfy-Org/ComfyUI_frontend/archive/c336d1027c1cf999c68c6b97874847f8a70e6b65.tar.gz). Its package manifest and lockfile describe the upstream build.

| Component | Origin and license |
| --- | --- |
| ComfyUI frontend 1.59.10, localhost build | Comfy Org, GPL-3.0-only. See `Vendor/comfyui-frontend/LICENSE` or `ComfyUI-frontend-LICENSE.txt` in the app. |
| LiteGraph and Comfy Org modules | `LiteGraph-MIT.txt` and `ComfyOrg-packages-MIT.txt` (account-core, billing-contract and ingest-types) |
| JavaScript packages, including Vue, Pinia, three.js and PrimeIcons | `Frontend-dependencies.txt` lists upstream versions, sources and notices. |
| [Inter](https://github.com/rsms/inter), [Material Design Icons](https://github.com/Templarian/MaterialDesign-Webfont), [Lucide](https://github.com/lucide-icons/lucide) and Feather | `Inter-OFL.txt`, `MaterialDesign.txt`, `Apache-2.0.txt` and `Lucide.txt` |
| Node descriptions in `comfy-core-nodes.json` | [ComfyUI](https://github.com/Comfy-Org/ComfyUI), GPL-3.0 |
| Adapted web extensions and workflows | SDMLX Suite, GPL-3.0 |
| Editor components of [rgthree-comfy](https://github.com/rgthree/rgthree-comfy) and [ComfyUI_essentials](https://github.com/cubiq/ComfyUI_essentials) | MIT |
| Editor components of [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) and [ComfyUI-Easy-Use](https://github.com/yolain/ComfyUI-Easy-Use) | GPL-3.0 |

Changes included as of 27 December 2026 are in `Tools/patch-image-compare.py` (Image Compare in Nodes 2.0) and `Tools/patch-sdmlx-web.py` (SDMLX integration, including SDXL model selection). The build applies them to working copies. The bundled frontend archive also omits embedded workflow metadata from the upstream cloud subscription preview. The extension licenses are in `Vendor/node-packs` and `Vendor/sdmlx-web` in the source and in `node-packs` and `sdmlx-web` in the app.

## Swift and inference code

The release includes the package revisions in `Package.resolved`. The app collects Swift package licenses, acknowledgments and notices in `licenses/swift-packages`. These include [MLX Swift](https://github.com/ml-explore/mlx-swift), MLX, MLX C, fmt, nlohmann/json, metal-cpp, [MLX Swift LM](https://github.com/ml-explore/mlx-swift-lm), Hummingbird and SwiftNIO. See `Swift-runtime.txt` for the Swift compatibility library and its runtime exception.

The engine adapts the following work for Swift and MLX. Apache-licensed code uses the terms in `Apache-2.0.txt`.

| Component | Origin and license |
| --- | --- |
| SDXL | Apple [mlx-swift-examples](https://github.com/ml-explore/mlx-swift-examples), MIT. See `Sources/SDXLEngine/LICENSE-mlx-swift-examples.txt` or `LICENSE-mlx-swift-examples.txt` in the app. |
| MOSS Image transformer | [OpenMOSS](https://github.com/OpenMOSS/MOSS-Image), Apache-2.0 |
| MiniMax H3 Image block streaming | [Anionex/h3-image-mlx](https://github.com/Anionex/h3-image-mlx), Apache-2.0 |
| Krea 2 Edit nodes | [lbouaraba/ComfyUI-Krea2Edit](https://github.com/lbouaraba/ComfyUI-Krea2Edit), Apache-2.0 |
| Ideogram magic prompt | [Ideogram 4.6](https://github.com/ideogram-oss/ideogram4.6), Apache-2.0 |
| iPNDM coefficients | [diff-sampler](https://github.com/zju-pi/diff-sampler), Apache-2.0 |
| INT8 matrix kernel layout | [ccv](https://github.com/liuliu/ccv), `ccv-BSD-3-Clause.txt` |
| Realign to Source | [ComfyUI-AusBoss](https://github.com/ausboss/ComfyUI-AusBoss), `Realign-MIT.txt` |

## Data included in the app

- The SDXL, Qwen and MOSS tokenizers and configuration files use [OpenAI CLIP](https://github.com/openai/CLIP), [Qwen Image](https://huggingface.co/Qwen/Qwen-Image) and [MOSS Image](https://github.com/OpenMOSS/MOSS-Image). See `OpenAI-CLIP-MIT.txt` and `Apache-2.0.txt`.
- Preview decoders come from [TAESD](https://github.com/madebyollin/taesd) and [TAEHV](https://github.com/madebyollin/taehv), MIT. See `vae_approx/LICENSE-taesd` and `vae_approx/LICENSE-taehv` under Resources. The LTX 2.3/2.5 preview uses only the original FP16 decoder tensors from [taeltx2_3.safetensors](https://github.com/madebyollin/taehv/blob/9055eee0391548d1787938d040a161cbe396bf98/safetensors/taeltx2_3.safetensors). LTXAV linear preview coefficients come from [ComfyUI](https://github.com/Comfy-Org/ComfyUI/blob/4fcb6625/comfy/latent_formats.py), GPL-3.0.
- The template inputs in `sdmlx-templates/input` come from `Tools/sdmlx-templates/suite/input_images` (cat, cup and portrait, also used as `reference.png`) and `Tools/sdmlx-templates/own/input` (living room, lighthouse, Lisbon tram and red panda). The last three are SDXL renders made for this project.
- Template thumbnails use the SDMLX Suite and project examples in `Tools/sdmlx-templates/previews`. The project icon is in `Resources/AppIcon.icns`. The beach and fox in `Tools/nodebench/assets` are source-only test images.

## Models obtained separately

The catalog links to generation models, encoders, adapters and LoRAs. Check each publisher’s terms before use, conversion, merging or redistribution. For example, [IP-Adapter FaceID](https://huggingface.co/h94/IP-Adapter-FaceID#non-commercial-use) and [InsightFace pretrained models](https://github.com/deepinsight/insightface#license) have non-commercial research restrictions. [FLUX.2 Klein 9B FP8](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-fp8) uses the FLUX Non-Commercial License. The app’s GPL does not grant rights to downloaded weights.
