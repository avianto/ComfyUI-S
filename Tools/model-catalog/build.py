#!/usr/bin/env python3
"""Builds Resources/models.json: the models the app can download, with fixed revision, size and SHA-256 from Hugging Face.

  python3 -I Tools/model-catalog/build.py

Every entry: id -> title, dir (below the models folder), files [{name, url, size, sha256}], license, page, gated (needs a Hugging
Face sign-in: the app then shows the page instead of downloading), setup (offered by the setup assistant).
Single file:  "repo" + "path" (+ "name" when the file should be called differently)
Folder:       "repo" + "folder" (name of the folder below dir) + "only" (files of the repo; default all)
"""
import hashlib, json, os, re, urllib.request

HF = "https://huggingface.co"
Z, K4, K9 = "Comfy-Org/z_image_turbo", "Comfy-Org/flux2-klein-4B", "Comfy-Org/flux2-klein-9B"
KR, MO, QW = "Comfy-Org/Krea-2", "Comfy-Org/MOSS-Image", "Comfy-Org/Qwen-Image-2.1"
H3, IDE, LTX = "Comfy-Org/MiniMax-H3-Image", "ideogram-ai/Ideogram-4.6-dev-Comfy", "dgrauet/ltx-2.3-mlx-q8"
PATCH = "elef4nt/sdmlx-acceleration-patches"

LTX_SKIP = ["ltx-2.3-22b-distilled-lora-384.safetensors", "ltx-2.3-22b-distilled-lora-384-1.1.safetensors", "spatial_upscaler_x1_5_v1_0.safetensors",
            "temporal_upscaler_x2_v1_0.safetensors", "transformer-distilled.safetensors"]

def f(title, dir, repo, path, license, **kw): return dict(title=title, dir=dir, repo=repo, path=path, license=license, **kw)
def folder(title, dir, name, repo, license, **kw): return dict(title=title, dir=dir, folder=name, repo=repo, license=license, **kw)
def patch(title, name, license): return folder(title, "SDMLX/AccelerationPatches", name, PATCH, license, sub=name)

ENTRIES = {
    # setup assistant: one file is enough for SDXL
    "sdxl_juggernaut": f("Juggernaut XL v9", "checkpoints", "RunDiffusion/Juggernaut-XL-v9", "Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors",
                         "CreativeML OpenRAIL-M", setup="Popular photorealistic model"),
    "sdxl_realvis": f("RealVisXL 5.0", "checkpoints", "SG161222/RealVisXL_V5.0", "RealVisXL_V5.0_fp16.safetensors", "OpenRAIL++",
                      setup="Photorealistic people and scenes"),
    "sdxl_base": f("SDXL Base 1.0", "checkpoints", "stabilityai/stable-diffusion-xl-base-1.0", "sd_xl_base_1.0.safetensors", "OpenRAIL++",
                   setup="Versatile base model from Stability AI"),
    # SDXL adapters are optional template downloads, never bundled with the app.
    "sdxl_faceid_plusv2": f("IP-Adapter FaceID Plus V2 SDXL", "ipadapter", "h94/IP-Adapter-FaceID",
                             "ip-adapter-faceid-plusv2_sdxl.bin", "Non-commercial research only"),
    "sdxl_vision_h": f("CLIP Vision ViT-H/14", "clip_vision", "h94/IP-Adapter", "models/image_encoder/model.safetensors",
                        "Apache 2.0", name="CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"),
    "insightface_buffalo_l": folder("InsightFace buffalo_l (detection and recognition)", "insightface/models", "buffalo_l",
                                    "public-data/insightface", "Non-commercial research only", sub="models/buffalo_l",
                                    only=["det_10g.onnx", "w600k_r50.onnx"]),
    "sdxl_union_promax": f("ControlNet Union ProMax SDXL", "controlnet", "xinsir/controlnet-union-sdxl-1.0",
                            "diffusion_pytorch_model_promax.safetensors", "Apache 2.0",
                            name="xinsir-controlnet-union-sdxl-1.0-promax.safetensors"),
    "patch_dmd2": patch("DMD2 acceleration for SDXL", "dmd2_sdxl_4step_lora_fp16.sdmlxpatch", "CC BY-NC 4.0 (non-commercial)"),
    "patch_lightning8": patch("Lightning acceleration for SDXL (8 steps)", "sdxl_lightning_8step_lora.sdmlxpatch", "OpenRAIL++"),
    # Z-Image, FLUX.2 [klein]
    "zimage_turbo": f("Z-Image Turbo", "diffusion_models", Z, "split_files/diffusion_models/z_image_turbo_bf16.safetensors", "Apache 2.0"),
    "qwen3_4b": f("Text-Encoder Qwen3 4B", "text_encoders", Z, "split_files/text_encoders/qwen_3_4b.safetensors", "Apache 2.0"),
    "flux_vae": f("FLUX-VAE", "vae", Z, "split_files/vae/ae.safetensors", "Apache 2.0"),
    "klein4b": f("FLUX.2 [klein] 4B", "diffusion_models", K4, "split_files/diffusion_models/flux-2-klein-4b.safetensors", "Apache 2.0"),
    "klein9b": f("FLUX.2 [klein] 9B", "diffusion_models", "black-forest-labs/FLUX.2-klein-9b-fp8", "flux-2-klein-9b-fp8.safetensors", "FLUX Non-Commercial"),
    "klein9b_kv": f("FLUX.2 [klein] 9B KV", "diffusion_models", "black-forest-labs/FLUX.2-klein-9b-kv-fp8", "flux-2-klein-9b-kv-fp8.safetensors", "FLUX Non-Commercial"),
    "qwen3_8b": f("Text-Encoder Qwen3 8B", "text_encoders", K9, "split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors", "Apache 2.0"),
    "flux2_small_vae": f("FLUX.2-VAE (small decoder)", "vae", "black-forest-labs/FLUX.2-small-decoder", "full_encoder_small_decoder.safetensors", "Apache 2.0"),
    "flux2_vae": f("FLUX.2-VAE", "vae", K4, "split_files/vae/flux2-vae.safetensors", "Apache 2.0"),
    # Krea 2
    "krea2_turbo": f("Krea 2 Turbo", "diffusion_models", KR, "diffusion_models/krea2_turbo_int8_convrot.safetensors", "Krea 2 Community License"),
    "qwen3vl_4b": f("Text-Encoder Qwen3-VL 4B", "text_encoders", KR, "text_encoders/qwen3vl_4b_fp8_scaled.safetensors", "Apache 2.0"),
    "qwen_vae": f("Qwen-Image-VAE", "vae", KR, "vae/qwen_image_vae.safetensors", "Apache 2.0"),
    "krea2_general_v2": f("Krea 2 General Edit V2 (LoRA)", "loras/Krea2", "conradlocke/krea2-identity-edit", "krea2_general_edit_v2.safetensors", "Free for personal use, permission required for commercial use"),
    "krea2_identity_v2": f("Krea 2 Identity Edit V2 (LoRA)", "loras/Krea2", "conradlocke/krea2-identity-edit", "krea2_identity_edit_v2.safetensors", "Free for personal use, permission required for commercial use"),
    "krea2_identity_v12": f("Krea 2 Identity Edit 1.2 (LoRA)", "loras/Krea2", "conradlocke/krea2-identity-edit", "krea2_identity_edit_v1_2.safetensors", "See model page"),
    "krea2_anypaint": f("Krea 2 AnyPaint (LoRA)", "loras/Krea2", "yijunwang2/krea2-anypaint", "krea2_anypaint_rank32.safetensors", "See model page"),
    "krea2_inpaint": f("Krea 2 Inpaint Edit (LoRA)", "loras/Krea2", "Cierpliwy/krea2-inpaint-edit", "krea2_inpaint_edit_v2_17500.safetensors", "See model page"),
    # MOSS Image
    "moss_sft": f("MOSS Image SFT", "diffusion_models", MO, "diffusion_models/moss_image_sft_bf16.safetensors", "Apache 2.0"),
    "moss_te": f("Text-Encoder Qwen3.5 9B (MOSS)", "text_encoders", MO, "text_encoders/qwen3.5_9b_int8_convrot.safetensors", "Apache 2.0"),
    "moss_vae": f("MOSS-VAE", "vae", MO, "vae/flux2-vae_small.safetensors", "Apache 2.0"),
    "moss_dmd8": f("MOSS DMD Latest, 8 steps (LoRA)", "loras", "lodestones/MOSS-Image-SFT-8-steps-dmd", "lora_latest.safetensors", "Apache 2.0", name="MOSS_Image_SFT_8_steps_dmd_Latest.safetensors"),
    # Qwen Image 2.1
    "qwen21": f("Qwen Image 2.1", "diffusion_models", QW, "diffusion_models/qwen_image_2.1_bf16.safetensors", "See model page"),
    "qwen3vl_8b": f("Text-Encoder Qwen3-VL 8B", "text_encoders", QW, "text_encoders/qwen3vl_8b_bf16.safetensors", "Apache 2.0"),
    "qwen21_vae": f("Qwen-Image-2.1-VAE", "vae", QW, "vae/qwen_image_2.1_vae_bf16.safetensors", "See model page"),
    # Ideogram 4.6, MiniMax H3 Image
    "ideogram46": f("Ideogram 4.6 [dev]", "diffusion_models/Ideogram 4.6", IDE, "diffusion_models/ideogram_4.6_int8_convrot.safetensors", "Ideogram Non-Commercial"),
    "ideogram46_magic": f("Ideogram 4.6 Magic Prompt (LoRA)", "loras/Ideogram 4.6", IDE, "loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors", "Ideogram Non-Commercial"),
    "h3_image": f("MiniMax H3 Image", "diffusion_models/MiniMax H3", H3, "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors", "See model page"),
    "h3_te": f("MiniMax H3 Image text encoder", "text_encoders", H3, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "See model page"),
    "h3_vae": f("MiniMax-H3-VAE", "vae", H3, "vae/minimax_h3_image_vae_fp16.safetensors", "See model page"),
    # LTX-2.3: distilled and dev are two packages (a package holds one transformer); what both share is copied, not loaded twice
    "ltx23": folder("LTX-2.3 (Video, 8-bit MLX)", "SDMLX/LTX-2.3", "ltx-2.3-mlx-q8.sdmlx", LTX, "LTX-2 Community License", skip=LTX_SKIP + ["transformer-dev.safetensors"]),
    "ltx23_dev": folder("LTX-2.3 Dev (Video, 8-bit MLX)", "SDMLX/LTX-2.3", "ltx-2.3-dev-mlx-q8.sdmlx", LTX, "LTX-2 Community License", skip=LTX_SKIP + ["transformer-distilled-1.1.safetensors"]),
    "gemma3": folder("Text-Encoder Gemma 3 12B (4 Bit)", "SDMLX/text_encoders", "gemma-3-12b-it-4bit.sdmlx", "mlx-community/gemma-3-12b-it-4bit", "Gemma Terms of Use"),
    "ltx23_distill_lora": f("LTX-2.3 Distilled-LoRA 1.1", "loras/LTX", "Lightricks/LTX-2.3", "ltx-2.3-22b-distilled-lora-384-1.1.safetensors", "LTX-2 Community License"),
    "ltx23_faceid": f("LTX-2.3 Best FaceID (LoRA)", "loras/LTX", "Alissonerdx/LTX-Best-Face-ID", "Best_FaceID_v1.0_LoRA.safetensors", "See model page"),
    "rife": folder("RIFE 4.25 (frame interpolation)", "rife", "RIFE-4.25", "mlx-community/RIFE-4.25", "MIT"),
    # tools
    "sam2_large": folder("SAM 2.1 (Object Selection)", "sam2", "coreml-sam2.1-large", "apple/coreml-sam2.1-large", "Apache 2.0"),
    # FLUX 3 uses the full FLUX.2 VAE and the same Qwen3-VL 4B encoder as Krea 2.
    "flux3_distilled_bf16": f("FLUX 3 Image Klein Distilled BF16", "diffusion_models",
                              "black-forest-labs/flux-3-image-klein-comfy",
                              "diffusion_models/flux3-image-klein-bf16.safetensors", "FLUX Kommunity License"),
    "flux3_distilled_int8": f("FLUX 3 Image Klein Distilled INT8 ConvRot", "diffusion_models",
                              "black-forest-labs/flux-3-image-klein-comfy",
                              "diffusion_models/flux3-image-klein-int8-convrot.safetensors", "FLUX Kommunity License"),
}

def api(path):
    req = urllib.request.Request(f"{HF}/api/models/{path}", headers={"User-Agent": "model-catalog-check"})
    return json.load(urllib.request.urlopen(req, timeout=60))

cache = {}
def repo(r):
    if r not in cache:
        info = api(r)
        cache[r] = (info["sha"], bool(info.get("gated")), {x["path"]: x for x in api(f"{r}/tree/{info['sha']}?recursive=true") if x["type"] == "file"})
    return cache[r]

# Small Git files have no LFS checksum. Hash the pinned file directly, once per URL.
hashes = {}
def checksum(url, entry, gated):
    oid = (entry.get("lfs") or {}).get("oid") or ""
    if re.fullmatch(r"[a-fA-F0-9]{64}", oid):
        return oid.lower()
    if gated:
        return None
    if entry["size"] > 8 * 1024 * 1024:
        raise ValueError(f"Missing SHA-256 for large file {url}")
    if url not in hashes:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read(entry["size"] + 1)
        if len(data) != entry["size"]:
            raise ValueError(f"Unexpected size for {url}")
        hashes[url] = hashlib.sha256(data).hexdigest()
    return hashes[url]

out = {}
for id, e in ENTRIES.items():
    sha, gated, files = repo(e["repo"])
    if "path" in e:
        names = {e["path"]: e.get("name", os.path.basename(e["path"]))}
        dir = e["dir"]
    else:
        sub = e["sub"] + "/" if "sub" in e else ""
        names = {p: p[len(sub):] for p in files if p.startswith(sub) and not os.path.basename(p).startswith(".")}
        if "only" in e: names = {p: n for p, n in names.items() if n in e["only"]}
        names = {p: n for p, n in names.items() if n not in e.get("skip", []) and not n.endswith((".md", ".png", ".jpg", ".pdf", ".mp4")) or n in ("LICENSE.md",)}
        dir = f"{e['dir']}/{e['folder']}"
    assert names, id
    item = {"title": e["title"], "dir": dir, "license": e["license"], "page": f"{HF}/{e['repo']}", "gated": gated, "folder": "folder" in e, "files": []}
    if "setup" in e: item["setup"] = e["setup"]
    for p, n in sorted(names.items()):
        x = files[p]
        url = f"{HF}/{e['repo']}/resolve/{sha}/" + urllib.request.quote(p)
        item["files"].append({"name": n, "url": url, "size": x["size"], "sha256": checksum(url, x, gated)})
    item["size"] = sum(x["size"] for x in item["files"])
    out[id] = item
    print(f"{id:22} {item['size'] / 1e9:6.1f} GB  {'GATED ' if gated else ''}{dir}  ({len(item['files'])} files)")

here = os.path.dirname(os.path.abspath(__file__))
json.dump(out, open(os.path.join(here, "..", "..", "Resources", "models.json"), "w"), ensure_ascii=False, indent=1)
