"""Isolated MOSS smoke test. Supply the original SFT, DMD Latest, matching merge,
MOSS encoder and VAE. Verifies the RAM merge against a permanent conversion."""
import argparse
import os
import time
from pathlib import Path
from urllib.parse import quote
import numpy as np
from PIL import Image
from ltx_last_frame import server, node, run


def check(args):
    d = args.output.resolve()
    d.mkdir(parents=True, exist_ok=False)
    for name in ("app/temp/previews", "app/temp/video", "models/diffusion_models",
                 "models/loras", "models/text_encoders", "models/vae", "input", "output"):
        (d / name).mkdir(parents=True)
    latest = "MOSS_Image_SFT_8_steps_dmd_Latest.safetensors"
    base = "diffusion_models/moss_image_sft_bf16.safetensors"
    merged = "diffusion_models/baked.safetensors"
    for rel, f in [(base, args.source), (merged, args.merged), ("loras/" + latest, args.lora),
                   ("text_encoders/mossImage_sft_txt_int8.safetensors", args.encoder),
                   ("vae/moss_image_small_vae.safetensors", args.vae)]:
        (d / "models" / rel).symlink_to(f.resolve(strict=True))
    os.environ.update(COMFYSWIFT_APP_DATA=str(d / "app"), COMFYSWIFT_INT8_GPU="all" if args.mode == "int8" else "0",
                      COMFYSWIFT_ANE="0.5" if args.ane else "0", COMFYSWIFT_MOSS_SPEED_CACHE="1")
    expected_merge = "preparing FP32 merge to " + ("BF16" if args.mode == "bf16" else "INT8 ConvRot Full")
    side = 512 if args.ane else 384  # ANE needs at least 1024 tokens.
    graph = {
        "1": node("SDMLX_CheckpointLoader", ckpt_name=base, memory_assist="auto", source_contract="auto"),
        "2": node("SDMLX_CLIPTextEncode", mlx_clip=["8", 1], text="A red fox on a mossy stone in a pine forest."),
        "3": node("SDMLX_CLIPTextEncode", mlx_clip=["8", 1], text=""),
        "4": node("EmptyLatentImage", width=side, height=side, batch_size=1),
        "5": node("SDMLX_KSampler", sdmlx_model=["8", 0], mlx_vae=["1", 2], positive=["2", 0],
                  negative=["3", 0], latent_image=["4", 0], seed=12842, steps=8, cfg=1., sampler_name="euler",
                  scheduler="moss", force_no_cfg=False, denoise=1., speed_patch="None", patch_strength=1.,
                  spectrum_acceleration="off", preview=False),
        "6": node("SDMLX_VAEDecode", mlx_latent=["5", 1], mlx_vae=["1", 2]),
        "7": node("SaveImage", images=["6", 0], filename_prefix="cache"),
        "8": node("SDMLX_LoraLoader", sdmlx_model=["1", 0], mlx_clip=["1", 1],
                  lora_name=latest, strength=1., enabled=True),
    }
    with server(d, port=args.port) as get:
        def included(path):
            status = get("comfyswift/models?ids=moss_sft,moss_dmd8&moss=" + quote(path, safe=""))
            return next(i for i in status["items"] if i["id"] == "moss_dmd8").get("included", False)
        assert not included(base) and included(merged)
        def sample(label, checkpoint=base, strength=1., dropdown=False, expected=None):
            graph["1"]["inputs"]["ckpt_name"] = checkpoint
            graph["7"]["inputs"]["filename_prefix"] = label
            graph["8"]["inputs"].update(enabled=bool(strength) and not dropdown, strength=strength)
            graph["5"]["inputs"]["speed_patch"] = "MOSS Image SFT / DMD Latest (8-step)" if dropdown else "None"
            offset = (d/"server.log").stat().st_size
            start = time.monotonic()
            status, error, out = run(graph, args.port, timeout=180)
            print(label, status, error, round(time.monotonic() - start, 2), flush=True)
            assert status == "success", (d/"server.log").read_text()[-1200:]
            if expected:
                assert expected in (d/"server.log").read_bytes()[offset:].decode(), expected
            image = out["7"]["images"][0]
            with Image.open(d/"output"/image["subfolder"]/image["filename"]) as im:
                return np.array(im.convert("RGB"))
        cold = sample("cold", expected=expected_merge)
        warm = sample("warm", dropdown=True, expected="cache hit")
        np.testing.assert_array_equal(cold, warm)
        changed = sample("strength", strength=.65, expected=expected_merge)
        assert not np.array_equal(cold, changed)
        clean = sample("plain", strength=0)
        assert not np.array_equal(clean, changed)
        permanent = sample("permanent", merged, expected="already merged")
        np.testing.assert_array_equal(cold, permanent)
        # A different unused strength avoids hitting the generic sampler result cache.
        graph["5"]["inputs"]["patch_strength"] = .9
        np.testing.assert_array_equal(clean, sample("restored", strength=0))
        assert not [p for p in d.rglob("*.safetensors") if not p.is_symlink()]
        assert "Neural Engine off:" not in (d/"server.log").read_text()
        print("PASS MOSS Fast, cache reuse, strength change, restore, switched model and merged DMD")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["source", "merged", "lora", "encoder", "vae", "output"]:
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--mode", choices=("bf16", "int8"), default="int8")
    p.add_argument("--ane", action="store_true", help="Exercise Neural Engine buffers on M1–M4")
    p.add_argument("--port", type=int, default=8197)
    check(p.parse_args())
