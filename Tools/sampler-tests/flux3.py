"""Compare the same FLUX 3 graph on ComfyUI and the built Swift app, sequentially.

First run with --comfy PORT --output COMFY_OUTPUT --results DIR on a local
ComfyUI that sees the three files. Stop ComfyUI to free memory, then run with
--models MODEL_ROOT --results DIR. The second pass starts a disposable Swift
server. Requires Pillow and NumPy. No downloads.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
from PIL import Image

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / "nodebench"))
from nodebench import run

CHECKPOINT = "flux3-image-klein-bf16.safetensors"
INT8 = "flux3-image-klein-int8-convrot.safetensors"
TEXT = "qwen3vl_4b_fp8_scaled.safetensors"
VAE = "flux2-vae.safetensors"
FOX = ("A red fox sitting on a mossy stone in a misty pine forest, looking at the camera. "
       "Soft morning light, fine fur, natural wildlife photography.")
TRAM = ("An old yellow tram crossing a rain-soaked street in Lisbon, blue tiled facades, reflections in the road. "
        "Warm evening light, 35mm street photography.")
HARBOR = ("A wide cinematic photograph of a tiny fishing harbor in the north of Scotland in late summer. "
          "On the left, a red wooden boat is tied to a stone pier with a thick coil of weathered rope. "
          "On the right, a white lighthouse stands on a rocky breakwater. A few gulls circle overhead. "
          "Low golden sunlight catches the ripples on the surface of the water. Dark clouds above the distant hills. "
          "Natural colors, fine detail, shot on film.")
CASES = {"fox": (512, 512, 12842, FOX), "fox1024": (1024, 1024, 12842, FOX),
         "tram": (512, 512, 7263, TRAM), "harbor": (640, 384, 43121, HARBOR)}


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def graph(label, universal=False, checkpoint=CHECKPOINT):
    width, height, seed, prompt = CASES[label]
    common = dict(positive=["4", 0], negative=["4", 0], latent_image=["5", 0], seed=seed, steps=16,
                  cfg=1., sampler_name="euler", scheduler="simple", denoise=1.)
    g = {
        "1": node("UNETLoader", unet_name=checkpoint, weight_dtype="default"),
        "2": node("CLIPLoader", clip_name=TEXT, type="flux3", device="default"),
        "3": node("VAELoader", vae_name=VAE),
        "4": node("CLIPTextEncode", clip=["2", 0], text=prompt),
        "5": node("EmptyFlux2LatentImage", width=width, height=height, batch_size=1),
        "6": node("KSampler", model=["1", 0], **common),
        "7": node("VAEDecode", samples=["6", 0], vae=["3", 0]),
        "8": node("SaveImage", images=["7", 0], filename_prefix=label),
    }
    if universal:
        g["1"] = node("SDMLX_CheckpointLoader", ckpt_name="diffusion_models/" + checkpoint,
                      memory_assist="auto", source_contract="auto")
        del g["2"], g["3"], g["7"]
        g["4"] = node("SDMLX_CLIPTextEncode", mlx_clip=["1", 1], text=prompt)
        g["5"]["class_type"] = "EmptyLatentImage"
        g["6"] = node("SDMLX_KSampler", sdmlx_model=["1", 0], mlx_vae=["1", 2], force_no_cfg=False,
                      speed_patch="None", patch_strength=1., spectrum_acceleration="off", preview=False, **common)
        g["8"]["inputs"]["images"] = ["6", 0]
    return g


def render(label, port, output, folder, universal=False, checkpoint=CHECKPOINT):
    g = graph(label, universal, checkpoint)
    start = time.monotonic()
    status, error, out = run(g, port, timeout=3600)
    assert status == "success", (label, status, error)
    elapsed = time.monotonic() - start
    f = out["8"]["images"][0]
    name = "universal" if universal else label
    dest = folder / (name + ".png")
    shutil.copyfile(output / f["subfolder"] / f["filename"], dest)
    with Image.open(dest) as im:
        assert im.size == CASES[label][:2]
        a = np.array(im.convert("RGB"), dtype=float)
    assert a.std() > 5, "Flat image"
    (folder / (name + ".json")).write_text(json.dumps(g, indent=2))
    print(name, round(elapsed, 2), "s", flush=True)
    return a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--comfy", type=int)
    source.add_argument("--models", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    args = parser.parse_args()
    folder = args.results / ("comfy" if args.comfy else "swift")
    folder.mkdir(exist_ok=True, parents=True)
    if args.comfy:
        if not args.output:
            parser.error("--comfy requires --output")
        for label in args.cases:
            render(label, args.comfy, args.output, folder)
        return
    sys.path.insert(0, str(TOOLS / "model-catalog"))
    from test_detection import server
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        os.environ["COMFYSWIFT_APP_DATA"] = str(root / "app")
        for sub in ("app", "models", "input", "output"):
            (root / sub).mkdir()
        with server(root, [args.models.resolve()]) as get:
            items = get("comfyswift/models?ids=flux3_distilled_bf16,qwen3vl_4b,flux2_vae")["items"]
            assert len(items) == 3 and all(i["installed"] for i in items), items
            for label in args.cases:
                ref = args.results / "comfy" / label
                assert json.loads(ref.with_suffix(".json").read_text()) == graph(label)
                log = root / "server.log"
                offset = log.stat().st_size
                a = render(label, 8197, root / "output", folder)
                for line in log.read_bytes()[offset:].decode().splitlines():
                    if "Prompt executed in" in line or "Text (flux3)" in line:
                        print(line)
                with Image.open(ref.with_suffix(".png")) as im:
                    b = np.array(im.convert("RGB"), dtype=float)
                mae = np.abs(a - b).mean()
                corr = np.corrcoef(a.ravel(), b.ravel())[0, 1]
                print("RGB MAE", mae, "correlation", corr)
                # Catch gross mismatches while allowing precision differences between MPS and MLX.
                assert corr > 0.9 and mae < 10, (label, mae, corr)
                if label == "fox":
                    auto = render(label, 8197, root / "output", folder, universal=True)
                    assert np.array_equal(a, auto), "Different output from Universal Loader"


if __name__ == "__main__":
    main()
