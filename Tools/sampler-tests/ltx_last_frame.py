"""Integration test for the LTX sampler's last_frame output after make-app.sh.

Run with an isolated output directory, a configured model root and a distilled
LTX checkpoint name relative to the model root (including diffusion_models/).
Requires Pillow, numpy, Gemma 3 and the LTX spatial upscaler.
"""
import argparse
import os
from pathlib import Path
import sys

from PIL import Image
import numpy as np

tools = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(tools / "nodebench"), str(tools / "model-catalog")]
from nodebench import run
from test_detection import server


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def graph(model, encoder):
    prompt = "A yellow sailboat glides across a blue alpine lake. Bright daylight, steady camera."
    g = {
        "1": node("SDMLX_CheckpointLoader", ckpt_name=model, memory_assist="auto", source_contract="auto"),
        "2": node("SDMLX_CLIPLoader", text_encoder_name=encoder, type="ltx2"),
        "3": node("SDMLX_CLIPTextEncode", mlx_clip=["2", 0], text=prompt),
    }
    for i, label in enumerate(["first", "continuation"]):
        cond, sampler = str(4+i*4), str(5+i*4)
        g[cond] = node("SDMLX_LTX2Conditioning", positive=["3", 0], width=384, height=256,
                       frames=9, frame_rate=24., image_strength=1.)
        if i:
            g[cond]["inputs"]["image"] = ["5", 3]
        g[sampler] = node("SDMLXLTX2Sampler", sdmlx_model=["1", 0], positive=[cond, 0],
                          negative=[cond, 1], latent_image=[cond, 2], mlx_vae=["1", 2], seed=42+i,
                          sampling_mode="distilled", steps=30, cfg_scale=3., stg_scale=1., preview=False)
        g[str(6+i*4)] = node("SaveImage", images=[sampler, 0], filename_prefix=label)
        g[str(7+i*4)] = node("SaveImage", images=[sampler, 3], filename_prefix=label+"-last")
    g["12"] = node("CreateVideo", images=["5", 0], audio=["5", 1], fps=24.)
    g["13"] = node("SaveVideo", video=["12", 0], filename_prefix="first-video")
    return g


def check(args):
    d = args.output.resolve()
    d.mkdir(parents=True, exist_ok=False)
    # The app normally creates both temp subdirectories before launching the server.
    for name in ("app/temp/previews", "app/temp/video", "models", "input", "output"):
        (d / name).mkdir(parents=True)
    os.environ.update(COMFYSWIFT_APP_DATA=str(d / "app"), COMFYSWIFT_INT8_GPU="all", COMFYSWIFT_ANE="0")
    with server(d, [args.models.resolve()], port=args.port) as get:
        info = get("object_info/SDMLXLTX2Sampler")["SDMLXLTX2Sampler"]
        assert info["output_name"] == ["frames", "audio", "latent", "last_frame"]
        assert info["output"] == ["IMAGE", "AUDIO", "LATENT", "IMAGE"]
        status, error, out = run(graph(args.checkpoint, args.encoder), args.port, timeout=420)
        assert status == "success", (status, error)

        def path(item):
            return d / "output" / item["subfolder"] / item["filename"]

        def pixels(item):
            with Image.open(path(item)) as image:
                assert image.size == (384, 256)
                return np.asarray(image.convert("RGB"))

        for batch, single in [("6", "7"), ("10", "11")]:
            frames, last = out[batch]["images"], out[single]["images"]
            assert len(frames) == 9 and len(last) == 1
            np.testing.assert_array_equal(pixels(frames[-1]), pixels(last[0]))
            assert not np.array_equal(pixels(frames[0]), pixels(last[0]))
        assert path(out["13"]["images"][0]).stat().st_size > 0
        print("PASS both clips, two exact final images, image conditioning and video export")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--encoder", default="sdmlx/text_encoders/gemma-3-12b-it-4bit.sdmlx")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--port", type=int, default=8197)
    check(p.parse_args())
