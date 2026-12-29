"""After make-app.sh, run with Python 3 and Pillow. Pass a model root containing
Krea 2 Turbo, its text encoder and VAE. Uses a disposable server and no downloads.
"""
import argparse
import os
from pathlib import Path
import sys
import tempfile

from PIL import Image, ImageDraw

TOOLS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TOOLS / "model-catalog"), str(TOOLS / "nodebench")]
from test_detection import server
from nodebench import run

MODE = "krea2_mode"
FLAG = "krea2_turbo_fixed_steps"
HIRES, TILED, DETAIL = "SDMLX_HiresFix", "SDMLX_TiledUpscale", "SDMLX_InpaintDetailer"


def node(cls, **args):
    return {"class_type": cls, "inputs": args}


def graph(checkpoint, kind, denoise, steps, fixed=None):
    g = {
        "1": node("SDMLX_CheckpointLoader", ckpt_name=checkpoint, memory_assist="auto", source_contract="auto"),
        "2": node("LoadImage", image="test.png"),
        "3": node("SDMLX_CLIPTextEncode", mlx_clip=["1", 1], text="A smooth green leaf"),
        "4": node("SDMLX_CLIPTextEncode", mlx_clip=["1", 1], text=""),
        "6": node("SaveImage", images=["5", 0], filename_prefix="turbo"),
    }
    opts = dict(mlx_model=["1", 0], mlx_vae=["1", 2], image=["2", 0], positive=["3", 0], negative=["4", 0],
                seed=12842, steps=steps, denoise=denoise, cfg=1., sampler_name="euler", scheduler="simple",
                speed_patch="None", patch_strength=1., force_no_cfg=False, resize_method="lanczos", preview=False)
    if kind == HIRES:
        opts.update(scale_factor=1., custom_size=False, custom_width=128, custom_height=128,
                    decode_mode="full", decode_tile_size=512, decode_overlap=128)
    elif kind == TILED:
        opts.update(scale="custom", custom_width=128, custom_height=128, tile_size=512, tile_overlap=64,
                    tile_control_strength=0., max_megapixels=1.)
    else:
        opts.update(mask=["2", 1], crop=1.5, megapixels=0., guide_size=128, guide_size_for=False,
                    max_size=128, max_megapixels=1., grow_mask=0, soft_mask=4, edge_shift=0.,
                    soft_mask_strength=1. if fixed else 0., crop_blend=0, spectrum_acceleration="off")
    if isinstance(fixed, str):
        opts[MODE] = fixed
    elif fixed is not None:
        opts[FLAG] = fixed
    if fixed and fixed != "Standard":
        # Deliberately conflicting settings must not change the fixed schedule.
        g["7"] = node("SDMLX_SamplerZoo", sampler_name="lcm", scheduler="karras")
        opts.update(sampler_zoo=["7", 0], sampler_name="lcm", scheduler="karras")
        if kind != DETAIL:
            opts.update(denoise_mask=["2", 1], denoise_min=0., detail_steps=5)
    elif kind != DETAIL:
        opts.update(denoise_mask=["2", 1], denoise_min=0., detail_steps=0)
    g["5"] = node(kind, **opts)
    return g


def check(root, get, args):
    for kind in (HIRES, TILED, DETAIL, "SDMLX_KSampler"):
        info = get("object_info/" + kind)[kind]
        optional = info["input"]["optional"]
        if kind in (HIRES, "SDMLX_KSampler"):
            assert MODE not in optional
        else:
            assert info["input_order"]["optional"][-1] == MODE
            assert optional[MODE][1]["default"] == "Standard"
            assert optional[MODE][0] == ["Standard", "Turbo Fixed", "Turbo Adaptive"]

    def pixels(kind, d, steps, fixed=None):
        status, error, out = run(graph(args.checkpoint, kind, d, steps, fixed), args.port)
        assert status == "success", (kind, d, status, error)
        f = out["6"]["images"][0]
        with Image.open(root / "output" / f["subfolder"] / f["filename"]) as img:
            return img.convert("RGB").tobytes()

    # With d = n/8 the legacy path builds exactly eight sigmas and keeps n.
    # This gives an independent reference including noise scaling and mask handling.
    for kind, d, n in [(TILED, 0., 0), (TILED, .15, 1), (TILED, .25, 2),
                       (DETAIL, .15, 1), (TILED, .5, 4), (TILED, 1., 8)]:
        expected = pixels(kind, n / 8, max(n, 1))
        actual = pixels(kind, d, 19, "Turbo Fixed")
        assert actual == expected, (kind, d, n)
        print(kind, d, n, "steps match reference", flush=True)
    assert pixels(HIRES, .15, 3) == pixels(HIRES, .15, 3, "Standard")
    assert pixels(TILED, .15, 3) == pixels(TILED, .15, 3, False)
    assert pixels(TILED, .15, 3, True) == pixels(TILED, .15, 3, "Turbo Fixed")
    for kind in (DETAIL, TILED):
        one = pixels(kind, .15, 1, "Turbo Adaptive")
        assert one == pixels(kind, .15, 1)
        eight = pixels(kind, .15, 8, "Turbo Adaptive")
        assert eight != one
        assert eight != pixels(kind, .15, 8, "Turbo Fixed")
        print(kind, "Adaptive at 1 and 8 steps passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("--checkpoint", default="diffusion_models/krea2_turbo_int8_convrot.safetensors")
    parser.add_argument("--port", type=int, default=8196)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        os.environ["COMFYSWIFT_APP_DATA"] = str(root / "app")
        for folder in ("app", "models", "input", "output"):
            (root / folder).mkdir()
        im = Image.new("RGBA", (128, 128), (58, 140, 50, 255))
        ImageDraw.Draw(im).ellipse((20, 20, 107, 107), fill=(120, 157, 41, 0))
        im.save(root / "input/test.png")
        with server(root, [args.models.resolve()], port=args.port) as get:
            check(root, get, args)
