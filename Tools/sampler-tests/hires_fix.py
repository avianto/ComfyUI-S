"""Run Hires Fix on SDXL, MOSS Image and Krea 2 after make-app.sh.

Pass one or more local model roots. Checkpoint names use the Universal Loader menu.
"""
import argparse
import os
from pathlib import Path
import tempfile

from PIL import Image

from krea_turbo import HIRES, RELEASE, graph, run, server


def check(root, get, args):
    menu = get("object_info/SDMLX_CheckpointLoader")["SDMLX_CheckpointLoader"]["input"]["required"]["ckpt_name"]
    families = menu[1]["sdmlxPackageFamilies"]
    for family, checkpoint in [("sdxl", args.sdxl), ("moss-image", args.moss), ("krea2", args.krea)]:
        assert families.get(checkpoint) == family, (checkpoint, families.get(checkpoint))

        def render(kind=RELEASE, *, width=272, height=208, empty_mask=False, oversized=False, **options):
            prompt = graph(checkpoint, kind, .15, 1)
            inputs = prompt["5"]["inputs"]
            if not empty_mask:
                del inputs["denoise_mask"]
            inputs.update(custom_size=True, custom_width=width, custom_height=height)
            inputs.update(options)
            status, error, out = run(prompt, args.port)
            if oversized:
                assert status == "error" and "4.5 MP" in error, (family, status, error)
                return
            assert status == "success", (family, kind, status, error)
            f = out["6"]["images"][0]
            with Image.open(root / "output" / f["subfolder"] / f["filename"]) as img:
                assert img.size == (width, height), (family, img.size)
                return img.convert("RGB").tobytes()

        base = render()
        assert base == render(HIRES, krea2_mode="Standard")
        assert base == render(empty_mask=True)
        assert base != render(resize_method="bicubic")
        assert base != render(resize_method="bilinear")
        # 1.5 times 192 x 144 gives 288 x 216, rounded to the next grid line.
        render(width=288, height=224, custom_size=False, scale_factor=1.5)
        # 528 is one 16-pixel grid cell wider than the decode tile.
        render(width=528, decode_mode="tiled")
        render(width=3072, height=2048, oversized=True)
        print(f"{family} passed. Standard, empty mask, resize, grid, tiled decode and size limit.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--sdxl", default="sd_xl_base_1.0.safetensors")
    parser.add_argument("--moss", default="diffusion_models/moss_image_sft_bf16.safetensors")
    parser.add_argument("--krea", default="diffusion_models/krea2_turbo_int8_convrot.safetensors")
    parser.add_argument("--port", type=int, default=8197)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        os.environ["COMFYSWIFT_APP_DATA"] = str(root / "app")
        for folder in ("app", "models", "input", "output"):
            (root / folder).mkdir()
        # Opaque, high-contrast edges reveal ignored interpolation choices.
        img = Image.new("RGB", (192, 144))
        img.putdata([(x % 256, (x * 7) % 256, (x * 11) % 256) for x in range(192 * 144)])
        img.save(root / "input/test.png")
        with server(root, [p.resolve() for p in args.models], port=args.port) as get:
            check(root, get, args)
