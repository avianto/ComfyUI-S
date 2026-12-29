"""After make-app.sh, test an RGB SPAN checkpoint against Spandrel and export a tiled video.

Run in a ComfyUI environment with PyAV, Pillow, NumPy, torch and Spandrel.
"""
import argparse
import os
import shutil
from pathlib import Path
import tempfile

import av
import numpy as np
from PIL import Image
from spandrel import ModelLoader
import torch

from ltx_last_frame import node, run, server, tools


def check(model, port, d):
    for name in ("app/temp/previews", "app/temp/video", "models/upscale_models", "input", "output"):
        (d / name).mkdir(parents=True)
    os.environ.update(COMFYSWIFT_APP_DATA=str(d / "app"), COMFYSWIFT_ANE="0")
    name = "test" + model.suffix
    shutil.copyfile(model, d / "models/upscale_models" / name)
    with Image.open(tools / "nodebench/assets/fox.png") as original:
        image = original.convert("RGB").resize((159, 221))
        image.save(d / "input/fox.png")
        original.convert("RGB").resize((384, 544)).save(d / "input/video.png")

    torch.set_num_threads(4)
    reference = ModelLoader().load_from_file(str(model)).eval()
    factor = reference.scale
    with torch.inference_mode():
        x = torch.from_numpy(np.array(image)).permute(2, 0, 1).float()[None] / 255
        expected = reference(x)[0].permute(1, 2, 0).clamp(0, 1).mul(255).round().numpy()

    def export(graph):
        status, error, out = run(graph, port, timeout=120)
        assert status == "success", (status, error)
        item = out["16"]["images"][0]
        return d / "output" / item["subfolder"] / item["filename"]

    with server(d, port=port):
        video = {
            "1": node("LoadImage", image="video.png"),
            "2": node("ImageInvert", image=["1", 0]),
            "7": node("ImageBatch", image1=["1", 0], image2=["2", 0]),
            "15": node("SDMLXCreateVideo", images=["7", 0], fps=24., audio_enabled=True,
                       upscale_enabled=True, upscale_by=1.5, upscale_method="lanczos",
                       upscale_model_name=name, bit_depth=10, color_space="sRGB",
                       chroma_subsampling="auto", codec="h264"),
            "16": node("SaveVideo", video=["15", 0], filename_prefix="clip"),
        }
        for enabled, selection, scale in [(True, name, factor), (True, "None", 1.5), (False, name, 1)]:
            video["15"]["inputs"].update(upscale_enabled=enabled, upscale_model_name=selection)
            with av.open(str(export(video))) as clip:
                frames = list(clip.decode(video=0))
                assert len(frames) == 2 and clip.streams.video[0].average_rate == 24
                assert all((f.width, f.height) == (384 * scale, 544 * scale) for f in frames)
                rgb = [f.to_ndarray(format="rgb24").astype(float) for f in frames]
                assert np.abs(rgb[0] - rgb[1]).mean() > 10
                print(f"PASS video scale {scale}, {frames[0].width}x{frames[0].height}")

        path = export({
            "1": node("LoadImage", image="fox.png"),
            "2": node("UpscaleModelLoader", model_name=name),
            "3": node("ImageUpscaleWithModel", upscale_model=["2", 0], image=["1", 0]),
            "16": node("SaveImage", images=["3", 0], filename_prefix="reference"),
        })
        with Image.open(path) as result:
            actual = np.asarray(result.convert("RGB"))
        diff = np.abs(actual - expected)
        print(f"RGB difference vs Spandrel, mean {diff.mean():.6f}, max {diff.max()} / 255")
        assert diff.mean() < .05 and diff.max() <= 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--port", type=int, default=8197)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        check(args.model.resolve(strict=True), args.port, Path(tmp))
