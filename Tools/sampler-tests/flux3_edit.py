"""Swift-only FLUX 3 edit checks. Run after make-app.sh with --models MODEL_ROOT --results DIR."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

from flux3 import TOOLS, CHECKPOINT, INT8, graph, node, run

sys.path.insert(0, str(TOOLS / "model-catalog"))
from test_detection import server

PAINT = ("Change only the yellow paint on the tram to deep cherry red. Keep the cream upper body, "
         "windows, blue tiled buildings, wet street, lighting and camera angle unchanged.")
STYLE = "Turn this scene into a delicate watercolor painting on textured paper. Keep the original composition."
MIX = ("Place the animal from the second image in the foreground on the left of the first image. "
       "Keep the yellow tram and the buildings in the background. Realistic street photograph.")


def edit(checkpoint, prompt, files, mode):
    universal = mode == "universal"
    g = graph("tram", universal, checkpoint)
    g["4"]["inputs"]["text"] = prompt
    vae = ["1", 2] if universal else ["3", 0]
    cond = ["4", 0]
    images = {}
    for i, file in enumerate(files):
        load, encode, ref = (str(10 + 3*i + j) for j in range(3))
        g[load] = node("LoadImage", image=file)
        images[f"images.image{i+1}"] = [load, 0]
        if mode == "multi":
            continue
        if universal:
            g[encode] = node("SDMLX_VAEEncode", image=[load, 0], mlx_vae=vae)
        else:
            g[encode] = node("VAEEncode", pixels=[load, 0], vae=vae)
        g[ref] = node("SDMLXFlux2ReferenceLatent" if universal else "ReferenceLatent",
                      conditioning=cond, latent=[encode, 0])
        cond = [ref, 0]
    if mode == "multi":
        g["5"] = node("ReferenceMultiLatent", positive=cond, vae=vae, resolution="keep resolution", **images)
        cond = ["5", 0]
        g["6"]["inputs"]["latent_image"] = ["5", 2]
    g["6"]["inputs"]["positive"] = cond
    return g


def render(root, label, g):
    g["8"]["inputs"]["filename_prefix"] = label
    (root / (label + ".json")).write_text(json.dumps(g, indent=2))
    log = root / "server.log"
    offset = log.stat().st_size
    status, error, out = run(g, 8197, timeout=3600)
    assert status == "success", (label, status, error)
    f = out["8"]["images"][0]
    dest = root / (label + ".png")
    shutil.copyfile(root / "output" / f["subfolder"] / f["filename"], dest)
    with Image.open(dest) as im:
        a = np.array(im.convert("RGB"), dtype=float)
    assert a.shape == (512, 512, 3) and a.std() > 5, label
    print(label, *[l for l in log.read_bytes()[offset:].decode().splitlines() if "Prompt executed in" in l], flush=True)
    return a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    tram, panda = "lisbon-tram.jpg", "red-panda.jpg"
    for variant, checkpoint in [("bf16", CHECKPOINT), ("int8", INT8)]:
        root = args.results.resolve() / variant
        for sub in ("app", "models", "input", "output"):
            (root / sub).mkdir(exist_ok=True, parents=True)
        for file in (tram, panda):
            shutil.copyfile(TOOLS / "sdmlx-templates/own/input" / file, root / "input" / file)
        os.environ["COMFYSWIFT_APP_DATA"] = str(root / "app")
        print(variant)
        with server(root, [args.models.resolve()]):
            render(root, "paint", edit(checkpoint, PAINT, [tram], "universal"))
            a = render(root, "style", edit(checkpoint, STYLE, [tram], "core"))
            b = render(root, "other", edit(checkpoint, STYLE, [panda], "core"))
            assert np.abs(a - b).mean() > 5, "Reference was ignored"
            one = render(root, "single", edit(checkpoint, MIX, [tram], "core"))
            both = render(root, "multi", edit(checkpoint, MIX, [tram, panda], "multi"))
            assert np.abs(one - both).mean() > 1, "Second reference was ignored"
            chain = render(root, "chain", edit(checkpoint, MIX, [tram, panda], "core"))
            assert np.allclose(chain, both, atol=1), "Reference order or empty target mismatch"
            render(root, "fox", graph("fox", checkpoint=checkpoint))


if __name__ == "__main__":
    main()
