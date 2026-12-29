"""Render the two bundled SDXL adapter templates and controls after make-app.sh.
Supply local model roots with SDXL, ProMax, FaceID Plus V2, ViT-H and buffalo_l.
Uses a disposable editor, no downloads. Requires Pillow and a Mac with a login session.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from PIL import Image, ImageChops

TOOLS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TOOLS / "model-catalog"), str(TOOLS / "nodebench")]
from test_detection import server
from nodebench import run


def check(args, root):
    args.output.mkdir(parents=True, exist_ok=False)
    for sub in ("app/temp/previews", "app/temp/video", "models", "input", "output"):
        (root / sub).mkdir(parents=True)
    os.environ["COMFYSWIFT_APP_DATA"] = str(root / "app")
    script = root / "export.js"
    script.write_text("""
        const result = {};
        for (const name of ["sdmlx_sdxl_faceid", "sdmlx_sdxl_controlnet"]) {
            const workflow = await (await fetch("/templates/" + name + ".json")).json();
            await app.loadGraphData(workflow);
            await sl(1100);
            const card = document.querySelector('[data-testid="comfyui-s-models"]');
            if (card) throw Error(card.innerText);
            result[name] = (await app.graphToPrompt()).output;
        }
        return JSON.stringify(result);
    """)
    with server(root, [p.resolve() for p in args.models]) as get:
        assert get("comfyswift/models?ids=sdxl_base")["sdxl"], "Missing SDXL checkpoint"
        raw = subprocess.check_output(["xcrun", "swift", TOOLS / "subgraph-tests/run.swift", script],
                                      text=True, timeout=160)
        for name, graph in json.loads(raw).items():
            face = name.endswith("faceid")
            adapter = "SDMLX_ApplyIPAdapterFaceIDAIO" if face else "SDMLX_ApplyControlNet"
            sampler = next(k for k, n in graph.items() if n["class_type"] == "SDMLX_KSampler")
            assert graph[sampler]["inputs"]["seed"] == 12842
            outputs = []
            for state in ("on", "off"):
                prompt = copy.deepcopy(graph)
                controls = next(n["inputs"] for n in prompt.values() if n["class_type"] == adapter)
                if state == "off":
                    if face:
                        controls["enabled"] = False
                    else:
                        controls["strength"] = 0.
                start = time.monotonic()
                status, error, out = run(prompt, 8197)
                assert status == "success", (name, state, status, error)
                for key, node in prompt.items():
                    if node["class_type"] not in ("PreviewImage", "SDMLX_SaveImage"):
                        continue
                    image = out[key]["images"][0]
                    folder = "output" if image["type"] == "output" else "app/temp/previews"
                    file = root / folder / image["subfolder"] / image["filename"]
                    if str(node["inputs"]["images"][0]) == sampler:
                        path = args.output / f"{name}_{state}.png"
                        shutil.copyfile(file, path)
                        with Image.open(path) as im:
                            assert im.size == (832, 1152)
                            outputs.append(im.convert("RGB"))
                    elif state == "on":
                        shutil.copyfile(file, args.output / f"{name}_edges.png")
                        with Image.open(file) as im:
                            assert im.convert("L").getextrema() == (0, 255), "Empty edge map"
                print(name, state, round(time.monotonic() - start, 2), flush=True)
            assert len(outputs) == 2 and ImageChops.difference(*outputs).getbbox(), name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    with tempfile.TemporaryDirectory() as tmp:
        check(parser.parse_args(), Path(tmp))
