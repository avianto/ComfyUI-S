"""Measure Swift FLUX 3 Distilled BF16 and INT8 on the same four inputs.

Run after make-app.sh with --models MODEL_ROOT --results DIR. Requires both
checkpoints, Qwen3-VL 4B, the full FLUX.2 VAE, Pillow and NumPy. Each precision
gets a new server. Only the first job per server includes initial model loading.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
from PIL import Image

from flux3 import CHECKPOINT, INT8, TOOLS, render

CASES = ("fox", "tram", "harbor", "fox1024")
FILES = {"int8": INT8, "bf16": CHECKPOINT}


def measure(models, folder, variant):
    sys.path.insert(0, str(TOOLS / "model-catalog"))
    from test_detection import server

    folder.mkdir(exist_ok=True, parents=True)
    stats = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        os.environ["COMFYSWIFT_APP_DATA"] = str(root / "app")
        for sub in ("app", "models", "input", "output"):
            (root / sub).mkdir()
        log = root / "server.log"
        with server(root, [models.resolve()]) as get:
            expected = {"flux3_distilled_" + key: name for key, name in FILES.items()}
            items = get("comfyswift/models?ids=" + ",".join(expected) + ",qwen3vl_4b,flux2_vae")["items"]
            assert len(items) == 4 and all(i["installed"] for i in items), items
            for item in items:
                if item["id"] in expected:
                    assert item["rel"] == expected[item["id"]], item
            print(variant, "loaded catalog", flush=True)
            try:
                for label in CASES:
                    offset = log.stat().st_size
                    render(label, 8197, root / "output", folder, checkpoint=FILES[variant])
                    output = log.read_bytes()[offset:].decode()
                    job = re.search(r"Prompt executed in ([0-9.]+) seconds .*peak ([0-9.]+) GB", output)
                    sampler = re.search(r"euler/simple 16 steps: ([0-9.]+) s", output)
                    assert job and sampler, output[-600:]
                    stats[label] = dict(seconds=float(job[1]), peakGB=float(job[2]), sampling=float(sampler[1]))
                    print(variant, label, stats[label], flush=True)
                    (folder / "stats.json").write_text(json.dumps(stats, indent=2))
            finally:
                (folder / "server.log").write_bytes(log.read_bytes())


def compare(results):
    for label in CASES:
        graphs, pixels = [], []
        for variant, name in FILES.items():
            stem = results / variant / label
            g = json.loads(stem.with_suffix(".json").read_text())
            assert g["1"]["inputs"].pop("unet_name") == name
            graphs.append(g)
            with Image.open(stem.with_suffix(".png")) as im:
                pixels.append(np.asarray(im.convert("RGB"), dtype=float))
        assert graphs[0] == graphs[1], "Different test parameters"
        a, b = pixels
        print(label, "RGB MAE", np.abs(a-b).mean(), "correlation", np.corrcoef(a.ravel(), b.ravel())[0, 1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    for precision in FILES:
        measure(args.models, args.results / precision, precision)
    compare(args.results)
