"""Integration check for FLUX.3 Klein LoRAs. Supply two compatible LoRA names relative to loras/."""
import argparse
import os
import shutil
import numpy as np
from pathlib import Path
from flux3_edit import CHECKPOINT, INT8, PAINT, TOOLS, edit, graph, node, render, server


def check(args):
    for fmt, checkpoint in (("bf16", CHECKPOINT), ("int8", INT8)):
        root = args.results.resolve() / fmt
        root.mkdir(parents=True, exist_ok=False)
        for sub in ("app/temp/previews", "app/temp/video", "models", "input", "output"):
            (root / sub).mkdir(parents=True)
        tram = "lisbon-tram.jpg"
        shutil.copyfile(TOOLS / "sdmlx-templates/own/input" / tram, root / "input" / tram)
        os.environ.update(COMFYSWIFT_APP_DATA=str(root / "app"),
                          COMFYSWIFT_INT8_GPU="all" if fmt == "int8" else "0")
        with server(root, [args.models.resolve()]) as get:
            loader = "SDMLX_MultiLoraLoader"
            slots = get("object_info/" + loader)[loader]["input"]["required"]
            def sample(label, strength, reference=False, multi=False):
                g = edit(checkpoint, PAINT, [tram], "universal") if reference else graph("tram", True, checkpoint)
                base = dict(sdmlx_model=["1", 0], mlx_clip=["1", 1])
                if multi:
                    g["9"] = node("SDMLX_MultiLoraLoader", **base, slot_count=2, enabled_1=True,
                                  lora_1=args.lora, strength_1=strength, enabled_2=True,
                                  lora_2=args.second, strength_2=.35)
                    for field in slots:
                        if field.startswith(("lora_", "strength_", "enabled_")):
                            default = args.lora if field.startswith("lora_") else (False if field.startswith("enabled_") else 0.)
                            g["9"]["inputs"].setdefault(field, default)
                else:
                    g["9"] = node("SDMLX_LoraLoader", **base, enabled=True,
                                  lora_name=args.lora, strength=strength)
                g["6"]["inputs"].update(sdmlx_model=["9", 0], steps=args.steps)
                g["4"]["inputs"]["mlx_clip"] = ["9", 1]
                # Change an unused option to avoid serving the baseline from the sampler cache.
                if label == "restored":
                    g["6"]["inputs"]["patch_strength"] = .9
                return render(root, label, g)

            baseline = sample("base", 0.)
            single = sample("single", .55)
            assert not np.array_equal(baseline, single)
            edited = sample("edit", .55, True)
            assert not np.array_equal(edited, sample("edit_base", 0., True))
            assert not np.array_equal(single, sample("stack", .55, multi=True))
            assert not np.array_equal(single, sample("strength", .25))
            np.testing.assert_array_equal(baseline, sample("restored", 0.))
            log = (root / "server.log").read_text()
            matches = [line for line in log.splitlines() if "LoRA:" in line and "modules" in line]
            print(fmt, matches, flush=True)
            assert matches and not any("unmatched" in line for line in matches)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--lora", required=True)
    p.add_argument("--second", required=True)
    p.add_argument("--steps", type=int, default=16)
    check(p.parse_args())
