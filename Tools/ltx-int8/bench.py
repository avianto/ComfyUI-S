"""Fresh Swift process for each LTX video. Needs av, numpy and safetensors."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

import av
import numpy as np
from safetensors.numpy import load_file
from convert import BASE

SCENES = {
    "fox": (12842, "A red fox with thick winter fur trots through powdery snow in a quiet pine forest. "
            "The camera tracks it from the side in a medium shot, tiny snowflakes catch the warm sunlight. "
            "Realistic nature documentary. Soft crunching footsteps in snow, faint birdsong."),
    "lake": (17051, "A single small yellow sailboat glides across a blue alpine lake, a white sail billows "
             "in the breeze. Sun glints on ripples in the foreground, distant snow-covered peaks. "
             "Steady wide shot, realistic photography, the sound of water gently lapping against the hull."),
}
COUNTS = {"full": (1344,0), "hq": (1232,112), "adaptive": (1232,112),
          "bf16": (0,1344), "auto": (1344,0)}


def run(args, scene, mode):
    seed, prompt = SCENES[scene]
    key = f"{scene}-{args.label or mode}"
    out = args.output / key
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.original if mode in ("bf16","auto") else args.variants / (BASE + mode + ".safetensors")
    if args.checkpoint:
        checkpoint = args.checkpoint
    video = out / "video.mp4"
    report = out / "result.json"
    if report.exists():
        raise FileExistsError(f"Result already exists: {out}")
    if video.exists():
        raise FileExistsError(video)
    for path in [args.binary, checkpoint, args.gemma, args.upscaler]:
        if not path.exists():
            raise FileNotFoundError(path)
    env = dict(os.environ, COMFYSWIFT_INT8_GPU="all", COMFYSWIFT_ANE="0", LTX_TIMING="1",
               LTX_AS_STORED="1" if mode == "bf16" else "0", LTX_KEEP="0",
               LTX_COMPUTE="genau", COMFYSWIFT_HALF_ATTENTION="1",
               LTX_DUMP=str(out / "final.safetensors"), LTX_DUMP1=str(out / "first.safetensors"))
    cmd = [args.binary, "--ltx-generate", checkpoint, "--gemma", args.gemma,
           "--upscaler", args.upscaler, "--two-stage", "1", "--prompt", prompt, "--seed", str(seed),
           "--width", str(args.width), "--height", str(args.height), "--frames", str(args.frames),
           "--fps", "24", "--cache-gb", "2", "--out", video]
    if args.lora:
        if not args.lora.is_file():
            raise FileNotFoundError(args.lora)
        cmd.extend(["--ltx-lora", args.lora, "--ltx-lora-strength", "1"])
    print("Rendering", key, time.strftime("%H:%M:%S"), flush=True)
    start = time.monotonic()
    with (out / "run.log").open("w") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    wall = time.monotonic()-start
    text = (out / "run.log").read_text()
    counts = tuple(map(int, re.search(r"LTX projections: INT8 (\d+), BF16 (\d+), total 1344", text).groups()))
    if counts != COUNTS[mode] or "Step 11/11" not in text:
        raise ValueError(f"{mode}: expected {COUNTS[mode]}, got {counts}; check {out}")
    times = {k:float(v) for k,v in re.findall(
        r"(Text total|Transformer loaded in|Stage 1|Stage 2|Upsampler|Decoder|completed in|peak):? ([0-9.]+) (?:s|GB)", text)}
    compute = times["Stage 1"] - times["Transformer loaded in"] + times["Stage 2"]
    for stage in ("first", "final"):
        data = load_file(out / (stage+".safetensors"))
        for k in ("video", "audio"):
            if not np.all(np.isfinite(data[k])):
                raise ValueError("Non-finite " + stage + " " + k)
    with av.open(str(video)) as c:
        if not c.streams.audio:
            raise ValueError("Audio missing")
        frames = 0
        for f in c.decode(video=0):
            if (f.width, f.height) != (args.width, args.height):
                raise ValueError("Wrong video dimensions")
            if f.to_ndarray(format="gray").std() < 1:
                raise ValueError("Blank frame")
            frames += 1
        if frames != args.frames:
            raise ValueError(f"Got {frames} frames")
    result = dict(mode=mode, seed=seed, scene=scene, prompt=prompt, checkpoint=checkpoint.name,
                  frames=frames, width=args.width, height=args.height, counts=counts, times=times,
                  denoise_seconds=round(compute, 2), wall=round(wall, 2))
    if args.lora:
        matches = re.search(r"LTX LoRA: (\d+) applied, (\d+) unmatched", text)
        if not matches or int(matches[1]) == 0:
            raise ValueError("LoRA did not apply")
        result.update(lora=args.lora.name, lora_strength=1, applied=int(matches[1]), unmatched=int(matches[2]))
        print(matches[0], flush=True)
    if args.label:
        result.update(mode=args.label)
    report.write_text(json.dumps(result, indent=2))
    print(key, times, "denoise", result["denoise_seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, default=Path(".xcbuild/Build/Products/Release/comfyui-s-server"))
    for name in ("original", "gemma", "upscaler", "variants", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, help="Override file for the chosen precision profile")
    p.add_argument("--label", help="Unique output suffix for a separate experiment")
    p.add_argument("--lora", type=Path, help="Control run with a LoRA at strength 1")
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--frames", type=int, default=49)
    p.add_argument("jobs", nargs="+", help="e.g. fox-full fox-hq fox-adaptive")
    args = p.parse_args()
    for job in args.jobs:
        run(args, *job.split("-"))
