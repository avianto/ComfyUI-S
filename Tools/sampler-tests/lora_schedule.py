"""Check scheduled LoRAs with a compatible checkpoint and LoRA on a disposable server."""
import argparse
import os
from pathlib import Path
import shutil
import sys
import tempfile

from PIL import Image

TOOLS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TOOLS / "model-catalog"), str(TOOLS / "nodebench")]
from test_detection import server
from nodebench import run


def node(cls, **args):
    return {"class_type": cls, "inputs": args}


def graph(args, label, strength, mode=None, low=0., high=.75, start=0., end=1., enabled=True, steps=6):
    g = {
        "1": node("SDMLX_CheckpointLoader", ckpt_name=args.checkpoint, memory_assist="auto", source_contract="auto"),
        "2": node("SDMLX_LoraLoader", sdmlx_model=["1", 0], mlx_clip=["1", 1],
                  lora_name=args.lora, strength=strength, enabled=enabled),
        "4": node("SDMLX_CLIPTextEncode", mlx_clip=["2", 1],
                  text="A photograph of a red fox sitting on a mossy stone in a misty pine forest, "
                       "soft morning light, detailed fur, green ferns, shallow depth of field."),
        "5": node("EmptyLatentImage", width=512, height=512, batch_size=1),
        "6": node("SDMLX_KSampler", sdmlx_model=["2", 0], mlx_vae=["1", 2], positive=["4", 0],
                  negative=["4", 0], latent_image=["5", 0], seed=12842, steps=steps, denoise=1.,
                  cfg=1., sampler_name="euler", scheduler="simple", speed_patch="None",
                  patch_strength=1., force_no_cfg=False, spectrum_acceleration="off", preview=False),
        "7": node("SaveImage", images=["6", 0], filename_prefix=label),
    }
    if mode:
        g["3"] = node("SDMLX_LoraSchedule", mode=mode, curve="linear", minimum_strength=low,
                      maximum_strength=high, advanced=True, start_percent=start, end_percent=end)
        g["2"]["inputs"]["lora_scheduler"] = ["3", 0]
    return g


def check(args, root):
    for sub in ("app/temp/previews", "app/temp/video", "models", "input", "output"):
        (root / sub).mkdir(parents=True)
    os.environ["COMFYSWIFT_APP_DATA"] = str(root / "app")
    args.results.mkdir(parents=True, exist_ok=True)

    def sample(label, strength, mode=None, **options):
        g = graph(args, label, strength, mode, **options)
        if label == "split":
            # Two instances of the same low-rank file cover disjoint halves.
            # Both gains must change at once and sum to .75 on every step.
            g["8"] = node("SDMLX_LoraSchedule", mode="blend in", curve="linear", minimum_strength=.75,
                          maximum_strength=.75, advanced=True, start_percent=.5, end_percent=1.)
            g["9"] = node("SDMLX_LoraLoader", sdmlx_model=["2", 0], mlx_clip=["2", 1],
                          lora_name=args.lora, strength=.1, enabled=True, lora_scheduler=["8", 0])
            g["6"]["inputs"]["sdmlx_model"] = ["9", 0]
        # Different unused patch strength forces a fresh sampler run.
        if label == "repeat":
            g["6"]["inputs"]["patch_strength"] = .9
        status, error, outputs = run(g, args.port)
        assert status == "success", (label, status, error)
        img = outputs["7"]["images"][0]
        path = root / "output" / img["subfolder"] / img["filename"]
        shutil.copyfile(path, args.results / (label + ".png"))
        print(label, "rendered", flush=True)
        with Image.open(path) as im:
            return im.convert("RGB").tobytes()

    try:
        with server(root, [args.models.resolve()], port=args.port):
            base = sample("base", 0.)
            fixed = sample("fixed", .75)
            assert fixed != base, "LoRA has no effect"
            assert sample("constant", .1, "blend in", low=.75) == fixed, "constant strength"
            up = sample("in", .1, "blend in")
            down = sample("out", .1, "blend out")
            assert len({base, fixed, up, down}) == 4, "opposite curves or controls match"
            assert sample("window", .1, "blend out", start=.03, end=.04) == base, "outside window"
            assert sample("disabled", .1, "blend in", enabled=False) == base, "disabled LoRA"
            assert sample("repeat", .9, "blend in") == up, "schedule reset or widget override"
            assert sample("split", .1, "blend in", low=.75, end=.49) == fixed, "two scheduled loaders"
            assert sample("first", .1, "blend in", steps=1) == sample("zero", 0., steps=1), "first step"
            assert sample("last", .1, "blend out", steps=1) == sample("full", .75, steps=1), "first step out"
            print("PASS", args.checkpoint)
    finally:
        if (root / "server.log").exists():
            shutil.copyfile(root / "server.log", args.results / "server.log")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--checkpoint", required=True, help="Name shown by the Universal Loader")
    p.add_argument("--lora", required=True, help="Name shown by the LoRA Loader")
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--port", type=int, default=18247)
    with tempfile.TemporaryDirectory() as tmp:
        check(p.parse_args(), Path(tmp))
