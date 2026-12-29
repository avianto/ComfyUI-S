"""After make-app.sh, test custom distilled I2V stage overrides with a fixed seed.

Pass the model root (Gemma and the spatial upsampler), an LTX 2.3 checkpoint
and a separate Distill/DMD/CondSafe adapter. All outputs stay in a fresh directory.
"""
import argparse
import os
import re
from pathlib import Path
import time

from PIL import Image, ImageOps
from safetensors import safe_open

from ltx_last_frame import graph, node, run, server, tools


def check(args):
    d = args.output.resolve()
    d.mkdir(parents=True, exist_ok=False)
    for name in ("app/temp/previews", "app/temp/video", "models/diffusion_models",
                 "models/loras/DMD", "input", "output"):
        (d / name).mkdir(parents=True)
    (d / "models/diffusion_models/test.safetensors").symlink_to(args.checkpoint.resolve(strict=True))
    adapter = args.lora.resolve(strict=True)
    (d / "models/loras/DMD" / adapter.name).symlink_to(adapter)
    # Same tensors under an unrelated name in a DMD folder. Only the name of the
    # actual file may select it, and an override must not affect both adapters.
    (d / "models/loras/DMD/style.safetensors").symlink_to(adapter)
    with Image.open(tools / "nodebench/assets/fox.png") as im:
        ImageOps.fit(im.convert("RGB"), (256, 320)).save(d / "input/fox.png")
    dumps = [d / "stage1.safetensors", d / "stage2.safetensors"]
    os.environ.update(COMFYSWIFT_APP_DATA=str(d / "app"), COMFYSWIFT_INT8_GPU="all", COMFYSWIFT_ANE="0",
                      LTX_KEEP="1", LTX_DUMP1=str(dumps[0]), LTX_DUMP=str(dumps[1]))
    g = {k: v for k, v in graph("diffusion_models/test.safetensors", args.encoder).items() if int(k) <= 7}
    g["3"]["inputs"]["text"] = "A red fox turns its head slowly. Daylight, steady camera."
    g["4"]["inputs"].update(width=256, height=320, image=["8", 0])
    g["8"] = node("LoadImage", image="fox.png")
    g["9"] = node("SDMLX_LoraLoader", sdmlx_model=["1", 0], lora_name="DMD/" + adapter.name,
                  strength=1., enabled=True)
    g["10"] = node("SDMLX_LoraLoader", sdmlx_model=["9", 0], lora_name="DMD/style.safetensors",
                   strength=.1, enabled=True)
    sampler = g["5"]["inputs"]
    sampler.update(sdmlx_model=["10", 0], sampling_mode="custom distilled", stage1_steps=8, stage2_steps=3)
    with server(d, [args.models.resolve()], port=args.port):
        def sample(label, loader, first, second, *, upscale=True, refine_steps=3):
            g["9"]["inputs"].update(strength=loader, enabled=bool(loader))
            sampler.update(stage1_distill_strength=first, stage2_distill_strength=second)
            g["6"]["inputs"]["filename_prefix"] = label
            for file in dumps:
                file.unlink(missing_ok=True)
            log_path = d / "server.log"
            offset = log_path.stat().st_size
            start = time.monotonic()
            status, error, out = run(g, args.port, timeout=240)
            assert status == "success", (label, status, error)
            with log_path.open("rb") as stream:
                stream.seek(offset)
                log = stream.read().decode()
            phases = re.findall(r"LTX · (Stage 1|Upsampler|Stage 2|Decoder) · (.+) · (\d+\.\d{2}) s", log)
            expected = ["Stage 1"]
            if upscale:
                expected.append("Upsampler")
            if refine_steps:
                expected.append("Stage 2")
            expected.append("Decoder")
            assert [phase for phase, _, _ in phases] == expected, (label, phases)
            details = {phase: detail for phase, detail, _ in phases}
            rational = sampler.get("resolution_mode") == "2/3 → Full (1.5×)"
            size = ("160×224" if rational else "128×160") if upscale else "256×320"
            assert details["Stage 1"] == f"{size} · 8 steps", details
            if "Stage 2" in details:
                assert details["Stage 2"] == f"256×320 · {refine_steps} steps", details
            if "Upsampler" in details:
                name = details["Upsampler"]
                assert name.endswith(".safetensors") and "/" not in name, name
            assert details["Decoder"] == "video + audio"
            def image(n):
                item = out[n]["images"][-1]
                with Image.open(d / "output" / item["subfolder"] / item["filename"]) as im:
                    assert im.size == (256, 320)
                    return im.tobytes()
            assert len(out["6"]["images"]) == 9 and image("6") == image("7")
            print(label, round(time.monotonic() - start, 1), "s", flush=True)
            def video(path):
                with safe_open(path, framework="numpy") as f:
                    return f.get_tensor("video").tobytes()
            return tuple(map(video, dumps))
        if args.refinement or args.upscalers:
            # One real adapter, matching the original I2V smoke test.
            g.pop("10")
            sampler.update(sdmlx_model=["9", 0])
            def render(label, **expected):
                return sample(label, 1., 1., .4, **expected)
            legacy = render("original")
            if args.reference:
                for i, current in enumerate(legacy, 1):
                    with safe_open(args.reference / f"stage{i}.safetensors", framework="numpy") as f:
                        assert current == f.get_tensor("video").tobytes(), i
                print("PASS identical to previous build", flush=True)
            if args.upscalers:
                sampler.update(resolution_mode="2/3 → Full (1.5×)")
                alt = render("1_5x")
                assert alt[0] != legacy[0] and alt[1] != legacy[1]
                sampler.update(refine_denoise=0.)
                raw = render("1_5x_unrefined", refine_steps=0)
                assert raw[0] == alt[0] and raw[1] != alt[1]
                for i, file in enumerate(dumps, 1):
                    (d / f"raw_stage{i}.safetensors").write_bytes(file.read_bytes())
                sampler.update(resolution_mode="Half → Full (2×)", refine_denoise=1.)
                assert legacy == render("2x")
                sampler.update(resolution_mode="Half → Full")
                assert legacy == render("legacy-half")
                print("PASS 1.5×, 2×, legacy, retained model, zero refinement and exact output size")
                return
            sampler.update(refine_denoise=1.)
            assert legacy == render("one")
            sampler.update(refine_denoise=.5)
            half = render("half")
            assert legacy[0] == half[0] and legacy[1] != half[1]
            sampler.update(refine_denoise=0.)
            zero = render("zero", refine_steps=0)
            assert zero[0] == legacy[0] and zero[1] not in [legacy[1], half[1]]
            # Even with both controls set to zero the linked curve must run three steps.
            sampler.update(refine_sigmas=["11", 0], stage2_steps=0)
            g["11"] = node("ManualSigmas", sigmas="[0.4546875, 0.3625, 0.2109375, 0]")
            assert half == render("manual-half")
            g["11"]["inputs"]["sigmas"] = "0.77, 0.55, 0.29, 0"
            gentle = render("gentle")
            assert gentle[0] == legacy[0] and gentle[1] != half[1]
            sampler.update(stage2_steps=9, refine_denoise=1., sigmas=["12", 0], stage1_steps=5)
            g["12"] = node("ManualSigmas", sigmas="1 0.99375 0.9875 0.98125 0.975 0.909375 0.725 0.421875 0")
            assert gentle == render("two-curves")
            sampler.pop("sigmas")
            sampler.pop("refine_sigmas")
            sampler.update(stage1_steps=8, stage2_steps=5, refine_denoise=.15, resolution_mode="Full")
            assert all(render("five-steps", upscale=False, refine_steps=5))
            sampler.update(stage2_steps=0, resolution_mode="Half → Full")
            assert all(render("single-stage", upscale=False, refine_steps=0))
            log = (d / "server.log").read_text()
            assert "stage 1: 8 steps · stage 2: 5 steps" in log
            assert log.count("stage 1: 8 steps · stage 2: 3 steps") == 6
            assert "stage 1: 8 steps · stage 2: 0 steps" in log
            print("PASS stage independence, step preservation and external curve priority")
            return
        default = sample("loader", 1., -1, -1)
        split = sample("split", 1., -1, .4)
        assert default[0] == split[0] and default[1] != split[1]
        assert split == sample("override-first", .4, 1., -1)
        off = sample("disabled", 1., 0, 0)
        assert off != default and off == sample("style-only", 0., -1, -1)
        assert default == sample("restored", .4, 1., 1.)
        print("PASS independent overrides, loader fallback, zero, second adapter and retained model")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("models", "checkpoint", "lora", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--encoder", default="sdmlx/text_encoders/gemma-3-12b-it-4bit.sdmlx")
    p.add_argument("--port", type=int, default=8197)
    p.add_argument("--upscalers", action="store_true", help="Compare both LTX spatial upscalers with a retained model")
    p.add_argument("--refinement", action="store_true", help="Test Manual Sigmas and refine_denoise")
    p.add_argument("--reference", type=Path, help="Optional prior-build I2V dumps for --refinement")
    check(p.parse_args())
