"""Compare the bundled MLX preview with the full madebyollin/taehv decoder.

Run after make-app.sh with PyTorch, safetensors and a local checkout of
madebyollin/taehv (revision in Tools/licenses/NOTICES.md).

    python Tools/sampler-tests/ltx_preview.py /path/to/taehv
"""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from safetensors.torch import load_file, save_file

root = Path(__file__).resolve().parents[2]
app = root / "dist/ComfyUI-S.app/Contents"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("reference", type=Path)
args = parser.parse_args()
sys.path.insert(0, str(args.reference))
from taehv import TAEHV

model = TAEHV(str(args.reference / "safetensors/taeltx2_3.safetensors")).eval()
torch.manual_seed(42)
with torch.inference_mode(), tempfile.TemporaryDirectory() as work:
    src, dst = Path(work) / "in.safetensors", Path(work) / "out.safetensors"
    for count in (1, 5, 8):
        x = torch.randn(1, count, 128, 4, 6)
        save_file({"latent": x[0].permute(0, 2, 3, 1).contiguous()}, src)
        subprocess.run([app / "MacOS/comfyui-s-server", "--taesd-test",
                        app / "Resources/vae_approx/taeltx2_3_decoder.safetensors",
                        "--latent", src, "--out", dst], check=True)
        actual = load_file(dst)["rgb"]
        # Full decoder already trimmed the initial seven frames.
        frames = model.decode_video(x, show_progress_bar=False)[0, ::8]
        expected = (frames.permute(0, 2, 3, 1).clamp(0, 1) * 255).round()
        assert actual.shape == expected.shape and actual.dtype == torch.uint8
        err = (actual.float() - expected).abs().mean(dim=(1, 2, 3))
        print(f"Worst frame mean absolute difference: {err.max():.3f} / 255")
        assert err.max() < 1, err
