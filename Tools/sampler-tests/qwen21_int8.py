"""Check the Qwen Image 2.1 direct loader after make-app.sh on M5 or later.

Pass a full row INT8 checkpoint with 256-wide ConvRot and fused gate/up.
The same input must give the same result with and without automatic conversion
of dense weights. Only the image transformer is loaded. No downloads.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

SERVER = Path(__file__).resolve().parents[2] / "dist/ComfyUI-S.app/Contents/MacOS/comfyui-s-server"


def predict(checkpoint, directory, mode):
    output = directory / (mode + ".safetensors")
    env = dict(os.environ, COMFYSWIFT_INT8_GPU=mode, COMFYSWIFT_ANE="0",
               COMFYSWIFT_APP_DATA=str(directory / "app"))
    result = subprocess.run([SERVER, "--qwen21-bench", checkpoint, "--side", "32",
                             "--steps", "2", "--out", output],
                            cwd=directory, env=env, text=True, stdout=subprocess.PIPE, check=True)
    # 32 blocks, each with Q/K/V, output, gate, up and down projections.
    assert "224 projections loaded directly, 0 converted" in result.stdout, result.stdout
    with output.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))["out"]
        assert header["dtype"] == "F32" and header["shape"] == [1, 64, 32, 32]
        start, end = header["data_offsets"]
        f.seek(start, 1)
        values = np.frombuffer(f.read(end - start), dtype="<f4").reshape(header["shape"])
    assert np.isfinite(values).all() and values.std() > 0
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    checkpoint = parser.parse_args().checkpoint.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        direct = predict(checkpoint, Path(tmp), "1")
        automatic = predict(checkpoint, Path(tmp), "all")
        np.testing.assert_array_equal(direct, automatic)
    print("PASS Qwen 2.1 loaded all 224 projections directly in both INT8 modes")


if __name__ == "__main__":
    main()
