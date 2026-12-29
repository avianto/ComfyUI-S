"""Check actual LTX 2.3 transformer precision on the M5 without sampling."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

SERVER = Path(__file__).resolve().parents[2] / "dist/ComfyUI-S.app/Contents/MacOS/comfyui-s-server"


def verify(server, checkpoint, counts):
    with tempfile.TemporaryDirectory() as work:
        env = dict(os.environ, COMFYSWIFT_INT8_GPU="all", LTX_TIMING="1",
                   COMFYSWIFT_APP_DATA=work, LTX_AS_STORED="0")
        result = subprocess.run([server, "--ltx-load-test", checkpoint.resolve()],
                                cwd=work, env=env, text=True, capture_output=True, timeout=180)
        expected = f"LTX projections: INT8 {counts[0]}, BF16 {counts[1]}, total 1344"
        if result.returncode or expected not in result.stdout or "48 blocks" not in result.stdout:
            raise RuntimeError(f"{checkpoint.name}: expected {expected}\n{result.stdout}\n{result.stderr}")
        print(checkpoint.name, expected, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, default=SERVER)
    parser.add_argument("--hq", type=Path, nargs="+", required=True, help="HQ ConvRot with 4 BF16 blocks")
    parser.add_argument("--full", type=Path, required=True, help="Full INT8 ConvRot")
    args = parser.parse_args()
    for path in args.hq:
        verify(args.server.resolve(), path, (1232, 112))
    verify(args.server.resolve(), args.full, (1344, 0))
