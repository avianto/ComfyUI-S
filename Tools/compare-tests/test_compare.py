"""Run after make-app.sh. Exercises the packaged Nodes 2.0 widget in WebKit."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import zlib

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / "Tools/model-catalog"))
from test_detection import server


def png(path, width, height, rgba):
    def chunk(key, data):
        return struct.pack(">I", len(data)) + key + data + struct.pack(">I", zlib.crc32(key + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    rows = (b"\0" + bytes(rgba) * width) * height
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
                     chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp).resolve()
    for folder in ("input", "output", "models", "temp/previews", "data", "session"):
        (root / folder).mkdir(parents=True)
    os.environ["COMFYSWIFT_APP_DATA"] = str(root)
    png(root / "input/source.png", 128, 96, [200, 50, 40, 0])
    png(root / "input/mask.png", 128, 96, [255, 255, 255, 255])
    png(root / "input/crop.png", 48, 32, [140, 50, 160, 255])
    with server(root):
        raw = subprocess.check_output(["xcrun", "swift", "Tools/subgraph-tests/run.swift", HERE / "compare.js"],
                                      cwd=PROJECT, text=True, timeout=100)
        print(raw)
        results = json.loads(raw)
        assert len(results) == 6
        for result in results:
            assert result["actual"] == result["expected"], result
            color = [32, 64, 48, 255] if result["run"] == "changed" else [16, 96, 220, 255]
            assert result["pixels"] == [[200, 50, 40, 255], color], result
        for first, cached, changed in zip(results[:2], results[2:4], results[4:]):
            assert first["expected"] == cached["expected"] != changed["expected"]
        print("PASS both comparison widgets, cached runs, new results and late preview updates")
