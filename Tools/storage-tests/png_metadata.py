"""From the repo root, after make-app.sh: python3 Tools/storage-tests/png_metadata.py"""
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import time
import urllib.request
import uuid

app = Path("dist/ComfyUI-S.app/Contents").resolve()
resources = app / "Resources"
domain = "test.comfyui-s.png." + uuid.uuid4().hex
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]


def api(path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/" + path,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as response:
        return json.load(response)


def render():
    graph = {"1": {"class_type": "EmptyImage",
                   "inputs": {"width": 64, "height": 64, "batch_size": 2, "color": 0x123456},
                   "_meta": {"title": "test-private-title"}}}
    for i, cls in enumerate(["SaveImage", "SDMLX_SaveImage", "SaveImageAdvanced", "PreviewImage"], 2):
        inputs = {"images": ["1", 0]}
        if cls != "PreviewImage":
            inputs["filename_prefix"] = cls
        if cls == "SDMLX_SaveImage":
            inputs.update(preview="off", preview_method="auto")
        graph[str(i)] = {"class_type": cls, "inputs": inputs}
    extra = {"workflow": {"nodes": [], "title": "test-private-workflow"},
             "custom": "test-private-extra", "sdmlx_positive_prompt": "test-private-positive"}
    prompt_id = api("prompt", {"prompt": graph, "extra_data": {"extra_pnginfo": extra}})["prompt_id"]
    for _ in range(150):
        entry = api("history/" + prompt_id).get(prompt_id)
        if entry:
            assert entry["status"]["status_str"] == "success", entry["status"]
            return entry["outputs"]
        time.sleep(0.1)
    raise RuntimeError("Timed out waiting for image output")


def check_png(file, enabled):
    raw = file.read_bytes()
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    pos, text, pixels = 8, {}, []
    while pos < len(raw):
        size, tag = struct.unpack_from(">I4s", raw, pos)
        body = raw[pos + 8:pos + 8 + size]
        if tag == b"tEXt":
            key, value = body.split(b"\0", 1)
            text[key.decode()] = json.loads(value)
        if tag == b"IDAT":
            pixels.append(body)
        if not enabled:
            assert tag not in (b"tEXt", b"zTXt", b"iTXt", b"eXIf"), tag
        pos += size + 12
    assert pos == len(raw) and pixels
    if enabled:
        assert text["prompt"]["1"]["_meta"]["title"] == "test-private-title"
        assert text["workflow"]["title"] == "test-private-workflow"
        assert text["custom"] == "test-private-extra"
        assert text["sdmlx_positive_prompt"] == "test-private-positive"
    else:
        assert b"test-private-" not in raw
    return b"".join(pixels)


def test(root):
    for _ in range(100):
        try:
            args = api("system_stats")["system"]["argv"]
            assert args[args.index("--data") + 1] == str(root / "data")
            break
        except OSError:
            time.sleep(0.1)
    else:
        raise RuntimeError("Test server did not start")
    previous, reference = set(), None
    for setting in (None, False, True):
        if setting is not None:
            subprocess.run(["defaults", "write", domain, "embedPNGMetadata", "-bool", str(setting)], check=True)
        outputs = render()
        assert set(outputs) == {"2", "3", "4", "5"}
        for node, ui in outputs.items():
            assert len(ui["images"]) == 2
            for descriptor in ui["images"]:
                where = "temp/previews" if node == "5" else "output"
                file = root / where / descriptor["subfolder"] / descriptor["filename"]
                assert file not in previous, "Stale image from the previous metadata setting"
                previous.add(file)
                pixels = check_png(file, setting is not False)
                reference = reference or pixels
                assert pixels == reference
        assert render() == outputs, "Same setting should still reuse cached results"
        print(f"OK setting={setting}, three save nodes and preview, two images each")
    print("OK identical PNG image data and correct cache behavior")
    for _ in range(20):
        log = "".join(entry["m"] for entry in api("internal/logs/raw")["entries"])
        if log.count("Prompt executed in") >= 2:
            break
        time.sleep(0.1)
    assert "Got prompt" in log and "Prompt executed in" in log and "cached" in log and "peak" in log
    assert "test-private" not in log
    print("OK execution log contains timings and cache information without private metadata")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        for sub in ("session", "workflows", "temp/previews", "output"):
            (root / sub).mkdir(parents=True)
        server = subprocess.Popen([app / "MacOS/comfyui-s-server", "--port", str(port),
                                   "--data", root / "data", "--output", root / "output",
                                   "--configs", resources / "sdxl", "--frontend", resources / "frontend"],
                                  cwd=root, stdout=subprocess.DEVNULL,
                                  env=dict(os.environ, COMFYSWIFT_PREFERENCES_DOMAIN=domain,
                                           COMFYSWIFT_APP_DATA=str(root)))
        try:
            test(root)
        finally:
            server.terminate()
            server.wait(timeout=10)
            subprocess.run(["defaults", "delete", domain], stderr=subprocess.DEVNULL)
