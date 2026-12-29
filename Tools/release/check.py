"""Offline beta checks. Run after make-app.sh, optionally with a source tar.gz."""
from pathlib import Path, PurePosixPath
import io
import json
import os
import plistlib
import re
import socket
import sys
import tempfile
import tarfile
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
CONTENTS = ROOT / "dist/ComfyUI-S.app/Contents"
RES = CONTENTS / "Resources"
VERSION = (ROOT / "VERSION").read_text().strip()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_name(name):
    p = PurePosixPath(name)
    require(not p.is_absolute() and ".." not in p.parts, f"Unexpected path {name}")
    require(not {".git", ".DS_Store", ".xcbuild", ".env"}.intersection(p.parts), f"Private artifact {p}")
    require(p.suffix.lower() not in {".p12", ".pfx", ".mobileprovision"}, f"Signing material {p}")


def check_bytes(name, data):
    # Report the file, never the matched private string.
    for folder in (Path.home(), ROOT):
        require((str(folder) + "/").encode() not in data, f"Local path in {name}")
    require(not re.search(rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----", data),
            f"Private key in {name}")

    if name.endswith(".png"):
        # Match the PNG keyword, including SDMLX's positive/negative prompt fields.
        require(not re.search(rb"(?:tEXt|zTXt|iTXt)[^\0]{0,79}(?:prompt|workflow)\0", data, re.I),
                f"Embedded generation data in {name}")
    if name.endswith(".tar.xz"):
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:xz") as nested:
            for item in nested:
                check_name(item.name)
                require(not item.uname and not item.gname and not item.uid and not item.gid,
                        f"Non-anonymous ownership in {name}")
                require(item.isfile() or item.isdir(), f"Unexpected member in {name}")
                if item.isfile():
                    check_bytes(item.name, nested.extractfile(item).read())


def check_documents():
    files = {
        "LICENSE": "LICENSE",
        "Package.resolved": "licenses/Package.resolved",
        "Vendor/comfyui-frontend/LICENSE": "licenses/ComfyUI-frontend-LICENSE.txt",
        "Sources/SDXLEngine/LICENSE-mlx-swift-examples.txt": "licenses/LICENSE-mlx-swift-examples.txt",
    }
    for path in (ROOT / "Tools/licenses").glob("*"):
        if path.is_file() and not path.name.startswith("."):
            files[str(path.relative_to(ROOT))] = "licenses/" + path.name
    for path in (ROOT / "Vendor/node-packs").glob("*/LICENSE"):
        files[str(path.relative_to(ROOT))] = str(path.relative_to(ROOT / "Vendor"))
    for name in ("sdmlx-web/LICENSE", "vae_approx/LICENSE-taehv", "vae_approx/LICENSE-taesd"):
        files[("Vendor/" if name.startswith("sdmlx") else "Resources/") + name] = name
    for src, dst in files.items():
        require((ROOT / src).read_bytes() == (RES / dst).read_bytes(), f"Release copy differs: {dst}")
    guide = (ROOT / "GUIDE.md").read_text().replace("](Tools/licenses/", "](licenses/")
    require(guide == (RES / "README.md").read_text(), "App guide differs")
    for image in re.findall(r'<img src="(media/[^"]+)"', guide):
        require((ROOT / image).read_bytes() == (RES / image).read_bytes(), f"App guide image differs: {image}")
    notes = (ROOT / "RELEASE_NOTES.md").read_text().replace("](GUIDE.md#", "](README.md#")
    require(notes == (RES / "RELEASE_NOTES.md").read_text(), "App release notes differ")
    for doc in (guide, notes, (ROOT / "README.md").read_text(), (ROOT / "NODES.md").read_text()):
        require(VERSION in " ".join(doc.splitlines()[:10]), "Check release documentation version")
    notices = (RES / "licenses/NOTICES.md").read_text()
    frontend = json.loads((RES / "frontend/build-manifest.json").read_text())
    require(frontend["distribution"] == "localhost" and frontend["commit"] in notices,
            "Check frontend build and source link")
    pins = json.loads((RES / "licenses/Package.resolved").read_text())["pins"]
    for pin in pins:
        package = pin["identity"]
        require(any((RES / "licenses/swift-packages").glob(package + "-LICENSE*")),
                f"Missing license for {package}")
    print(f"PASS release documents, frontend revision and {len(pins)} Swift package licenses")


def check_app():
    with (CONTENTS / "Info.plist").open("rb") as f:
        info = plistlib.load(f)
    require(info["CFBundleShortVersionString"] == VERSION == info["CFBundleVersion"], "Version mismatch")
    require(not info.get("ComfySwiftUpdateRepo"), "Unexpected update feed in beta")
    check_documents()
    for path in ["licenses/NOTICES.md", "AppIcon.icns", "frontend/index.html"]:
        require((RES / path).is_file(), f"Missing {path}")
    for path in CONTENTS.rglob("*"):
        rel = str(path.relative_to(CONTENTS))
        check_name(rel)
        if path.is_file():
            check_bytes(rel, path.read_bytes())


def check_node_catalog():
    # Query the packaged server with isolated data, preferences and model folders.
    sys.path.insert(0, str(ROOT / "Tools/model-catalog"))
    from test_detection import server
    from unittest.mock import patch

    documented = set(re.findall(r"^\| .*\| `([^`]+)` \|$", (ROOT / "NODES.md").read_text(), re.M))
    with tempfile.TemporaryDirectory() as work, patch.dict(os.environ, COMFYSWIFT_APP_DATA=work):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        with server(Path(work), port=port) as get:
            catalog = get("object_info")
    require(set(catalog) == documented, f"Node catalog mismatch: {set(catalog) ^ documented}")
    for key, node in catalog.items():
        require("lab" not in node["category"].lower().split("/"), f"Development node in release: {key}")
    print(f"PASS packaged server matches all {len(documented)} documented nodes")


def check_templates():
    catalog = json.loads((RES / "models.json").read_text())
    count = 0
    for key, model in catalog.items():
        check_name(model["dir"])
        require(model["files"] and sum(f["size"] for f in model["files"]) == model["size"], key)
        for f in model["files"]:
            check_name(f["name"])
            url = urlparse(f["url"])
            require(url.scheme == "https" and url.netloc == "huggingface.co" and not url.query and
                    re.search(r"/resolve/[0-9a-f]{40}/", url.path), f"Unpinned download in {key}")
            if not model["gated"]:
                require(re.fullmatch(r"[a-f0-9]{64}", f.get("sha256") or ""), f"Missing digest in {key}")
                count += 1
    templates = RES / "sdmlx-templates"
    sources = ROOT / "Tools/sdmlx-templates"
    inputs = {name: sources / "suite/input_images" / name
              for name in ("cat-small.png", "woman.png", "cup.png")}
    inputs["reference.png"] = inputs["woman.png"]
    for name in ("krea2_livingroom.png", "lighthouse.jpg", "lisbon-tram.jpg", "red-panda.jpg"):
        inputs[name] = sources / "own/input" / name
    require(set(inputs) == {p.name for p in (templates / "input").iterdir()}, "Review input credits")
    for name, source in inputs.items():
        require(source.read_bytes() == (templates / "input" / name).read_bytes(), f"Check source of {name}")
    names = [entry["name"] for group in json.loads((templates / "index.json").read_text())
             for entry in group["templates"]]
    require(len(names) == len(set(names)) and set(names) == {p.stem for p in templates.glob("*.json")
                                                             if p.stem != "index"}, "Template index mismatch")
    for name in names:
        require((templates / (name + "-1.jpg")).is_file(), f"No preview for {name}")
        workflow = json.loads((templates / (name + ".json")).read_text())
        req = workflow["extra"]["comfyui_s"]
        for key in req.get("models", []) + req.get("any", []):
            require(key in catalog, f"Unknown model {key} in {name}")
        outputs = []
        for graph in [workflow] + workflow.get("definitions", {}).get("subgraphs", []):
            for node in graph["nodes"]:
                require(node["type"] not in ("LoadImage", "SaveImage"), f"Standard image node in {name}")
                if node["type"] == "SDMLX_SaveImage":
                    require(node["widgets_values"][1:] == ["full_image", "auto"], f"Live preview settings in {name}")
                if node["type"] in ("SDMLX_SaveImage", "SaveVideo"):
                    outputs.append(node["type"])
                if node["type"] == "SDMLX_LoadImageScale":
                    file = node["widgets_values"][0]
                    check_name(file)
                    require(isinstance(node["widgets_values"][2], bool), f"Missing original_size in {name}")
                    require((templates / "input" / file).is_file(), f"Missing input for {name}")
        require(outputs, f"Missing final output in {name}")
    print(f"PASS {len(names)} templates, {len(catalog)} catalog entries, {count} pinned automatic downloads")


def check_archive(archive):
    prefix = f"ComfyUI-S-{VERSION}/"
    with tarfile.open(archive, "r:gz") as source:
        for entry in source:
            check_name(entry.name)
            require(entry.uname in ("", "root") and entry.gname in ("", "root") and
                    not entry.uid and not entry.gid, "Non-anonymous archive owner")
            require(entry.isfile() or entry.isdir(), "Unsupported archive entry")
            require(entry.name == prefix[:-1] or entry.name.startswith(prefix), "Unexpected archive root")
            if entry.isfile():
                check_bytes(entry.name, source.extractfile(entry).read())
        required = ["README.md", "GUIDE.md", "NODES.md", "BENCHMARKS.md", "RELEASE_NOTES.md",
                    "LICENSE", "make-app.sh", "Package.resolved",
                    "VERSION", "Tools/patch-image-compare.py", "Tools/patch-sdmlx-web.py",
                    "Vendor/comfyui-frontend/LICENSE", "Sources/SDXLEngine/LICENSE-mlx-swift-examples.txt"]
        required.extend(str(p.relative_to(ROOT)) for p in (ROOT / "Tools/licenses").glob("*")
                        if p.is_file() and not p.name.startswith("."))
        required.extend(str(p.relative_to(ROOT)) for p in (ROOT / "media").glob("*")
                        if p.is_file() and not p.name.startswith("."))
        for path in required:
            require(source.extractfile(prefix + path).read() == (ROOT / path).read_bytes(), path)
    print("PASS source archive structure and local path scan")


if __name__ == "__main__":
    check_app()
    check_node_catalog()
    check_templates()
    if len(sys.argv) > 1:
        check_archive(sys.argv[1])
