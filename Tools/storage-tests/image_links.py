"""Exercise the packaged server against disposable linked input/output libraries."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tools/model-catalog"))
from test_detection import server

PORT = 18349
BASE = f"http://127.0.0.1:{PORT}/api/"


def post(route, data):
    req = Request(BASE + route, json.dumps(data).encode(), {"Content-Type": "application/json"})
    with urlopen(req, timeout=10) as response:
        return json.load(response)


def load(get, node, image, **options):
    graph = {"1": dict(class_type=node, inputs=dict(image=image, **options)),
             "2": dict(class_type="PreviewImage", inputs=dict(images=["1", 0]))}
    key = post("prompt", {"prompt": graph})["prompt_id"]
    for _ in range(200):
        result = get("history/" + key).get(key)
        if result:
            assert result["status"]["completed"] and result["outputs"]["2"]["images"], result["status"]
            return
        time.sleep(.05)
    raise TimeoutError(node)


def check(tmp, get):
    def browse(kind="input", sub="", **params):
        return get("sdmlx/image-browser?" + urlencode(dict(type=kind, subfolder=sub, **params)))

    def values(result):
        return {entry["value"] for entry in result["images"]}

    folders = set(browse()["directories"])
    assert {"Photos", "shortcut", "local", "album.png"} <= folders, folders
    assert not {"self", "missing", "loop1", "loop2"} & folders
    assert set(browse(sub="Photos")["directories"]) == {"Photos/extra"}
    assert "Photos/extra/back" not in browse(sub="Photos/extra")["directories"]
    paths = {"Photos/extra/test.png", "shortcut/extra/test.png", "album.png/extra/test.png",
             "local/test.png", "real/test.png", "linked-test.png"}
    found = browse(q="test.png")
    assert values(found) == paths, found
    assert found["total"] == len(paths)
    pages = [browse(q="test.png", offset=i, limit=2, sort="date_desc") for i in range(0, len(paths), 2)]
    assert set.union(*map(values, pages)) == paths
    assert values(browse("output", "album/extra")) == {"album/extra/test.png [output]"}
    # Neither a full R refresh nor a single-node lookup should walk the library.
    definitions = get("object_info")
    for node in ["LoadImage", "SDMLX_LoadImageScale", "SDMLX_LoadImageAdvanced"]:
        for info in (definitions, get("object_info/" + node)):
            choices, options = info[node]["input"]["required"]["image"]
            assert choices == [] and options["image_upload"], node
    assert "linked-test.png" in browse(menu=1)["paths"]
    assert "Photos/extra/test.png" not in browse(menu=1)["paths"]
    assert browse(sub="Photos/extra", menu=1)["paths"] == ["Photos/extra/test.png"]
    assert browse("output", "album/extra", menu=1)["paths"] == ["album/extra/test.png"]
    # Simulate a change in Finder, then an explicit refresh while the cache is hot.
    new = tmp / "other/img2.png"
    shutil.copyfile(tmp / "other/test.png", new)
    assert browse(sub="Photos/extra", menu=1)["paths"] == ["Photos/extra/img2.png", "Photos/extra/test.png"]
    assert browse(sub="Photos/extra", sort="name_desc")["images"][0]["filename"] == "test.png"
    new.unlink()
    get("object_info")
    assert browse(sub="Photos/extra", menu=1)["paths"] == ["Photos/extra/test.png"]
    assert not {"lost.png", "album.png"} & set(browse(menu=1)["paths"])
    assert "lost.png" not in values(browse())
    for method in ["sdmlx/image-browser/thumbnail", "view"]:
        with urlopen(BASE + method + "?type=input&subfolder=Photos/extra&filename=test.png", timeout=10) as response:
            assert len(response.read()) > 100
    load(get, "LoadImage", "Photos/extra/test.png")
    load(get, "SDMLX_LoadImageScale", "linked-test.png", original_size=True, scale_to_mp=1.0)
    load(get, "SDMLX_LoadImageScale", "album/extra/test.png [output]", original_size=True, scale_to_mp=1.0)
    load(get, "SDMLX_LoadImageAdvanced", "shortcut/extra/test.png", scale_mode="original",
         upscale_method="lanczos", mask_method="nearest-exact", megapixels=1.0, max_side=1024,
         allow_upscale=False, width=1024, height=1024, scale_by=1.0, multiple=1)
    prompts = get("sdmlx/prompt-browser?library=input&folder=Photos&view=gallery&q=sample.txt")
    assert [i["path"] for i in prompts["images"]] == ["Photos/extra/sample.txt"]
    assert get("sdmlx/prompt-browser?library=input&folder=Photos")["items"] == [dict(name="extra", directory=True)]
    try:
        post("sdmlx/image-browser/trash", dict(type="input", filename="album.png"))
    except HTTPError as e:
        assert e.code == 400
    else:
        raise AssertionError("Allowed trashing a folder named like an image")
    assert (tmp / "input/album.png/extra/test.png").is_file()
    print("PASS linked galleries, aliases, loops, broken links, pagination, previews, three loaders and folder protection")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for sub in ["app", "models", "library/real", "outside", "other", "output", "data", "temp/previews"]:
            (tmp / sub).mkdir(parents=True)
        os.environ["COMFYSWIFT_APP_DATA"] = str(tmp / "app")
        (tmp / "input").symlink_to(tmp / "library")
        for dest in ["library/real/test.png", "other/test.png"]:
            shutil.copyfile(ROOT / "Resources/sdmlx-templates/input/cat-small.png", tmp / dest)
        (tmp / "other/sample.txt").write_text("sample")
        for name, target in {
            "input/Photos": tmp / "outside", "input/shortcut": "Photos", "input/album.png": "Photos",
            "output/album": "../outside", "outside/extra": "../other", "other/back": tmp / "outside",
            "input/local": "real", "input/linked-test.png": "../other/test.png",
            "input/self": ".", "input/loop1": "loop2", "input/loop2": "loop1",
            "input/missing": "gone", "input/lost.png": "absent.png"
        }.items():
            (tmp / name).symlink_to(target)
        with server(tmp, port=PORT) as get:
            check(tmp, get)
