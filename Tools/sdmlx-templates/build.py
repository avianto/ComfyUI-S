#!/usr/bin/env python3
"""Builds Resources/sdmlx-templates: the SDMLX Suite workflows that run in ComfyUI-S, as a category of the editor's
template dialog.

  python3 -I Tools/sdmlx-templates/build.py [<workflows folder, default Tools/sdmlx-templates/suite>] [<previews folder>] [<out>]

suite/ holds the Suite's workflows as they are, own/ the ones made for this app. Each template gets what a new user needs:
"needs" (model ids of Resources/models.json, stored as workflow extra.comfyui_s for web/model_downloads.js), "replace" (file
names -> the freely available ones), "set" (node type -> [widget, value]), "nodes" (node id -> [widget, value] or a list of such pairs), "note" (text of the note node). "skip": not shipped.
manifest.json lists each template: file (relative to the workflows folder), group, title,
description, tags, optional models (default: the group's entry in "models", the editor's model filter) and the test output to use as preview ("preview": file name in the outputs folder, image or video).
Previews become 512 px JPEGs (sips for images, Quick Look for the first frame of videos).
"""
import json, os, shutil, subprocess, sys, tempfile

here = os.path.dirname(os.path.abspath(__file__))
suite = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "suite")
catalog = json.load(open(os.path.join(here, "..", "..", "Resources", "models.json")))
outputs = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "previews")
out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(here, "..", "..", "Resources", "sdmlx-templates")
manifest = json.load(open(os.path.join(here, "manifest.json")))

def image_nodes(graph):
    """Adapt Suite image I/O after applying the template's original widget overrides."""
    nodes = graph["nodes"]
    # Older SDXL and detailer templates end in PreviewImage. Leave intermediate
    # views (Canny, FaceID crops, etc.) alone, even when they have no title.
    by_id = {n["id"]: n["type"] for n in nodes}
    sources = {}
    for link in graph["links"]:
        if isinstance(link, list):
            sources[link[0]] = by_id.get(link[1])
        else:
            sources[link["id"]] = by_id.get(link["origin_id"])
    final = {"SDMLX_KSampler", "SDMLX_InpaintDetailer", "SDMLX_HiresFix"}
    preview_only = not {"SaveImage", "SDMLX_SaveImage", "SaveVideo"}.intersection(by_id.values())
    resized = set()
    for n in nodes:
        kind = n["type"]
        old_height = n["size"][1]
        if kind in ("LoadImage", "SDMLX_LoadImageScale"):
            # Plain LoadImage never resizes. Suite scale nodes already specify a
            # megapixel target and predate the original_size toggle.
            v = n["widgets_values"]
            original = kind == "LoadImage" or (len(v) > 2 and v[2] is True)
            mp = 1 if kind == "LoadImage" else v[1]
            n["type"] = "SDMLX_LoadImageScale"
            widgets = [("image", "COMBO", v[0]), ("scale_to_mp", "FLOAT", mp),
                       ("original_size", "BOOLEAN", original), ("upload", "IMAGEUPLOAD", "image")]
            for output in n["outputs"]:
                output["name"] = output["localized_name"] = output["type"].lower()
            n["size"][1] = max(n["size"][1], 400)
        elif kind == "SaveImage" or (kind == "PreviewImage" and preview_only
                                     and sources.get(n["inputs"][0]["link"]) in final):
            prefix = n["widgets_values"][0] if kind == "SaveImage" else "ComfyUI-S"
            n["type"] = "SDMLX_SaveImage"
            widgets = [("filename_prefix", "STRING", prefix), ("preview", "COMBO", "full_image"),
                       ("preview_method", "COMBO", "auto")]
            n["size"] = [max(n["size"][0], 500), max(n["size"][1], 640)]
        else:
            continue
        if n["size"][1] > old_height:
            resized.add(n["id"])
        props = n.setdefault("properties", {})
        if kind != n["type"]:
            props.pop("cnr_id", None)
            props.pop("ver", None)
        props["Node name for S&R"] = n["type"]
        inputs = {i["name"]: i for i in n["inputs"]}
        n["inputs"] = [inputs["images"]] if "images" in inputs else []
        for key, dtype, _ in widgets:
            n["inputs"].append(dict(name=key, localized_name=key, type=dtype,
                                    widget={"name": key}, link=inputs.get(key, {}).get("link")))
        n["widgets_values"] = [value for _, _, value in widgets]
        n["widgets_values_named"] = {key: value for key, _, value in widgets}

    # Make room for the browser and the preview controls in stacked layouts.
    above = []
    for n in sorted(nodes, key=lambda n: n["pos"][1]):
        if n["type"] not in ("SDMLX_LoadImageScale", "SDMLX_SaveImage", "Note", "MarkdownNote"):
            continue
        x, y = n["pos"]
        for left, right, bottom in above:
            if left < x + n["size"][0] and x < right:
                n["pos"][1] = max(n["pos"][1], bottom + 60)
        if n["id"] in resized or n["pos"][1] != y:
            above.append((x, x + n["size"][0], n["pos"][1] + n["size"][1]))
            for group in graph.get("groups", []):
                box = group["bounding"]
                if box[0] <= x < box[0]+box[2] and box[1] <= y < box[1]+box[3]:
                    box[2] = max(box[2], x + n["size"][0] - box[0] + 10)
                    box[3] = max(box[3], n["pos"][1] + n["size"][1] - box[1] + 10)

def prepare(wf, t):
    nodes = wf["nodes"] + [n for s in wf.get("definitions", {}).get("subgraphs", []) for n in s["nodes"]]
    # Keep upstream workflow files intact and translate only their display titles.
    titles = {
        "LTX-2.3 — Start hier": "LTX-2.3 — Start Here",
        "Startbild — Szene / Pose": "Starting image — Scene / Pose",
        "FaceID — Identitaetsreferenz": "FaceID — Identity reference",
        "Keyframes — experimenteller Workflow": "Keyframes — Experimental Workflow"
    }
    for item in nodes + wf.get("groups", []):
        if item.get("title") in titles:
            item["title"] = titles[item["title"]]
    replace, note = t.get("replace", {}), t.get("note")
    for n in nodes:
        if n["type"] == "SDMLXLTX2Sampler" and [o["name"] for o in n["outputs"]] == ["frames", "audio", "latent"]:
            n["outputs"].append({"name": "last_frame", "type": "IMAGE", "links": []})
        v = n.get("widgets_values")
        if not isinstance(v, list): continue
        n["widgets_values"] = v = [replace.get(x, x) if isinstance(x, str) else x for x in v]
        if n["type"] in t.get("set", {}):
            i, value = t["set"][n["type"]]
            v[i] = value
        if str(n["id"]) in t.get("nodes", {}):
            changes = t["nodes"][str(n["id"])]
            for i, value in (changes if isinstance(changes[0], list) else [changes]):
                v[i] = value
        if note and n["type"] in ("Note", "MarkdownNote"):
            v[0], note = note, None
            n["type"] = "Note"
    assert not note, t["file"]
    # every template runs as it is: no image node without an example image
    for graph in [wf] + wf.get("definitions", {}).get("subgraphs", []):
        image_nodes(graph)
    assert all(n["widgets_values"][0] for n in nodes if n["type"] == "SDMLX_LoadImageScale"), t["file"]
    assert any(n["type"] in ("SDMLX_SaveImage", "SaveVideo") for n in nodes), t["file"]
    needs = t["needs"]
    for id in needs.get("models", []) + needs.get("any", []): assert id in catalog, id
    wf.setdefault("extra", {})["comfyui_s"] = needs

shutil.rmtree(out, ignore_errors=True)
os.makedirs(out)
groups = {}
for t in manifest["templates"]:
    if t.get("skip"):
        print(f"skipped ({t['skip']}): {t['file']}")
        continue
    name = os.path.splitext(os.path.basename(t["file"]))[0]
    if not os.path.exists(os.path.join(outputs, t["preview"])):
        # a template joins the dialog once a test run has given it a preview
        print(f"skipped (no preview yet): {t['file']}")
        continue
    # Multiple presets can share a graph while retaining independent workflow IDs.
    source = t.get("source", t["file"])
    own = os.path.join(here, "own", source)
    wf = json.load(open(own if os.path.exists(own) else os.path.join(suite, source)))
    if "source" in t:
        wf["id"] = t["workflow_id"]
    prepare(wf, t)
    json.dump(wf, open(os.path.join(out, name + ".json"), "w"), ensure_ascii=False, indent=1)
    src = os.path.join(outputs, t["preview"])
    thumb = os.path.join(out, name + "-1.jpg")
    if src.lower().endswith((".mp4", ".mov")):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["qlmanage", "-t", "-s", "512", "-o", tmp, src], check=True, capture_output=True)
            png = os.path.join(tmp, os.path.basename(src) + ".png")
            subprocess.run(["sips", "-s", "format", "jpeg", "-s", "formatOptions", "80", png, "--out", thumb], check=True, capture_output=True)
    else:
        subprocess.run(["sips", "-Z", "512", "-s", "format", "jpeg", "-s", "formatOptions", "80", src, "--out", thumb], check=True, capture_output=True)
    g = groups.setdefault(t["group"], [])
    g.append({"name": name, "title": t["title"], "description": t["description"], "mediaType": "image", "mediaSubtype": "jpg",
              "tags": t.get("tags", []), "models": t.get("models", manifest.get("models", {}).get(t["group"], [])), "username": "SDMLX Suite", "openSource": True})

# Example input images of the Suite (cat-small.png, woman.png, cup.png): the server puts them into the input folder
# when a template is opened and they are missing there
shutil.copytree(os.path.join(suite, "input_images"), os.path.join(out, "input"))
shutil.copytree(os.path.join(here, "own", "input"), os.path.join(out, "input"), dirs_exist_ok=True)
# Names a workflow expects for its example image ("input_alias": {"reference.png": "woman.png"})
for t in manifest["templates"]:
    for alias, src in t.get("input_alias", {}).items():
        shutil.copyfile(os.path.join(suite, "input_images", src), os.path.join(out, "input", alias))

icons = manifest.get("icons", {})
index = [{"moduleName": "default", "category": manifest["category"], "title": g, "icon": icons.get(g, "icon-[lucide--image]"),
          "type": "video" if "LTX" in g else "image", "templates": ts} for g, ts in groups.items()]
json.dump(index, open(os.path.join(out, "index.json"), "w"), ensure_ascii=False, indent=1)
print(f"{sum(len(v) for v in groups.values())} templates in {len(groups)} groups -> {out}")
