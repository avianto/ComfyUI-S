"""Run after make-app.sh. Only disposable model headers, no inference."""
from pathlib import Path
import json
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen
from test_detection import PROJECT, server, weights


def post(route, data):
    request = Request("http://127.0.0.1:8197/api/" + route, json.dumps(data).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=30) as reply:
        return json.load(reply)


def test_qwen_packages(root):
    # Both CLIP menus show labels, while the actual folder lives in another model root.
    other = root / "extra"
    encoders = other / "text_encoders"
    packages = [
        ("Qwen3.5-4B PE", "small.sdmlx", "qwen3_5", 2560),
        ("Qwen3.5-9B PE", "medium.sdmlx", "qwen3_5", 4096),
        ("Qwen3.8-27B", "large.sdmlx", "qwen3_5", 5120),
        ("Qwen4-35B", "moe.sdmlx", "qwen4_moe", 2048),
        ("Qwen3.5-4B PE", "plain", "qwen3_5", 2560),
    ]
    for _, name, kind, width in packages:
        package = encoders / "nested" / name
        package.mkdir(parents=True)
        (package/"config.json").write_text(json.dumps({"model_type": kind, "text_config": {"hidden_size": width}}))
    loaders = [("SDMLX_CLIPLoader", "text_encoder_name"), ("CLIPLoader", "clip_name")]
    labels = [f"{family} / nested/{name}" for family, name, _, _ in packages]
    with server(root, [other]) as get:
        def selections(loader, field):
            return get("object_info/"+loader)[loader]["input"]["required"][field][0]
        for loader, field in loaders:
            assert set(labels) <= set(selections(loader, field))
        # A newly added file would appear if resolving a valid label forced a full refresh.
        weights(encoders/"new.safetensors", {"dummy": [1]})
        items = [dict(node=n, field=k, value=v) for n, k in loaders for v in labels]
        assert post("comfyswift/models/resolve", items) == []
        assert "new.safetensors" not in selections(*loaders[0]), "Unexpected model rescan"
        print("PASS Qwen 3.5, 3.8 and 4 labels without forced refresh", flush=True)
        (encoders/"nested").rename(encoders/"moved")
        expected = [dict(index=i, path=item["value"].replace("nested/", "moved/"))
                    for i, item in enumerate(items)]
        assert post("comfyswift/models/resolve", items) == expected
        assert "new.safetensors" in selections(*loaders[0])
        # Moving an extensionless package alone must also invalidate the old path.
        (encoders/"moved"/"plain").rename(encoders/"plain")
        items[-1]["value"] = expected[-1]["path"]
        assert post("comfyswift/models/resolve", items[-1:]) == [dict(index=0, path="Qwen3.5-4B PE / plain")]
        # Return the folder from the root to a subfolder. Duplicate names must stay ambiguous.
        items[-1]["value"] = "Qwen3.5-4B PE / plain"
        (encoders/"plain").rename(encoders/"moved"/"plain")
        assert post("comfyswift/models/resolve", items[-1:]) == [dict(index=0, path="Qwen3.5-4B PE / moved/plain")]
        (encoders/"moved"/"moe.sdmlx").rename(encoders/"moe.sdmlx")
        duplicate = encoders/"second"/"moe.sdmlx"
        duplicate.mkdir(parents=True)
        (duplicate/"config.json").write_bytes((encoders/"moe.sdmlx"/"config.json").read_bytes())
        assert post("comfyswift/models/resolve", items[3:4]) == [dict(index=0, ambiguous=True)]
        print("PASS relocated Qwen packages in both CLIP loaders", flush=True)


def test(root):
    models = root / "models"
    other = root / "extra"
    sdxl = {"model.diffusion_model.label_emb.0.0.weight": [1], "conditioner.embedders.1.model.x": [1]}
    weights(models/"checkpoints/new/deep/Fox.safetensors", sdxl)
    weights(other/"checkpoints/one/twin.safetensors", sdxl)
    weights(models/"checkpoints/two/twin.safetensors", sdxl)
    for path in ["loras/styles/Fox.safetensors","vae/first/Fox.safetensors","clip/encoders/X.safetensors",
                 "upscale_models/up/Fox.safetensors", "loras/styles/Grey.safetensors"]:
        weights(other/path, {"dummy": [1]})
    ltx = {k: [1] for k in ("model.diffusion_model.audio_patchify_proj.weight",
          "model.diffusion_model.prompt_adaln_single.x","text_embedding_projection.video_aggregate_embed.weight",
          "vae.decoder.x","vae.encoder.x","audio_vae.decoder.x","vocoder.bwe_generator.x")}
    weights(other/"unet/LTX2.3/Video.safetensors", ltx, model_version="2.3.0")
    with server(root, [other]) as get:
        # R requests all definitions once. Repeat immediately, inside the menu cache lifetime.
        new = "nested/Added.safetensors"
        def check_refresh(present):
            nodes = get("object_info")
            for loader in ("SDMLX_CheckpointLoader", "CheckpointLoaderSimple"):
                names = nodes[loader]["input"]["required"]["ckpt_name"][0]
                assert (new in names) == present, (loader, present, names)
            menu = get("object_info/SDMLX_CheckpointLoader")["SDMLX_CheckpointLoader"]
            assert (new in menu["input"]["required"]["ckpt_name"][0]) == present

        check_refresh(False)
        added = other/"checkpoints"/new
        weights(added, sdxl)
        check_refresh(True)
        added.unlink()
        check_refresh(False)
        print("PASS one refresh updates both checkpoint loaders and the menu cache", flush=True)

        items = [
            ("SDMLX_CheckpointLoader", "ckpt_name", "old/Fox.safetensors", "new/deep/Fox.safetensors"),
            ("CheckpointLoaderSimple", "ckpt_name", "fox.safetensors", "new/deep/Fox.safetensors"),
            ("SDMLX_CheckpointLoader", "ckpt_name", r"diffusion_models\old\Video.safetensors", "diffusion_models/LTX2.3/Video.safetensors"),
            ("SDMLX_MultiLoraLoader", "lora_1", "Fox.safetensors", "styles/Fox.safetensors"),
            ("SDMLX_LoraLoader", "lora_name", "Old/Fox.safetensors", "styles/Fox.safetensors"),
            ("LoraLoader", "lora_name", "Old/Grey.safetensors", "styles/Grey.safetensors"),
            ("VAELoader", "vae_name", "Fox.safetensors", "first/Fox.safetensors"),
            ("SDMLX_CLIPLoader", "text_encoder_name", "old/X.safetensors", "encoders/X.safetensors"),
            ("UpscaleModelLoader", "model_name", "old/Fox.safetensors", "up/Fox.safetensors"),
            ("SDMLX_CheckpointLoader", "ckpt_name", "old/twin.safetensors", "ambiguous"),
            ("SDMLX_CheckpointLoader", "ckpt_name", "two/twin.safetensors", None),
            ("SDMLX_CheckpointLoader", "ckpt_name", "MISSING.safetensors", None),
            ("SDMLX_CheckpointLoader", "ckpt_name", "diffusion_models/Fox.safetensors", None),
            ("SDMLX_CheckpointLoader", "ckpt_name", "../Fox.safetensors", None),
            ("SDMLX_CheckpointLoader", "ckpt_name", "Fox.gguf", None),
            ("PrimitiveString", "value", "Fox.safetensors", None),
            ("LoadImage", "image", "Fox.safetensors", None),
        ]
        data = [dict(node=n,field=k,value=v) for n,k,v,_ in items]
        changes = post("comfyswift/models/resolve",data)
        actual = {c["index"]:c.get("path","ambiguous") for c in changes}
        for i, item in enumerate(items):
            assert actual.get(i)==item[3],(i, item, actual)
        # Disconnected loader normalizes in the API prompt without loading its fake weights.
        graph = {"1":dict(class_type="SDMLX_CheckpointLoader", inputs=dict(ckpt_name="old/Fox.safetensors",memory_assist="auto")),
                 "2":dict(class_type="PreviewAny",inputs=dict(source="old/Fox.safetensors"))}
        job = post("prompt",dict(prompt=graph))["prompt_id"]
        for _ in range(60):
            result = get("history/"+job)
            if job in result: break
            time.sleep(.1)
        saved=result[job]["prompt"][2]
        assert saved["1"]["inputs"]["ckpt_name"]=="new/deep/Fox.safetensors" and saved["2"]==graph["2"],saved
        print("PASS model menus, duplicates, categories, secondary root and normalized API history",flush=True)
        js=Path(__file__).with_suffix(".js").resolve()
        output=subprocess.check_output(["xcrun","swift","Tools/subgraph-tests/run.swift",js],cwd=PROJECT,text=True,timeout=90)
        print(output,flush=True)
        assert "PASS relocated models in WebKit" in output
        # Both endpoints see a move even before the normal background rescan.
        a = models/"checkpoints/new/deep/Fox.safetensors"
        b = models/"checkpoints/new/Fox.safetensors"
        a.rename(b)
        changed = post("comfyswift/models/resolve",[dict(node=items[0][0],field="ckpt_name",value=items[0][3])])
        assert changed == [dict(index=0,path="new/Fox.safetensors")], changed
        b.rename(a)
        graph["1"]["inputs"]["ckpt_name"]="new/Fox.safetensors"
        job = post("prompt",dict(prompt=graph))["prompt_id"]
        for _ in range(60):
            result = get("history/"+job)
            if job in result: break
            time.sleep(.1)
        assert result[job]["prompt"][2]["1"]["inputs"]["ckpt_name"]==items[0][3]
        print("PASS moves while server is running")


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as work:
        test_qwen_packages(Path(work))
    with tempfile.TemporaryDirectory() as work:
        test(Path(work))
