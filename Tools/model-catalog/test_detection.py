"""Run after make-app.sh. Exercise the app server against disposable model roots."""
import contextlib
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen
import uuid

PROJECT = Path(__file__).resolve().parents[2]
RES = PROJECT / "dist/ComfyUI-S.app/Contents/Resources"
CATALOG = json.loads((RES / "models.json").read_text())


@contextlib.contextmanager
def server(tmp, extra=(), port=8197, preferences=None):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
    models = tmp / "models"
    options = dict(port=port, parent=os.getpid(), data=tmp/"data", input=tmp/"input",
                   output=tmp/"output", models=models/"SDMLX", checkpoints=models/"checkpoints",
                   loras=models/"loras", frontend=RES/"frontend", web=RES/"web", configs=RES/"sdxl",
                   catalog=RES/"models.json", workflows=RES/"workflows", sdmlx_web=RES/"sdmlx-web",
                   custom_nodes=RES/"node-packs", sdmlx_templates=RES/"sdmlx-templates",
                   model_roots=";".join(map(str, extra)), app_version=(PROJECT/"VERSION").read_text().strip())
    args = [RES.parent/"MacOS/comfyui-s-server"]
    for key, value in options.items():
        args.extend(["--" + key.replace("_", "-"), str(value)])
    def get(path):
        with urlopen(f"http://127.0.0.1:{port}/api/{path}", timeout=45) as response:
            return json.load(response)
    with (tmp/"server.log").open("w") as log:
        proc = subprocess.Popen(args, cwd=tmp, stdout=log, stderr=log,
                                env=dict(os.environ, COMFYSWIFT_PREFERENCES_DOMAIN=preferences or "test." + uuid.uuid4().hex))
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError((tmp/"server.log").read_text()[-1000:])
                try:
                    get("system_stats")
                    break
                except OSError:
                    time.sleep(.2)
            else:
                raise TimeoutError("Server startup")
            yield get
        finally:
            proc.terminate()
            proc.wait(timeout=15)


def weights(path, shapes, **metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"__metadata__": metadata}
    offset = 0
    for name, shape in shapes.items():
        end = offset + math.prod(shape) * 2
        header[name] = dict(dtype="BF16", shape=shape, data_offsets=[offset, end])
        offset = end
    raw = json.dumps(header, separators=(",", ":")).encode()
    with path.open("wb") as file:
        file.write(struct.pack("<Q", len(raw)) + raw)
        file.truncate(8 + len(raw) + offset)


def sdxl_adapters(extra):
    """Small headers with the SDXL adapter signatures, in non-default folders."""
    buffalo = extra/"insightface/models/buffalo_l"
    buffalo.mkdir(parents=True, exist_ok=True)
    (buffalo/"w600k_r50.onnx").write_bytes(b"fixture")
    cn = extra/"controlnet/guide/map.safetensors"
    weights(cn, {"task_embedding": [8, 320], "control_add_embedding.linear_1.weight": [1280, 2048],
                 "down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight": [1, 2048],
                 "controlnet_mid_block.weight": [1], "controlnet_cond_embedding.conv_in.weight": [1]})
    weights(extra/"clip_vision/nested/encoder.safetensors", {
        "vision_model.embeddings.patch_embedding.weight": [1280, 3, 14, 14],
        "vision_model.encoder.layers.31.self_attn.k_proj.weight": [1280, 1280],
        "visual_projection.weight": [1024, 1280]})
    weights(extra/"ipadapter/nested/ref.safetensors", {
        "ip_adapter.139.to_k_ip.weight": [1, 2048], "ip_adapter.0.to_q_lora.down.weight": [1],
        "image_proj.proj.0.weight": [1], "image_proj.perceiver_resampler.proj_in.weight": [1]})
    (buffalo/"det_10g.onnx").write_bytes(b"fixture")
    return cn


def test(root):
    extra = root/"shared"
    te = extra/"clip"
    vae = extra/"vae"
    models = extra/"unet"
    plain = {"model.embed_tokens.weight": [1,2560], "model.layers.35.input_layernorm.weight": [2560],
             "model.layers.34.mlp.down_proj.weight": [1], "model.layers.35.mlp.down_proj.weight": [1], "model.layers.0.self_attn.q_norm.weight": [128]}
    weights(te/"qwen3vl_4b_fp8_scaled.safetensors", plain)
    vision = {"model.visual." + k: [1] for k in ("patch_embed.proj.weight", "pos_embed.weight", "blocks.0.attn.qkv.weight")}
    weights(te/"other"/"vision.safetensors", {**plain, **vision, "model.layers.35.input_layernorm.weight": [4096]})
    weights(vae/"ae.safetensors", {"encoder.conv_in.weight": [1], "decoder.conv_in.weight": [512,4,3,3]})
    weights(vae/"test"/"real.safetensors", {"encoder.conv_in.weight": [1], "decoder.conv_in.weight": [512,16,3,3],
                                             "decoder.up.0.block.0.conv1.weight": [1]})
    weights(models/"krea2_turbo_int8_convrot.safetensors", {"cap_embedder.1.weight": [3840,2560],
                                                          "noise_refiner.0.attention.k_norm.weight": [1]})
    flux = {"double_stream_modulation_img.lin.weight": [1], "single_blocks.0.linear1.weight": [1]}
    # A plausible name and partial header must not unlock the FLUX 3 template.
    weights(models/"flux3-image-klein-bf16.safetensors", {
        "ref_time_in.in_layer.weight": [3072, 256], "emb_in.image.weight": [3072, 128]})
    weights(models/"small.safetensors", dict(flux, **{"txt_in.weight": [1,7680]}))
    weights(models/"dev.safetensors", dict(flux, **{"txt_in.weight": [1,15360]}))
    weights(models/"large.safetensors", dict(flux, **{"txt_in.weight": [1,12288]}), variant="klein 9B KV")
    weights(models/"old.safetensors", {"embed_image_indicator.weight": [1], "final_layer.linear.weight": [1]})
    package = extra/"SDMLX"/"nested"/"renamed.sdmlx"
    weights(package/"weights.safetensors", {"transformer_blocks.31.attn.to_q.weight": [1], "txt_in.text_norm.weight": [1]})
    (package/"manifest.json").write_text(json.dumps(dict(base_model_family="qwen21", transformer_checkpoint=dict(path="weights.safetensors"))))
    gemma = extra/"SDMLX"/"text_encoders"/"sub"/"unknown.sdmlx"
    prefix = "language_model.model."
    weights(gemma/"a.safetensors", {prefix+"embed_tokens.weight": [1], prefix+"norm.weight": [3840]})
    weights(gemma/"b.safetensors", {prefix+f"layers.{i}.self_attn.q_proj.weight": [1] for i in range(48)})
    (gemma/"config.json").write_text(json.dumps(dict(model_type="gemma3", text_config=dict(hidden_size=3840))))
    (gemma/"model.safetensors.index.json").write_text(json.dumps(dict(weight_map=dict(old="old.safetensors"))))
    (gemma/"tokenizer.json").write_text("{}")
    ltx = extra/"SDMLX"/"video"/"renamed.sdmlx"
    for part in ["transformer-dev", "audio_vae", "vae_decoder", "vae_encoder", "vocoder", "connector"]:
        weights(ltx/(part + ".safetensors"), {"dummy": [1]})
    (ltx/"split_model.json").write_text(json.dumps(dict(model_version="2.3.0")))
    shadow = root/"models/SDMLX/video/renamed.sdmlx"
    shadow.mkdir(parents=True)
    with server(root, [extra], port=8196) as get:
        def query(*ids):
            return {i["id"]: i for i in get("comfyswift/models?ids=" + ",".join(ids))["items"]}
        result = query(*CATALOG)
        detected = {k: i["rel"] for k, i in result.items() if i["installed"]}
        assert detected == {"qwen3_4b": "qwen3vl_4b_fp8_scaled.safetensors", "qwen3vl_8b": "other/vision.safetensors",
                            "flux_vae": "test/real.safetensors", "zimage_turbo": "krea2_turbo_int8_convrot.safetensors",
                            "klein4b": "small.safetensors", "klein9b_kv": "large.safetensors",
                            "qwen21": "nested/renamed.sdmlx", "gemma3": "text_encoders/sub/unknown.sdmlx",
                            "ltx23_dev": "video/renamed.sdmlx"}, detected
        assert result["qwen21"]["selection"] == "sdmlx/nested/renamed.sdmlx"
        # Empty and partial packages in the first root must not shadow a complete copy.
        assert result["ltx23_dev"]["selection"] == "sdmlx/video/renamed.sdmlx"
        (shadow/"split_model.json").write_bytes((ltx/"split_model.json").read_bytes())
        for part in ltx.glob("*.safetensors"):
            (shadow/part.name).write_bytes(b"" if part.name == "connector.safetensors" else part.read_bytes())
        assert query("ltx23_dev")["ltx23_dev"]["installed"]
        print("PASS LTX 2.3 empty and incomplete earlier packages")
        # Matching dimensions and a plausible filename cannot establish the 9B variant.
        ambiguous = {**flux, "txt_in.weight": [4096,12288], "img_in.weight": [4096,128],
                     **{f"double_blocks.{i}.img_attn.qkv.weight": [512] for i in range(8)},
                     **{f"single_blocks.{i}.linear1.weight": [512] for i in range(24)}}
        weights(models/"flux-2-klein-9b.safetensors", ambiguous)
        assert not query("klein9b")["klein9b"]["installed"]
        weights(models/"other"/"unknown.safetensors", dict(flux, **{"txt_in.weight": [1,12288]}), variant="klein 9B")
        variants = query("klein9b", "klein9b_kv")
        assert variants["klein9b"]["rel"] == "other/unknown.safetensors"
        assert variants["klein9b_kv"]["rel"] == "large.safetensors"
        print("PASS FLUX.2 Klein 9B standard / KV isolation")
        # Filenames and folders alone do not identify the SDXL adapters.
        parts = ("sdxl_union_promax", "sdxl_faceid_plusv2", "sdxl_vision_h", "insightface_buffalo_l")
        for key in parts[:3]:
            item = CATALOG[key]
            weights(extra/item["dir"]/item["files"][0]["name"], {"unrelated": [1]})
        buffalo = extra/"insightface/models/buffalo_l"
        buffalo.mkdir(parents=True)
        (buffalo/"w600k_r50.onnx").write_bytes(b"fixture")
        assert not any(i["installed"] for i in query(*parts).values())
        cn = sdxl_adapters(extra)
        found = query(*parts)
        assert [found[k].get("rel") for k in parts] == [
            "guide/map.safetensors", "nested/ref.safetensors", "nested/encoder.safetensors", "models/buffalo_l"], found
        weights(cn, {"task_embedding": [6, 320]})
        assert not query(parts[0])[parts[0]]["installed"]
        print("PASS SDXL FaceID Plus V2, ViT-H, buffalo_l pair and ControlNet Union ProMax")
        weights(te/"qwen3vl_4b_fp8_scaled.safetensors", {**plain, **vision})
        updated = query("qwen3_4b", "qwen3vl_4b")
        assert updated["qwen3vl_4b"]["installed"] and not updated["qwen3_4b"]["installed"]
        (gemma/"b.safetensors").unlink()
        (ltx/"connector.safetensors").unlink()
        assert not any(i["installed"] for i in query("gemma3", "ltx23_dev").values())
        # Full LTX 2.3 fine-tunes often omit variant metadata. Check all
        # required components, variant precedence and isolation from Distilled.
        ltx_keys = {k: [1] for k in ("model.diffusion_model.audio_patchify_proj.weight",
                    "model.diffusion_model.prompt_adaln_single.weight",
                    "text_embedding_projection.video_aggregate_embed.weight",
                    "vae.decoder.x", "vae.encoder.x", "audio_vae.decoder.x", "vocoder.bwe_generator.x")}
        weights(models/"a.safetensors", ltx_keys, model_version="2.5.0", variant="Dev")
        weights(models/"ltx-dev.safetensors", {"vae.decoder.x": [1]}, model_version="2.3.0", variant="Dev")
        weights(models/"b.safetensors", ltx_keys, model_version="2.3.0", variant="Distilled")
        pair = query("ltx23_dev", "ltx23")
        assert not pair["ltx23_dev"]["installed"] and pair["ltx23"]["rel"] == "b.safetensors", pair
        (models/"b.safetensors").unlink()
        weights(models/"custom"/"c.safetensors", ltx_keys, model_version="2.3.0")
        pair = query("ltx23_dev", "ltx23")
        assert pair["ltx23_dev"]["selection"] == "diffusion_models/custom/c.safetensors", pair
        assert not pair["ltx23"]["installed"], pair
        weights(models/"z.safetensors", ltx_keys, model_version="2.3.0", variant="Dev")
        assert query("ltx23_dev")["ltx23_dev"]["rel"] == "z.safetensors"
        box = extra/"SDMLX"/"local.sdmlx"
        weights(box/"image.safetensors", {"txtfusion.projector.weight": [1,12], "blocks.0.mod.lin": [36864],
                                         "first.weight": [6144,64], "last.linear.weight": [64,6144]})
        (te/"qwen3vl_4b_fp8_scaled.safetensors").rename(box/"text.safetensors")
        parts = dict(model="image.safetensors", text_encoder="text.safetensors")
        (box/"manifest.json").write_text(json.dumps(dict(format="sdmlx-container", family="krea2", parts=parts)))
        local = query("qwen3vl_4b", "krea2_turbo", "qwen_vae")
        assert local["krea2_turbo"]["selection"] == "sdmlx/local.sdmlx" and local["qwen3vl_4b"]["installed"]
        assert not local["qwen_vae"]["installed"] and not query("qwen3vl_4b")["qwen3vl_4b"]["installed"]
        moss = {"final_norm_video.weight": [1], "layers.41.proj.qkv.weight": [1]}
        weights(models/"plain.safetensors", moss)
        weights(models/"merged.safetensors", moss, comfys_merged_lora="MOSS_Image_SFT_8_steps_dmd_Latest.safetensors")
        weights(models/"other.safetensors", moss, comfys_merged_lora="style.safetensors")
        for stem in ["plain", "merged", "other"]:
            items = get("comfyswift/models?ids=moss_sft,moss_dmd8&moss=diffusion_models/" + stem + ".safetensors")["items"]
            dmd = next(i for i in items if i["id"] == "moss_dmd8")
            assert dmd["installed"] == (stem == "merged") and dmd.get("included", False) == (stem == "merged"), dmd
            assert dmd["file"] == "MOSS_Image_SFT_8_steps_dmd_Latest.safetensors"
        print("PASS MOSS DMD Latest and merged checkpoint without a separate adapter")
        print("PASS renamed, nested, mismatched and replaced files, variant checks and SDMLX selection")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        test(Path(temp))
    # Optional original BFL weights. Exercise the unlabelled BF16 path without copying the model.
    if original := os.environ.get("KLEIN9B_BF16"):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            renamed = root/"models/diffusion_models/subfolder/renamed.safetensors"
            renamed.parent.mkdir(parents=True)
            renamed.symlink_to(Path(original).expanduser().resolve(strict=True))
            with server(root, port=8196) as get:
                matches = {i["id"]: i["rel"] for i in get("comfyswift/models?ids=klein9b,klein9b_kv,klein4b")["items"]
                           if i["installed"]}
                assert matches == {"klein9b": "subfolder/renamed.safetensors"}, matches
                print("PASS renamed original FLUX.2 Klein 9B BF16")
    # Optional read-only model roots for the full WebKit test. Keep all app data in a temporary directory.
    if len(sys.argv) > 1:
        with tempfile.TemporaryDirectory() as temp:
            with server(Path(temp), [Path(arg).expanduser().resolve() for arg in sys.argv[1:]]):
                js = Path(__file__).with_name("test_templates.js").resolve()
                output = subprocess.check_output(["xcrun", "swift", "Tools/subgraph-tests/run.swift", js],
                                                 cwd=PROJECT, text=True, timeout=220)
                result = json.loads(output)
                assert result["count"] == len(list((RES/"sdmlx-templates").glob("*.json"))) - 1, result
                assert not result["failures"], result
                print(f'PASS {result["count"]} templates in WebKit')
