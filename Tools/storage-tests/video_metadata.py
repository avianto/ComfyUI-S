"""Run after make-app.sh with Python 3 and ffprobe. Pass model roots to include a real LTX render."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / "Tools/model-catalog"))
from test_detection import server

domain = "test.comfyui-s.video." + uuid.uuid4().hex
ffprobe = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"


def setting(key, on):
    subprocess.run(["defaults", "write", domain, key, "-bool", str(on)], check=True)


def job(get, graph, workflow):
    body = {"prompt": graph, "extra_data": {"extra_pnginfo": {"workflow": workflow, "other": "skip-private-extra"}}}
    request = urllib.request.Request("http://127.0.0.1:8197/api/prompt", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        pid = json.load(response)["prompt_id"]
    for _ in range(1200):
        record = get("history/" + pid).get(pid)
        if record:
            assert record["status"]["status_str"] == "success", record["status"]
            return record["outputs"]
        time.sleep(0.5)
    raise TimeoutError("Video export")


def editor(root, script):
    js = root / "editor.js"
    js.write_text(script)
    raw = subprocess.check_output(["xcrun", "swift", "Tools/subgraph-tests/run.swift", js],
                                  cwd=PROJECT, text=True, timeout=100)
    if not raw.startswith("{"):
        raise RuntimeError(raw[:900])
    return json.loads(raw)


def drop(root, descriptor, workflow, large=False):
    script = f"const descriptor={json.dumps(descriptor)}, large={json.dumps(large)};\n"
    result = editor(root, script + (HERE / "video_drop.js").read_text())
    assert result["prevented"], result
    expected = {n["id"]: n for n in workflow["nodes"]}
    actual = {n["id"]: n for n in result["nodes"]}
    assert actual.keys() == expected.keys(), (actual.keys(), expected.keys())
    for i, n in expected.items():
        assert actual[i]["type"] == n["type"]
        assert actual[i]["widgets_values"] == n["widgets_values"], (i, actual[i]["widgets_values"], n["widgets_values"])
        assert actual[i]["pos"] == n["pos"], (i, actual[i]["pos"], n["pos"])
    assert result["links"] == workflow["links"]
    print("PASS canvas drop", result["size"], "bytes,", len(actual), "nodes,", len(result["links"]), "links")


def check_file(root, descriptor, graph, workflow, enabled, codec="h264"):
    where = "output" if descriptor["type"] == "output" else "temp/previews"
    path = root / where / descriptor["subfolder"] / descriptor["filename"]
    info = json.loads(subprocess.check_output([ffprobe, "-v", "error", "-show_format", "-show_streams",
                                              "-of", "json", path]))
    assert info["streams"][0]["codec_name"] == codec, path
    tags = info["format"]["tags"]
    raw = path.read_bytes()
    assert b"skip-private-extra" not in raw
    if enabled:
        assert json.loads(tags["workflow"]) == workflow
        assert json.loads(tags["prompt"]) == graph
    else:
        assert "workflow" not in tags and "prompt" not in tags
        assert all(t not in raw for t in (b"private-", b"workflow", b"prompt"))
    return info


def test(root, get):
    graph = {"1": {"class_type": "EmptyImage", "_meta": {"title": "private-🦊"},
                   "inputs": {"width": 96, "height": 96, "batch_size": 3, "color": 0x4914da}},
             "2": {"class_type": "CreateVideo", "inputs": {"images": ["1", 0], "fps": 24}},
             "3": {"class_type": "SaveVideo", "inputs": {"video": ["2", 0], "filename_prefix": "normal"}}}
    for key, codec, enabled in [("4", "h264", True), ("5", "h265", True), ("6", "h264", False)]:
        graph[key] = {"class_type": "VHS_VideoCombine",
                      "inputs": dict(images=["1", 0], frame_rate=24, loop_count=0, filename_prefix="vhs" + key,
                                     format="video/" + codec + "-mp4", pingpong=False, save_output=True,
                                     save_metadata=enabled, pix_fmt="yuv420p", crf=19, trim_to_audio=False)}
    ui = editor(root, """
      app.graph.clear();
      const combine = LiteGraph.createNode("VHS_VideoCombine");
      app.graph.add(combine);
      const format = combine.widgets.find(w => w.name === "format");
      format.value = "video/h264-mp4";
      format.callback?.(format.value);
      const toggle = combine.widgets.filter(w => w.name === "save_metadata");
      if (toggle.length !== 1 || toggle[0].value !== true) throw Error("Missing metadata toggle");
      toggle[0].value = false;
      const p = await app.graphToPrompt();
      return JSON.stringify(p.output[combine.id].inputs);
    """)
    assert ui["save_metadata"] is False
    print("PASS Video Combine widget submits opt-out")
    workflow = editor(root, """
      app.graph.clear();
      const n = LiteGraph.createNode('EmptyImage');
      n.pos = [128,320]; n.title = 'private-Füchse 🦊'; app.graph.add(n);
      const note = LiteGraph.createNode('Note'); note.pos = [512,320]; app.graph.add(note);
      note.widgets[0].value = 'private-workflow';
      return JSON.stringify((await app.graphToPrompt()).workflow);
    """)
    previous = None
    for png, video in [(None, None), (True, False), (False, True), (False, False)]:
        if png is not None:
            setting("embedPNGMetadata", png)
            setting("embedMP4Metadata", video)
        outputs = job(get, graph, workflow)
        for key in ["3", "4", "5", "6"]:
            descriptor = outputs[key]["images"][0]
            check_file(root, descriptor, graph, workflow, video is not False and key != "6",
                       "hevc" if key == "5" else "h264")
        assert previous != outputs["3"]
        previous = outputs["3"]
        print("PASS Save Video, Video Combine H.264 / H.265, node opt-out. PNG", png, "MP4", video)
    graph["4"]["inputs"]["save_output"] = False
    previews = []
    for enabled in (False, True, False):
        setting("embedMP4Metadata", enabled)
        temp = job(get, graph, workflow)["4"]["images"][0]
        assert temp["type"] == "temp"
        check_file(root, temp, graph, workflow, enabled)
        previews.append(temp)
    assert previews[0] != previews[1] and previews[1] != previews[2]
    print("PASS temporary videos stay separate across off/on/off")
    graph["4"]["inputs"]["save_output"] = True
    setting("embedMP4Metadata", True)
    workflow["nodes"][0]["pos"] = [640, 416]
    updated = job(get, graph, workflow)
    check_file(root, updated["3"]["images"][0], graph, workflow, True)
    assert job(get, graph, workflow)["3"] == updated["3"]
    print("PASS changed layout and cache reuse")
    drop(root, updated["4"]["images"][0], workflow)
    drop(root, updated["5"]["images"][0], workflow, large=True)


def ltx(root, get):
    prompt = editor(root, """
      const wf = await (await fetch("/templates/sdmlx_ltx23_distilled_t2v.json")).json();
      wf.nodes.find(n=>n.id===5).widgets_values.splice(0,3,320,256,17);
      wf.nodes.find(n=>n.id===3).widgets_values[0] += ' Soft breeze. Füchse 🦊';
      await app.loadGraphData(wf); await sl(600);
      return JSON.stringify(await app.graphToPrompt());
    """)
    graph, workflow = prompt["output"], prompt["workflow"]
    assert graph["5"]["inputs"]["frames"] == 17
    outputs = job(get, graph, workflow)
    descriptor = outputs["8"]["images"][0]
    info = check_file(root, descriptor, graph, workflow, True)
    assert int(info["streams"][0]["nb_frames"]) == 17
    assert any(s["codec_type"] == "audio" for s in info["streams"])
    print("PASS LTX output with 17 frames and audio")
    drop(root, descriptor, workflow)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        os.environ["COMFYSWIFT_APP_DATA"] = str(root)
        for sub in ("session", "workflows", "temp/previews", "temp/video", "output", "input", "models", "data"):
            (root / sub).mkdir(parents=True)
        try:
            with server(root, [Path(r).expanduser().resolve() for r in sys.argv[1:]], preferences=domain) as get:
                test(root, get)
                if len(sys.argv) > 1:
                    ltx(root, get)
        finally:
            subprocess.run(["defaults", "delete", domain], stderr=subprocess.DEVNULL)
