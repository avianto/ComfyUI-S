"""Open each SDXL adapter template before its models exist. No downloads or GPU work."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen

from test_detection import PROJECT, server, sdxl_adapters, weights


def check(root, name, expected):
    for sub in ("app/temp/previews", "app/temp/video", "models", "input", "output", "library"):
        (root / sub).mkdir(parents=True)
    os.environ["COMFYSWIFT_APP_DATA"] = str(root / "app")
    script = root / "install.js"
    script.write_text('const name = ' + json.dumps(name) + ';\n' + """
        const wf = await (await fetch("/templates/" + name + ".json")).json();
        await app.loadGraphData(wf);
        await sl(600);
        const card = () => document.querySelector('[data-testid="comfyui-s-models"]');
        if (!card()) throw Error("Expected missing models before installation");
        // Signal the fixture writer only after the open graph has settled.
        await fetch("/api/settings", {method:"POST", headers:{"Content-Type":"application/json"},
            body:JSON.stringify({testInstall:name})});
        for (let i=0; i<35 && card(); ++i) await sl(500);
        await sl(1200);
        const store = document.getElementById("vue-app").__vue_app__.config.globalProperties.$pinia._s.get("missingModel");
        const warnings = (store.missingModelCandidates ?? []).filter(c => c.isMissing).map(c => c.widgetName);
        const graph = (await app.graphToPrompt()).output;
        return JSON.stringify({card:!!card(), warnings, inputs:Object.values(graph).map(n => n.inputs)});
    """)
    library = root / "library"
    with server(root, [library]) as get:
        with urlopen(Request("http://127.0.0.1:8197/api/settings", b'{"Comfy.VueNodes.Enabled":true}',
                             {"Content-Type": "application/json"}), timeout=10):
            pass
        with subprocess.Popen(["xcrun", "swift", "Tools/subgraph-tests/run.swift", script],
                              cwd=PROJECT, text=True, stdout=subprocess.PIPE) as proc:
            try:
                start = time.monotonic()
                while proc.poll() is None and get("settings").get("testInstall") != name:
                    if time.monotonic() - start > 60:
                        raise TimeoutError(name)
                    time.sleep(.2)
                weights(library/"checkpoints/base.safetensors", {
                    "model.diffusion_model.label_emb.0.0.weight": [1], "conditioner.embedders.1.model.test": [1]})
                sdxl_adapters(library)
                raw = proc.communicate(timeout=90)[0]
            finally:
                if proc.poll() is None:
                    proc.kill()
        result = json.loads(raw)
        assert not result["card"] and not result["warnings"], result
        for key, path in dict(expected, ckpt_name="base.safetensors").items():
            assert [v[key] for v in result["inputs"] if key in v] == [path], (key, result)
        print("PASS", name, "ready without reopening")


if __name__ == "__main__":
    for template, fields in [
        ("sdmlx_sdxl_faceid", dict(ipadapter_name="nested/ref.safetensors", clip_vision_name="nested/encoder.safetensors")),
        ("sdmlx_sdxl_controlnet", dict(control_net_name="guide/map.safetensors")),
    ]:
        with tempfile.TemporaryDirectory() as tmp:
            check(Path(tmp), template, fields)
