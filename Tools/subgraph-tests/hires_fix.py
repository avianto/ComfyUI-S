"""Run from the repo root after make-app.sh. Uses WebKit on a disposable server."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, "Tools/model-catalog")
from test_detection import RES, server, weights

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    os.environ["COMFYSWIFT_APP_DATA"] = tmp
    weights(root / "models/checkpoints/renamed.safetensors", {
        "model.diffusion_model.label_emb.0.0.weight": [1], "conditioner.embedders.1.model.test": [1]})
    weights(root / "models/diffusion_models/other.safetensors", {
        "txtfusion.projector.weight": [1, 12], "blocks.0.mod.lin": [36864],
        "first.weight": [6144, 64], "last.linear.weight": [64, 6144]})
    templates = [json.loads(p.read_text()) for p in (RES / "sdmlx-templates").glob("sdmlx_hires_fix*.json")]
    assert len(templates) >= 3
    script = root / "ui.js"
    script.write_text("const templates = " + json.dumps(templates) + ";\n" + Path(__file__).with_suffix(".js").read_text())
    with server(root) as get:
        result = subprocess.check_output(["xcrun", "swift", "Tools/subgraph-tests/run.swift", script],
                                         text=True, timeout=90)
        print(result.strip())
        assert result.strip() == "Hires Fix editor passed"
