#!/usr/bin/env python3
"""Compares the reference positions of the Krea2 Edit node (Swift) with the original comfyui-krea2edit code.

  <ComfyUI venv python> Tools/krea2edit-tests/positions.py <path to comfyui-krea2edit/__init__.py> <comfyui-s-server>

Only the position functions are taken from the original file, so ComfyUI itself is not needed (torch is)."""
import ast, itertools, json, subprocess, sys, tempfile
import torch

src = open(sys.argv[1]).read()
keep = {"_imgids", "_imgids_offset", "_place_refs"}
ns = {"torch": torch}
for node in ast.parse(src).body:
    if isinstance(node, ast.FunctionDef) and node.name in keep:
        exec(compile(ast.Module([node], []), "krea2edit", "exec"), ns)
names = {"aligned": "aligned (trained)", "beside": "beside (right of target)", "bag": "bag of features"}
cases = [[t, grids, centred, last, first]
         for t in ([64, 64], [48, 85]) for grids in ([[64, 64]], [[47, 64]], [[64, 43], [48, 48]], [[30, 85], [48, 31]])
         for centred in (True, False) for last, first in itertools.product(names, names)]
with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
    json.dump(cases, f); f.flush()
    swift = json.loads(subprocess.run([sys.argv[2], "--krea2edit-positions", f.name], check=True, capture_output=True, text=True).stdout.splitlines()[-1])
worst = 0.0
for (t, grids, centred, last, first), got in zip(cases, swift, strict=True):
    ids = [ns["_imgids_offset"](1, i + 1, h, w, *t, "cpu") if centred else ns["_imgids"](1, i + 1, h, w, "cpu") for i, (h, w) in enumerate(grids)]
    ids = torch.cat(ns["_place_refs"](ids, [names[first]] * (len(ids) - 1) + [names[last]], *t), 1)[0]
    worst = max(worst, (ids - torch.tensor(got)).abs().max().item())
print(f"{len(cases)} cases, largest difference {worst}")
sys.exit(worst > 0)
