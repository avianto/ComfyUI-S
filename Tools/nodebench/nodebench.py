#!/usr/bin/env python3
"""Node test bench: runs small API graphs on the Swift server and on a reference ComfyUI (with the same custom
node packs) and compares outputs (images: mean abs difference in 0..255, text: equality).

  python3 Tools/nodebench/nodebench.py --swift 8190 --comfy 8299 \
      --swift-data data --comfy-temp <comfy temp dir> --comfy-input <comfy input dir> [cases...]

Needs numpy + Pillow (e.g. the ComfyUI venv python). Assets in assets/ are copied into both input folders."""
import argparse, glob, json, os, shutil, sys, time, urllib.error, urllib.request

def run(w, port, timeout=900):
    try:
        req = urllib.request.Request(f'http://127.0.0.1:{port}/prompt', data=json.dumps({'prompt': w}).encode(),
                                     headers={'Content-Type': 'application/json'})
        r = json.load(urllib.request.urlopen(req))
    except urllib.error.HTTPError as e:
        return 'rejected', e.read().decode()[:600], {}
    pid = r['prompt_id']; t = time.time()
    while time.time() - t < timeout:
        h = json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/history/{pid}'))
        if pid in h:
            st = h[pid]['status']
            errs = [m[1] for m in st.get('messages', []) if m[0] == 'execution_error']
            return st.get('status_str'), (errs[0].get('exception_message', '') if errs else ''), h[pid]['outputs']
        time.sleep(0.5)
    return 'timeout', '', {}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--swift', type=int, default=8190); ap.add_argument('--comfy', type=int, default=8299)
    ap.add_argument('--swift-data', required=True); ap.add_argument('--comfy-temp', required=True)
    ap.add_argument('--comfy-input', required=True); ap.add_argument('--comfy-output', default=None)
    ap.add_argument('cases', nargs='*')
    a = ap.parse_args()
    import numpy as np
    from PIL import Image
    here = os.path.dirname(os.path.abspath(__file__))
    for f in glob.glob(os.path.join(here, 'assets', '*')):
        for d in (os.path.join(a.swift_data, 'input'), a.comfy_input):
            shutil.copy(f, d)
    cases = a.cases or sorted(glob.glob(os.path.join(here, 'cases', '*.json')))
    def find(o, swift):
        sub = o.get('subfolder', ''); kind = o.get('type', 'output')
        if swift:
            return os.path.join(a.swift_data, kind, sub, o['filename'])
        root = a.comfy_temp if kind == 'temp' else (a.comfy_output or a.comfy_temp)
        hits = glob.glob(os.path.join(root, '**', sub, o['filename']), recursive=True)
        return hits[0] if hits else None
    worst = 0.0
    for c in cases:
        w = json.load(open(c))
        sa, se, so = run(w, a.swift); ca, ce, co = run(w, a.comfy)
        print(f'== {os.path.basename(c)}: swift {sa} {se[:200]} | comfy {ca} {ce[:200]}')
        for nid, outs in so.items():
            for key, v in outs.items():
                ref = co.get(nid, {}).get(key)
                if isinstance(v, list) and v and isinstance(v[0], dict) and 'filename' in v[0]:
                    for i, (x, y) in enumerate(zip(v, ref or [])):
                        px, py = find(x, True), find(y, False)
                        if not px or not py: print(f'  {nid}.{key}[{i}] file missing'); continue
                        X = np.asarray(Image.open(px).convert('RGB')).astype(float); Y = np.asarray(Image.open(py).convert('RGB')).astype(float)
                        if X.shape != Y.shape: print(f'  {nid}.{key}[{i}] SHAPE {X.shape} vs {Y.shape}'); worst = 999; continue
                        d = float(np.abs(X - Y).mean()); worst = max(worst, d)
                        print(f'  {nid}.{key}[{i}] {X.shape[1]}x{X.shape[0]} diff {d:.2f}/255')
                else:
                    print(f'  {nid}.{key} swift={v} comfy={ref} {"OK" if v == ref else "DIFF"}')
    print(f'worst image diff {worst:.2f}/255')

if __name__ == '__main__':
    main()
