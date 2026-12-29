"""Small offline comparison viewer for the local videos produced by bench.py."""
import argparse
import html
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file

LABELS = {"bf16":"BF16-Original", "full":"INT8 vollständig", "hq":"INT8 HQ", "adaptive":"INT8 nach Fehler", "auto":"Automatisch beim Laden"}


def distance(a, b):
    x = load_file(a / "final.safetensors")["video"].astype(np.float64)
    y = load_file(b / "final.safetensors")["video"].astype(np.float64)
    return 100 * np.sqrt(np.sum((x-y)**2) / np.sum(y*y))


def report(root):
    data = {}
    for path in sorted(root.glob("*/result.json")):
        row = json.loads(path.read_text())
        data.setdefault(row["scene"], {})[row["mode"]] = row
    if not data:
        raise ValueError("No results")
    content = """<!doctype html><html lang="de"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LTX 2.3</title>
<style>body{background:#12171e;color:#eff4fa;margin:auto;max-width:1280px;padding:3vw;font:16px/1.5 system-ui}
p{max-width:80ch;color:#bacbdb}button{padding:.75em 1em;color:#0c1a21;background:#83dccb;border:0;border-radius:.5em;cursor:pointer}
a{color:#83dccb}article{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:16px}
video{width:100%;border-radius:8px;display:block;margin:10px 0}section{margin-top:42px}
table{width:100%;font-size:14px;border-collapse:collapse;white-space:nowrap}td,th{text-align:right;border-bottom:1px solid #405160;padding:10px}td:first-child,th:first-child{text-align:left}
div{overflow:auto}h1{line-height:1.15}</style>
<header>24 Bilder/s · 8 + 3 Schritte</header><h1>Lightricks LTX 2.3 Distilled 1.1</h1>
<p>Jeder Lauf startet in einem eigenen Prozess. Die Gesamtzeit umfasst Text, Laden, Berechnung, Dekodierung und MP4-Export.
Die Rechenzeit umfasst die beiden Sampling-Stufen ohne Laden und ohne Upscaler. Die Speicherangabe stammt von MLX.</p>
<p>Die Abweichung misst den relativen Abstand der Videodaten zum BF16-Lauf vor dem Dekodieren.
Ein kleinerer Abstand bedeutet größere Ähnlichkeit im Modell. Die sichtbare Qualität lässt sich daraus allein nicht ableiten.</p>"""
    for scene, rows in data.items():
        first = next(iter(rows.values()))
        fields = ["prompt","seed","width","height","frames"]
        if any(any(r[k]!=first[k] for k in fields) for r in rows.values()):
            raise ValueError("Cannot compare unlike settings")
        title = {"fox":"Fuchs im Schnee", "lake":"Segelboot auf dem See"}[scene]
        content += f"""<section><h2>{title}</h2><p>{first['width']} × {first['height']} · {first['frames']} Bilder · Seed {first['seed']}</p>
<button onclick="playAll(this)">Alle von vorn abspielen</button>
<article>"""
        table = "<div><table><tr><th>Variante</th><th>Modell laden</th><th>Rechnen</th><th>Gesamt</th><th>MLX-Spitze</th><th>Abweichung</th></tr>"
        for mode, title in LABELS.items():
            if mode not in rows:
                continue
            t = rows[mode]["times"]
            sub = f"{scene}-{mode}"
            deviation = "–"
            if mode != "bf16" and "bf16" in rows:
                deviation = f"{distance(root/sub,root/(scene+'-bf16')):.2f} %"
            content += f'<div><h3>{title}</h3><video src="{sub}/video.mp4" controls muted loop playsinline preload="auto"></video><a href="{sub}/video.mp4">MP4 öffnen</a></div>'
            table += f"""<tr><td>{title}</td><td>{t['Transformer loaded in']:.1f} s</td><td>{rows[mode]['denoise_seconds']:.1f} s</td><td>{t['completed in']:.1f} s</td><td>{t['peak']:.1f} GB</td><td>{deviation}</td></tr>"""
        content += "</article>" + table + "</table></div><details><summary>Prompt</summary>" + html.escape(first["prompt"]) + "</details></section>"
    content += """<script>function playAll(button){for(const v of button.closest("section").querySelectorAll("video")){v.currentTime=0;v.muted=true;v.play()}}</script></html>"""
    (root / "Vergleich.html").write_text(content)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    report(p.parse_args().folder)
