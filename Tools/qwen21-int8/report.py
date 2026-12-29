"""Generate a standalone comparison from two passes of the Qwen 2.1 benchmark."""
import base64
import csv
import json
from pathlib import Path
import re
import statistics
import sys
import numpy as np
from PIL import Image
from safetensors.numpy import load_file

jobs = dict(fox=12842, tram=7263, portrait=16028, harbor=43121)
names = dict(zip(jobs, ['Fuchs', 'Straßenbahn', 'Porträt', 'Hafen']))
labels = dict(A='BF16 + LoRA', B='Auto-INT8 + LoRA', C='BF16 mit Merge', D='INT8 mit Merge')


def parse(folder, tag):
    log = (folder / f'{tag}.log').read_text()
    assert f'config {tag} 0.0 0.0 true' in log
    assert log.count('ANE ') == 5 and log.count('warmup ') == 1
    assert ('LoRA 224 0' in log) == (tag[0] in 'AB')
    assert ('224 converted' in log) == tag.startswith('B')
    assert ('224 projections loaded directly' in log) == tag.startswith('D')
    peak = int(re.search(r'(\d+)\s+peak memory footprint', log)[1])/1e9
    runs = {}
    for line in log.splitlines():
        if line.startswith('run '):
            _, case, name, seed, a, b, sp, vp, _, _ = line.split()
            assert tag == case and jobs[name] == int(seed)
            s, v = float(a), float(b)
            runs[name] = dict(sample=s, vae=v, time=s+v, ram=max(int(sp), int(vp))/1e9, peak=peak)
        elif line.startswith('warmup '):
            assert line.split()[3] == '12841'
    assert list(runs) == (list(jobs) if len(tag) == 1 else list(reversed(jobs)))
    return runs


def report(folder, out):
    metrics, raw, images = {}, {}, {}
    rows = []
    for case in labels:
        first, second = [parse(folder, case+t) for t in ('', '2')]
        raw[case] = [first, second]
        images[case] = {}
        values = {}
        for name, seed in jobs.items():
            for n, run in enumerate([first, second], 1):
                row = run[name]
                rows.append([case, labels[case], n, names[name], seed] +
                            [f'{row[k]:.6f}'.replace('.', ',') for k in ('sample','vae','time','ram','peak')])
            def combine(k):
                return (max if k in ('ram', 'peak') else statistics.mean)([first[name][k], second[name][k]])
            values[name] = {k: combine(k) for k in first[name]}
            for suffix in ('', '2'):
                img = folder / f'{case}{suffix}-{name}.png'
                with Image.open(img) as im:
                    pixels = np.asarray(im.convert('RGB'))
                assert pixels.shape == (1024, 1024, 3) and pixels.std() > 5
                latent = load_file(img.with_suffix('.safetensors'))['latent']
                assert latent.shape == (1, 64, 64, 64) and np.isfinite(latent).all()
                if not suffix:
                    images[case][name] = 'data:image/png;base64,' + base64.b64encode(img.read_bytes()).decode()
                    reference = pixels
                else:
                    print(case, name, 'max repeat difference', abs(pixels.astype(int)-reference).max())
            print(case, name, round(first[name]['time'], 3), round(second[name]['time'], 3))
        avg = {k: (max if k == 'peak' else statistics.mean)(r[k] for r in values.values()) for k in values['fox']}
        metrics[case] = dict(avg=avg, runs=values)
        print(case, avg)
    with out.with_suffix('.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f, delimiter=';')
        writer.writerow(['ID','Variante','Durchgang','Motiv','Seed','Sampling s','VAE s','Bildzeit s','Bildspitze GB','Prozessspitze GB'])
        writer.writerows(rows)
    data = dict(metrics=metrics, labels=labels, jobs=jobs, names=names, raw=raw, images=images)
    template = Path(__file__).with_name('report.html').read_text()
    out.with_suffix('.html').write_text(template.replace('/*RESULTS*/', json.dumps(data, ensure_ascii=False)))


if __name__ == '__main__':
    report(Path(sys.argv[1]), Path(sys.argv[2]))
