"""Bake the TenStrip DMD Hybrid v2 adapter at strength 1 into LTX 2.3 BF16.

Merge in FP32, round once to BF16 and stream both ConvRot variants to disk.
The adapter must provide a complete A/B/alpha triplet for every affected layer.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from convert import header, candidates, hq_preserved, kernel, layout, read


def fp32(x):
    return np.left_shift(x, 16, dtype=np.uint32).view(np.float32)


def bf16(x):
    # Nearest-even rounding of the FP32 significand, including ties.
    bits = x.view(np.uint32)
    return ((bits + (0x7fff + ((bits >> 16) & 1))) >> 16).astype('<u2')


class Hybrid:
    def __init__(self, path, source):
        with path.open('rb') as f:
            entries, _, start = header(f)
        self.data = np.memmap(path, mode='r', dtype='u1', offset=start)
        self.pairs = {}
        for key in entries:
            if not key.endswith('.alpha'):
                continue
            stem = key[:-6]
            target = 'model.' + stem + '.weight'
            weight = source[target]
            a, b = [entries[stem + '.lora_' + side + '.weight'] for side in 'AB']
            rank, cols = a['shape']
            rows, rank_b = b['shape']
            if (weight['dtype'] != 'BF16' or weight['shape'] != [rows, cols] or rank_b != rank
                    or a['dtype'] != 'BF16' or b['dtype'] != 'BF16' or entries[key]['dtype'] != 'F32'):
                raise ValueError(f'Incompatible LoRA tensors: {stem}')
            begin, end = entries[key]['data_offsets']
            scale = np.float32(self.data[begin:end].view('<f4').item() / rank)
            if not math.isfinite(scale):
                raise ValueError(key)
            self.pairs[target] = (a, b, scale)
        if len(self.pairs) != 1660 or len(entries) != 3 * len(self.pairs):
            raise ValueError('Expected the complete 1660-layer Hybrid v2 adapter')

    def matrix(self, entry):
        i, j = entry['data_offsets']
        return fp32(self.data[i:j].view('<u2').reshape(entry['shape']))

    def apply(self, key, raw):
        a, b, scale = self.pairs[key]
        left, right = self.matrix(b), self.matrix(a)
        original = np.frombuffer(raw, '<u2').reshape(len(left), right.shape[1])
        result = np.empty_like(original)
        # Work in row groups to bound temporary memory even for the MLP.
        for start in range(0, len(left), 2048):
            part = slice(start, start+2048)
            delta = left[part] @ right
            delta *= scale
            delta += fp32(original[part])
            if not np.isfinite(delta).all():
                raise ValueError(f'Non-finite merge: {key}')
            result[part] = bf16(delta)
        return result.tobytes()


def merge(src, lora, folder, quantize):
    start = time.monotonic()
    with ExitStack() as stack:
        f = stack.enter_context(src.open('rb'))
        entries, meta, _ = header(f)
        if '_quantization_metadata' in meta or not meta['model_version'].startswith('2.3'):
            raise ValueError('LTX 2.3 BF16 source required')
        hybrid = Hybrid(lora, entries)
        keys = set(candidates(entries))
        if not keys.issubset(hybrid.pairs):
            raise ValueError('Incomplete block coverage')
        protected = hq_preserved(keys)
        meta.update(comfys_source=src.name, comfys_merged_lora=lora.name, comfys_merged_strength='1.0')
        folder.mkdir(parents=True, exist_ok=False)
        files, paths, sizes, digests = {}, {}, {}, {}
        hashes = {}
        for mode, selected in [('full', keys), ('hq', keys-protected)]:
            name = src.stem.removesuffix('_bf16') + '_Hybrid_v2_merged_int8_convrot_' + mode
            paths[mode] = folder / (name+'.safetensors')
            files[mode] = stack.enter_context(paths[mode].with_suffix('.part').open('xb'))
            buf, size = layout(entries, meta, selected, mode)
            files[mode].write(buf)
            digests[mode] = hashlib.sha256(buf)
            sizes[mode] = len(buf) + size

        count = 0
        for key, entry in entries.items():
            i, j = entry['data_offsets']
            raw = read(f, j-i)
            if key in hybrid.pairs:
                raw = hybrid.apply(key, raw)
                count += 1
                if count % 128 == 0:
                    print(count, 'merges', round(time.monotonic()-start,1), 's', flush=True)
            if key in keys:
                q, scale, _ = quantize(raw, *entry['shape'])
            for mode, out in files.items():
                direct = key in keys and (mode=='full' or key not in protected)
                for data in ((q, scale) if direct else (raw,)):
                    out.write(data)
                    digests[mode].update(data)
        if count != len(hybrid.pairs):
            raise ValueError('Incomplete merge')
        for mode, out in files.items():
            out.flush()
            os.fsync(out.fileno())
            if out.tell() != sizes[mode]:
                raise ValueError('Incorrect file size')
            hashes[mode] = digests[mode].hexdigest()
    stats = {'base': src.name, 'adapter': lora.name, 'strength': 1.0, 'applied': count,
             'bytes': sizes, 'sha256': hashes, 'files': {k:p.name for k,p in paths.items()}}
    for mode, path in paths.items():
        path.with_suffix('.part').rename(path)
    (folder/'merge.json').write_text(json.dumps(stats, indent=2))
    print(stats, round(time.monotonic()-start,1), 's', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('original','adapter','destination'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as work:
        merge(args.original, args.adapter, args.destination, kernel(work))
