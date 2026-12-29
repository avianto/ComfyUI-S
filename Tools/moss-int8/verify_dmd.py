"""CPU checks for MOSS SFT + split Q/K/V 8-step DMD at strength 1.0.
Pass original BF16 or FP16, DMD LoRA, merged BF16 and merged MSE INT8 safetensors paths.
"""
import json
import sys
import numpy as np


class File:
    def __init__(self, path):
        with open(path, 'rb') as f:
            entries = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
            self.start = f.tell()
        self.data = np.memmap(path, dtype=np.uint8, mode='r')
        self.meta = entries.pop('__metadata__', {})
        self.entries = {k.removeprefix('diffusion_model.'): v for k, v in entries.items()}

    def tensor(self, key):
        e = self.entries[key]
        a, b = e['data_offsets']
        dtype = {'F16': '<f2', 'F32': '<f4', 'BF16': '<u2', 'I8': 'i1'}[e['dtype']]
        return self.data[self.start+a:self.start+b].view(dtype).reshape(e['shape'])


def fp32(x):
    if x.dtype == np.float16: return x.astype(np.float32)
    return (x.astype(np.uint32) << 16).view(np.float32)


def check(original, adapter, dense, quantized):
    metadata = quantized.meta
    assert metadata['comfys_merge_precision'] == 'fp32_direct_int8'
    layers = json.loads(metadata['_quantization_metadata'])['layers']
    assert len(layers) == 168 and len(quantized.entries) == len(original.entries) + 168
    assert dense.entries.keys() == original.entries.keys()
    for f in (dense, quantized):
        assert float(f.meta['comfys_merged_strength']) == 1
        assert f.meta['comfys_merged_lora'] == metadata['comfys_merged_lora']
    for k in original.entries:
        if not k.endswith('.weight') or k[:-7] not in layers:
            for f in (dense, quantized):
                if original.tensor(k).dtype == np.float16:
                    np.testing.assert_allclose(fp32(f.tensor(k)), fp32(original.tensor(k)), rtol=.00391)
                else:
                    assert np.array_equal(f.tensor(k), original.tensor(k)), k
    h = np.ones((1, 1))
    for _ in range(4):
        h = np.kron(h, (1 - 2*np.eye(4)[::-1]) / 2)
    h = h.astype(np.float32)
    count = 0
    worst = 0.
    for stem, info in sorted(layers.items()):
        assert info == {'format': 'int8_tensorwise', 'convrot': True, 'convrot_groupsize': 256}
        key = stem + '.weight'
        q = quantized.tensor(key)
        scales = quantized.tensor(stem + '.weight_scale')
        assert q.dtype == np.int8 and q.shape == original.tensor(key).shape
        assert scales.shape == (len(q), 1) and np.isfinite(scales).all() and (scales > 0).all()
        names = [stem[:-3] + part for part in 'qkv'] if stem.endswith('.qkv') else [stem]
        height = len(q) // len(names)
        for part, name in enumerate(names):
            a = adapter.tensor(name + '.lora_down.weight')
            b = adapter.tensor(name + '.lora_up.weight')
            scale = adapter.tensor(name + '.alpha').item() / len(a)
            # Rows on both sides of streaming boundaries and Q/K/V joins.
            ix = np.array([0, 1023, 1024, 2047, 2048, height - 1])
            rows = ix + part*height
            x = fp32(original.tensor(key)[rows])
            ref = x + (b[ix] @ a) * scale
            w = fp32(dense.tensor(key)[rows])
            assert np.linalg.norm(ref - x) > 0, name
            assert np.all(np.abs(w - ref) <= 0.00391*np.abs(ref) + 1e-7), name
            rotated = (ref.reshape(-1, 256) @ h).reshape(ref.shape)
            decoded = q[rows].astype(np.float32) * scales[rows]
            error = np.linalg.norm(rotated - decoded) / np.linalg.norm(rotated)
            assert error < .03, (name, error)
            # Compare the selected scale against ordinary row-wise absmax.
            peak = np.max(np.abs(rotated), axis=1, keepdims=True) / 127
            baseline = np.rint(rotated / peak) * peak
            assert np.all(np.sum((rotated - decoded)**2, axis=1)
                          <= np.sum((rotated - baseline)**2, axis=1) * 1.0001 + 1e-10), name
            worst = max(worst, error)
            count += 1
    assert count == 252
    print(f'PASS {count} adapter targets, {count*6} sampled rows, 168 ConvRot matrices, '
          f'other tensors unchanged. Worst sampled relative error {worst:.4%}')


if __name__ == '__main__':
    check(*(File(p) for p in sys.argv[1:]))
