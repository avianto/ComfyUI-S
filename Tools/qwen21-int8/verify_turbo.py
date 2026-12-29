"""Check CPU merges independently. Supply the BF16 model, Turbo r128 and check_conversion's output folder."""
from pathlib import Path
import json
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'moss-int8'))
from verify_dmd import File, fp32


def check(base, turbo, folder):
    bf = File(folder / 'merged-bf16.safetensors')
    q = File(folder / 'merged-int8.safetensors')
    for output in (bf, q):
        assert output.meta['comfys_qwen21_patch'] == 'qwen-turbo-r128'
        assert float(output.meta['comfys_merged_strength']) == 1
    assert q.meta['comfys_merge_precision'] == 'fp32_direct_int8'
    layers = json.loads(q.meta['_quantization_metadata'])['layers']
    assert len(layers) == 192 and len(q.entries) == len(base.entries) + 192
    assert bf.entries.keys() == base.entries.keys()
    for key in base.entries:
        if key.removesuffix('.weight') not in layers:
            for output in (bf, q):
                assert np.array_equal(output.tensor(key), base.tensor(key)), key
    rotation = np.ones((1, 1))
    for _ in range(4):
        rotation = np.kron(rotation, (1 - 2*np.eye(4)[::-1]) / 2)
    rotation = rotation.astype(np.float32)
    count = 0
    worst = 0
    for stem, desc in layers.items():
        assert desc == {'format': 'int8_tensorwise', 'convrot': True, 'convrot_groupsize': 256}
        key = stem + '.weight'
        scales = q.tensor(stem + '.weight_scale')
        assert np.isfinite(scales).all() and (scales > 0).all()
        names = [stem[:-7] + part for part in ('gate_layer', 'proj')] if stem.endswith('.gate_up') else [stem]
        height = len(scales) // len(names)
        for part, name in enumerate(names):
            # Include both sides of streaming boundaries and the gate/up seam.
            ix = np.array([0, 1023, 1024, 2047, 2048, height - 1])
            rows = ix + part * height
            a = fp32(turbo.tensor(name + '.lora_A.default.weight'))
            b = fp32(turbo.tensor(name + '.lora_B.default.weight')[ix])
            expected = fp32(base.tensor(key)[rows]) + b @ a
            actual = fp32(bf.tensor(key)[rows])
            assert np.all(abs(actual-expected) <= .00391*abs(expected) + 1e-7), name
            rotated = (expected.reshape(-1, 256) @ rotation).reshape(expected.shape)
            decoded = q.tensor(key)[rows].astype(np.float32) * scales[rows]
            error = np.linalg.norm(rotated-decoded) / np.linalg.norm(rotated)
            assert error < .03, (name, error)
            peak = np.max(abs(rotated), axis=1, keepdims=True) / 127
            baseline = np.rint(rotated / peak) * peak
            assert np.all(np.sum((rotated-decoded)**2, axis=1)
                          <= np.sum((rotated-baseline)**2, axis=1)*1.0001 + 1e-10), name
            worst = max(worst, error)
            count += 1
    assert count == 224
    print(f'PASS {count} targets, {count*6} sampled rows, worst relative error {worst:.4%}')


if __name__ == '__main__':
    check(File(sys.argv[1]), File(sys.argv[2]), Path(sys.argv[3]))
