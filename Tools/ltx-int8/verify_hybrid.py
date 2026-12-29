"""Cross-check both merged checkpoints against the source and adapter on the CPU."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from safetensors import safe_open
from convert import header, candidates, hq_preserved, DESC


class Weights:
    def __init__(self, path):
        with path.open('rb') as f:
            self.tensors, self.meta, start = header(f)
        self.data = np.memmap(path, dtype='u1', mode='r', offset=start)

    def array(self, key):
        e = self.tensors[key]
        i, j = e['data_offsets']
        dtype = {'I8':'i1', 'BF16':'<u2', 'F32':'<f4'}[e['dtype']]
        return self.data[i:j].view(dtype).reshape(e['shape'])


def unpack(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def verify(src, lora, folder):
    info = json.loads((folder/'merge.json').read_text())
    base, adapter = Weights(src), Weights(lora)
    keys = set(candidates(base.tensors))
    protected = hq_preserved(keys)
    targets = ['model.' + k[:-6] + '.weight' for k in adapter.tensors if k.endswith('.alpha')]
    assert len(targets) == info['applied'] == 1660
    h4 = np.array([[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]], dtype=np.float64)
    h = np.kron(np.kron(h4,h4),np.kron(h4,h4))/16
    outputs = {}
    for mode in ('full', 'hq'):
        file = folder / info['files'][mode]
        quantized = keys if mode=='full' else keys-protected
        output = outputs[mode] = Weights(file)
        with safe_open(str(file), framework='numpy', device='cpu') as sf:
            assert set(sf.keys()) == set(base.tensors) | {k[:-7]+'.weight_scale' for k in quantized}
        assert output.meta['comfys_merged_lora'] == lora.name
        assert output.meta['comfys_merged_strength'] == '1.0'
        assert output.meta['comfys_ltx_profile'] == mode
        assert output.meta['comfys_ltx_preserve_bf16'] == '1'
        assert json.loads(output.meta['_quantization_metadata'])['layers'] == {k[:-7]:DESC for k in quantized}
        for k, v in base.tensors.items():
            entry = output.tensors[k]
            assert entry['shape'] == v['shape']
            assert entry['dtype'] == ('I8' if k in quantized else v['dtype'])
        digest = hashlib.sha256()
        with file.open('rb') as f:
            for part in iter(lambda: f.read(16<<20), b''):
                digest.update(part)
        assert digest.hexdigest() == info['sha256'][mode]
        print(mode, len(quantized), 'INT8, checksum and layout OK', flush=True)

    # Recompute one row from every pair independently in double precision.
    errors = {'full': [], 'hq': []}
    for idx, key in enumerate(sorted(targets, key=lambda k:base.tensors[k]['data_offsets'][0])):
        stem = key[len('model.'):-7]
        row = (idx*71+17) % base.array(key).shape[0]
        a = unpack(adapter.array(stem+'.lora_A.weight'))
        b = unpack(adapter.array(stem+'.lora_B.weight')[row])
        x = unpack(base.array(key)[row])
        expected = x + (b @ a) * (adapter.array(stem+'.alpha').item()/len(b))
        for mode, output in outputs.items():
            raw = output.array(key)[row]
            if raw.dtype == np.int8:
                scale = output.array(key[:-7]+'.weight_scale')[row].item()
                assert np.isfinite(scale) and scale > 0
                actual = ((raw.reshape(-1,256) * scale) @ h.T).ravel()
            else:
                actual = unpack(raw)
            err = float(np.linalg.norm(actual-expected) / max(np.linalg.norm(expected), 1e-12))
            errors[mode].append(err)
            if err > (.06 if raw.dtype == np.int8 else .005) or not np.isfinite(err):
                raise ValueError((mode,key,row,err))
    for mode, values in errors.items():
        print(mode, len(values), 'merged rows checked, max relative error', round(max(values),6))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('original','adapter','destination'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    verify(args.original, args.adapter, args.destination)
