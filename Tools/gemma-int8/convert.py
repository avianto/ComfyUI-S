"""Create three local LTX-only Gemma 3 12B packages from the MLX BF16 original."""
import argparse
import ctypes as ct
from contextlib import ExitStack
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
PREFIX = 'language_model.model.'
PROFILES = ('full', 'mse', 'hq')
DESC = dict(format='int8_tensorwise', convrot=True, convrot_groupsize=256)


def kernels(temp):
    src = ROOT / 'Sources/ConversionKernels'
    path = Path(temp) / 'quant.dylib'
    subprocess.run(['xcrun', 'clang', '-O3', '-ffp-contract=off', '-fblocks', '-dynamiclib',
                    '-I', src/'include', src/'convrot.c', src/'convrot_mse.c', '-o', path], check=True)
    lib = ct.CDLL(str(path))
    for fn in (lib.convrot, lib.convrot_mse):
        fn.argtypes = [ct.c_char_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int]
    lib.convrot.restype = ct.c_double
    lib.convrot_mse.restype = ct.c_bool
    return lib


def scan(src):
    tensors = {}
    for shard in sorted(src.glob('*.safetensors')):
        with shard.open('rb') as f:
            length, = struct.unpack('<Q', f.read(8))
            if length > 100_000_000:
                raise ValueError(shard)
            for name, info in json.loads(f.read(length)).items():
                if not name.startswith(PREFIX):
                    continue
                a, b = info['data_offsets']
                if name in tensors or info['dtype'] != 'BF16' or b-a != 2 * math.prod(info['shape']):
                    raise ValueError(name)
                tensors[name] = (shard, 8+length+a, info['shape'])
    if len(tensors) != 626 or tensors[PREFIX+'embed_tokens.weight'][2][1] != 3840:
        raise ValueError('Expected the original MLX Gemma 3 12B BF16 package')
    return tensors


def header(tensors, mode):
    info, layers = {}, {}
    pos = 0

    def add(key, dtype, shape, width):
        nonlocal pos
        end = pos+math.prod(shape)*width
        info[key] = dict(dtype=dtype, shape=shape, data_offsets=[pos, end])
        pos = end

    for name, (_, _, shape) in tensors.items():
        if name.startswith(PREFIX+'layers.') and len(shape) == 2:
            block = int(name[len(PREFIX+'layers.'):].split('.')[0])
            if shape[1] % 256:
                raise ValueError(name)
            if mode != 'hq' or 2 <= block < 46:
                layers[name[:-7]] = DESC
                add(name, 'I8', shape, 1)
                add(name+'_scale', 'F32', [shape[0], 1], 4)
                continue
        add(name, 'BF16', shape, 2)
    if len(layers) != (308 if mode == 'hq' else 336):
        raise ValueError('Unexpected projection count')
    metadata = {'comfys_gemma_convrot': mode, '_quantization_metadata': json.dumps(
        dict(format_version='1.0', layers=layers), separators=(',', ':'))}
    data = json.dumps({'__metadata__': metadata, **info}, separators=(',', ':')).encode()
    data += b' ' * (-len(data) % 8)
    return struct.pack('<Q', len(data))+data, pos, layers


def package(src, folder, mode):
    manifest = json.loads((src/'manifest.json').read_text())
    for item in src.iterdir():
        if item.is_file() and item.suffix in ('.json', '.model') and item.name not in (
                'manifest.json', 'model.safetensors.index.json'):
            shutil.copyfile(item, folder/item.name)
    shutil.copyfile(src/'NOTICE', folder/'NOTICE')
    (folder/'README.md').write_text(
        'Local Gemma 3 12B text-only conversion for ComfyUI-S 0.5.34 or later.\n'
        'The original tokenizer and BF16 token embeddings are preserved.\n'
        'ConvRot uses groups of 256 with a scale per row.\nProfile ' + mode + '\n')
    manifest.update(dtype='int8_convrot', weights={'loader': 'comfys_gemma_convrot',
        'shards': ['model.safetensors'], 'profile': mode, 'clipping': mode != 'full',
        'bf16_blocks': [0, 1, 46, 47] if mode == 'hq' else []})
    manifest['files'] = {p.name: {'bytes': p.stat().st_size} for p in sorted(folder.iterdir())}
    (folder/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


def convert(src, dest):
    start = time.monotonic()
    tensors = scan(src)
    layouts = {m: header(tensors, m) for m in PROFILES}
    if shutil.disk_usage(dest.parent).free < sum(v[1] for v in layouts.values()) + 500_000_000:
        raise ValueError('Insufficient free space')
    dest.mkdir()
    with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
        lib = kernels(temp)
        outputs = {}
        for mode, (buf, size, layers) in layouts.items():
            folder = dest/('gemma-3-12b-it-int8-convrot-'+mode+'.sdmlx')
            folder.mkdir()
            out = stack.enter_context((folder/'model.safetensors').open('xb'))
            out.write(buf)
            outputs[mode] = out
            print(mode, len(layers), size, flush=True)
        inputs = {}
        count = 0
        for key, (path, offset, shape) in tensors.items():
            if path not in inputs:
                inputs[path] = stack.enter_context(path.open('rb'))
            f = inputs[path]
            f.seek(offset)
            length = 2 * math.prod(shape)
            if key[:-7] not in layouts['full'][2]:
                while length:
                    data = f.read(min(length, 16 << 20))
                    if not data:
                        raise EOFError(key)
                    for stream in outputs.values():
                        stream.write(data)
                    length -= len(data)
                continue
            raw = f.read(length)
            if len(raw) != length:
                raise EOFError(key)
            rows, cols = shape
            q, scale = ct.create_string_buffer(rows*cols), ct.create_string_buffer(rows*4)
            err = lib.convrot(raw, q, scale, rows, cols)
            if not math.isfinite(err) or err >= 1:
                raise ValueError(key)
            outputs['full'].write(q)
            outputs['full'].write(scale)
            if not lib.convrot_mse(raw, q, scale, rows, cols):
                raise ValueError(key)
            for mode in ('mse', 'hq'):
                if key[:-7] in layouts[mode][2]:
                    outputs[mode].write(q)
                    outputs[mode].write(scale)
                else:
                    outputs[mode].write(raw)
            count += 1
            if count % 21 == 0:
                print(count, '/ 336', round(time.monotonic()-start, 1), 's', flush=True)
        for mode, out in outputs.items():
            buf, size, _ = layouts[mode]
            if out.tell() != len(buf)+size:
                raise IOError(mode)
            out.close()
            package(src, Path(out.name).parent, mode)
    print('Complete', round(time.monotonic()-start, 1), 's')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    convert(args.source, args.destination)
