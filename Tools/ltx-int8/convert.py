"""Generate local ComfyUI-style LTX-2.3 checkpoints from a BF16 source.

Usage: python3 convert.py [--hq-only] original.safetensors new_output_directory
Needs Apple clang. No MLX, GPU, torch, or extra Python packages required.
"""
import argparse
import collections
import ctypes as ct
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time

PREFIX = "model.diffusion_model.transformer_blocks."
BASE = "ltx-2.3-22b-distilled-1.1-comfys-int8-"
DESC = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}


def kernel(directory):
    lib = Path(directory) / "convrot.dylib"
    subprocess.run(["xcrun", "clang", "-O3", "-ffp-contract=off", "-dynamiclib",
                    str(Path(__file__).resolve().parents[2] / "Sources/ConversionKernels/convrot.c"), "-o", str(lib)], check=True)
    fn = ct.CDLL(str(lib)).convrot
    fn.restype = ct.c_double
    fn.argtypes = [ct.c_char_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int]

    def quantize(raw, rows, cols):
        if len(raw) != 2 * rows * cols:
            raise ValueError("Invalid BF16 matrix")
        q = bytearray(rows * cols)
        scales = bytearray(4 * rows)
        error = fn(raw, ct.addressof(ct.c_char.from_buffer(q)),
                   ct.addressof(ct.c_char.from_buffer(scales)), rows, cols)
        if not math.isfinite(error) or error >= 1:
            raise ValueError(f"Bad relative error: {error}")
        return q, scales, error
    return quantize


def header(f):
    n, = struct.unpack("<Q", f.read(8))
    if n > 100_000_000:
        raise ValueError("Invalid header length")
    entries = json.loads(f.read(n))
    meta = entries.pop("__metadata__")
    entries = dict(sorted(entries.items(), key=lambda item: item[1]["data_offsets"][0]))
    offset = 0
    for v in entries.values():
        a, b = v["data_offsets"]
        if a != offset or b-a != math.prod(v["shape"]) * {"I8": 1, "BF16": 2, "F32": 4}[v["dtype"]]:
            raise ValueError("Invalid tensor offsets")
        offset = b
    if offset + 8 + n != os.fstat(f.fileno()).st_size:
        raise ValueError("Truncated or oversized file")
    return entries, meta, 8+n


def candidates(entries):
    keys = [k for k, v in entries.items() if k.startswith(PREFIX) and k.endswith(".weight")
            and v["dtype"] == "BF16" and len(v["shape"]) == 2 and min(v["shape"]) >= 1024
            and v["shape"][1] % 256 == 0]
    if len(keys) != 1344 or collections.Counter(block(k) for k in keys) != {i: 28 for i in range(48)}:
        raise ValueError("Expected the original BF16 LTX-2.3 22B transformer")
    return keys


def block(key):
    return int(key[len(PREFIX):].split(".")[0])


def hq_preserved(keys):
    return {k for k in keys if block(k) in (0, 1, 46, 47)}


def choose(keys, entries, errors):
    # Equal memory cost: for each matrix shape keep exactly as many BF16
    # weights as the fixed-edge scheme, ranked by relative Frobenius error.
    groups = collections.defaultdict(list)
    for k in keys:
        groups[tuple(entries[k]["shape"])].append(k)
    edges = hq_preserved(keys)
    adaptive = set()
    for group in groups.values():
        count = len(edges.intersection(group))
        adaptive.update(sorted(group, key=lambda k: (-errors[k], k))[:count])
    return {"hq": edges, "adaptive": adaptive}


def layout(entries, meta, selected, mode):
    info, layers = {}, {}
    pos = 0

    def add(key, dtype, shape, length):
        nonlocal pos
        info[key] = dict(dtype=dtype, shape=shape, data_offsets=[pos, pos+length])
        pos += length

    for k, v in entries.items():
        a, b = v["data_offsets"]
        if k not in selected:
            add(k, v["dtype"], v["shape"], b-a)
            continue
        stem = k[:-7]
        rows, cols = v["shape"]
        layers[stem] = DESC
        add(k, "I8", v["shape"], rows*cols)
        add(stem+".weight_scale", "F32", [rows, 1], 4*rows)
    annotations = dict(meta, _quantization_metadata=json.dumps({"format_version": "1.0", "layers": layers}, separators=(",", ":")),
                       comfys_ltx_profile=mode, comfys_ltx_preserve_bf16="1")
    buf = json.dumps({"__metadata__": annotations, **info}, separators=(",", ":")).encode()
    buf += b" " * (-len(buf) % 8)
    return struct.pack("<Q", len(buf)) + buf, pos


def read(f, n):
    raw = f.read(n)
    if len(raw) != n:
        raise EOFError(f.name)
    return raw


def write_checkpoints(src, dest, quantize, hq_only=False):
    start = time.monotonic()
    with src.open("rb") as f:
        entries, meta, base = header(f)
        keys = set(candidates(entries))
        if "_quantization_metadata" in meta or not meta.get("model_version", "").startswith("2.3"):
            raise ValueError("Expected an unquantized 2.3 checkpoint")
        dest.mkdir(parents=True, exist_ok=False)
        files = {m: dest / (BASE + m + ".safetensors") for m in ("full", "hq", "adaptive")}
        errors = {}
        selected = keys - hq_preserved(keys) if hq_only else keys
        mode = "hq" if hq_only else "full"
        if hq_only:
            files[mode] = dest / (src.stem.removesuffix("_bf16") + "_int8_convrot_hq.safetensors")
        buf, size = layout(entries, meta, selected, mode)
        with files[mode].open("xb") as out:
            out.write(buf)
            for k, v in entries.items():
                a, b = v["data_offsets"]
                raw = read(f, b-a)
                if k in selected:
                    q, s, errors[k] = quantize(raw, *v["shape"])
                    out.write(q)
                    out.write(s)
                    if len(errors) % 96 == 0:
                        print("Converted", len(errors), "/", len(selected), round(time.monotonic()-start, 1), "s", flush=True)
                else:
                    out.write(raw)
            if out.tell() != len(buf)+size:
                raise IOError("Output size mismatch")
        if hq_only:
            stats = {"error": errors, "preserved": {"hq": sorted(keys-selected)}, "hq_file": files[mode].name}
            (dest / "errors.json").write_text(json.dumps(stats, indent=2))
            print(mode, len(errors), files[mode].stat().st_size, round(time.monotonic()-start, 1), "s", flush=True)
            return
        keep = choose(keys, entries, errors)
        stats = {"error": errors, "preserved": {k: sorted(v) for k, v in keep.items()}}
        (dest / "errors.json").write_text(json.dumps(stats, indent=2))
        with files["full"].open("rb") as full, files["hq"].open("xb") as hq, files["adaptive"].open("xb") as adaptive:
            full.seek(len(buf))
            outputs = {"hq": hq, "adaptive": adaptive}
            sizes = {}
            for mode, out in outputs.items():
                buf, size = layout(entries, meta, keys - keep[mode], mode)
                out.write(buf)
                sizes[mode] = len(buf)+size
            for k, v in entries.items():
                a, b = v["data_offsets"]
                raw = read(full, (b-a)//2 + 4*v["shape"][0] if k in keys else b-a)
                if k in keep["hq"] or k in keep["adaptive"]:
                    f.seek(base+a)
                    original = read(f, b-a)
                for mode, out in outputs.items():
                    out.write(original if k in keep[mode] else raw)
            for mode, out in outputs.items():
                if out.tell() != sizes[mode]:
                    raise IOError(mode + " size mismatch")
    for mode, path in files.items():
        with path.open("rb") as f:
            entries, meta, _ = header(f)
            count = sum(v["dtype"] == "I8" for v in entries.values())
            if count != (1344 if mode == "full" else 1232):
                raise ValueError("Wrong quantization count")
            print(mode, count, path.stat().st_size, round(time.monotonic()-start, 1), "s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--hq-only", action="store_true", help="Write only the fixed-edge HQ variant in one pass.")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as work:
        write_checkpoints(args.original, args.directory, kernel(work), hq_only=args.hq_only)
