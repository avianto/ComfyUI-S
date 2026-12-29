"""CPU checks for the converted checkpoints. Needs numpy and safetensors."""
import argparse
import json
from pathlib import Path
import numpy as np
from safetensors import safe_open
from convert import BASE, DESC, candidates, choose, header, hq_preserved


def verify(original, folder):
    stats = json.loads((folder/"errors.json").read_text())
    with original.open("rb") as f:
        source, meta, start = header(f)
    keys = candidates(source)
    if "hq_file" in stats:
        keep = {"hq": hq_preserved(keys)}
        paths = {"hq": folder / Path(stats["hq_file"]).name}
        assert set(stats["error"]) == set(keys) - keep["hq"]
    else:
        keep = choose(keys, source, stats["error"])
        paths = {m: folder / (BASE+m+".safetensors") for m in ("full", "hq", "adaptive")}
        print("Shared BF16 projections", len(keep["adaptive"] & keep["hq"]), "/ 112")
    ref = np.memmap(original, mode="r", dtype="u1", offset=start)
    h4 = np.array([[1,1,1,-1], [1,1,-1,1], [1,-1,1,1], [-1,1,1,1]], np.float64)
    h = np.kron(np.kron(h4, h4), np.kron(h4, h4))/16
    for mode, path in paths.items():
        selected = set(keys) - keep.get(mode, set())
        with path.open("rb") as f:
            entries, annotations, offset = header(f)
        with safe_open(str(path), framework="numpy", device="cpu") as sf:
            assert set(sf.keys()) == set(entries)
        assert set(entries) == set(source) | {k[:-7]+".weight_scale" for k in selected}
        assert all(annotations[k] == v for k,v in meta.items())
        assert annotations["comfys_ltx_profile"] == mode and annotations["comfys_ltx_preserve_bf16"] == "1"
        descriptors = json.loads(annotations["_quantization_metadata"])["layers"]
        assert descriptors == {k[:-7]:DESC for k in selected}
        data = np.memmap(path, mode="r", dtype="u1", offset=offset)
        max_err = 0
        for k, v in source.items():
            a, b = v["data_offsets"]
            i, j = entries[k]["data_offsets"]
            assert entries[k]["shape"] == v["shape"]
            if k not in selected:
                assert v["dtype"] == entries[k]["dtype"]
                # Unchanged components, including all preserved weights, bit for bit.
                assert np.array_equal(ref[a:b], data[i:j]), k
                continue
            rows, cols = v["shape"]
            scale_key = k[:-7]+".weight_scale"
            assert entries[k]["dtype"] == "I8"
            assert entries[scale_key]["dtype"] == "F32" and entries[scale_key]["shape"] == [rows,1]
            x,y = entries[scale_key]["data_offsets"]
            scales = data[x:y].view("<f4")
            assert np.isfinite(scales).all() and (scales > 0).all()
            # Check one rotating row in every matrix against an independent H4 transform.
            row = (a//(2*cols)+97) % rows
            raw = ref[a:b].view("<u2").reshape(rows, cols)[row]
            w = (raw.astype("<u4") << 16).view("<f4")
            rotated = (w.reshape(-1,256) @ h).ravel()
            q = data[i:j].view("i1").reshape(rows, cols)[row]
            err = abs(q-rotated/scales[row]).max()
            assert err < .501, (k,err)
            max_err = max(max_err, float(err))
        rms = np.sqrt(np.mean([stats["error"][k]**2 if k in selected else 0 for k in keys]))
        print(mode, "OK", len(selected), "INT8; max error in quantization steps", round(max_err,6),
              "RMS relative matrix error (%)", round(100*rms,5))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    verify(args.original, args.directory)
