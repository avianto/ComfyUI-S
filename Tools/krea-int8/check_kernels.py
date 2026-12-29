"""Numerical checks of the app's CPU kernels on Apple Silicon. Requires numpy and Xcode."""
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def bf16(a):
    bits = np.asarray(a, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def floats(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


def check(lib):
    rng = np.random.default_rng(12842)
    ptr, i, f = ct.c_void_p, ct.c_int, ct.c_float
    lib.convrot_mse.restype = ct.c_bool
    lib.convrot_mse.argtypes = [ptr, ptr, ptr, i, i]
    lib.merge_lokr.restype = ct.c_bool
    lib.merge_lokr.argtypes = [ptr, ct.c_bool, ptr, ptr, i, i, i, i, i, f]
    lib.merge_f32.restype = ct.c_bool
    lib.merge_f32.argtypes = [ptr, ptr, ptr, i, i, i, f]
    lib.pack_bf16.restype = ct.c_bool
    lib.pack_bf16.argtypes = [ptr, ptr, i]

    # Reconstruct the full Hadamard matrix independently of the C butterflies.
    h = np.ones((1, 1))
    for _ in range(4):
        h = np.kron(h, (1 - 2 * np.eye(4)[::-1]) / 2)
    for cols in (6144, 16384):
        w = bf16(rng.standard_normal((17, cols)))
        w[0] = 0
        q = np.empty_like(w, dtype=np.int8)
        scales = np.empty(len(w), dtype=np.float32)
        args = w.ctypes.data, q.ctypes.data, scales.ctypes.data, len(w), cols
        assert lib.convrot_mse(*args)
        assert np.isfinite(scales).all() and (scales > 0).all() and (q > -128).all()
        rotated = (floats(w).reshape(-1, 256) @ h).reshape(w.shape)
        for row, stored, scale in zip(rotated, q, scales):
            options = np.maximum(np.max(abs(row)) * np.linspace(.55, 1, 80)[:, None] / 127, 1e-30)
            errors = np.square(np.rint(row / options).clip(-127, 127) * options - row).sum(axis=1)
            actual = np.square(stored.astype(float) * scale - row).sum()
            assert actual <= errors.min() * 1.00001
        w[4, 17] = 0x7fc0
        assert not lib.convrot_mse(*args)

    # Work in several slices, including one starting partway through a factor.
    a = rng.standard_normal((4, 4), dtype=np.float32)
    b = rng.standard_normal((5, 6), dtype=np.float32)
    x = rng.standard_normal((20, 24), dtype=np.float32)
    for fp32 in (False, True):
        base = x.copy() if fp32 else bf16(x)
        reference = (x if fp32 else floats(base)) + np.kron(a, b) * -0.75
        for start in range(0, len(x), 7):
            chunk = base[start:start + 7]
            assert lib.merge_lokr(chunk.ctypes.data, fp32, a.ctypes.data, b.ctypes.data,
                                  start, *chunk.shape, *b.shape, -0.75)
        np.testing.assert_array_equal(base, reference if fp32 else bf16(reference))

    a = rng.standard_normal((3, 24), dtype=np.float32)
    b = rng.standard_normal((20, 3), dtype=np.float32)
    expected = x + (b @ a) * .75
    assert lib.merge_f32(x.ctypes.data, a.ctypes.data, b.ctypes.data, *x.shape, 3, .75)
    np.testing.assert_allclose(x, expected, atol=1e-6)
    packed = np.empty_like(x, dtype=np.uint16)
    assert lib.pack_bf16(x.ctypes.data, packed.ctypes.data, x.size)
    np.testing.assert_array_equal(packed, bf16(x))
    x[0, 0] = np.inf
    assert not lib.pack_bf16(x.ctypes.data, packed.ctypes.data, x.size)
    print("PASS MSE grid, nonfinite inputs, BF16 rounding, FP32 merge and sliced LoKr")


if __name__ == "__main__":
    src = Path(__file__).resolve().parents[2] / "Sources/ConversionKernels"
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "kernels.dylib"
        subprocess.run(["xcrun", "clang", "-O3", "-fblocks", "-ffp-contract=off", "-dynamiclib",
                        "-DACCELERATE_NEW_LAPACK", "-I", src / "include", src / "convrot_mse.c",
                        src / "merge.c", "-framework", "Accelerate", "-o", path], check=True)
        check(ct.CDLL(str(path)))
