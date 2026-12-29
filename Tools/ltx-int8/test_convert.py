"""Small independent CPU check. Run with Python and NumPy."""
import tempfile
import unittest
import numpy as np
from convert import kernel, choose, PREFIX


class TestRotation(unittest.TestCase):
    def test_roundtrip(self):
        h4 = np.array([[1,1,1,-1], [1,1,-1,1], [1,-1,1,1], [-1,1,1,1]], np.float64)
        h = np.kron(np.kron(h4, h4), np.kron(h4, h4))/16
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as work:
            fn = kernel(work)
            for cols in (256, 2048, 4096, 16384):
                x = rng.normal(size=(11, cols)).astype("f")
                x[0] = 0
                x[1] = 1
                x[2] = 0
                x[2, 0] = -1
                src = (x.view("u4") >> 16).astype("u2")
                original = (src.astype("u4") << 16).view("f")
                raw, scales, error = fn(src.tobytes(), len(x), cols)
                q = np.frombuffer(raw, np.int8).reshape(x.shape)
                s = np.frombuffer(scales, "f").reshape(-1, 1)
                rotated = (original.reshape(-1, 256) @ h).reshape(x.shape)
                np.testing.assert_allclose(s[:,0], np.maximum(abs(rotated).max(axis=1),1e-12)/127, rtol=2e-6)
                self.assertLessEqual(np.max(abs(q-rotated/s)), 0.5001)
                restored = ((q*s).reshape(-1, 256) @ h).reshape(x.shape)
                self.assertAlmostEqual(np.linalg.norm(original-restored)/np.linalg.norm(original), error, places=6)

    def test_equal_budget(self):
        entries = {f"{PREFIX}{i}.proj{j}.weight": {"shape": (2048, j*1024)}
                   for i in range(48) for j in (1, 2)}
        keep = choose(entries, entries, {k: i for i, k in enumerate(entries)})
        self.assertEqual(len(keep["hq"]), 8)
        self.assertEqual(keep["adaptive"], set(list(entries)[-8:]))


if __name__ == "__main__":
    unittest.main()
