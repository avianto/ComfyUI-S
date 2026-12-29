"""Small CPU checks for conversion and the Hybrid v2 merge."""
import unittest
import numpy as np
from merge_hybrid import bf16, fp32, Hybrid


class TestHybrid(unittest.TestCase):
    def test_rounding(self):
        # Values on either side of a tie, then ties with even and odd mantissas.
        x = np.array([0x3f807fff, 0x3f808001, 0x3f808000, 0x3f818000,
                      0xbf808000, 0xbf818000], dtype='<u4').view('<f4')
        np.testing.assert_array_equal(bf16(x), [0x3f80, 0x3f81, 0x3f80, 0x3f82, 0xbf80, 0xbf82])
        np.testing.assert_array_equal(fp32(bf16(x)), [1, 1+1/128, 1, 1+2/128, -1, -1-2/128])

    def test_scaled_update_across_row_groups(self):
        # Exercise the last partial group and a non-unit alpha/rank scale.
        a = np.array([[1, 2, 0], [0, -1, 2]], dtype='f')
        b = np.ones((2049, 2), dtype='f')
        b[-1] = [-1, 3]
        original = np.full((len(b), 3), 2, dtype='f')
        adapter = Hybrid.__new__(Hybrid)
        adapter.data = np.frombuffer(bf16(a).tobytes() + bf16(b).tobytes(), 'u1')
        split = a.size * 2
        adapter.pairs = {'w': ({'shape': a.shape, 'data_offsets': (0, split)},
                               {'shape': b.shape, 'data_offsets': (split, adapter.data.size)},
                               np.float32(.5))}
        raw = adapter.apply('w', bf16(original).tobytes())
        result = fp32(np.frombuffer(raw, '<u2')).reshape(original.shape)
        np.testing.assert_array_equal(result[:-1], np.tile([2.5, 2.5, 3], (2048, 1)))
        np.testing.assert_array_equal(result[-1], [1.5, -.5, 5])


if __name__ == '__main__':
    unittest.main()
