import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fast_ops import cluster_triangles_by_vertex_sharing as reference
from native_components import load_components


@unittest.skipUnless(shutil.which("c++"), "C++17 compiler required")
class NativeComponents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        lib = Path(tmp.name) / "components.so"
        source = Path(__file__).with_name("components.cpp")
        subprocess.run(["c++", "-std=c++17", "-O3", "-fPIC", "-shared",
                        str(source), "-o", str(lib)], check=True)
        cls.components = staticmethod(load_components(lib))

    def check(self, faces):
        out = self.components(faces)
        for actual, expected in zip(out, reference(faces)):
            self.assertEqual(actual.dtype, np.int32)
            np.testing.assert_array_equal(actual, expected)
        return out

    def test_vertex_sharing_and_first_appearance(self):
        faces = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [8, 1, 8],
                 [4, 4, 4], [3, 4, 5], [9, 10, 11]]
        with patch("native_components.fallback", side_effect=AssertionError):
            labels, counts = self.check(faces)
        np.testing.assert_array_equal(labels, [0, 1, 0, 0, 1, 1, 2])
        np.testing.assert_array_equal(counts, [3, 3, 1])

    def test_random_noncontiguous(self):
        rng = np.random.default_rng(42)
        for n in (1, 17, 128, 4096):
            for dtype in (np.int32, np.int64, np.uint32):
                f = rng.integers(3*n + 1, size=(n, 6), dtype=dtype)[:, ::-2]
                f.flags.writeable = False
                self.check(f)

    def test_empty_and_sparse(self):
        self.check([])
        self.check(np.empty((0, 3), np.int32))
        with patch("native_components.fallback", wraps=reference) as fallback:
            self.check([[0, -1, 2], [3, 4, -1], [6, 7, 8]])
            self.check([[2**50, 1, 2], [3, 4, 5], [6, 2**50, 7]])
            self.assertEqual(fallback.call_count, 2)

    def test_bad_shape_or_dtype(self):
        for f in ([[1, 2]], [[1, 2, 3, 4]], [0, 1, 2], [[1.1, 2, 3]]):
            with self.assertRaises(ValueError):
                self.components(f)


if __name__ == "__main__":
    unittest.main()
