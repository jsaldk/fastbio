import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import benchmark as b
import fast_ops
from verify_operators import exact, measure


class Tensor:
    def __init__(self, value):
        self.x = value

    def detach(self):
        return self

    def numpy(self):
        return self.x


def tensors():
    return {"a": dict(name="a", graph_embedding=Tensor(np.zeros((2, 7))),
                      graph_node_pos=Tensor(np.zeros((2, 3))),
                      surface_verts=Tensor(np.zeros((5, 3))),
                      surface_embedding=Tensor(np.zeros((5, 11))))}


class Benchmark(unittest.TestCase):
    def test_strict_comparison(self):
        ref = b.arrays(tensors(), ["a"])
        for field in b.FIELDS:
            for delta in (-0.0, 1e-12):
                other = b.arrays(tensors(), ["a"])
                other["a"][field][0, 0] = delta
                with self.assertRaisesRegex(ValueError, "bytes differ"):
                    b.compare(ref, other)
            other = b.arrays(tensors(), ["a"])
            other["a"][field] = other["a"][field].astype(np.float32)
            with self.assertRaisesRegex(ValueError, "dtype"):
                b.compare(ref, other)

    def test_coverage_and_shapes(self):
        for names in ([], ["missing"], ["a", "missing"]):
            with self.assertRaises(ValueError):
                b.arrays(tensors(), names)
        for x in (np.zeros((2, 3)), np.full((5, 3), np.nan), np.zeros((5, 0))):
            bad = tensors()
            bad["a"]["surface_verts"] = Tensor(x)
            with self.assertRaises(ValueError):
                b.arrays(bad, ["a"])

    def test_repeat_and_activation(self):
        calls = []
        def run(fast):
            calls.append(fast)
            return b.arrays(tensors(), ["a"]), 1 if fast else 2, {"build_grad": 1}, 100
        out, receipt = b.paired(run, 2)
        self.assertEqual(calls, [False, True, False, True, True, False])
        self.assertEqual(receipt["speedup"], 2)
        self.assertEqual(receipt["runs_s"], [1, 1])
        with self.assertRaisesRegex(RuntimeError, "no gradient"):
            b.paired(lambda _: (out, 1, {"build_grad": 0}, 1), 2)
        def unstable(fast):
            result = run(fast)
            if len(calls) == 9:  # reference repeat
                result[0]["a"]["graph_embedding"][0, 0] = -0.0
            return result
        with self.assertRaisesRegex(ValueError, "bytes differ"):
            b.paired(unstable, 2)

    def test_esm_binds_input_and_cache(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a = SimpleNamespace(esm_dir=root, esm_manifest=root/"esm.json")
            (root/"a.pdb").write_text("one")
            (root/"a_esm.pt").write_text("two")
            files = b.inventory(root)
            rec = {"a.pdb": {"pdb": files["a.pdb"], "esm": b.sha256(root/"a_esm.pt")}}
            a.esm_manifest.write_text(json.dumps(rec))
            self.assertEqual(b.validate_esm(a, files), rec)
            for name in ("a.pdb", "a_esm.pt"):
                p = root/name
                old = p.read_bytes()
                p.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    b.validate_esm(a, b.inventory(root))
                p.write_bytes(old)

    def test_gradient_and_sparse_comparison(self):
        e = np.array([[0, 0, 0, 1, 1], [1, 1, 0, 0, 1]])
        g = fast_ops.build_grad(np.zeros((3, 3)), e, np.array(
            [[1, 0], [1, 0], [2, 1], [0, 1], [0, 2]], dtype=np.float32))
        self.assertTrue(exact(g, g.copy()))
        np.testing.assert_array_equal(g.toarray(), np.array([
            [-2/(2+1e-5), 2/(2+1e-5), 0],
            [1j/(1+1e-5), -1j/(1+1e-5), 0], [0, 0, 0]]))
        other = g.copy()
        other.indices[0] += 1
        self.assertFalse(exact(g, other))
        with self.assertRaises(AssertionError):
            measure((lambda: g, lambda: other), (), 1)


if __name__ == "__main__":
    unittest.main()
