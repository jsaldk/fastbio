"""CPU checks for the native request cache. No model or GPU required."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
RUNNERS = [HERE / "tmbed_run.py", HERE.parent / "light-attention-fast/tmbed_run.py",
           HERE.parent / "unizyme-fast/tmbed_run.py"]


def load_runner(path):
    spec = importlib.util.spec_from_file_location("cache_runner", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(path, inputs, gpu=True):
    import torch

    runner = load_runner(path)
    with patch.object(torch.cuda, "is_available", return_value=True), \
         patch.object(torch.cuda, "get_device_name", return_value="test"), \
         patch.object(torch.cuda, "get_device_capability", return_value=(8, 0)):
        return runner.embed_all(inputs, "", runner.cache_from_env(""), use_gpu=gpu)


class ExactCacheTest(unittest.TestCase):
    def setUp(self):
        try:
            import torch
            import numpy
        except ModuleNotFoundError as e:
            self.skipTest(str(e))
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.weights = self.root / "prot_t5_xl_u50.t5enc"
        self.weights.write_bytes(b"model")
        self.bin = self.root / "test_encoder"
        self.bin.write_text("""#!/usr/bin/env python3
from pathlib import Path
import sys, time
import numpy as np
def arg(key):
    return sys.argv[sys.argv.index(key) + 1]
assert Path(arg('--prott5-weights')).is_file()
assert arg('--out-dtype') == 'fp16'
assert arg('--device') == 'cuda'
with Path(__file__).with_name('calls').open('a') as f:
    f.write('x')
time.sleep(0.1)
out = Path(arg('-o'))
out.mkdir()
for i, seq in enumerate(Path(arg('-i')).read_text().splitlines()[1::2]):
    row = np.full((len(seq), 1024), i + 0.125, dtype=np.float16)
    row[0, 0] = -0.0
    np.save(out / ('s%d.npy' % i), row)
""")
        self.bin.chmod(0o700)
        env = patch.dict(os.environ, CATAPRO_FAST_BIN=str(self.bin),
                         CATAPRO_WEIGHTS_DIR=str(self.root), PROTT5_NATIVE_TMPDIR=str(self.root),
                         ENZO_PROTT5_EXACT="1", ENZO_PROTT5_NATIVE="1", ENZO_PROTT5_EXACT_RUNTIME="A",
                         ENZO_PROTT5_CACHE_DIR=str(self.root), ENZO_PROTT5_NATIVE_MAX_TOKENS="5000")
        env.start()
        os.environ.pop("CATAPRO_CUDA_LIB", None)
        os.environ.pop("ENZO_PROTT5_EXACT_LIBS", None)
        self.addCleanup(env.stop)

    def calls(self):
        return (self.root / "calls").read_text().count("x")

    def test_exact_cross_tool(self):
        cold = run(RUNNERS[0], ["AB", "X", "AX"])
        self.assertEqual(list(cold), ["AX", "X"])
        for path in RUNNERS[1:]:
            warm = run(path, ["AX", "x"])
            for key, row in cold.items():
                self.assertEqual(row.numpy().tobytes(), warm[key].numpy().tobytes())
        self.assertEqual(self.calls(), 1)

    def test_invalidations(self):
        inputs = ["AA", "BB"]
        def compute():
            run(RUNNERS[0], inputs)

        compute()
        inputs.reverse()
        compute()
        inputs.pop()
        compute()
        self.weights.write_bytes(b"other")
        compute()
        self.bin.write_text(self.bin.read_text() + "\n")
        compute()
        os.environ["ENZO_PROTT5_EXACT_RUNTIME"] = "B"
        compute()
        os.environ["ENZO_PROTT5_NATIVE_MAX_TOKENS"] = "2048"
        compute()
        self.assertEqual(self.calls(), 7)

    def test_companion_identity(self):
        runner = load_runner(RUNNERS[0])

        def key():
            return runner._exact_recipe(self.bin, self.weights, 5000, "A", "test", ["A"])

        original = key()
        lib = self.root / "libcatapro_cuda_cu12.so"
        lib.write_bytes(b"first")
        first = key()
        self.assertNotEqual(first, original)
        lib.write_bytes(b"other")
        self.assertNotEqual(first, key())
        plugin = self.root / "custom.so"
        plugin.write_bytes(b"plugin")
        for variable in ("CATAPRO_CUDA_LIB", "ENZO_PROTT5_EXACT_LIBS"):
            previous = key()
            with patch.dict(os.environ, {variable: str(plugin)}):
                self.assertNotEqual(previous, key())
        with patch.dict(os.environ, {"ENZO_PROTT5_EXACT_LIBS": str(self.root / "absent")}):
            with self.assertRaises(FileNotFoundError):
                key()

    def test_malformed_and_truncated_cache(self):
        ref = run(RUNNERS[0], ["A"])["A"]
        path, = self.root.rglob("*.fp16")
        data = path.read_bytes()
        for bad in (data[:-1], data + b"x", b"xx" + data[2:]):
            path.write_bytes(bad)
            result = run(RUNNERS[0], ["A"])["A"]
            self.assertEqual(result.numpy().tobytes(), ref.numpy().tobytes())
        self.assertEqual(self.calls(), 4)

    def test_reject_cpu_or_missing_runtime(self):
        with self.assertRaises(ValueError):
            run(RUNNERS[0], ["A"], gpu=False)
        del os.environ["ENZO_PROTT5_EXACT_RUNTIME"]
        with self.assertRaises(ValueError):
            run(RUNNERS[0], ["A"])

    def test_reject_wrong_precision_and_nonfinite(self):
        import torch
        path = self.root / "x"
        for row in [torch.zeros(1, 1024), torch.zeros(1, 256).half(),
                    torch.full((1, 1024), float("inf")).half()]:
            with self.assertRaises(ValueError):
                load_runner(RUNNERS[0])._write_exact(path, "00"*32, ["A"], {"A": row})
        self.assertEqual(list(self.root.glob("*.tmp")), [])
        self.assertFalse(path.exists())

    def test_encoder_failure_and_retry(self):
        src = self.bin.read_text()
        self.bin.write_text("#!/bin/sh\nexit 1\n")
        with self.assertRaises(subprocess.CalledProcessError):
            run(RUNNERS[0], ["A"])
        self.assertFalse(list(self.root.rglob("*.fp16")))
        self.bin.write_text(src)
        run(RUNNERS[0], ["A"])

    def test_simultaneous_cold_start(self):
        code = ("from test_exact_cache import run, RUNNERS; "
                "x = run(RUNNERS[{}], ['A']); assert x['A'][0, 1].item() == 0.125")
        procs = [subprocess.Popen([sys.executable, "-c", code.format(i)], cwd=HERE)
                 for i in range(len(RUNNERS))]
        try:
            self.assertEqual([p.wait(timeout=45) for p in procs], [0, 0, 0])
        finally:
            for proc in procs:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
        self.assertEqual(self.calls(), 1)


if __name__ == "__main__":
    unittest.main()
