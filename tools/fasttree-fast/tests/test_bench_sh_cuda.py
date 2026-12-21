"""CLI benchmark guard tests with simulated process output. No GPU required."""
import importlib.util
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / "scripts" / "bench_sh_cuda.py"
SPEC = importlib.util.spec_from_file_location("bench_sh_cuda", PATH)
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)
ARGS = SimpleNamespace(binary=PATH, alignment=PATH, nt=False, boot=1000, threads=4, repeat=1)


def fake_run(seed_rows=6, inconsistent=False, sh_nodes=7):
    def invoke(cmd, env, capture_output):
        assert env["FASTTREE_GPU_STATS"] == "1"
        mode = env["FASTTREE_CUDA_SH"]
        stderr = ""
        if "cuda" in cmd and seed_rows:
            used = seed_rows - int(inconsistent and mode == "0")
            stderr += f"gpu seed scan: 1 batches, 9 seed rows computed, {used} used, 1 pair blocks, 0.1s in GPU calls\n"
        if mode != "0":
            check = str(mode == "check").lower()
            stderr += f"CUDA SH nodes={sh_nodes} boot=1000 check={check}\n"
        return CompletedProcess(cmd, 0, stdout=b"(a,b,c);\n", stderr=stderr.encode())
    return invoke


class BenchmarkTests(unittest.TestCase):
    def test_seed_coverage(self):
        with patch.object(bench.subprocess, "run", fake_run()):
            result = bench.benchmark(ARGS)
        self.assertEqual(result["cuda_seed_rows_used"], 6)
        self.assertEqual(result["checked_nodes"], 7)
        self.assertEqual(result["speedup_vs_seed_only"], result["speedup_vs_existing_cuda_mode"])

    def test_no_seed_work(self):
        with patch.object(bench.subprocess, "run", fake_run(0)):
            result = bench.benchmark(ARGS)
        self.assertIsNone(result["speedup_vs_seed_only"])

    def test_changed_coverage(self):
        with patch.object(bench.subprocess, "run", fake_run(inconsistent=True)):
            with self.assertRaisesRegex(RuntimeError, "seed coverage changed"):
                bench.benchmark(ARGS)

    def test_missing_sh(self):
        with patch.object(bench.subprocess, "run", fake_run(sh_nodes=0)):
            with self.assertRaisesRegex(RuntimeError, "did not exercise SH"):
                bench.benchmark(ARGS)


if __name__ == "__main__":
    unittest.main()
