"""Portable checks of the benchmark controller using simulated process results."""
import argparse
import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location('jet2_bench', Path(__file__).with_name('benchmark.py'))
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class BenchmarkTest(unittest.TestCase):
    def simulate(self, fault=None, warm=3):
        calls = []
        def execute(cmd, **kwargs):
            cuda = '--cuda-pairs' in cmd
            stderr = "jet2-fast: cuda_pairs=9 trees=3\n" if cuda else ""
            Path(cmd[cmd.index('-o')+1]).write_bytes(b'header\nrow 0.0000\n')
            calls.append('--trace-bits' in cmd)
            if calls[-1]:
                payload = struct.pack('<8sQQ6Q', b'JET2BIT1', 1, 2, 0, 0, 0, 0, 0,
                                      int(cuda and fault == 'mismatch'))
                if fault == 'truncated':
                    payload = payload[:-1]
                Path(cmd[cmd.index('--trace-bits')+1]).write_bytes(payload)
                if '--benchmark-warm' in cmd and fault != 'missing':
                    n = int(cmd[cmd.index('--benchmark-warm')+1])
                    elapsed = 500000 if cuda else 1000000
                    stderr += f'jet2-fast: warm_scoring_ns={elapsed}\n' * n
            else:
                self.assertNotIn('--benchmark-warm', cmd)
            return SimpleNamespace(returncode=0, stderr=stderr)

        args = argparse.Namespace(seed=1, iterations=2, threads=3, repeats=3, warm_repeats=warm)
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench.subprocess,'run', execute):
            result = bench.benchmark('mock', args, Path(tmp))
        self.assertEqual(calls, [True,True]+[False]*6)
        self.assertEqual(len(result['samples_ms']['cpu']), 3)
        return result

    def test_timing_separation(self):
        result = self.simulate()
        self.assertEqual(result['warm_scoring']['speedup'], 2)
        self.assertEqual(len(result['trace_bits_sha256']),64)
        self.assertNotIn('warm_scoring',self.simulate(warm=0))

    def test_single_bit_mismatch(self):
        with self.assertRaisesRegex(ValueError, 'unrounded'):
            self.simulate('mismatch')

    def test_truncated_trace_file(self):
        with self.assertRaisesRegex(ValueError, 'malformed'):
            self.simulate('truncated')

    def test_missing_warm_results(self):
        with self.assertRaisesRegex(ValueError, 'warm'):
            self.simulate('missing')


if __name__ == '__main__':
    unittest.main()
