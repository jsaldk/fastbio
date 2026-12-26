"""Small oracle and replay checks, independent of the Rust builds."""
import contextlib
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

from sweep import run_matrix, within_budget


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.raw = b'a\0b\n'
        self.sha = hashlib.sha256(self.raw).hexdigest()

    def arm(self, body, code=0):
        script = f'import sys; sys.stdout.buffer.write({body!r}); sys.exit({code})'
        return [sys.executable, '-c', script]

    def test_budget_and_no_eligible_file(self):
        results = {'p6': (50, 100), 'p1': (5, 101), 'f1': (1, 116), 'f2': (2, 115),
                   'f3': (3, 110)}
        self.assertEqual(within_budget(results, 15), 'f2')
        self.assertEqual(within_budget(results, 10), 'f3')
        self.assertIsNone(within_budget(results, 9))

    def test_paired_orders_and_excluded_warmup(self):
        arms = {str(i): self.arm(self.raw) for i in range(3)}
        times = run_matrix('test', arms, self.sha, len(self.raw), self.root, 2)
        self.assertEqual(list(map(len, times.values())), [2, 2, 2])
        rows = [json.loads(x[7:]) for x in self.output.getvalue().splitlines() if x.startswith('SAMPLE ')]
        order = [row['arm'] for row in rows]
        self.assertEqual(len(order), 6)
        self.assertEqual(order[:3], order[3:][::-1])

    def test_same_size_corruption_and_failure_rejected(self):
        for cmd in (self.arm(self.raw[::-1]), self.arm(self.raw, 5)):
            with self.assertRaises((ValueError, RuntimeError)):
                run_matrix('test', {'bad': cmd}, self.sha, len(self.raw), self.root, 2)
        self.assertNotIn('RESULT', self.output.getvalue())

    def test_reject_bad_tail_before_timing(self):
        wire = gzip.compress(self.raw) + gzip.compress(b'')[:-3]
        with self.assertRaises((OSError, EOFError)):
            run_matrix('test', {'bad': self.arm(wire)}, self.sha, len(self.raw), self.root, 2,
                       compressed=True)
        self.assertNotIn('SAMPLE', self.output.getvalue())

    def test_wire_size_matches_saved_file(self):
        wire = gzip.compress(self.raw)
        run_matrix('test', {'gzip': self.arm(wire)}, self.sha, len(self.raw), self.root, 2,
                   compressed=True, keep=('gzip',))
        self.assertEqual((self.root/'gzip.gz').read_bytes(), wire)
        row = json.loads(self.output.getvalue().splitlines()[-1][7:])
        self.assertEqual((row['raw'], row['size']), (len(self.raw), len(wire)))


if __name__ == '__main__':
    unittest.main()
