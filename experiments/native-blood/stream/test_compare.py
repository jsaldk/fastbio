from collections import Counter
from pathlib import Path
import tempfile
import unittest

import compare
import qualify


class HarnessTests(unittest.TestCase):
    def test_orders(self):
        for header in (True, False):
            programs = compare.commands(Path('.'), header)
            orders = list(compare.orders(programs, 2, 'seed'))
            for slot in zip(*orders):
                self.assertEqual(Counter(slot), Counter(dict.fromkeys(programs, 4)))
            for first, second in zip(orders[::2], orders[1::2]):
                self.assertEqual(first, second[::-1])

    def test_summary_is_paired(self):
        rows = [dict(stock=[10, 4], stream=[2, 2]),
                dict(stock=[1, 5], stream=[1, 3]),
                dict(stock=[9, 6], stream=[3, 5])]
        s = compare.summarize(rows, 1048576)
        self.assertEqual(s['stock']['paired_stream_speedup'], 3)
        self.assertEqual(s['stock']['stream_wins'], 2)
        self.assertEqual(s['stream']['MiB_s'], 500000000)
        self.assertEqual(s['stream']['median_peak_KiB'], 3)
        self.assertEqual(s['stream']['max_peak_KiB'], 5)

    def test_window_paired_against_assembly(self):
        rows = [dict(asm=[a, 4], window=[w, 1], **{'stream-asm': [1, 0]})
                for a, w in [(10, 2), (1, 1), (9, 3)]]
        stats = qualify.summary(rows, 1048576)
        self.assertEqual(stats['window']['speed_vs_63'], 3)
        self.assertEqual(stats['asm']['speed_vs_63'], 1)
        self.assertEqual(stats['window']['speedup'], 2)

    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'sample.fa'
            path.write_bytes(b'AB')
            compare.invoke(['/bin/cat'], path, b'AB')
            for cmd in (['/bin/false'], ['/bin/true'],
                        ['/bin/sh', '-c', 'echo noise >&2; printf AB']):
                with self.assertRaises(ValueError):
                    compare.invoke(cmd, path, b'AB')

    def test_nontext_header_and_missing_lf(self):
        raw = b'x>ignore\n>\xff\0\tw\nA>B\r\n>last'
        self.assertEqual(compare.oracle(raw, True), b'\xff\0 4 15 20\nlast 0 25 25\n')
        self.assertEqual(compare.oracle(raw, False), b'4 15 20\n0 25 25\n')


if __name__ == '__main__':
    unittest.main()
