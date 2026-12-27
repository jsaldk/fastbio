import os
from pathlib import Path
import random
import subprocess
import sys
import unittest

import starters as s


class CacheTests(unittest.TestCase):
    def test_scans_and_repeats(self):
        for seed in range(10):
            stream = list(s.requests(random.Random(seed)))
            self.assertEqual(len(stream), 640)
            self.assertTrue(all(0 <= x < 60 for x in stream))
        self.assertEqual(s.hits(s.fifo, [7] * 5), 4)
        self.assertEqual(s.hits(s.evict, []), 0)

    def test_policies_differ_when_recently_used(self):
        stream = list(range(8)) + [0, 8, 0]
        self.assertEqual(s.hits(s.fifo, stream), 1)
        self.assertEqual(s.hits(s.evict, stream), 2)
        self.assertEqual(s.hits(lambda r, h, x: x, stream), 2)

    def test_bounded_context_and_causality(self):
        seen = []
        def callback(r, h, x):
            seen.append((r, h, x))
            return x
        s.hits(callback, range(75))
        self.assertEqual(seen[0], (tuple(range(8)), tuple(range(8)), 8))
        self.assertEqual(seen[-1], (tuple(range(8)), tuple(range(10, 74)), 74))

    def test_invalid_moves(self):
        for victim in [None, -1, 123, True, 2.0, '0', []]:
            with self.assertRaises(ValueError):
                s.hits(lambda r, h, x: victim, range(9))

    def test_reference_scores(self):
        self.assertEqual(s.cache_score(s.fifo, 2027), (7099 / 15360, '7099/15360 hits'))
        self.assertEqual(s.cache_score(s.evict, 2027), (7517 / 15360, '7517/15360 hits'))


class EchoTests(unittest.TestCase):
    def test_known_answers(self):
        self.assertEqual(s.align('AB', 'AXB'), [(0, 0), (1, 2)])
        self.assertEqual(s.diagonal('AB', 'AXB'), [(0, 0)])
        self.assertEqual(s.align('ABC', ''), [])
        self.assertEqual(s.align('ABC', 'ABC'), [(0, 0), (1, 1), (2, 2)])

    def test_generator_consistency(self):
        rng = random.Random(147)
        for _ in range(100):
            msg, noisy, gold = s.text_pair(rng)
            self.assertEqual(len(msg), 72)
            self.assertLessEqual(len(noisy), 144)
            self.assertEqual(s.check_pairs(msg, noisy, sorted(gold)), gold)

    def test_invalid_pairs(self):
        for pairs in [None, (), [[0, 0]], [(0, 0, 0)], [(True, 1)], [(1, 1.0)],
                      [(0, 0), (0, 0)], [(1, 1), (0, 0)], [(0, 0), (0, 1)],
                      [(0, 0), (1, 0)], [(-1, -1)], [(3, 3)], [(2, 0)]]:
            with self.assertRaises(ValueError):
                s.check_pairs('AAB', 'AAB', pairs)

    def test_reference_scores(self):
        self.assertEqual(s.text_score(s.diagonal, 2027)[0], 2116 / 7097)
        self.assertEqual(s.text_score(s.align, 2027)[0], 7026 / 10002)
        self.assertEqual(s.text_score(lambda a,b: [], 2027)[0], 0)


class RunnerTests(unittest.TestCase):
    def test_cli(self):
        cmd = [sys.executable, '-B', str(Path(s.__file__).resolve())]
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        def run(*args):
            return subprocess.check_output(cmd + list(args), env=env, text=True)
        both = run()
        self.assertEqual(both, run('both', '--seed', '2027'))
        self.assertNotIn('Echo Match', run('cache-rush'))
        self.assertNotIn('Cache Rush', run('echo-match'))
        self.assertIn('seed 91', run('--seed', '91'))
        self.assertNotEqual(run('--seed', '91').splitlines()[2:], both.splitlines()[2:])

    def test_reruns(self):
        for score, method, example in ((s.text_score, s.diagonal, s.align),
                                       (s.cache_score, s.fifo, s.evict)):
            score_a = score(example, 91)
            self.assertGreater(score_a[0], score(method, 91)[0])
            self.assertEqual(score_a, score(example, 91))


if __name__ == '__main__':
    unittest.main()
