import copy
from pathlib import Path
import tempfile
import unittest

import benchmark_targets as targets


def sample_report():
    fingerprint = '1' * 64
    baseline = dict(wall_ns=100, peak_rss_bytes=512, outputs={'stdout': 'a'*64, 'stderr': 'b'*64},
                    workload_sha256=fingerprint, status=0)
    candidate = dict(baseline, wall_ns=80)
    pairs = [copy.deepcopy(dict(first=k, baseline=baseline, candidate=candidate))
             for k in targets.SIDES]
    return dict(tool='ufasta-fast', device='cpu', workload_sha256=fingerprint, pairs=pairs)


class TestTargets(unittest.TestCase):
    def test_published_catalog(self):
        for tool in targets.catalog():
            with self.subTest(tool=tool):
                self.assertEqual(targets.score(dict(sample_report(), tool=tool))['verdict'],
                                 'improvement')
        with self.assertRaises(ValueError):
            targets.score(dict(sample_report(), tool='not-in-catalog'))

    def test_memory_spike_prevents_win(self):
        data = sample_report()
        data['pairs'][1]['candidate']['peak_rss_bytes'] = 513
        result = targets.score(data)
        self.assertEqual(result['verdict'], 'tradeoff')
        self.assertEqual(result['peaks']['peak_rss_bytes']['candidate'], 513)

    def test_tradeoff_tie_and_regression(self):
        for wall, peak, expected in [(100, 256, 'improvement'), (120, 256, 'tradeoff'),
                                     (100, 512, 'tie'), (120, 512, 'regression')]:
            data = sample_report()
            for p in data['pairs']:
                p['candidate'].update(wall_ns=wall, peak_rss_bytes=peak)
            self.assertEqual(targets.score(data)['verdict'], expected)

    def test_missing_and_invalid_measurements(self):
        for k, v in [('wall_ns', False), ('peak_rss_bytes', 0), ('wall_ns', float('nan')),
                     ('status', 1), ('workload_sha256', '0'*64), ('outputs', {})]:
            data = sample_report()
            data['pairs'][0]['candidate'][k] = v
            with self.assertRaises(ValueError):
                targets.score(data)

    def test_mismatch_and_unstable_baseline(self):
        for side in targets.SIDES:
            for field in ('stdout', 'stderr', 'files/out'):
                data = sample_report()
                outputs = dict(data['pairs'][1][side]['outputs'])
                outputs[field] = '2'*64
                data['pairs'][1][side]['outputs'] = outputs
                with self.assertRaises(ValueError):
                    targets.score(data)

    def test_gpu_requires_both_peaks(self):
        data = dict(sample_report(), device='gpu')
        with self.assertRaises(ValueError):
            targets.score(data)
        for p in data['pairs']:
            p['baseline']['peak_vram_bytes'] = 200
            p['candidate']['peak_vram_bytes'] = 201
        self.assertEqual(targets.score(data)['verdict'], 'tradeoff')
        for p in data['pairs']:
            p['candidate']['peak_vram_bytes'] = 199
        self.assertEqual(targets.score(data)['verdict'], 'improvement')

    def test_order(self):
        data = sample_report()
        data['pairs'][0]['first'] = 'candidate'
        with self.assertRaises(ValueError):
            targets.score(data)
        data['pairs'].pop()
        with self.assertRaises(ValueError):
            targets.score(data)

    def test_cpu_checks_file_bytes_in_fresh_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/'input'
            src.write_bytes(b'abc')
            base = ['/bin/cp', '{input}', 'out']
            same = targets.run_cpu('ufasta-fast', src, base, base, 1)
            self.assertEqual(same['pairs'][0]['baseline']['outputs']['files/out'], targets.sha(src))
            with self.assertRaises(ValueError):
                targets.run_cpu('ufasta-fast', src, base, ['/bin/cp', '{input}', 'other'], 1)


if __name__ == '__main__':
    unittest.main()
