"""Offline regression checks for the benchmark and patch generator."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import run


class Screen(unittest.TestCase):
    def test_published_samples(self):
        for file in ('results.json', 'repeat.json'):
            receipt = json.loads((run.HERE / file).read_text())
            self.assertEqual(len(receipt['results']), len(run.CASES))
            for result, case in zip(receipt['results'], run.CASES):
                self.assertEqual({k: result[k] for k in case}, case)
                summary = {}
                for mode in run.MODES:
                    samples = result['samples'][mode]
                    self.assertEqual(len(samples), receipt['rounds'])
                    summary[mode] = run.summarize(samples)
                self.assertEqual(result['summary'], summary)
                self.assertEqual(result['selected'], run.selected(summary))

    def test_exact_matching(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            helper = '#[inline]\nfn push(v: u64) {\n    let _ = v;\n}'
            path = root / 'sample.rs'
            case = dict(name='push', path=path.name, sha256=hashlib.sha256(helper.encode()).hexdigest())
            path.write_text(helper)
            self.assertEqual(run.checked_source(root, case)[1], helper)
            for changed in ['', helper.replace('v;', 'v+1;'), helper + '\n' + helper,
                            helper.replace('\n', '\r\n'), helper + '\nmod packed_decimal {}']:
                path.write_bytes(changed.encode())
                with self.assertRaises(ValueError):
                    run.checked_source(root, case)

    def test_paired_statistics_and_selection(self):
        rows = [['021', 200, 150, 100], ['201', 260, 200, 130], ['102', 350, 10, 140]]
        stats = run.summarize(rows)
        self.assertEqual(stats['packed'], 2)
        self.assertEqual(stats['packed_vs_pairs'], 1.5)
        summary = {k: stats.copy() for k in run.MODES}
        self.assertTrue(run.selected(summary))
        for mode, field, value in [('short', 'packed', .94), ('mixed', 'q1', 1),
                                   ('mixed', 'packed_vs_pairs', .99), ('mixed', 'packed', 1.04)]:
            changed = {**summary, mode: {**summary[mode], field: value}}
            self.assertFalse(run.selected(changed))

    def test_only_selected_and_one_license_per_crate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            refs = root / 'refs'
            refs.mkdir()
            (refs / 'BLOOD-LICENSE.txt').write_text('test license\n')
            changes = [('tools/example/src/' + n + '.rs', 'a\n', 'b\n') for n in 'xyz']
            diff = run.patch_text(root, refs, changes, [True, False, True])
            self.assertIn('x.rs', diff)
            self.assertNotIn('y.rs', diff)
            self.assertIn('z.rs', diff)
            self.assertEqual(diff.count('test license'), 1)
            self.assertEqual(run.patch_text(root, refs, changes, [False] * 3), '')
            lic = root / 'tools/example/BLOOD-LICENSE.txt'
            lic.parent.mkdir(parents=True)
            lic.write_text('conflicting license\n')
            with self.assertRaises(ValueError):
                run.patch_text(root, refs, changes, [True] * 3)


if __name__ == '__main__':
    unittest.main()
