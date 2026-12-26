"""Two internally stable runs can disagree with one another."""
import hashlib
import tempfile
import unittest
from pathlib import Path

from compare_exact_runs import compare


class CrossRun(unittest.TestCase):
    def test_internal_agreement_is_insufficient(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            panel = root / "in.fa"
            panel.write_bytes(b">one\nX\n")
            pin = hashlib.sha256(panel.read_bytes()).hexdigest()
            stock, trial = root / "stock", root / "trial"
            for folder in (stock, trial):
                folder.mkdir()
                for tool, tsv in [
                    ("tmbed", "key tm_class n_tm_helices n_tm_strands tm_segments\none A 1 0 X\n"),
                    ("light", "key location location_probability p_extracellular\none A 0.9 0.0\n"),
                    ("unizyme", "key ph_opt t_opt tm solubility plddt\none 1 2 3 4 5\n")
                ]:
                    for phase in ("reference", "uncached_repeat", "cold" if tool == "tmbed"
                                  else "cross_tool", "self_replay"):
                        (folder / f"{tool}-{phase}.tsv").write_text(tsv.replace(" ", "\t"))
            self.assertTrue(compare(panel, pin, stock, trial, {})["exact"])
            for p in trial.glob("light-*.tsv"):
                p.write_text(p.read_text().replace("0.0", "-0.0"))
            result = compare(panel, pin, stock, trial, {})
            self.assertFalse(result["exact"])
            self.assertFalse(result["tools"]["light"]["exact"])
            self.assertTrue(result["tools"]["tmbed"]["exact"])
            self.assertEqual(result["tools"]["light"]["checks"]["candidate_cross_tool"]["signed_zero_changes"], 1)
            with self.assertRaises(ValueError):
                compare(panel, pin, trial, trial, {})
