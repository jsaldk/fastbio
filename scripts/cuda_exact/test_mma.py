"""Host-only checks for the encoder matrix gates."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mma import allowed_node, compare_rows, inspect_sass, main, native_code, receipt, verify_ptx


def fixture(arm):
    name = "cutlass_wmma" if arm & 1 else "wmma"
    pragma = '.pragma "mma_throughput";' if arm & 2 else ""
    return (f'.version 9.3\n.target sm_90a\n.visible .entry _Z{len(name)}{name}IiE() {{\n'
            f'{pragma}\nwmma.mma.sync.aligned {{a,b}}, {{x,y}};\n}}\n')


class MatrixTests(unittest.TestCase):
    def test_exclusion_is_additive(self):
        self.assertTrue(allowed_node("other", "hopper", {}))
        self.assertFalse(allowed_node("other", "other01", {}))
        self.assertFalse(allowed_node("other", "PUMA03", {}))
        for key in ("SLURM_JOB_PARTITION", "SLURM_CLUSTER_NAME", "SLURM_JOB_NODELIST"):
            self.assertFalse(allowed_node("other", "hopper", {key: "PuMa"}))

    def test_single_native_target(self):
        self.assertEqual(native_code("sm_90a"), "-gencode=arch=compute_90a,code=sm_90a")
        for arch in ("sm_75", "native", "sm_90,sm_90a"):
            with self.assertRaises(ValueError):
                native_code(arch)
        with self.assertRaises(ValueError):
            verify_ptx(fixture(0), "wmma", 1, 0, "sm_90")

    def test_four_spellings_share_a_comparison_key(self):
        for arm in range(4):
            text = fixture(arm) + '// .pragma "mma_throughput";'
            self.assertEqual(list(verify_ptx(text, "wmma", 1, arm, "sm_90a")), ["_ZwmmaIiE"])

    def test_wrong_entry_missing_mma_or_stray_directive(self):
        valid = fixture(2)
        for text in (fixture(0), fixture(3), valid.replace("9.3", "9.2"),
                     valid.replace("mma.sync", "mul"), valid + valid,
                     valid + '.entry other() { .pragma "mma_throughput"; }',
                     valid + '.pragma "mma_throughput";'):
            with self.assertRaises(ValueError):
                verify_ptx(text, "wmma", 1, 2, "sm_90a")

    def test_native_code_includes_control_bits(self):
        source = ("Function : abc\n/*0000*/ HMMA.16816.F32 ; /* 0x0000000000000001 */\n"
                  " /* 0x0000000000000002 */")
        def signatures(text):
            return inspect_sass(text, "Function abc:", {"norm": "abc"})
        self.assertNotEqual(signatures(source), signatures(source.replace("02 ", "03 ")))
        with self.assertRaises(ValueError):
            signatures(source.replace("HMMA", "FMA"))

    def test_probe_identity_and_lt_controls(self):
        args = SimpleNamespace(tool="squidly", arch="sm_90", precision="fp16",
                               no_graphs=False, fixed_first=False)
        log = ("fastbio_lt sm=90 pci=1 uuid=" + "a" * 32 + " runtime=1 driver=1 gpu=test\n"
               "fastbio_mma arm=32 precision=fp16\n"
               "fastbio_lt tuned=0 graph=1 checked=4 ms=1\n"
               "fastbio_mma launches=33 layers=33 width=64 tokens=44 bucket=128 graph=1\n")
        log += ("fastbio_mma stages=2 swizzle=0 custom=0 inner=0 cluster=0\n"
                "fastbio_lt incumbent=test fixed=0\nfastbio_lt natural=1\n") * 4
        self.assertEqual(len(receipt(log, args, 32)["plans"]), 4)
        for bad in (log.replace("fp16", "bf16"), log.replace("fixed=0", "fixed=1"),
                    log.replace("arm=32", "arm=33"), log.replace("tuned=0", "tuned=1"),
                    log.replace("stages=", "missing="), log.replace("launches=33", "launches=0"),
                    log.replace("width=64", "width=128"), log.replace("launches=", "lost=")):
            with self.assertRaises(ValueError):
                receipt(bad, args, 32)

    def test_raw_signed_zero_and_plan_drift_reject_equal_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            a.write_bytes(bytes(4))
            b.write_bytes(bytes.fromhex("00000080"))
            row = dict(raw=a, output=a, device="same", checked=[4], plans=["A"], dispatch=["ok"])
            self.assertFalse(compare_rows(row, row))
            diff = compare_rows(row, dict(row, raw=b, plans=["B"]))
            self.assertTrue(diff["plans"])
            self.assertEqual(diff["raw"]["offset"], 3)
            self.assertNotIn("output", diff)

    def test_old_compiler_never_builds(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            argv = ["mma", "catapro", "--cli", "x", "--weights", "w", "--input", "i",
                    "--arch", "sm_90", "--tune-dir", "t", "--exclude-node", "excluded",
                    "--out", str(out)]
            with patch("sys.argv", argv), patch.dict("os.environ", {}, clear=True), \
                    patch("socket.gethostname", return_value="other"), patch("sys.stderr"), \
                    patch("subprocess.check_output", return_value="release 13.2"), \
                    patch("mma.build") as build, self.assertRaises(SystemExit):
                main()
            build.assert_not_called()
            self.assertEqual(json.loads((out / "unavailable.json").read_text())["skipped"], 8)
