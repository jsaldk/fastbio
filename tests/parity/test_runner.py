"""Exercise the public entry point in a temporary checkout without compilers."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


class ParityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "checkout with spaces"
        self.data = self.root / "tests/parity"
        shutil.copytree(HERE, self.data)
        self.cli = self.root / "parity"
        shutil.copy2(HERE.parents[1] / "parity", self.cli)
        self.fast = self.root / "dist/bin/seqtk-fast"
        self.stock = self.root / "original/seqtk"
        self.input = self.root / "own input.fa"
        self.input.write_bytes(b">id\nacgt\n")

    @staticmethod
    def script(path, body):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\nset -eu\n" + body + "\n")
        path.chmod(0o755)

    def cli_run(self, *args, code=0):
        r = subprocess.run([self.cli, *args], cwd=self.root.parent, capture_output=True, text=True)
        self.assertEqual(r.returncode, code, r.stdout + r.stderr)
        return r.stdout + r.stderr

    def live(self, code=0):
        return self.cli_run("seqtk.clean", "--input", self.input,
                            "--stock-dir", self.stock.parent, code=code)

    def install_pair(self, name, script, candidate=None, stock=None):
        self.script(self.stock.with_name(stock or name), "# reference\n" + script)
        self.script(self.fast.with_name(name + "-fast"), "# candidate\n" + (candidate or script))

    def native(self, *args, code=0):
        return json.loads(self.cli_run(*args, "--stock-dir", self.stock.parent, "--json", code=code))

    def install_protein_tools(self):
        self.script(self.stock.with_name("makeblastdb"), r"""
            test "$1 $3 $4 $5 $6 $7" = "-in -dbtype prot -blastdb_version 4 -out"
            for ext in phr pin psq; do echo database > "$8.$ext"; done
        """)
        self.install_pair("blastp", r"""
            test "$1 $5 $6 $7 $8" = "-query -num_threads 1 -outfmt 6"
            if test "$3" = "-subject"; then test "$2" = "$4"; cat "$2"
            else
                test "$3" = "-db" && test "$9" = "-out" || exit 17
                cat "$4.pin" "$4.phr" "$4.psq" > "${10}"
            fi
        """)
        self.install_pair("diamond", r"""
            case "$0" in *diamond-*) marker=candidate;; *) marker=original;; esac
            case "$1" in
                makedb) test "$2 $4 $6 $7" = "--in -d -p 1"; echo "$marker" > "$5";;
                blastp) test "$2 $4 $6 $7 $8 $9 ${10}" = "-q -d -p 1 -f 6 -o"
                        test "$(cat "$5")" = "$marker"; cat "$3" > "${11}";;
                *) exit 18;;
            esac
        """)
        self.install_pair("famsa", r"""
            test "$1 $2" = "-t 1"
            if test "$3" = "-gt"; then
                test "$5" = "-gt_export"; echo "$4" > "$7"
            else cat "$3" > "$4"; fi
        """)
        self.install_pair("cdhit", r"""
            if test "$1" = "cd-hit"; then shift; fi
            test "$1 $3 $5 $6 $7 $8 $9 ${10} ${11} ${12}" = "-i -o -c 0.9 -n 5 -T 1 -d 0"
            cat "$2" > "$4"; echo cluster > "$4.clstr"; echo "$0"
        """, stock="cd-hit")

    def install_codec(self):
        gzip = shutil.which("gzip")
        if not gzip:
            self.skipTest("requires gzip")
        self.stock.parent.mkdir(exist_ok=True)
        self.stock.with_name("gzip").symlink_to(gzip)
        # Python is a test double. Force a different header from stock gzip.
        codec = self.fast.with_name("fastgz")
        codec.parent.mkdir(parents=True, exist_ok=True)
        codec.write_text("""#!/usr/bin/env python3
import gzip, sys
from pathlib import Path
assert sys.argv[-2:] == ['-p', '1']
raw = Path(sys.argv[3]).read_bytes()
sys.stdout.buffer.write(gzip.decompress(raw) if sys.argv[1] == '-d'
                        else gzip.compress(raw, compresslevel=6, mtime=123))
""")
        codec.chmod(0o755)
        return codec

    def test_default_and_asm_remain_separate(self):
        for args, total in [(("--bin-dir", self.root), 42), (("all", "--bin-dir", self.root), 42),
                            (("--asm-dir", self.root), 21)]:
            report = json.loads(self.cli_run(*args, "--json", code=1))
            self.assertEqual((report["exact_total"], report["lossless_total"]), (total, 0))
            self.assertTrue(all(r["total"] == 7 for r in report["checks"]))
        self.assertIn("unsupported", self.cli_run("--asm-dir", self.root, "extended", code=2))
        self.assertIn("fastgz.compress", self.cli_run("--list"))

    def test_extended_and_counts(self):
        self.install_protein_tools()
        self.install_codec()
        r = self.native("extended", "cd-hit", "famsa.sl", "blastp")
        self.assertEqual((r["passed"], r["total"], len(r["checks"])), (21, 21, 9))
        self.assertEqual((r["exact_passed"], r["lossless_passed"]), (14, 7))
        self.assertEqual(r["decoded_bytes"], 15489)
        checks = {row["test"]: row for row in r["checks"]}
        self.assertEqual(checks["fastgz.compress"]["bytes"], 0)
        self.assertEqual(checks["fastgz.decompress"]["bytes"], 15489)
        self.assertEqual(checks["cdhit.nr90"]["artifacts"][0]["sizes"],
                         {"reps.fa": 2503, "reps.fa.clstr": 8})
        self.assertEqual(checks["famsa.sl"]["bytes"], 3)
        self.assertEqual(checks["famsa.slink"]["bytes"], 6)
        for name, row in checks.items():
            if not name.startswith("fastgz"):
                self.assertEqual(row["total"], 1)
                self.assertTrue(row["artifacts"][0]["input"].endswith("mmseqs.fa"))

    def test_wrong_or_missing_sidecar_and_empty_artifact(self):
        self.install_protein_tools()
        for code, error in [('echo clusteR > reps.fa.clstr', "reps.fa.clstr: byte 7"),
                            ('true', "missing or empty artifact: reps.fa.clstr"),
                            (': > reps.fa.clstr', "missing or empty artifact: reps.fa.clstr")]:
            self.script(self.fast.with_name("cdhit-fast"), 'cat "$3" > reps.fa; ' + code)
            r = self.native("cdhit", "famsa.align", code=1)
            self.assertEqual((r["passed"], r["matched_bytes"]), (1, 2503))
            self.assertIn(error, str(r["checks"][0]["failures"]))

    def test_no_stale_outputs_or_speed_after_timed_failure(self):
        self.install_protein_tools()
        self.script(self.fast.with_name("famsa-fast"), r"""
            if test ! -f "$0.once"; then touch "$0.once"; cat "$3" > "$4"; fi
        """)
        r = self.native("famsa.align", "--bench", "--rounds", "2", code=1)
        self.assertEqual(len(r["files"]), 1)
        self.assertIn("aligned.fa", str(r["checks"][0]["failures"]))
        self.assertNotIn("benchmark", r["checks"][0])

    def test_complete_databases_required(self):
        self.install_protein_tools()
        self.script(self.stock.with_name("makeblastdb"), 'echo 1 > "$8.pin"; echo 1 > "$8.phr"')
        self.script(self.fast.with_name("diamond-fast"), "true")
        r = self.native("blastp.db", "diamond", code=1)
        self.assertEqual(r["passed"], 0)
        self.assertIn("targets.psq", str(r["checks"][0]["failures"]))
        self.assertIn("targets.dmnd", str(r["checks"][1]["failures"]))
        self.script(self.stock.with_name("makeblastdb"), "exit 17")
        self.assertIn("exited 17", str(self.native("blastp.db", code=1)))

    def test_database_builds_once_per_side_and_input(self):
        self.install_protein_tools()
        for exe in (self.stock.with_name("diamond"), self.fast.with_name("diamond-fast")):
            exe.write_text(exe.read_text().replace('makedb)', 'makedb) echo built >> "$0.log";'))
        r = self.native("diamond", "--input", self.input, "--input", self.data / "fasta/mmseqs.fa",
                        "--bench", "--rounds", "2")
        self.assertEqual(r["passed"], 2)
        self.assertIn("benchmark", r["checks"][0])
        for exe in (self.stock.with_name("diamond"), self.fast.with_name("diamond-fast")):
            self.assertEqual(Path(str(exe) + ".log").read_text(), "built\nbuilt\n")

    def test_gzip_corruption_wrong_payload_and_alias(self):
        codec = self.install_codec()
        for script, error in [('printf garbage', 'exited'), ('echo BAD | gzip -c', 'fast decoded: byte')]:
            self.script(codec, script)
            result = self.native("fastgz.compress", "--input", self.input, "--bench", code=1)
            self.assertEqual((result["matched_bytes"], result["decoded_bytes"]), (0, 0))
            self.assertIn(error, str(result["checks"][0]["failures"]))
            self.assertNotIn("benchmark", result["checks"][0])
        self.script(codec, 'echo BAD')
        self.assertIn("byte 1", str(self.native("fastgz.decompress", "--input", self.input, code=1)))
        original = self.stock.with_name("gzip")
        original.unlink()
        original.symlink_to(codec)
        self.assertIn("refusing", str(self.native("fastgz", code=1)))

    def test_mixed_selection_and_lossless_summary(self):
        self.install_codec()
        self.script(self.fast, r"""awk '/^>/ {if(NR>1) print ""; print $1; next}
            {printf "%s",$0} END {print ""}' "$5" """)
        with patch.dict(os.environ, PATH=str(self.stock.parent) + os.pathsep + os.environ["PATH"]):
            text = self.cli_run("seqtk.clean", "fastgz.compress")
            self.assertIn("7/7 byte-identical · 14,694 bytes matched", text)
            self.assertIn("7/7 lossless · 15,489 bytes decoded", text)
            self.assertNotIn("14/14 byte-identical", text)

    def test_build_uses_real_package_names(self):
        self.install_protein_tools()
        self.install_codec()
        self.script(self.root / "scripts/build_all.sh", 'echo "$@" > build-args')
        self.native("extended", "--build")
        self.assertEqual((self.root / "build-args").read_text().split(),
                         ["--cpu-only", "blastp-fast", "cdhit-fast", "diamond-fast", "famsa-fast", "fastgz"])

    def test_selectors_deduplicate_and_check_all_bytes(self):
        # Independent ID/sequence projection for the seven bundled inputs.
        self.script(self.fast, r"""awk '/^>/ {if(NR>1) print ""; print $1; next}
            {printf "%s",$0} END {print ""}' "$5" """)
        output = self.cli_run("seqtk.clean", "seqtk.clean", "--json")
        result = json.loads(output)
        self.assertEqual((result["passed"], result["total"]), (7, 7))
        self.assertEqual(result["matched_bytes"], 14694)
        self.assertIn("saved seqtk", result["checks"][0]["reference"])

    def test_multi_tool_and_single_bad_byte(self):
        self.script(self.fast, "printf 'x'")
        self.script(self.fast.with_name("ufasta-fast"), "exit 4")
        text = self.cli_run("seqtk.clean", "ufasta", code=1)
        self.assertIn("byte 1 differs", text)
        self.assertIn("exited 4", text)
        self.assertIn("0/21 byte-identical", text)

    def test_live_and_truncated_final_newline(self):
        self.script(self.stock, 'cat "$5"')
        self.script(self.fast, 'exec cat "$5"')
        self.assertIn("1/1 byte-identical", self.live())
        self.script(self.fast, "printf '>id\\nacgt'")
        self.assertIn("byte 9 differs (hex): expected 0a, got EOF", self.live(1))

    def test_empty_and_failed_process_are_not_matches(self):
        self.script(self.stock, "true")
        self.script(self.fast, "exit 0")
        self.assertIn("both outputs empty", self.live(1))
        self.script(self.stock, "exit 13")
        self.assertIn("exited 13", self.live(1))

    def test_no_self_comparisons(self):
        self.script(self.fast, 'cat "$5"')
        self.stock.parent.mkdir()
        self.stock.symlink_to(self.fast)
        self.assertIn("refusing FastBio alias", self.live(1))
        self.stock.unlink()
        shutil.copy2(self.fast, self.stock)
        self.assertIn("same executable", self.live(1))
        self.script(self.stock, 'exec seqtk-fast "$@"')
        self.assertIn("refusing FastBio alias", self.live(1))

    def test_missing_and_invalid_selections_fail(self):
        self.assertIn("missing executable", self.cli_run("--bin-dir", self.root, "seqtk", code=1))
        self.assertIn("unknown", self.cli_run("typo", code=2))
        self.assertIn("no FASTA files", self.cli_run("--here", code=2))
        self.assertIn("--rounds needs", self.cli_run("--bench", "--rounds", "3", code=2))
        self.assertIn("--rounds needs", self.cli_run("--rounds", "4", code=2))
        self.assertIn("seqkit.lengths", self.cli_run("--list"))

    def test_here_runs_in_callers_directory_and_times_every_pair(self):
        cwd = self.root.parent
        (cwd / "reads.FASTA").write_bytes(b">A\nACGT\n")
        (cwd / "name with spaces.faa").write_bytes(b">B\nMP\n")
        (cwd / ".hidden.fa").write_bytes(b"x")
        (cwd / "folder.fa").mkdir()
        self.script(self.stock, 'printf S >> order; cat "$5"')
        self.script(self.fast, 'test "$1 $2" = "-@ 1"; printf F >> order; cat "$7"')
        alias = self.fast.with_name("seqtk")
        alias.symlink_to(self.fast)
        path = os.pathsep.join([str(alias.parent), str(self.stock.parent), os.environ["PATH"]])
        with patch.dict(os.environ, PATH=path):
            output = self.cli_run("seqtk.clean", "--here", "--bench", "--json")
        result = json.loads(output)
        self.assertEqual((result["passed"], result["total"]), (2, 2))
        self.assertEqual(result["matched_bytes"], 14)
        self.assertEqual((cwd / "order").read_text(), "SFSFFSSFFS" * 2)
        bench = result["checks"][0]["benchmark"]
        self.assertEqual(len(bench["original_rounds_ms"]), 4)
        self.assertEqual(len(bench["fastbio_rounds_ms"]), 4)
        self.assertEqual(bench["speedup"], bench["original_ms"] / bench["fastbio_ms"])

    def test_no_speed_on_timed_mismatch(self):
        self.script(self.stock, 'cat "$5"')
        self.script(self.fast, 'if test -f ran; then echo oops; else touch ran; cat "$7"; fi')
        text = self.cli_run("seqtk.clean", "--input", self.input, "--bench",
                            "--stock-dir", self.stock.parent, "--json", code=1)
        row = json.loads(text)["checks"][0]
        self.assertNotIn("benchmark", row)
        self.assertEqual(row["passed"], 0)
        self.assertIn("byte 1 differs", str(row["failures"]))

    def test_benchmark_requires_original(self):
        self.script(self.fast, "exit 1")
        with patch.dict(os.environ, PATH=str(self.root)):
            result = subprocess.run([sys.executable, self.cli,
                                     "seqtk", "--bench"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("independent seqtk missing", result.stdout)
        self.assertNotIn("×", result.stdout)

    def test_missing_and_modified_fixtures(self):
        path = self.data / "fasta/game-1.fa"
        path.write_bytes(b">different\nA\n")
        self.assertIn("fixture changed", self.cli_run(code=2))
        path.unlink()
        self.assertIn("fixture list", self.cli_run(code=2))


if __name__ == "__main__":
    unittest.main()
