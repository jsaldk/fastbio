"""Offline qualification tests. No SSH daemon, network, or existing data required."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import qualify as q

BIN = Path(__file__).resolve().parent


class Qualification(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.local, self.peer = self.root / "local", self.root / "peer"
        self.local.mkdir()
        self.peer.mkdir()
        self.output = self.root / "out.json"
        self.argv = ["--host", "peer.invalid", "--storage", "scratch",
                     str(self.local), str(self.peer), "--json", str(self.output),
                     "--jobs", "1", "--repeat", "1", "--pilots", "1",
                     "--mib", "1", "--files", "3", "--checkpoint-mib", "2",
                     "--shards", "2", "--structures", "3"]
        # The real scpfast binary uses our process-only ssh, as does tar.
        self.script("ssh", """#!/bin/sh
while [ "$#" -gt 0 ] && [ "$1" != peer.invalid ]; do shift; done
[ "$#" -gt 0 ] || exit 91
shift
case "$*" in
  'scpfast --serve') exec scpfast --serve ;;
  'python3 - '*|'tar -C '*) exec /bin/sh -c "$*" ;;
  *) exit 92 ;;
esac
""")
        for tool in ("scp", "rsync"):
            self.script(tool, """#!/bin/sh
case "$0" in
  */rsync) [ "$1" = -e ] && [ "${2#ssh }" != "$2" ] || exit 93 ;;
  */scp) [ "$1" = -B ] || exit 94 ;;
esac
while [ "$#" -gt 0 ] && [ "$1" != -- ]; do
    if [ "$1" = -r ]; then recursive=-r; fi
    shift
done
[ "$#" = 3 ] || exit 95
case "$2 $3" in
  peer.invalid:*/peer/*' '*/local/*|*/local/*' 'peer.invalid:*/peer/*) ;;
  *) exit 96 ;;
esac
exec cp $recursive -- "${2#peer.invalid:}" "${3#peer.invalid:}"
""")
        env = patch.dict(os.environ, PATH=f"{self.root}:{BIN}:{os.defpath}")
        env.start()
        self.addCleanup(env.stop)

    def script(self, name, contents):
        p = self.root / name
        p.write_text(contents)
        p.chmod(0o700)

    def run_mock(self, *args):
        real_call = q.call

        def simulate(host, path, action, *rest):
            result = real_call(host, path, action, *rest)
            if action == "probe" and host:
                result["boot"] = "simulated-peer"
            return result

        with patch.object(q, "call", simulate), redirect_stdout(io.StringIO()):
            q.main([*self.argv, "--execute", *args])

    def test_plan_is_offline_and_stratified(self):
        out = io.StringIO()
        with patch.object(q, "call", side_effect=AssertionError), redirect_stdout(out):
            q.main(self.argv + ["--storage", "second", "/var/tmp", "/tmp",
                                "--cache", "warm", "evict-hint", "--resume"])
        plan = json.loads(out.getvalue())
        self.assertEqual(len(plan["plan"]), 32)
        self.assertEqual(plan["copy_trials"], 192)
        self.assertEqual(plan["recovery_trials"], 8)
        self.assertFalse(plan["execute"])
        self.assertFalse(self.output.exists())

    def test_existing_report_preserved(self):
        self.output.write_bytes(b"keep")
        with patch.object(q, "call", side_effect=AssertionError), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                q.main(self.argv + ["--execute"])
        self.assertEqual(self.output.read_bytes(), b"keep")

    def test_bad_arguments(self):
        for extra in (["--host", "-x"], ["--host", "user@Puma01"], ["--jobs", "65"],
                      ["--jobs", "1", "1"], ["--cache", "evict-hint", "--resume"],
                      ["--storage", "foo", "/tmp", "/a/../b"], ["--storage", "foo", "/a", "/x;y"],
                      ["--checkpoint-mib", "3"], ["--move"], ["--pilots", "0"]):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                q.main(self.argv + extra)

    def test_same_boot_and_puma_rejected(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            q.main(self.argv + ["--execute"])
        with patch.dict(os.environ, SLURM_JOB_NODELIST="puma[1-2]"), self.assertRaises(ValueError):
            q.main(self.argv + ["--execute"])
        self.assertFalse(self.output.exists())

    def test_all_arms_and_recovery(self):
        self.run_mock("--resume", "--jobs", "1", "2")
        report = json.loads(self.output.read_text())
        self.assertEqual(len(report["results"]), 8)
        hashes = set()
        for cell in report["results"]:
            hashes.add(cell["sha256"])
            self.assertEqual(set(cell["pilots_s"]), {"1", "2"})
            self.assertEqual(len(cell["results"]), 6)
            for row in cell["results"]:
                self.assertTrue(row["checked"])
                self.assertEqual(len(row["samples_s"]), 1)
                self.assertEqual(set(row["speedup_vs"]), set(q.CONTROLS))
                if row["tool"] == "adaptive":
                    self.assertEqual(row["jobs"], cell["selected_jobs"])
            if cell["workload"] == "checkpoint":
                retries = {r["strategy"]: r for r in cell["recovery"]}
                self.assertEqual(retries["resume"]["retry_payload_bytes"], q.MIB)
                self.assertEqual(retries["restart"]["retry_payload_bytes"], 2 * q.MIB)
        self.assertEqual(len(hashes), 4)
        self.assertFalse(list(self.local.iterdir()) + list(self.peer.iterdir()))

    def test_adaptive_tolerance_and_separate_trials(self):
        self.assertEqual(q.choose({1: [1, 9, 8], 2: [4.1], 4: [4]}), 2)
        self.assertEqual(q.choose({8: [4], 1: [4.3]}), 8)
        self.assertEqual(q.choose({4: [4], 2: [4]}), 2)

    def test_hint_after_source_hash(self):
        src = self.local / "data"
        meta = q.fixture(src, "small", 3, 0)
        with patch.object(os, "posix_fadvise") as advise:
            q.operation(src, "check", meta["sha256"], "evict-hint")
            self.assertEqual(advise.call_count, 3)
            advise.reset_mock()
            q.operation(src, "check", meta["sha256"], "warm")
            advise.assert_not_called()
        self.run_mock("--cache", "evict-hint", "--mib", "0", "--checkpoint-mib", "0",
                      "--structures", "0")
        self.assertEqual(len(json.loads(self.output.read_text())["results"]), 2)

    def test_bad_control_no_report_and_cleanup(self):
        self.script("rsync", "#!/bin/sh\nexit 0\n")
        with self.assertRaises((ValueError, subprocess.CalledProcessError)):
            self.run_mock("--direction", "pull")
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.local.iterdir()) + list(self.peer.iterdir()))

    def test_both_pipeline_failures_propagate(self):
        ok = [sys.executable, "-c", "pass"]
        bad = [sys.executable, "-c", "raise SystemExit(13)"]
        for commands in ((ok, bad), (bad, ok)):
            with self.assertRaises(subprocess.CalledProcessError):
                q.pipeline(*commands)

    def test_retry_rejects_bad_state_and_collision(self):
        src = self.local / "data"
        meta = q.fixture(src, "checkpoint", 2, 2)
        manifest = q.shards_at(src)
        first = next(iter(manifest))
        for fault in ("corrupt", "symlink", "unexpected", "changed", "collision", "hardlink"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory(dir=self.peer) as tmp:
                stage = Path(tmp) / "stage"
                stage.mkdir()
                dst = Path(tmp) / "data"
                for name in manifest:
                    shutil.copy(src / name, stage / name)
                if fault == "corrupt":
                    (stage / first).write_bytes(b"!" * q.MIB)
                if fault == "symlink":
                    (stage / first).unlink()
                    (stage / first).symlink_to(src / first)
                if fault == "unexpected":
                    (stage / "other").touch()
                if fault == "hardlink":
                    (stage / first).unlink()
                    os.link(src / first, stage / first)
                if fault == "changed":
                    (src / "new").touch()
                if fault == "collision":
                    dst.mkdir()
                with self.assertRaises((ValueError, FileExistsError)):
                    q.recover(None, 1, None, src, None, stage, meta["sha256"], manifest, False)
                if fault == "changed":
                    (src / "new").unlink()
                self.assertEqual(q.fingerprint(src), meta["sha256"])
                self.assertEqual(dst.exists(), fault == "collision")
                if dst.exists():
                    self.assertFalse(list(dst.iterdir()))
                self.assertTrue(stage.is_dir())

    def test_retry_failure_cannot_publish(self):
        src = self.local / "data"
        meta = q.fixture(src, "checkpoint", 2, 2)
        stage = self.peer / "stage"
        stage.mkdir()
        for effect in (OSError("interrupted"), None):
            with patch.object(q, "copy", side_effect=effect), self.assertRaises((OSError, ValueError)):
                q.recover(None, 1, None, src, None, stage, meta["sha256"], q.shards_at(src), False)
            self.assertFalse((self.peer / "data").exists())
            self.assertEqual(q.fingerprint(src), meta["sha256"])


if __name__ == "__main__":
    unittest.main()
