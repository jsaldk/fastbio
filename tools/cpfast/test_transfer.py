"""Integration tests with real local I/O and a process-only SSH stand-in."""
import hashlib
import os
from pathlib import Path
import resource
import signal
import subprocess
import tempfile
import unittest

BIN = Path(__file__).resolve().parent
MIB = 1024 * 1024


def limit_output():
    # Simulate a destination that runs out of space without filling any disk.
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (4096, 4096))


class Transfer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src, self.dst = self.root / "source", self.root / "target"
        ssh = self.root / "ssh"
        ssh.write_text("""#!/bin/sh
case "$*" in *"$TEST_ROOT"*) exit 90;; esac
while [ "$#" -gt 0 ] && [ "$1" != peer.invalid ]; do shift; done
[ "$#" -gt 0 ] || exit 91
shift
[ "$*" = "cpfast --serve" ] || exit 92
[ -z "$FAIL_SSH" ] || exit 93
case "$SCENARIO" in
    late_failure)
        cpfast --serve || exit $?
        exit 97;;
    corrupt)
        cpfast --serve | python3 -u -c '
import os
changed = False
while True:
    block = os.read(0, 16384)
    if not block:
        break
    if not changed and b"corrupt-me" in block:
        block = block.replace(b"corrupt-me", b"Corrupt-me", 1)
        changed = True
    os.write(1, block)
'
        exit $?;;
    split)
        if mkdir "$TEST_ROOT/first" 2>/dev/null; then
            cd "$TEST_ROOT/one" || exit 94
        else
            cd "$TEST_ROOT/two" || exit 94
        fi;;
    compete)
        mkdir "$TEST_ROOT/first" 2>/dev/null || mkdir "$TEST_ROOT/target" || exit 96;;
    change)
        mkdir "$TEST_ROOT/first" 2>/dev/null || printf '!' >> "$TEST_ROOT/source" || exit 95;;
esac
exec cpfast --serve
""")
        ssh.chmod(0o700)

    def transfer(self, tool, *args, fail=False, limit=False, offline=False, scenario=""):
        env = dict(os.environ, PATH=f"{self.root}:{BIN}:{os.defpath}",
                   TEST_ROOT=str(self.root), FAIL_SSH="yes" if offline else "",
                   SCENARIO=scenario)
        p = subprocess.run([BIN / tool, *args], env=env, cwd=self.root, timeout=20,
                           preexec_fn=limit_output if limit else None,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertGreaterEqual(p.returncode, 0, p.stdout)
        self.assertEqual(p.returncode != 0, fail, (args, p.returncode, p.stdout))
        return p.stdout

    def test_automatic_stream_count(self):
        self.src.mkdir()
        for i in range(10):
            (self.src / str(i)).write_text(str(i))
        output = self.transfer("cpfast", "-r", "--stats", self.src, f"peer.invalid:{self.dst}")
        self.assertIn(b"1 SSH stream", output)
        output = self.transfer("cpfast", "-r", "-j4", "--stats", f"peer.invalid:{self.dst}",
                               self.root / "return")
        self.assertIn(b"4 SSH streams", output)

    def test_invalid_args(self):
        self.src.write_bytes(b"keep")
        for jobs in ("0", "-1", "65", "4jobs", ""):
            self.transfer("cpfast", "-j", jobs, self.src, self.dst, fail=True)
        for src, dst in (("x:a", "y:b"), (self.src, "--bad:target"),
                         (self.src, "bad hostname:target")):
            self.transfer("mvfast", "--", src, dst, fail=True)
        self.assertEqual(self.src.read_bytes(), b"keep")

    def test_verified_copy_and_metadata(self):
        self.src.write_bytes(b"small copy")
        self.src.chmod(0o751)
        os.utime(self.src, ns=(1234567890123456789,) * 2)
        self.transfer("cpfast", "--sync", "--verify", self.src, self.dst)
        self.assertEqual(self.src.read_bytes(), self.dst.read_bytes())
        self.assertEqual(self.src.stat().st_mtime_ns, self.dst.stat().st_mtime_ns)
        self.assertEqual(self.dst.stat().st_mode & 0o777, 0o751)

    def test_publish_race_cleans_readonly_tree(self):
        self.src.mkdir()
        (self.src / "a").write_bytes(b"a")
        (self.src / "b").write_bytes(b"b")
        self.src.chmod(0o500)
        self.addCleanup(self.src.chmod, 0o700)
        self.transfer("cpfast", "-r", "-j", "2", self.src, f"peer.invalid:{self.dst}",
                      scenario="compete", fail=True)
        self.assertEqual(list(self.dst.iterdir()), [])
        self.assertFalse(list(self.root.glob(".cpfast-*")))

    def test_stripes(self):
        for size in (0, 8 * MIB - 1, 8 * MIB, 17 * MIB + 37):
            with self.subTest(size=size):
                data = hashlib.shake_128(b"file").digest(size)
                self.src.write_bytes(data)
                self.transfer("cpfast", "-j", "4", "-f", self.src, self.dst)
                self.assertTrue(self.dst.read_bytes() == data)

    def test_collision_and_force(self):
        self.src.write_bytes(b"new")
        self.dst.write_bytes(b"old")
        for tool in ("cpfast", "mvfast"):
            self.transfer(tool, self.src, self.dst, fail=True)
            self.assertEqual(self.dst.read_bytes(), b"old")
        self.transfer("mvfast", "-f", self.src, self.dst)
        self.assertFalse(self.src.exists())
        self.assertEqual(self.dst.read_bytes(), b"new")

    def test_never_replace_self_or_symlink(self):
        self.src.write_bytes(b"original")
        alias = self.root / "alias"
        os.link(self.src, alias)
        self.dst.symlink_to(self.src)
        for tool in ("cpfast", "mvfast"):
            for path in (self.src, alias, self.dst):
                self.transfer(tool, "-f", self.src, path, fail=True)
        self.assertTrue(self.src.samefile(alias))
        self.assertTrue(self.dst.is_symlink())
        self.assertEqual(self.src.read_bytes(), b"original")

    def test_rename_into_directory(self):
        self.src.mkdir()
        self.dst.mkdir()
        inode = self.src.stat().st_ino
        self.transfer("mvfast", self.src, self.dst)
        self.assertEqual((self.dst / self.src.name).stat().st_ino, inode)
        self.assertFalse(self.src.exists())

    def test_local_tree_into_directory(self):
        self.src.mkdir()
        self.dst.mkdir()
        (self.src / "nested").mkdir()
        (self.src / "nested" / "data").write_bytes(b"payload")
        (self.src / "cycle").symlink_to(".")
        self.transfer("cpfast", "-r", "-j", "2", self.src, self.dst)
        out = self.dst / self.src.name
        self.assertEqual(os.readlink(out / "cycle"), ".")
        self.assertEqual((out / "nested" / "data").read_bytes(), b"payload")

    def test_reject_overlap_merge_and_special_files(self):
        self.src.mkdir()
        self.transfer("cpfast", self.src, self.dst, fail=True)
        alias = self.root / "alias"
        alias.symlink_to(self.src)
        self.transfer("cpfast", "-r", self.src, alias / "nested", fail=True)
        self.assertEqual(list(self.src.iterdir()), [])
        os.mkfifo(self.src / "pipe")
        self.transfer("cpfast", "-r", self.src, self.dst, fail=True)
        self.assertFalse(self.dst.exists())
        (self.src / "pipe").unlink()
        (self.dst / self.src.name).mkdir(parents=True)
        self.transfer("cpfast", "-r", "-f", self.src, self.dst, fail=True)

    def test_ssh_push_and_pull(self):
        self.src.mkdir()
        (self.src / "empty").mkdir()
        (self.src / "link").symlink_to("../missing")
        for i in range(100):
            (self.src / str(i)).write_bytes(b"x" * i)
        big = self.src / "a'b ; $(exit 4)\n"
        big.write_bytes(hashlib.shake_128(b"ssh").digest(17 * MIB + 37))
        remote = self.root / "host file ' $HOME ; $(exit 1)"
        self.transfer("cpfast", "-r", "-j", "4", self.src, f"peer.invalid:{remote}")
        self.assertTrue(remote.is_dir())
        self.transfer("mvfast", "-j", "4", f"peer.invalid:{remote}", self.dst)
        self.assertFalse(remote.exists())
        self.assertTrue((self.dst / "empty").is_dir())
        self.assertEqual(os.readlink(self.dst / "link"), "../missing")
        self.assertEqual(set(os.listdir(self.src)), set(os.listdir(self.dst)))
        for src in self.src.iterdir():
            if src.is_file():
                self.assertTrue((self.dst / src.name).read_bytes() == src.read_bytes(), src)

    def test_ssh_failure_retains_source(self):
        data = b"keep" * 65536
        self.src.write_bytes(data)
        self.dst.write_bytes(b"old")
        for fault in ({"offline": True}, {"limit": True}):
            with self.subTest(fault=fault):
                self.transfer("mvfast", "-f", self.src, f"peer.invalid:{self.dst}",
                              fail=True, **fault)
                self.assertEqual(self.src.read_bytes(), data)
                self.assertEqual(self.dst.read_bytes(), b"old")
                self.assertEqual(set(os.listdir(self.root)), {"source", "target", "ssh"})

    def test_corrupt_pull_never_retires_source(self):
        data = b"corrupt-me" * 10000
        self.src.write_bytes(data)
        output = self.transfer("mvfast", f"peer.invalid:{self.src}", self.dst,
                               scenario="corrupt", fail=True)
        self.assertIn(b"SHA-256 mismatch", output)
        self.assertEqual(self.src.read_bytes(), data)
        self.assertFalse(self.dst.exists())
        self.assertFalse(list(self.root.glob(".cpfast-*")))

    def test_lost_confirmation_keeps_both_copies(self):
        self.src.write_bytes(b"keep")
        self.transfer("mvfast", self.src, f"peer.invalid:{self.dst}",
                      scenario="late_failure", fail=True)
        self.assertEqual(self.src.read_bytes(), b"keep")
        self.assertEqual(self.dst.read_bytes(), b"keep")

    def test_pull_rejects_lanes_reading_different_files(self):
        # A load-balanced SSH alias can resolve the same name differently per session.
        for node, byte in (("one", b"A"), ("two", b"B")):
            (self.root / node).mkdir()
            (self.root / node / "input").write_bytes(byte * (8 * MIB + 1))
        self.transfer("mvfast", "-j", "2", "peer.invalid:input", self.dst,
                      scenario="split", fail=True)
        self.assertTrue((self.root / "one" / "input").is_file())
        self.assertTrue((self.root / "two" / "input").is_file())
        self.assertFalse(self.dst.exists())

    def test_push_rejects_changed_source(self):
        # The second SSH process appends a byte after the first stages the target.
        data = b"x" * (8 * MIB + 1)
        self.src.write_bytes(data)
        self.transfer("mvfast", "-j", "2", self.src, f"peer.invalid:{self.dst}",
                      scenario="change", fail=True)
        self.assertTrue(self.src.read_bytes() == data + b"!")
        self.assertFalse(self.dst.exists())
        self.assertFalse(list(self.root.glob(".cpfast-*")))

    def test_cross_device_move_and_failed_write(self):
        shm = Path("/dev/shm")
        if not os.access(shm, os.W_OK) or shm.stat().st_dev == self.root.stat().st_dev:
            self.skipTest("requires writable /dev/shm on a separate filesystem")
        with tempfile.TemporaryDirectory(dir=shm) as other:
            dst = Path(other) / "existing"
            dst.write_bytes(b"old")
            data = b"x" * MIB
            self.src.write_bytes(data)
            self.transfer("mvfast", "-f", self.src, dst, limit=True, fail=True)
            self.assertEqual(list(dst.parent.iterdir()), [dst])
            self.assertEqual(dst.read_bytes(), b"old")
            self.assertEqual(self.src.read_bytes(), data)
            self.transfer("mvfast", "-f", self.src, dst)
            self.assertFalse(self.src.exists())
            self.assertTrue(dst.read_bytes() == data)


if __name__ == "__main__":
    unittest.main()
