"""Integration tests with real local I/O and a process-only SSH stand-in."""
import hashlib
import json
import sys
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
[ "$*" = "scpfast --serve" ] || exit 92
[ -z "$FAIL_SSH" ] || exit 93
case "$SCENARIO" in
    late_failure)
        scpfast --serve || exit $?
        exit 97;;
    corrupt)
        scpfast --serve | python3 -u -c '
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
exec scpfast --serve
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

    @classmethod
    def setUpClass(cls):
        # Exercise only the child processes. Real I/O and publication except
        # for the unsupported flag, selected errors and inserted competitors.
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.shim = Path(tmp.name) / "rename-errors.so"
        subprocess.run(["g++", "-shared", "-fPIC", "-x", "c++", "-", "-o", cls.shim],
                       check=True, text=True, input=r"""
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

static bool fault(const char *scenario) {
    return !strcmp(getenv("RENAME_FAULT"), scenario);
}
extern "C" int renameat2(int fd, const char *from, int dir, const char *to,
                          unsigned flags) {
    if (!(flags & RENAME_NOREPLACE) || !getenv("RENAME_FAULT"))
        return syscall(SYS_renameat2, fd, from, dir, to, flags);
    bool staged = strstr(from, ".cpfast-");
    if (!staged && (fault("cross") || fault("commit_failure"))) {
        errno = EXDEV;
        return -1;
    }
    if (fault("file_race") && staged) {
        int f = openat(dir, to, O_CREAT | O_EXCL | O_WRONLY, 0600);
        if (f < 0 || write(f, "keep", 4) != 4) abort();
        close(f);
    }
    if (fault("dir_race") && mkdirat(dir, to, 0700)) abort();
    errno = fault("io") ? EIO : fault("enosys") ? ENOSYS :
            fault("unsupported") ? EOPNOTSUPP : EINVAL;
    return -1;
}
extern "C" int renameat(int fd, const char *from, int dir, const char *to) {
    if (getenv("RENAME_FAULT")) {
        if (fault("swap")) {
            if (unlinkat(dir, to, AT_REMOVEDIR) || mkdirat(dir, to, 0700)) abort();
            errno = EIO;
            return -1;
        }
        if (fault("commit_failure") || fault("rename_failure")) {
            errno = EIO;
            return -1;
        }
    }
    return syscall(SYS_renameat, fd, from, dir, to);
}
""")

    def fault_case(self, mode, *args, fail=False):
        env = dict(os.environ, LD_PRELOAD=str(self.shim), RENAME_FAULT=mode)
        result = subprocess.run(args, env=env, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, int(fail), result.stderr)
        self.assertFalse(list(self.root.glob(".cpfast-*")))
        return result

    def test_file_fallback_copy_and_move(self):
        for fault in ("invalid", "unsupported", "enosys", "cross"):
            with self.subTest(fault=fault):
                self.src.write_bytes(b"published")
                self.fault_case(fault, BIN / "cpfast", self.src, self.dst)
                self.assertEqual(self.dst.read_bytes(), self.src.read_bytes())
                self.assertEqual(self.dst.stat().st_nlink, 1)
                self.dst.unlink()
                out = self.fault_case(fault, BIN / "mvfast", "--stats", self.src, self.dst)
                self.assertIn(b"SHA-256 verified", out.stderr)
                self.assertFalse(self.src.exists())
                self.assertEqual(self.dst.read_bytes(), b"published")
                self.dst.unlink()

    def test_file_publish_race_and_io_failure_keep_source(self):
        self.src.write_bytes(b"source")
        for tool in ("cpfast", "mvfast"):
            self.fault_case("io", BIN / tool, self.src, self.dst, fail=True)
            self.assertFalse(self.dst.exists())
            self.fault_case("file_race", BIN / tool, self.src, self.dst, fail=True)
            self.assertEqual(self.dst.read_bytes(), b"keep")
            self.assertEqual(self.src.read_bytes(), b"source")
            self.dst.unlink()

    def test_directory_reservation_off_by_default(self):
        self.src.mkdir()
        (self.src / "child").write_text("data")
        for tool in ("cpfast", "mvfast"):
            result = self.fault_case("invalid", BIN / tool, "-r", "-f",
                                     self.src, self.dst, fail=True)
            self.assertIn(b"--reserve-dir", result.stderr)
            self.assertFalse(self.dst.exists())
            self.assertEqual((self.src / "child").read_text(), "data")
        self.transfer("scpfast", "--reserve-dir", self.src, "peer.invalid:a", fail=True)

    def test_directory_reservation_copy_and_move(self):
        self.src.mkdir()
        inode = self.src.stat().st_ino
        (self.src / "child").write_text("ok")
        for tool in ("cpfast", "mvfast"):
            self.fault_case("invalid", BIN / tool, "-r", "--reserve-dir", self.src, self.dst)
            self.assertEqual((self.dst / "child").read_text(), "ok")
            self.assertEqual(self.src.exists(), tool == "cpfast")
            if tool == "cpfast":
                (self.dst / "child").unlink()
                self.dst.rmdir()
        self.assertEqual(self.dst.stat().st_ino, inode)
        out = self.fault_case("cross", BIN / "mvfast", "--reserve-dir", "--stats", self.dst, self.src)
        self.assertIn(b"SHA-256 verified", out.stderr)
        self.assertFalse(self.dst.exists())
        self.assertEqual((self.src / "child").read_text(), "ok")

    def test_reservation_collision_and_cleanup(self):
        self.src.mkdir()
        (self.src / "child").write_text("retained")
        for tool in ("cpfast", "mvfast"):
            for fault in ("dir_race", "swap", "rename_failure", "commit_failure"):
                with self.subTest(tool=tool, fault=fault):
                    self.fault_case(fault, BIN / tool, "-r", "--reserve-dir",
                                    self.src, self.dst, fail=True)
                    self.assertEqual((self.src / "child").read_text(), "retained")
                    if fault in ("dir_race", "swap"):
                        self.assertEqual(list(self.dst.iterdir()), [])
                        self.dst.rmdir()
                    else:
                        self.assertFalse(self.dst.exists())

    def test_mounted_benchmark_preserves_executable_alias(self):
        binary = self.root / "multicall"
        binary.write_text('#!/bin/sh\ncase "$0" in */fastcp) exec cp -r -- "$1" "$2";; '
                          '*) exec mv -- "$1" "$2";; esac\n')
        binary.chmod(0o700)
        alias = self.root / "fastcp"
        alias.symlink_to(binary)
        report = self.root / "report.json"
        cmd = [sys.executable, "-B", BIN / "benchmark.py", "--source-parent", self.root,
               "--dest-parent", self.root, "--mib", "1", "--files", "3", "--repeat", "1",
               "--jobs", "2", "--fastcp-tree", "--reserve-dir", "--json", report,
               "--fastcp-exec"]
        self.fault_case("invalid", *cmd, alias)
        result = json.loads(report.read_text())
        self.assertTrue(result["reserve_dir"])
        rows = result["results"]
        self.assertEqual(sum(r["command"] == "fastcp-exec" for r in rows), 2)
        self.assertEqual([r["command"] for r in rows if r["ratio"] is None], ["mvfast -j 2"])
        report.unlink()
        error = subprocess.run([*cmd, binary], capture_output=True, timeout=20)
        self.assertIn(b"fastcp-exec altered source", error.stderr)
        self.assertFalse(report.exists())
        for args in ([alias, "--fastcp", alias], [self.root / "missing"]):
            error = subprocess.run([*cmd, *args], capture_output=True, timeout=20)
            self.assertEqual(error.returncode, 2, error.stderr)
            self.assertFalse(report.exists())

    def test_automatic_stream_count(self):
        self.src.mkdir()
        for i in range(10):
            (self.src / str(i)).write_text(str(i))
        output = self.transfer("scpfast", "-r", "--stats", self.src, f"peer.invalid:{self.dst}")
        self.assertIn(b"1 SSH stream", output)
        output = self.transfer("scpfast", "-r", "-j4", "--stats", f"peer.invalid:{self.dst}",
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
        self.transfer("scpfast", "-r", "-j", "2", self.src, f"peer.invalid:{self.dst}",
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

    def test_partial_kernel_copy(self):
        # Interpose only in the child. Perform an odd-sized short copy even on
        # filesystems without kernel offload, then interrupt the remaining range.
        shim = self.root / "partial.so"
        subprocess.run(["g++", "-shared", "-fPIC", "-x", "c++", "-", "-o", shim],
                       check=True, text=True, input=r"""
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

extern "C" ssize_t copy_file_range(int src, off64_t *r, int dst, off64_t *w,
                                   size_t left, unsigned) {
    static int call = 0;
    constexpr size_t prefix = 8191, range = 1 << 20;
    if (!r || !w || *r != *w) std::abort();
    if (++call == 1) {
        char bytes[prefix];
        if (*r != 0 || left != range ||
            pread(src, bytes, prefix, *r) != prefix ||
            pwrite(dst, bytes, prefix, *w) != prefix) std::abort();
        *r += prefix;
        *w += prefix;
        return prefix;
    }
    if (*r != prefix || left != range - prefix || call > 3) std::abort();
    if (call == 2) { errno = EINTR; return -1; }
    const char *fault = getenv("PARTIAL_COPY_FAULT");
    fprintf(stderr, "partial copy fault: %s\n", fault);
    if (!strcmp(fault, "zero")) return 0;
    errno = !strcmp(fault, "EXDEV") ? EXDEV : EIO;
    return -1;
}
""")
        data = hashlib.shake_128(b"partial-copy").digest(2 * MIB + 37)
        self.src.write_bytes(data)
        for fault in ("zero", "EXDEV", "EIO"):
            with self.subTest(fault=fault):
                self.dst.write_bytes(b"original")
                env = dict(os.environ, LD_PRELOAD=str(shim), PARTIAL_COPY_FAULT=fault)
                result = subprocess.run([BIN / "cpfast", "-j1", "--stripe-mib", "1",
                                         "-f", self.src, self.dst],
                                        env=env, capture_output=True, timeout=20)
                self.assertIn(f"partial copy fault: {fault}".encode(), result.stderr)
                self.assertEqual(result.returncode, 1 if fault == "EIO" else 0, result.stderr)
                self.assertEqual(self.dst.read_bytes(), b"original" if fault == "EIO" else data)
                self.assertEqual(self.src.read_bytes(), data)
                self.assertFalse(list(self.root.glob(".cpfast-*")))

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
        self.transfer("scpfast", "-r", "-j", "4", self.src, f"peer.invalid:{remote}")
        self.assertTrue(remote.is_dir())
        self.transfer("scpfast", "--move", "-j", "4", f"peer.invalid:{remote}", self.dst)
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
                self.transfer("scpfast", "--move", "-f", self.src, f"peer.invalid:{self.dst}",
                              fail=True, **fault)
                self.assertEqual(self.src.read_bytes(), data)
                self.assertEqual(self.dst.read_bytes(), b"old")
                self.assertEqual(set(os.listdir(self.root)), {"source", "target", "ssh"})

    def test_corrupt_pull_never_retires_source(self):
        data = b"corrupt-me" * 10000
        self.src.write_bytes(data)
        output = self.transfer("scpfast", "--move", f"peer.invalid:{self.src}", self.dst,
                               scenario="corrupt", fail=True)
        self.assertIn(b"SHA-256 mismatch", output)
        self.assertEqual(self.src.read_bytes(), data)
        self.assertFalse(self.dst.exists())
        self.assertFalse(list(self.root.glob(".cpfast-*")))

    def test_lost_confirmation_keeps_both_copies(self):
        self.src.write_bytes(b"keep")
        self.transfer("scpfast", "--move", self.src, f"peer.invalid:{self.dst}",
                      scenario="late_failure", fail=True)
        self.assertEqual(self.src.read_bytes(), b"keep")
        self.assertEqual(self.dst.read_bytes(), b"keep")

    def test_pull_rejects_lanes_reading_different_files(self):
        # A load-balanced SSH alias can resolve the same name differently per session.
        for node, byte in (("one", b"A"), ("two", b"B")):
            (self.root / node).mkdir()
            (self.root / node / "input").write_bytes(byte * (8 * MIB + 1))
        self.transfer("scpfast", "--move", "-j", "2", "peer.invalid:input", self.dst,
                      scenario="split", fail=True)
        self.assertTrue((self.root / "one" / "input").is_file())
        self.assertTrue((self.root / "two" / "input").is_file())
        self.assertFalse(self.dst.exists())

    def test_push_rejects_changed_source(self):
        # The second SSH process appends a byte after the first stages the target.
        data = b"x" * (8 * MIB + 1)
        self.src.write_bytes(data)
        self.transfer("scpfast", "--move", "-j", "2", self.src, f"peer.invalid:{self.dst}",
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


    def test_modes_reject_wrong_transport(self):
        self.src.write_bytes(b"retain")
        for tool in ("cpfast", "mvfast"):
            message = self.transfer(tool, self.src, f"peer.invalid:{self.dst}", fail=True)
            self.assertIn(b"use scpfast", message)
            self.transfer(tool, "--serve", fail=True)
            self.transfer(tool, "--move", self.src, self.dst, fail=True)
        self.transfer("scpfast", self.src, self.dst, fail=True)
        self.transfer("scpfast", "peer.invalid:a", "peer.invalid:b", fail=True)
        self.transfer("scpfast", "--stripe-mib", "1", self.src, "peer.invalid:b", fail=True)
        self.assertEqual(self.src.read_bytes(), b"retain")
        self.assertFalse(self.dst.exists())

    def test_chunk_tuning_and_workers(self):
        data = hashlib.shake_128(b"striped").digest(5 * MIB + 9)
        self.src.write_bytes(data)
        for size in ("0", "257", "-1", "", "2x"):
            self.transfer("cpfast", "--stripe-mib", size, self.src, self.dst, fail=True)
        for size, workers in [(1, 4), (2, 3), (6, 1), (256, 1)]:
            for extras in ((), ("--verify", "--sync"), ("--buffered",)):
                with self.subTest(chunk=size, extras=extras):
                    msg = self.transfer("cpfast", "-f", "-j4", "--stats",
                                        "--stripe-mib", str(size), *extras, self.src, self.dst)
                    self.assertIn(f"{workers} thread".encode(), msg)
                    self.assertEqual(self.dst.read_bytes(), data)
        self.assertEqual(self.src.read_bytes(), data)

    def test_mixed_dynamic_tree(self):
        self.src.mkdir()
        (self.src / "empty").mkdir()
        for i, size in enumerate([0, 1, MIB-1, MIB, MIB+1, 4*MIB+5, 2*MIB, 0, 1, 7*MIB]):
            (self.src / str(i)).write_bytes(hashlib.shake_128(str(i).encode()).digest(size))
        self.transfer("cpfast", "--verify", "--sync", "--stripe-mib", "1",
                      "-j8", "-r", self.src, self.dst)
        self.assertTrue((self.dst / "empty").is_dir())
        for item in self.src.iterdir():
            if item.is_file():
                out = self.dst / item.name
                self.assertEqual(item.read_bytes(), out.read_bytes())
                self.assertEqual(item.stat().st_mtime_ns, out.stat().st_mtime_ns)

    def test_multithreaded_errors_do_not_publish(self):
        self.src.write_bytes(b"x" * (9*MIB+1))
        self.dst.write_bytes(b"original")
        for extras in (("--buffered",), ("--verify",)):
            self.transfer("cpfast", "-f", "--stripe-mib", "1", "-j8", *extras,
                          self.src, self.dst, fail=True, limit=True)
            self.assertEqual(self.dst.read_bytes(), b"original")
            self.assertFalse(list(self.root.glob(".cpfast-*")))
            self.assertEqual(self.src.stat().st_size, 9*MIB+1)

    def test_verified_striped_cross_device_move(self):
        shm = Path("/dev/shm")
        if not os.access(shm, os.W_OK) or shm.stat().st_dev == self.root.stat().st_dev:
            self.skipTest("requires writable /dev/shm on a separate filesystem")
        with tempfile.TemporaryDirectory(dir=shm) as other:
            dst = Path(other) / "result"
            data = hashlib.shake_128(b"move").digest(9*MIB+1)
            self.src.write_bytes(data)
            msg = self.transfer("mvfast", "-j4", "--stripe-mib", "1", "--stats",
                                self.src, dst)
            self.assertIn(b"4 threads", msg)
            self.assertIn(b"SHA-256 verified", msg)
            self.assertEqual(dst.read_bytes(), data)
            self.assertFalse(self.src.exists())


    def test_mounted_benchmark_runs_and_checks_the_requested_script(self):
        helper = self.root / "local comparison.sh"
        report = self.root / "results.json"
        helper.write_text('exec cp -r -- "$1" "$2"\n')
        cmd = [sys.executable, "-B", BIN / "benchmark.py", "--source-parent", self.root,
               "--dest-parent", self.root, "--mib", "1", "--files", "3", "--repeat", "1",
               "--jobs", "2", "--fastcp", helper, "--fastcp-tree", "--json", report]
        subprocess.run(cmd, check=True, capture_output=True, timeout=30)
        rows = json.loads(report.read_text())["results"]
        self.assertEqual(len(rows), 10)
        self.assertEqual({r["command"] for r in rows},
                         {"cp", "mv", "cpfast -j 2", "mvfast -j 2", "fastcp.sh"})
        self.assertTrue(all(r["checked"] and r["renamed"] == r["command"].startswith("mv")
                            for r in rows))
        report.unlink()
        helper.write_text('printf wrong > "$2"\n')
        error = subprocess.run(cmd, capture_output=True, timeout=30)
        self.assertNotEqual(error.returncode, 0)
        self.assertIn(b"fastcp.sh destination mismatch", error.stderr)
        self.assertFalse(report.exists())
        helper.unlink()
        error = subprocess.run(cmd, capture_output=True, timeout=30)
        self.assertNotEqual(error.returncode, 0)
        self.assertIn(b"requested copy script missing", error.stderr)
        self.assertFalse(report.exists())


if __name__ == "__main__":
    unittest.main()
