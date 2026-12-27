"""Only disposable local files. The C shim injects faults into the test child."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

BIN = Path(__file__).resolve().parent
MIB = 1 << 20
ARM = os.environ.get("CPFAST_ARM", "blood")
if ARM not in ("blood", "rust", "backport"):
    raise ValueError(ARM)
CP, MV = BIN / f"cp-{ARM}", BIN / f"mv-{ARM}"


class Blood(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.shim = Path(tmp.name) / "faults.so"
        subprocess.run(["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", cls.shim, "-ldl"],
                       text=True, check=True, input=r"""
#define _GNU_SOURCE
#include <unistd.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
static int fault(const char *s) { return !strcmp(getenv("INJECT"),s); }
ssize_t copy_file_range(int a, off64_t *r, int b, off64_t *w, size_t n, unsigned flags) {
    static int i;
    if (fault("io")) { errno=EIO; return -1; }
    if (fault("partial")) {
        if (i++ == 0) {
            char buf[31];
            if (pread(a, buf, sizeof buf, *r)!=31 || pwrite(b, buf, sizeof buf, *w)!=31) return -1;
            *r+=31; *w+=31;
            return 31;
        }
        if (i==2) { errno=EINTR; return -1; }
        errno=EOPNOTSUPP; return -1;
    }
    return 0;
}
ssize_t pwrite(int fd, const void *buf, size_t len, off_t off) {
    static int i;
    ssize_t (*real)(int,const void*,size_t,off_t)=dlsym(RTLD_NEXT,"pwrite");
    if (fault("short") || fault("partial")) {
        if (!i++) { errno=EINTR; return -1; }
        if (len>8191) len=8191;
    }
    if ((fault("last") && off>=4*1048576) || fault("full")) { errno=ENOSPC; return -1; }
    ssize_t n=real(fd,buf,len,off);
    if (fault("corrupt") && n>0) {
        char c=*(const char*)buf ^ 1;
        real(fd,&c,1,off);
    }
    return n;
}
int fsync(int fd) {
    struct stat s;
    if (fstat(fd,&s)<0) return -1;
    if ((fault("after") && S_ISDIR(s.st_mode)) || (fault("before") && S_ISREG(s.st_mode))) {
        errno=EIO; return -1;
    }
    int (*real)(int)=dlsym(RTLD_NEXT,"fsync");
    return real(fd);
}
int linkat(int fd, const char *path, int dir, const char *name, int flags) {
    if (fault("linkio") && flags==AT_EMPTY_PATH) { errno=EIO; return -1; }
    if (!strncmp(getenv("INJECT"),"empty",5)) {
        if (flags==AT_EMPTY_PATH) { errno=ENOENT; return -1; }
        if (fd!=AT_FDCWD || strncmp(path,"/proc/self/fd/",14) || flags!=AT_SYMLINK_FOLLOW) {
            errno=EINVAL; return -1;
        }
        if (fault("empty-deny")) { errno=ENOENT; return -1; }
    }
    if (fault("race") || fault("empty-race")) {
        int f=openat(dir,name,O_CREAT|O_EXCL|O_WRONLY,0600);
        if (f>=0) { write(f,"won",3); close(f); }
    }
    if (fault("changed")) {
        int f=open(getenv("SOURCE"),O_WRONLY|O_APPEND);
        if (f>=0) { write(f,"!",1); close(f); }
    }
    int (*real)(int,const char*,int,const char*,int)=dlsym(RTLD_NEXT,"linkat");
    return real(fd,path,dir,name,flags);
}
""")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src, self.dst = self.root / "source", self.root / "target ü"
        self.data = hashlib.shake_256(b"test").digest(2 * MIB + 57)
        self.src.write_bytes(self.data)
        self.src.chmod(0o640)
        os.utime(self.src, ns=(1700000000000000011,) * 2)

    def other(self):
        shm = Path("/dev/shm")
        if not os.access(shm, os.W_OK) or shm.stat().st_dev == self.root.stat().st_dev:
            self.skipTest("requires /dev/shm on a second filesystem")
        tmp = tempfile.TemporaryDirectory(dir=shm)
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name) / "copy"

    def invoke(self, tool, dest, fault=None, fail=False, parallel=False):
        env = os.environ.copy()
        if fault:
            env.update(LD_PRELOAD=str(self.shim), INJECT=fault, SOURCE=str(self.src))
        flags = ["-j4"] if parallel else []
        p = subprocess.run([tool, *flags, self.src, dest], capture_output=True, timeout=15, env=env)
        self.assertEqual(p.returncode, 1 if fail else 0, (fault, p.stderr))

    def test_unprivileged_link(self):
        for tool in (CP, MV):
            dst = self.other()
            self.invoke(tool, dst, "empty")
            self.assertEqual(dst.read_bytes(), self.data)
            self.assertEqual(self.src.exists(), tool == CP)

    def test_link_failures_preserve_source(self):
        for fault in ("empty-deny", "empty-race", "linkio"):
            dst = self.other()
            self.invoke(MV, dst, fault, fail=True)
            self.assertEqual(self.src.read_bytes(), self.data)
            if fault == "empty-race":
                self.assertEqual(dst.read_bytes(), b"won")
            else:
                self.assertFalse(dst.exists())

    def test_exact_copy_and_metadata(self):
        for size in (0, 1, MIB - 1, MIB, len(self.data)):
            self.src.write_bytes(self.data[:size])
            self.invoke(CP, self.dst)
            self.assertEqual(self.dst.read_bytes(), self.data[:size])
            self.assertEqual(self.src.read_bytes(), self.data[:size])
            self.assertEqual(self.dst.stat().st_mtime_ns, self.src.stat().st_mtime_ns)
            self.assertEqual(self.dst.stat().st_mode & 0o777, 0o640)
            self.dst.unlink()

    def test_parallel_unequal_ranges(self):
        data = self.data * 3
        self.src.write_bytes(data)
        self.invoke(CP, self.dst, parallel=True)
        self.assertEqual(self.dst.read_bytes(), data)
        dst = self.other()
        self.invoke(MV, dst, parallel=True)
        self.assertFalse(self.src.exists())
        self.assertEqual(dst.read_bytes(), data)

    def test_parallel_worker_failure(self):
        data = self.data * 3
        self.src.write_bytes(data)
        for fault in ("last", "corrupt"):
            dst = self.other()
            self.invoke(MV, dst, fault, fail=True, parallel=True)
            self.assertFalse(dst.exists())
            self.assertEqual(self.src.read_bytes(), data)

    def test_short_io_and_fallback(self):
        for fault in ("partial", "short"):
            self.invoke(CP, self.dst, fault)
            self.assertEqual(self.dst.read_bytes(), self.data)
            self.dst.unlink()
        self.invoke(CP, self.dst, "io", fail=True)
        self.assertFalse(self.dst.exists())

    def test_no_overwrite(self):
        self.dst.write_text("original")
        for tool in (CP, MV):
            self.invoke(tool, self.dst, fail=True)
            self.invoke(tool, self.src, fail=True)
            self.assertEqual(self.dst.read_text(), "original")
            self.assertEqual(self.src.read_bytes(), self.data)

    def test_refuse_nonregular_sources(self):
        self.src.unlink()
        for kind in ("symlink", "fifo", "dir"):
            if kind == "symlink":
                self.src.symlink_to("missing")
            elif kind == "fifo":
                os.mkfifo(self.src)
            else:
                self.src.mkdir()
            for tool in (CP, MV):
                self.invoke(tool, self.dst, fail=True)
                self.assertFalse(self.dst.exists())
            self.src.rmdir() if kind == "dir" else self.src.unlink()

    def test_local_rename(self):
        inode = self.src.stat().st_ino
        self.invoke(MV, self.dst)
        self.assertEqual(self.dst.stat().st_ino, inode)
        self.assertFalse(self.src.exists())

    def test_copied_move(self):
        dst = self.other()
        self.invoke(MV, dst, "short")
        self.assertEqual(dst.read_bytes(), self.data)
        self.assertEqual(dst.stat().st_mtime_ns, 1700000000000000011)
        self.assertEqual(dst.stat().st_mode & 0o777, 0o640)
        self.assertFalse(self.src.exists())

    def test_hardlink_and_special_bits(self):
        dst = self.other()
        os.link(self.src, self.dst)
        self.invoke(MV, dst, fail=True)
        self.dst.unlink()
        self.src.chmod(0o2640)
        self.invoke(MV, dst, fail=True)
        self.assertFalse(dst.exists())
        self.assertEqual(self.src.read_bytes(), self.data)

    def test_xattrs(self):
        dst = self.other()
        os.setxattr(self.src, "user.test", b"value")
        self.invoke(MV, dst, fail=True)
        self.assertEqual(os.getxattr(self.src, "user.test"), b"value")
        self.assertFalse(dst.exists())

    def test_prepublication_failure(self):
        for fault in ("before", "corrupt", "full", "race"):
            dst = self.other()
            self.invoke(MV, dst, fault, fail=True)
            self.assertEqual(self.src.read_bytes(), self.data)
            if fault == "race":
                self.assertEqual(dst.read_bytes(), b"won")
            else:
                self.assertFalse(dst.exists())

    def test_postpublication_failure(self):
        for fault in ("after", "changed"):
            dst = self.other()
            self.invoke(MV, dst, fault, fail=True)
            self.assertEqual(self.src.read_bytes(), self.data + (b"!" if fault == "changed" else b""))
            self.assertEqual(dst.read_bytes(), self.data)


if __name__ == "__main__":
    unittest.main()
