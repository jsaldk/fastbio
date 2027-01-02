"""Offline loader, fallback and packaging tests. No CUDA toolkit or hardware required."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_standalone as builder


# Model both supported lookup locations, with an intentionally unusable CU13
# library and a valid second probe. Neither fixture executes a GPU kernel.
PROBE = r"""
use std::ffi::{c_char, c_int, c_void, CString};
#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}
pub fn probe() -> Option<i32> {
    let exe = std::env::current_exe().ok()?.canonicalize().ok()?;
    let dir = exe.parent()?;
    for name in ["../lib/libdemo_cuda.so", "libdemo_cuda_cu12.so"] {
        let path = dir.join(name);
        if !path.is_file() { continue; }
        let name = CString::new(path.to_str()?).ok()?;
        unsafe {
            let handle = dlopen(name.as_ptr(), 2);
            if handle.is_null() { continue; }
            let ptr = dlsym(handle, c"probe".as_ptr());
            if !ptr.is_null() {
                let func: unsafe extern "C" fn() -> i32 = std::mem::transmute(ptr);
                let result = func();
                dlclose(handle);
                return Some(result);
            }
            dlclose(handle);
        }
    }
    None
}
"""
MAIN = """
mod gpu;
fn main() {
    if std::env::args().nth(1).is_none() {
        println!("cpu");
        return;
    }
    let workers: Vec<_> = (0..4).map(|_| std::thread::spawn(gpu::probe)).collect();
    for worker in workers {
        println!("{}", worker.join().unwrap().unwrap_or(0));
    }
}
"""


class PackagingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="fastbio test ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "demo-fast"
        (self.src / "src").mkdir(parents=True)
        (self.src / "cuda").mkdir()
        (self.src / "cuda/kernel.cu").touch()
        (self.src / "Cargo.toml").write_text('[package]\nname="demo-fast"\nversion="1.0.0"\nedition="2024"\n')
        (self.src / "src/main.rs").write_text(MAIN)
        (self.src / "src/gpu.rs").write_text(PROBE)
        self.lib = self.root / "lib"
        self.lib.mkdir()
        self.out = self.root / "out"
        self.out.mkdir()
        self.names = ["libdemo_cuda.so", "libdemo_cuda_cu12.so"]

    def compile_shims(self):
        for name, symbol in zip(self.names, ("incompatible", "probe")):
            subprocess.run(["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", self.lib / name],
                           input=f"int {symbol}(void) {{return 12;}}", text=True, check=True)

    def test_isolated_native_probe_fallback_and_concurrency(self):
        self.compile_shims()
        loader, names = builder.inspect_tool(self.src)
        self.assertEqual(names, self.names)
        shims = builder.select_shims(self.root, names, True)
        result = builder.build(self.src, loader, shims, self.out)
        self.assertEqual((self.src / "src/gpu.rs").read_text(), PROBE)
        shutil.rmtree(self.lib)
        self.assertEqual([p.name for p in self.out.iterdir()], [result["asset"]])
        exe = self.out / result["asset"]
        self.assertEqual(result["bytes"], exe.stat().st_size)
        self.out.chmod(0o555)
        self.addCleanup(self.out.chmod, 0o755)
        scratch = self.root / "scratch space"
        scratch.mkdir()

        def run(tmp, *args):
            return subprocess.check_output([exe, *args], env=dict(os.environ, TMPDIR=str(tmp)),
                                           cwd=self.root, timeout=10, text=True).splitlines()

        self.assertEqual(run(self.root / "missing"), ["cpu"])
        self.assertEqual(run(self.root / "missing", "auto"), ["0"] * 4)
        with ThreadPoolExecutor(4) as pool:
            for output in pool.map(lambda _: run(scratch, "auto"), range(12)):
                self.assertEqual(output, ["12"] * 4)
        self.assertEqual(list(scratch.iterdir()), [])

    def test_reject_ambiguous_loader_or_corrupt_missing_and_conflicting_shims(self):
        (self.src / "src/gpu.rs").write_text(PROBE + PROBE)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            builder.inspect_tool(self.src)
        with self.assertRaisesRegex(ValueError, "missing CUDA"):
            builder.select_shims(self.root, self.names, False)
        (self.lib / self.names[0]).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "ELF"):
            builder.select_shims(self.root, self.names, False)
        self.compile_shims()
        (self.lib / self.names[1]).unlink()
        with self.assertRaisesRegex(ValueError, "both CUDA"):
            builder.select_shims(self.root, self.names, True)
        (self.root / self.names[0]).write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "conflicting"):
            builder.select_shims(self.root, self.names, False)

    def test_cpu_only_tool(self):
        (self.src / "cuda/kernel.cu").unlink()
        # A partial checkout still contains an active GPU loader.
        self.assertEqual(builder.inspect_tool(self.src)[1], self.names)
        (self.src / "src/gpu.rs").unlink()
        (self.src / "src/main.rs").write_text('fn main() { println!("cpu"); }')
        self.assertEqual(builder.inspect_tool(self.src), (None, []))
        result = builder.build(self.src, None, [], self.out)
        self.assertEqual(subprocess.check_output([self.out / result["asset"]]), b"cpu\n")


if __name__ == "__main__":
    unittest.main()
