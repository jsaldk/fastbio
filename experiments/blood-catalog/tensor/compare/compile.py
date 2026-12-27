"""Compile the direct device code offline. No CUDA driver or GPU needed."""
import ctypes as c
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
root = Path(sys.argv[1])
nvrtc = c.CDLL(str(root / "lib/libnvrtc.so"))
source = (HERE / "qk.cuh").read_text()
for dim in (64, 128):
    for bf in (0, 1):
        source += f"""
extern "C" __global__ void test_{dim}_{bf}(const unsigned short *src, float *dst) {{
    __shared__ __align__(16) unsigned short q[16*{dim+8}], k[16*{dim+8}];
    __shared__ float s[16*32];
    int lane = threadIdx.x;
    for (int i = lane; i < 16*{dim+8}; i += 32) {{
        q[i] = src[i];
        k[i] = src[i+16*{dim+8}];
    }}
    __syncthreads();
    fb_direct_qk<{dim}, {dim+8}, {bf}>(q, k, s, lane);
    __syncthreads();
    for (int j = lane; j < 256; j += 32) dst[j] = s[(j/16)*32 + j%16];
}}
"""


def check(status):
    if status:
        raise RuntimeError(f"NVRTC status {status}")


for arch in ("sm_80", "sm_90"):
    prog = c.c_void_p()
    check(nvrtc.nvrtcCreateProgram(c.byref(prog), source.encode(), b"test.cu", 0, None, None))
    options = (c.c_char_p * 2)(b"-std=c++17", f"-arch={arch}".encode())
    ret = nvrtc.nvrtcCompileProgram(prog, len(options), options)
    size = c.c_size_t()
    check(nvrtc.nvrtcGetProgramLogSize(prog, c.byref(size)))
    log = c.create_string_buffer(size.value)
    check(nvrtc.nvrtcGetProgramLog(prog, log))
    print(log.value.decode())
    check(ret)
    check(nvrtc.nvrtcGetCUBINSize(prog, c.byref(size)))
    buf = c.create_string_buffer(size.value)
    check(nvrtc.nvrtcGetCUBIN(prog, buf))
    check(nvrtc.nvrtcDestroyProgram(c.byref(prog)))
    p = root / f"qk-{arch}.cubin"
    p.write_bytes(buf.raw)
    asm = subprocess.check_output([root / "bin/nvdisasm", p], text=True)
    for symbol in ("test_64_0", "test_64_1", "test_128_0", "test_128_1"):
        if symbol not in asm:
            raise ValueError(f"{arch} missing {symbol}")
    if not all(name in asm for name in ("HMMA.", "LDSM.", "BF16")):
        print("\n".join(line for line in asm.splitlines() if "HMMA" in line or "LDSM" in line))
        raise ValueError("matrix instruction check failed")
    print("PASS NVRTC", arch, "FP16/BF16 D=64/128", asm.count("HMMA."), "HMMA")
