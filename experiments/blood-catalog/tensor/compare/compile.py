"""Compile the direct device code offline. No CUDA driver or GPU needed."""
import ctypes as c
from pathlib import Path
from stage import ARMS, SOURCES, generate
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


def compile_source(source, arch, name):
    prog = c.c_void_p()
    check(nvrtc.nvrtcCreateProgram(c.byref(prog), source.encode(), b"test.cu", 0, None, None))
    options = (c.c_char_p * 3)(b"-std=c++17", f"-arch={arch}".encode(),
                                      f"-I{root / 'include'}".encode())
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
    p = root / f"{name}-{arch}.cubin"
    p.write_bytes(buf.raw)
    asm = subprocess.check_output([root / "bin/nvdisasm", p], text=True)
    return asm


def attention(tool):
    # Extract the actual global function after generating each arm. Supply
    # only device-side headers and replace the standard trait with its CUDA
    # equivalent since NVRTC does not have a host C++ standard library.
    shared = """
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <cuda/std/type_traits>
using namespace nvcuda;
using int32_t = int;
using uint8_t = unsigned char;
static constexpr int MAX_REL_DIST = 128;
__constant__ uint8_t c_rel_bucket[257];
"""
    shared += (HERE/"qk.cuh").read_text()
    kernel = "k_t5_flash_attn_wmma" if tool == "catapro" else "k_esm2_flash_attn_wmma"
    for arm in ARMS:
        src = generate(tool, arm)
        if arm == "wmma":
            shared += src[src.index("template <typename T>\n__device__ __forceinline__ float"):
                          src.index("static inline float host_")]
        start = src.index("template <typename T, int HEAD_DIM>\n__global__ void "+kernel)
        body = src[start:src.index("\n}", start)+2]
        for dim in ((64, 128) if tool == "catapro" else (64,)):
            for typ in ("__half", "__nv_bfloat16"):
                symbol = f"fb_{arm}_{dim}_{typ}"
                specialized = body.split("\n", 1)[1].replace(kernel, symbol)
                shared += f'\nnamespace n_{symbol} {{ using T = {typ}; constexpr int HEAD_DIM = {dim};\n'
                shared += 'extern "C" ' + specialized.replace("std::is_same", "cuda::std::is_same") + "\n}\n"
    return shared


for arch in ("sm_80", "sm_89", "sm_90"):
    asm = compile_source(source, arch, "qk")
    for symbol in ("test_64_0", "test_64_1", "test_128_0", "test_128_1"):
        if symbol not in asm:
            raise ValueError(f"{arch} missing {symbol}")
    if not all(name in asm for name in ("HMMA.", "LDSM.", "BF16")):
        print("\n".join(line for line in asm.splitlines() if "HMMA" in line or "LDSM" in line))
        raise ValueError("matrix instruction check failed")
    print("PASS NVRTC", arch, "FP16/BF16 D=64/128", asm.count("HMMA."), "HMMA")

    for tool in SOURCES:
        image = compile_source(attention(tool), arch, tool)
        for arm in ARMS:
            if "fb_"+arm+"_" not in image:
                raise ValueError(f"{arch} missing {tool} {arm}")
        print("PASS NVRTC", tool, arch, "attention kernels for all three variants")
