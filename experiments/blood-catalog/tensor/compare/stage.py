"""Generate three isolated CUDA libraries without editing either production tree."""
from pathlib import Path
import hashlib
import subprocess

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SOURCES = {
    "catapro": ("tools/catapro-fast/csrc/catapro_cuda.cu", "083b86eaea22bdd33bcfce0325f6322ddfa23f33"),
    "squidly": ("tools/squidly-fast/csrc/esm2_cuda.cu", "90e282e2399e77689a74ac80932d60115ba22a21"),
}
ARMS = ("wmma", "ptx", "audit")


def once(src, before, after):
    if src.count(before) != 1:
        raise ValueError(f"source anchor drift: {before[:60]}")
    return src.replace(before, after)


def pinned(tool):
    path, pin = SOURCES[tool]
    data = (REPO/path).read_bytes()
    if hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest() != pin:
        raise ValueError("unreviewed CUDA source")
    return data.decode()


# Untimed diagnostic run only. Retain the original WMMA score bits in
# registers before reusing the same shared memory for the direct version.
SAVE = """
            __syncwarp();
            unsigned previous[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int i = lane + 32*j;
                previous[j] = __float_as_uint(s_S[(wm+i/16)*32 + wn+i%16]);
            }
            __syncwarp();
"""
CHECK = """
            __syncwarp();
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int i = lane + 32*j;
                if (__float_as_uint(s_S[(wm+i/16)*32 + wn+i%16]) != previous[j])
                    asm volatile("trap;");
            }
"""
DIRECT = """
            fb_direct_qk<HEAD_DIM, D_PAD, std::is_same<T, __nv_bfloat16>::value>(
                s_Q + wm * D_PAD, s_KV + wn * D_PAD, s_S + wm * 32 + wn, lane);
"""


def generate(tool, arm, attention=False):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    src = pinned(tool)
    first = src.index("            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;")
    last = src.index("\n        } else", first)
    wmma = src[first:last]
    if "wmma::store_matrix_sync(s_S" not in wmma or wmma.count("mma_sync(") != 1:
        raise ValueError("unexpected WMMA span")
    if arm == "audit":
        src = once(src, wmma, wmma+SAVE+DIRECT+CHECK)
    if arm == "ptx":
        src = once(src, wmma, DIRECT)
    prefix = "CATAPRO" if tool == "catapro" else "ESM2"
    dim = "eng->d_kv" if tool == "catapro" else "eng->head_dim"
    allowed = "dim == 64 || dim == 128" if tool == "catapro" else "dim == 64"
    # Graph captures do not preserve host event boundaries. Only the
    # attention diagnostic forces both variants onto eager launches.
    layers = "0"
    if attention:
        layers = "eng->num_layers"
        src = once(src, "    if (eng->use_graphs) {", "    if (false) {")
        grid = "        dim3 attn_grid(bp.max_q_tiles, H);"
        src = once(src, grid, grid+"\n        fb_call->mark(2*l);")
        proj = "        s = bp.o_proj.run("
        src = once(src, proj, "        fb_call->mark(2*l+1);\n"+proj)
    begin = f"""
    const int dim = {dim};
    const int dtype = eng->precision == {prefix}_PREC_FP16 ? 16 :
                      eng->precision == {prefix}_PREC_BF16 ? 17 : 0;
    if (!dtype || !({allowed}) || total_q_tiles < 1) abort();
    FbEvents events(eng->stream, {layers});
"""
    anchor = "    if (chosen->graph_exec) {"
    src = once(src, anchor, begin+anchor)
    end = "    if (mean_out) {\n        CUDA_RET_INT(cudaMemcpyAsync" if tool == "catapro" else (
        "    ESM2_CUDA_RET_INT(cudaMemcpyAsync(per_tok_out")
    src = once(src, end, "    events.stop();\n"+end)
    mean = "mean_out" if tool == "catapro" else "nullptr"
    marker = '    return 0;\n}\n\n} /* extern "C" */'
    emit = f"""    events.save("{arm}", dtype, dim, n_seqs, total_tokens, total_q_tiles,
                eng->d_model, chosen->graph_exec != nullptr, {mean}, per_tok_out);
"""
    src = once(src, marker, emit+marker)
    return once(src, "#include <mma.h>",
                '#include <mma.h>\n#include <type_traits>\n#include "events.h"\n#include "qk.cuh"')


def build(tool, out, sm, attention=False):
    if sm < 80:
        raise ValueError("requires sm_80 or newer")
    for arm in ARMS:
        cu = out / (arm+".cu")
        cu.write_text(generate(tool, arm, attention))
        subprocess.run(["nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC",
                        "-std=c++17", f"-arch=sm_{sm}", f"-DFB_AB_SM={sm}", "-I", str(HERE),
                        "-I", str((REPO/SOURCES[tool][0]).parent), str(cu),
                        "-o", str(out/(arm+".so")), "-lcublasLt", "-lcudart"], check=True)
