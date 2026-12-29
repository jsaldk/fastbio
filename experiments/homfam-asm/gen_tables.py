#!/usr/bin/env python3
"""Generate exact static .rodata tables (tables.s) matching stock MAFFT 7.526."""
import ctypes
import math
import struct
import sys

def f64_hex(x: float) -> str:
    return f"0x{struct.unpack('<Q', struct.pack('<d', x))[0]:016x}"

def shishagonyuu(x: float) -> int:
    if x > 0.0:
        return int(x + 0.5)
    elif x < 0.0:
        return int(x - 0.5)
    return 0

# Exact BLOSUM62 lower triangle from MAFFT blosum.c
BLOSUM62_TRI = [
    5.893685,
   -2.120252,  8.210189,
   -2.296072, -0.659672,  8.479856,
   -2.630151, -2.408668,  1.907550,  8.661363,
   -0.612761, -5.083814, -3.989626, -5.189966, 12.873172,
   -1.206025,  1.474162,  0.002529, -0.470069, -4.352838,  7.927704,
   -1.295821, -0.173087, -0.402015,  2.265459, -5.418729,  2.781955,  7.354247,
    0.239392, -3.456163, -0.634136, -1.970281, -3.750621, -2.677743, -3.165266,  8.344902,
   -2.437724, -0.374792,  0.867735, -1.678363, -4.481724,  0.672051, -0.176497, -3.061315, 11.266586,
   -1.982718, -4.485360, -4.825558, -4.681732, -1.841495, -4.154454, -4.791538, -5.587336, -4.847345,  5.997760,
   -2.196882, -3.231860, -5.068375, -5.408471, -1.916207, -3.200863, -4.269723, -5.440437, -4.180099,  2.282412,  5.774148,
   -1.101017,  3.163105, -0.268534, -1.052724, -4.554510,  1.908859,  1.163010, -2.291924, -1.081539, -4.005209, -3.670219,  6.756827,
   -1.402897, -2.050705, -3.226290, -4.587785, -2.129758, -0.631437, -2.997038, -4.014898, -2.326896,  1.690191,  2.987638, -2.032119,  8.088951,
   -3.315080, -4.179521, -4.491005, -5.225795, -3.563219, -4.746598, -4.788639, -4.661029, -1.851231, -0.241317,  0.622170, -4.618016,  0.018880,  9.069126,
   -1.221394, -3.162863, -3.000581, -2.220163, -4.192770, -1.922917, -1.674258, -3.200320, -3.241363, -4.135001, -4.290107, -1.520445, -3.714633, -5.395930, 11.046892,
    1.673639, -1.147170,  0.901353, -0.391548, -1.312485, -0.151708, -0.220375, -0.438748, -1.322366, -3.522266, -3.663923, -0.305170, -2.221304, -3.553533, -1.213470,  5.826527,
   -0.068042, -1.683495, -0.069138, -1.576054, -1.299983, -1.012997, -1.294878, -2.363065, -2.528844, -1.076382, -1.796229, -1.004336, -0.999449, -3.161436, -1.612919,  2.071710,  6.817956,
   -3.790328, -4.019108, -5.543911, -6.321502, -3.456164, -2.919725, -4.253197, -3.737232, -3.513238, -3.870811, -2.447829, -4.434676, -2.137255,  1.376341, -5.481260, -4.127804, -3.643382, 15.756041,
   -2.646022, -2.540799, -3.122641, -4.597428, -3.610671, -2.131601, -3.030688, -4.559647,  2.538948, -1.997058, -1.593097, -2.730047, -1.492308,  4.408690, -4.379667, -2.528713, -2.408996,  3.231335,  9.892544,
   -0.284140, -3.753871, -4.314525, -4.713963, -1.211518, -3.297575, -3.663425, -4.708118, -4.676220,  3.820569,  1.182672, -3.393535,  1.030861, -1.273542, -3.523054, -2.469318, -0.083276, -4.251392, -1.811267,  5.653391,
]
BLOSUM_FREQ = [
    0.077, 0.051, 0.043, 0.052, 0.020, 0.041, 0.062, 0.074, 0.023, 0.052,
    0.091, 0.059, 0.024, 0.040, 0.051, 0.069, 0.059, 0.014, 0.032, 0.066,
]
POLARITY = [
     8.1, 10.5, 11.6, 13.0,  5.5, 10.5, 12.3,  9.0, 10.4,  5.2,
     4.9, 11.3,  5.7,  5.2,  8.0,  9.2,  8.6,  5.4,  6.2,  5.9,
]
VOLUME = [
     31.0, 124.0,  56.0,  54.0,  55.0,  85.0,  83.0,   3.0,  96.0, 111.0,
    111.0, 119.0, 105.0, 132.0,  32.5,  32.0,  61.0, 170.0, 136.0,  84.0,
]

def build_blosum62():
    mtx = [[0.0] * 20 for _ in range(20)]
    k = 0
    for i in range(20):
        for j in range(i + 1):
            mtx[i][j] = mtx[j][i] = BLOSUM62_TRI[k]
            k += 1
    avg = 0.0
    for i in range(20):
        for j in range(20):
            avg += mtx[i][j] * BLOSUM_FREQ[i] * BLOSUM_FREQ[j]
    for i in range(20):
        for j in range(20):
            mtx[i][j] -= avg
    iavg = 0.0
    for i in range(20):
        iavg += mtx[i][i] * BLOSUM_FREQ[i]
    scale = 600.0 / iavg
    res = [[0] * 32 for _ in range(32)]
    for i in range(20):
        for j in range(20):
            res[i][j] = shishagonyuu(mtx[i][j] * scale)
    return res

def build_dna_matrix():
    freq = [0.25] * 4
    kr = 2.0
    rate = [
        [0.0, kr,  1.0, 1.0],
        [kr,  0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, kr ],
        [1.0, 1.0, kr,  0.0],
    ]
    mut = [sum(rate[i][j] * freq[j] for j in range(4)) for i in range(4)]
    tot = sum(mut[i] * freq[i] for i in range(4))
    delta = 0.01 / tot
    pam1 = [[(delta * rate[i][j] * freq[j] if i != j else 1.0 - delta * mut[i]) for j in range(4)] for i in range(4)]
    pamx = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    for _ in range(200):
        prev = [row[:] for row in pamx]
        for i in range(4):
            for j in range(4):
                s = 0.0
                for k in range(4):
                    s += prev[i][k] * pam1[k][j]
                pamx[i][j] = s
    for i in range(4):
        for j in range(4):
            v = pamx[i][j] / freq[j]
            if v <= 0.0:
                v = 0.00001
            pamx[i][j] = math.log10(v) * 1000.0
    avg = sum(pamx[i][j] * freq[i] * freq[j] for i in range(4) for j in range(4))
    for i in range(4):
        for j in range(4):
            pamx[i][j] -= avg
    davg = sum(pamx[i][i] * 0.25 for i in range(4))
    for i in range(4):
        for j in range(4):
            pamx[i][j] *= 600.0 / davg
    m = [[0] * 32 for _ in range(32)]
    for i in range(4):
        for j in range(4):
            m[i][j] = shishagonyuu(pamx[i][j])
    for i in range(5):
        m[4][i] = m[3][i]
        m[i][4] = m[i][3]
    for i in range(5, 10):
        for j in range(5, 10):
            m[i][j] = m[i - 5][j - 5]
    # FFT matrix keeps only 10x10 core
    m_fft = [row[:] for row in m]
    # Fill IUPAC ambiguity codes in m
    dna_chars = b"agctuAGCTUnNbdhkmnrsvwyx-O"
    dmap = {}
    for idx, ch in enumerate(dna_chars):
        dmap[ch] = idx
    a, g, c, t = dmap[ord('a')], dmap[ord('g')], dmap[ord('c')], dmap[ord('t')]
    for code, b1, b2 in [(b'r', a, g), (b'y', c, t), (b'k', g, t), (b'm', a, c), (b's', g, c), (b'w', a, t)]:
        ci = dmap[code[0]]
        for i in range(26):
            v = shishagonyuu((m[b1][i] + m[b2][i]) / 2.0)
            m[i][ci] = m[ci][i] = v
        m[ci][ci] = shishagonyuu((m[b1][b1] + m[b2][b2]) / 2.0)
    for code, b1, b2, b3 in [(b'b', c, g, t), (b'd', a, g, t), (b'h', a, c, t), (b'v', a, c, g)]:
        ci = dmap[code[0]]
        for i in range(26):
            v = shishagonyuu((m[b1][i] + m[b2][i] + m[b3][i]) / 3.0)
            m[i][ci] = m[ci][i] = v
        m[ci][ci] = shishagonyuu((m[b1][b1] + m[b2][b2] + m[b3][b3]) / 3.0)
    return m, m_fft

def znorm(vals):
    av = 0.0
    for x in vals:
        av += x
    av /= 20.0
    sd = 0.0
    for x in vals:
        d = x - av
        sd += d * d
    sd /= 20.0
    sd = math.sqrt(sd)
    return [(x - av) / sd for x in vals]

def emit_bytes(lines, name, arr):
    lines.append(f".balign 64\n.global {name}\n{name}:")
    for i in range(0, len(arr), 16):
        chunk = ", ".join(f"0x{b:02x}" for b in arr[i:i+16])
        lines.append(f"    .byte {chunk}")

def emit_i32_mtx(lines, name, mtx):
    lines.append(f".balign 64\n.global {name}\n{name}:")
    for r in range(32):
        for c in range(0, 32, 8):
            chunk = ", ".join(str(mtx[r][c+k]) for k in range(8))
            lines.append(f"    .long {chunk}")

def emit_f64_mtx(lines, name, mtx):
    lines.append(f".balign 64\n.global {name}\n{name}:")
    for r in range(32):
        for c in range(0, 32, 4):
            chunk = ", ".join(f64_hex(float(mtx[r][c+k])) for k in range(4))
            lines.append(f"    .quad {chunk}")

def main():
    out_path = sys.argv[1]
    libm = ctypes.CDLL("libm.so.6")
    libm.sin.argtypes = [ctypes.c_double]
    libm.sin.restype = ctypes.c_double
    M_PI = 3.14159265358979323846

    lines = [
        "# Auto-generated exact read-only tables matching stock MAFFT 7.526 (constants.c / blosum.c / fft.c).",
        "# Pure static .rodata, ZERO runtime C/libm dependency.",
        ".intel_syntax noprefix",
        ".section .rodata",
        "",
    ]

    # Scalar f64 constants
    consts = [
        ("c_zero", 0.0),
        ("c_one", 1.0),
        ("c_two", 2.0),
        ("c_half", 0.5),
        ("c_ten", 10.0),
        ("c_sueff1", 0.9),
        ("c_sueff05", 0.05),
        ("c_geta", 0.001),
        ("c_absent_999_9", 999.9),
        ("c_neg_9999_9", -9999.9),
        ("c_1e7", 10000000.0),
        ("c_sqrt_half", math.sqrt(0.5)),
        ("c_lenfaca", 0.01),
        ("c_lenfacb_p", 10000.0),
        ("c_lenfacc_p", 10000.0),
        ("c_lenfacb_d", 2500.0),
        ("c_lenfacc_d", 2500.0),
        ("c_lenfacd", 0.1),
        ("c_prot_pen_f64", -917.0),
        ("c_prot_hpen_f64", -458.5),
        ("c_prot_fft_thr", 9600.0),
        ("c_dna_pen_f64", -2753.0),
        ("c_dna_hpen_f64", -1376.5),
        ("c_dna_fft_thr", 48000.0),
    ]
    lines.append(".balign 64")
    for name, val in consts:
        lines.append(f".global {name}\n{name}: .quad {f64_hex(val)}")
    lines.append(".global c_max_f64\nc_max_f64: .quad 0x7fefffffffffffff")
    lines.append(".global c_neg_inf\nc_neg_inf: .quad 0xfff0000000000000")
    lines.append(".global c_sign_mask\nc_sign_mask: .quad 0x8000000000000000")
    # 4-wide SIMD constant vectors (32-byte aligned)
    lines.append(".balign 32")
    lines.append(".global v_zero, v_one, v_two, v_ten, v_neg_inf, v_idx_0123, v_idx_4444")
    lines.append(f"v_zero:     .quad {f64_hex(0.0)}, {f64_hex(0.0)}, {f64_hex(0.0)}, {f64_hex(0.0)}")
    lines.append(f"v_one:      .quad {f64_hex(1.0)}, {f64_hex(1.0)}, {f64_hex(1.0)}, {f64_hex(1.0)}")
    lines.append(f"v_two:      .quad {f64_hex(2.0)}, {f64_hex(2.0)}, {f64_hex(2.0)}, {f64_hex(2.0)}")
    lines.append(f"v_ten:      .quad {f64_hex(10.0)}, {f64_hex(10.0)}, {f64_hex(10.0)}, {f64_hex(10.0)}")
    lines.append("v_neg_inf:  .quad 0xfff0000000000000, 0xfff0000000000000, 0xfff0000000000000, 0xfff0000000000000")
    lines.append("v_idx_0123: .quad 0, 1, 2, 3")
    lines.append("v_idx_4444: .quad 4, 4, 4, 4")

    # char_detect_tbl[256]
    det = [0] * 256
    for c in range(256):
        ch = chr(c)
        if ch.upper() in "ATGCUN":
            det[c] = 2
        elif (ord('A') <= c <= ord('Z')) or (ord('a') <= c <= ord('z')):
            det[c] = 1
    emit_bytes(lines, "char_detect_tbl", det)

    # char_norm_prot[256] & char_norm_dna[256]
    np = [0] * 256
    nd = [0] * 256
    for c in range(256):
        if ord('A') <= c <= ord('Z'):
            np[c] = c
            nd[c] = c + 32
        elif ord('a') <= c <= ord('z'):
            np[c] = c - 32
            nd[c] = c
        elif c in (ord('-'), ord('.')):
            np[c] = nd[c] = c
        elif c == ord('*'):
            np[c] = nd[c] = ord('-')
    emit_bytes(lines, "char_norm_prot", np)
    emit_bytes(lines, "char_norm_dna", nd)

    # prot_amino_map & dna_amino_map
    pmap = [0xFF] * 256
    for i, ch in enumerate(b"ARNDCQEGHILKMFPSTWYVBZX.-J"):
        pmap[ch] = i
    emit_bytes(lines, "prot_amino_map", pmap)

    dmap = [0xFF] * 256
    for i, ch in enumerate(b"agctuAGCTUnNbdhkmnrsvwyx-O"):
        dmap[ch] = i
    emit_bytes(lines, "dna_amino_map", dmap)

    # prot_amino_grp[256] & dna_amino_grp[256]
    pgrp = [0xFF] * 256
    pgrp_src = [0, 3, 2, 2, 5, 2, 2, 0, 3, 1, 1, 3, 1, 4, 0, 0, 0, 4, 4, 1, 2, 2, 6, 6, 6, 1]
    for i, ch in enumerate(b"ARNDCQEGHILKMFPSTWYVBZX.-J"):
        if pgrp_src[i] < 6:
            pgrp[ch] = pgrp_src[i]
            if ord('A') <= ch <= ord('Z'):
                pgrp[ch + 32] = pgrp_src[i]
    emit_bytes(lines, "prot_amino_grp", pgrp)

    dgrp = [0xFF] * 256
    for ch, g in [(b'A', 0), (b'a', 0), (b'C', 1), (b'c', 1), (b'G', 2), (b'g', 2), (b'T', 3), (b't', 3), (b'U', 3), (b'u', 3)]:
        dgrp[ch[0]] = g
    emit_bytes(lines, "dna_amino_grp", dgrp)

    # BLOSUM62 matrices
    bl62 = build_blosum62()
    emit_i32_mtx(lines, "blosum62_i32", bl62)
    emit_f64_mtx(lines, "blosum62_f64", bl62)

    # Pre-split i16 vpshufb tables for blosum62_i32[0..19][0..19] (64 bytes per row a: lo_a[16], hi_a[16], lo_b[16], hi_b[16])
    vshuf = []
    for a in range(20):
        lo_a = [bl62[a][b] & 0xFF for b in range(16)]
        hi_a = [(bl62[a][b] >> 8) & 0xFF for b in range(16)]
        lo_b = [(bl62[a][16 + b] & 0xFF) if b < 4 else 0 for b in range(16)]
        hi_b = [((bl62[a][16 + b] >> 8) & 0xFF) if b < 4 else 0 for b in range(16)]
        vshuf.extend(lo_a + hi_a + lo_b + hi_b)
    emit_bytes(lines, "blosum62_vshuf_tbl", vshuf)

    # DNA matrices
    dmat, dfft = build_dna_matrix()
    emit_i32_mtx(lines, "dna_mat_i32", dmat)
    emit_f64_mtx(lines, "dna_mat_f64", dmat)
    emit_f64_mtx(lines, "dna_fft_f64", dfft)

    # Polarity and volume (32 f64s each, [20..31] = 0.0)
    pol = znorm(POLARITY) + [0.0] * 12
    vol = znorm(VOLUME) + [0.0] * 12
    lines.append(".balign 64\n.global polarity_f64\npolarity_f64:")
    for i in range(0, 32, 4):
        lines.append("    .quad " + ", ".join(f64_hex(x) for x in pol[i:i+4]))
    lines.append(".balign 64\n.global volume_f64\nvolume_f64:")
    for i in range(0, 32, 4):
        lines.append("    .quad " + ", ".join(f64_hex(x) for x in vol[i:i+4]))

    # sin(PI / 2^k) for k = 0..24
    lines.append(".balign 64\n.global sin_pi_pow2\nsin_pi_pow2:")
    sins = [0.0] + [libm.sin(M_PI / float(1 << k)) for k in range(1, 25)]
    for i in range(0, len(sins), 4):
        lines.append("    .quad " + ", ".join(f64_hex(x) for x in sins[i:i+4]))

    lines.append('.section .note.GNU-stack,"",@progbits')
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {out_path} ({len(lines)} lines)")

if __name__ == "__main__":
    main()
