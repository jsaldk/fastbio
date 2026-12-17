#!/usr/bin/env python3
"""Export SLAE encoder weights from a PyTorch .ckpt to a 64-byte-aligned .slae binary.

Pre-folds ScalarMLPFunction scale constants and pre-permutes channel/irrep
weights so the Rust/C/CUDA engines run with zero transposes and 100% coalesced
channel u=0..63 accesses. Verifies numerical equivalence against FastSLAEEncoder
on a synthetic graph before writing the output file.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np
import torch

MAGIC = b"SLAE1\x00\x00\x00"
VERSION = 1
ALIGN = 64

W_INDEX = (0, 1, 1, 1, 2, 2, 2, 2, 2)


def _fold_mlp(mlp) -> list[np.ndarray]:
    fwd = mlp._forward
    pattern = r"(?:torch\.mul\(_weight_(\d+), ([0-9.e+-]+)\))|(?:_weight_(\d+) \* ([0-9.e+-]+))"
    consts = {int(a or c): float(b or d) for a, b, c, d in re.findall(pattern, fwd.code)}
    n_params = len([n for n, _ in fwd.named_parameters()])
    if len(consts) != n_params or n_params == 0:
        raise ValueError(f"could not read MLP scales from generated code:\n{fwd.code}")
    return [
        (getattr(fwd, f"_weight_{i}").detach().float().cpu().numpy() * consts[i]).astype(np.float32)
        for i in range(n_params)
    ]


def _extract_linear0_groups(linear0) -> list[tuple[int, int, int, np.ndarray]]:
    code = linear0.code
    slices = [tuple(int(v) for v in m) for m in re.findall(r"torch\.slice\(_\d+, 2, (\d+), (\d+)\)", code)]
    wslices = [tuple(int(v) for v in m) for m in re.findall(r"torch\.slice\(w, 0, (\d+), (\d+)\)", code)]
    scales = [float(v) for v in re.findall(r"torch\.mul\(tensordot(?:_\d+)?, ([0-9.e+-]+)\)", code)]
    shapes = [
        tuple(int(v) for v in m)
        for m in re.findall(r"torch\.reshape\(getitem(?:_\d+)?, \[-1, 64, (\d+), (\d+)\]\)", code)
    ]
    assert len(slices) == len(wslices) == len(scales) == len(shapes) == 3, code
    w_lin = linear0.w.detach().float().cpu().numpy()
    groups = []
    for (c0, c1), (w0, w1), scale, (n, dim) in zip(slices, wslices, scales, shapes):
        assert c1 - c0 == n * dim and w1 - w0 == 64 * 64 * n
        # Original: w_slice[v=64, u=64, p=n] * scale
        # Permuted input order is (p=n, u=64) -> store row-major [N_out=64, K_in=n*64]
        w_vup = (w_lin[w0:w1].reshape(64, 64, n) * scale).astype(np.float32)
        w_vpu = np.transpose(w_vup, (0, 2, 1)).reshape(64, n * 64).copy()  # [64, n*64]
        groups.append((c0, n, dim, w_vpu))
    assert [g[2] for g in groups] == [1, 3, 5]
    return groups


def _permute_env_cols(w_kn: np.ndarray, n_parts: int) -> np.ndarray:
    """Permute columns [part, u=64, l=3] -> [part, l=3, u=64], return row-major [N, K]."""
    k, n = w_kn.shape
    assert n == n_parts * 64 * 3
    w = w_kn.reshape(k, n_parts, 64, 3)
    w = np.transpose(w, (0, 1, 3, 2)).reshape(k, n)
    return np.ascontiguousarray(w.T, dtype=np.float32)  # [N, K]


def _permute_latent_rows(w_kn: np.ndarray) -> np.ndarray:
    """Permute rows 1024..1216 from [u=64, k=3] -> [k=3, u=64], return row-major [N, K]."""
    k, n = w_kn.shape
    assert k == 1216 and n == 1024
    w = w_kn.copy()
    tail = w[1024:, :].reshape(64, 3, n)
    w[1024:, :] = np.transpose(tail, (1, 0, 2)).reshape(192, n)
    return np.ascontiguousarray(w.T, dtype=np.float32)  # [N, K]


def _to_nk(w_kn: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(w_kn.T, dtype=np.float32)


def _sha256_file(path: Path) -> bytes:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.digest()


def _self_check(encoder, tensors: dict[str, np.ndarray], meta: dict) -> float:
    """Run our exact pre-permuted math in NumPy and compare to the PyTorch encoder(fp32)."""
    extra = os.environ.get("SLAE_FAST_ENCODER_DIR")
    if extra and extra not in sys.path:
        sys.path.insert(0, extra)
    try:
        from slae_fast_encoder import FastSLAEEncoder
    except ImportError:
        print("Skipping optional PyTorch self-check (set SLAE_FAST_ENCODER_DIR or pass --skip-check).")
        return 0.0
    from torch_geometric.nn.pool import radius_graph

    gen = torch.Generator().manual_seed(42)
    pos = torch.randn(40, 3, generator=gen) * 3.0
    atom_type = torch.randint(0, 37, (40,), generator=gen)
    graph_index = torch.cat([torch.zeros(22, dtype=torch.long), torch.ones(18, dtype=torch.long)])
    residue_index = torch.arange(40) // 4
    n_res = 10
    edges = radius_graph(pos, r=6.0, batch=graph_index, loop=False, max_num_neighbors=1000, flow="source_to_target")

    fast = FastSLAEEncoder(encoder, mlp_dtype=torch.float32, tp_backend="torch")
    with torch.no_grad():
        ref = fast(pos, atom_type, edges, graph_index, residue_index, n_res).numpy()

    # Now execute our exact pre-permuted NumPy reference
    pos_np = pos.numpy()
    at_np = atom_type.numpy()
    g_np = graph_index.numpy()
    res_np = residue_index.numpy()
    c_idx = edges[0].numpy()
    n_idx = edges[1].numpy()
    N = len(pos_np)
    E = len(c_idx)

    node_counts = np.bincount(g_np, minlength=2)
    edge_counts = np.bincount(g_np[c_idx], minlength=2)
    node_norm = (1.0 / np.sqrt(edge_counts / node_counts)).astype(np.float32)[g_np]

    vec = pos_np[c_idx] - pos_np[n_idx]
    d_raw = np.linalg.norm(vec, axis=-1)
    d = np.maximum(d_raw, 1e-6).astype(np.float32)

    u_vec = np.where(d_raw[:, None] > 0, vec / np.maximum(d_raw[:, None], 1e-30), 0.0)
    x, y, z = u_vec[:, 0], u_vec[:, 1], u_vec[:, 2]
    sh = np.stack([
        np.ones_like(x),
        math.sqrt(3.0) * x,
        math.sqrt(3.0) * y,
        math.sqrt(3.0) * z,
        math.sqrt(15.0) * x * z,
        math.sqrt(15.0) * x * y,
        (math.sqrt(5.0) * 0.5) * (3.0 * y * y - 1.0),
        math.sqrt(15.0) * y * z,
        (math.sqrt(15.0) * 0.5) * (z * z - x * x),
    ], axis=-1).astype(np.float32)

    def poly_cut(dist, r_max, p):
        u = dist / r_max
        val = 1.0 - ((p + 1.0) * (p + 2.0) / 2.0) * (u ** p) + (p * (p + 2.0)) * (u ** (p + 1.0)) - (p * (p + 1.0) / 2.0) * (u ** (p + 2.0))
        return np.where(u < 1.0, val, 0.0).astype(np.float32)

    r_max = meta["r_max"]
    p = meta["poly_p"]
    cut_rb = poly_cut(d, r_max, p)
    bw = meta["bessel_weights"]
    raw_rb = meta["bessel_prefactor"] * np.sin(d[:, None] * bw[None, :] / r_max) / d[:, None]
    edge_emb = ((raw_rb - meta["rb_mean"][None, :]) * meta["rb_inv_std"][None, :]) * cut_rb[:, None]

    cut0 = poly_cut(d, meta["per_layer_cutoffs"][0], p)
    cut1 = poly_cut(d, meta["per_layer_cutoffs"][1], p)
    cut2 = poly_cut(d, meta["per_layer_cutoffs"][2], p)

    def silu(a):
        pos = np.maximum(a, 0.0)
        neg = np.minimum(a, 0.0)
        ep = np.exp(-pos)
        en = np.exp(neg)
        return np.where(a >= 0.0, a / (1.0 + ep), a * en / (1.0 + en))

    # Fused lat0_0
    h0 = silu(tensors["w_lat0_center"][at_np[c_idx]] + tensors["w_lat0_neighbor"][at_np[n_idx]] + edge_emb @ tensors["w_lat0_rad"])
    h1 = silu(h0 @ tensors["w_lat0_1"].T)
    h2 = silu(h1 @ tensors["w_lat0_2"].T)
    lat = (h2 @ tensors["w_lat0_3"].T) * cut0[:, None]

    w0_all = lat @ tensors["w_env0"].T  # [E, 384] -> [E, 2, 3, 64]
    w0_edge = w0_all[:, :192].reshape(E, 3, 64)
    w0_env = w0_all[:, 192:].reshape(E, 3, 64)

    env0 = np.zeros((N, 9, 64), dtype=np.float32)
    for e in range(E):
        cc = c_idx[e]
        for i in range(9):
            env0[cc, i, :] += sh[e, i] * w0_env[e, W_INDEX[i], :]
    env0 *= node_norm[:, None, None]

    # TP0
    w3j0 = meta["w3j0"]
    x1 = np.empty((E, 9, 64), dtype=np.float32)
    for i in range(9):
        x1[:, i, :] = sh[:, i:i+1] * w0_edge[:, W_INDEX[i], :]
    x2 = env0[c_idx]
    tp0 = np.einsum("eiu,eju,kij->eku", x1, x2, w3j0)  # [E, 35, 64]

    scalars0 = tp0[:, :3, :].reshape(E, 192)  # [k=3, u=64]
    # g0: k=0..3 -> [E, 3, 64] -> [E, 192]
    f0 = (tp0[:, 0:3, :].reshape(E, 192) @ tensors["w_lin0_g0"].T).reshape(E, 1, 64)
    # g1: k=3..15 = [p=4, m=3, u=64] -> transpose to [E, m=3, p=4, u=64] -> [E*3, 256]
    tp0_g1 = np.transpose(tp0[:, 3:15, :].reshape(E, 4, 3, 64), (0, 2, 1, 3)).reshape(E * 3, 256)
    f1 = (tp0_g1 @ tensors["w_lin0_g1"].T).reshape(E, 3, 64)
    # g2: k=15..35 = [p=4, m=5, u=64] -> transpose to [E, m=5, p=4, u=64] -> [E*5, 256]
    tp0_g2 = np.transpose(tp0[:, 15:35, :].reshape(E, 4, 5, 64), (0, 2, 1, 3)).reshape(E * 5, 256)
    f2 = (tp0_g2 @ tensors["w_lin0_g2"].T).reshape(E, 5, 64)
    f = np.concatenate([f0, f1, f2], axis=1)  # [E, 9, 64]

    buf1 = np.concatenate([lat, scalars0], axis=-1)
    t = silu(buf1 @ tensors["w_lat1_0"].T)
    t = silu(t @ tensors["w_lat1_1"].T)
    t = silu(t @ tensors["w_lat1_2"].T)
    t = t @ tensors["w_lat1_3"].T
    lat = meta["res_old"][0] * lat + (meta["res_new"][0] * cut1)[:, None] * t

    w1_env = (lat @ tensors["w_env1"].T).reshape(E, 3, 64)
    env1 = np.zeros((N, 9, 64), dtype=np.float32)
    for e in range(E):
        cc = c_idx[e]
        for i in range(9):
            env1[cc, i, :] += sh[e, i] * w1_env[e, W_INDEX[i], :]
    env1 *= node_norm[:, None, None]

    # TP1 diagonal
    prod = f * env1[c_idx]
    w3j1_d = meta["w3j1_diag"]
    s0 = prod[:, 0, :] * w3j1_d[0]
    s1 = prod[:, 1:4, :].sum(axis=1) * w3j1_d[1]
    s2 = prod[:, 4:9, :].sum(axis=1) * w3j1_d[2]
    scalars1 = np.concatenate([s0, s1, s2], axis=-1)  # [E, 3*64]

    buf2 = np.concatenate([lat, scalars1], axis=-1)
    t = silu(buf2 @ tensors["w_final_0"].T)
    t = silu(t @ tensors["w_final_1"].T)
    t = silu(t @ tensors["w_final_2"].T)
    t = t @ tensors["w_final_3"].T
    lat = meta["res_old"][1] * lat + (meta["res_new"][1] * cut2)[:, None] * t

    edge_eng = silu(lat @ tensors["w_edge_0"].T) @ tensors["w_edge_1"].T
    atom = np.zeros((N, 128), dtype=np.float32)
    np.add.at(atom, c_idx, edge_eng)
    atom *= node_norm[:, None]

    res = np.zeros((n_res, 128), dtype=np.float32)
    np.add.at(res, res_np, atom)
    cnt = np.maximum(np.bincount(res_np, minlength=n_res), 1)
    res /= cnt[:, None]

    max_err = float(np.abs(res - ref).max())
    rel_err = max_err / max(float(np.abs(ref).max()), 1e-12)
    cos = np.sum(res * ref, axis=-1) / (np.linalg.norm(res, axis=-1) * np.linalg.norm(ref, axis=-1) + 1e-12)
    min_cos = float(cos.min())
    print(f"Self-check vs FastSLAEEncoder(fp32): max_abs_err={max_err:.3e}, rel_err={rel_err:.3e}, min_cos={min_cos:.8f}")
    if rel_err > 1e-4 or min_cos < 0.999999:
        raise AssertionError(f"Self-check FAILED: max_abs_err={max_err}, rel_err={rel_err}, min_cos={min_cos}")
    return max_err


def export_checkpoint(ckpt_path: Path, out_path: Path, slae_src: Path, skip_check: bool = False) -> None:
    if str(slae_src) not in sys.path:
        sys.path.insert(0, str(slae_src))
    from SLAE import load_autoencoder

    encoder, _decoder = load_autoencoder(str(ckpt_path), device="cpu")
    encoder.eval()
    del _decoder

    a = encoder.allegro
    assert a.num_layers == 2 and a.env_embed_mul == 64 and a.embed_initial_edge
    assert a.latent_resnet and a.cutoff_type == "polynomial"
    assert tuple(a._env_weighter._w_index.tolist()) == W_INDEX

    r_max = float(encoder.radial_basis.basis.r_max)
    poly_p = float(a.polynomial_cutoff_p)
    bessel_prefactor = float(encoder.radial_basis.basis.basis.prefactor)
    bessel_weights = encoder.radial_basis.basis.basis.bessel_weights.detach().float().cpu().numpy()
    rb_mean = encoder.radial_basis.basis._mean.detach().float().cpu().numpy()
    rb_inv_std = encoder.radial_basis.basis._inv_std.detach().float().cpu().numpy()
    per_layer_cutoffs = a.per_layer_cutoffs.detach().float().cpu().numpy()

    coeff = a._latent_resnet_update_params.detach().float().sigmoid()
    res_old = torch.rsqrt(coeff.square() + 1.0).cpu().numpy().astype(np.float32)
    res_new = (coeff * torch.rsqrt(coeff.square() + 1.0)).cpu().numpy().astype(np.float32)

    w3j0 = a.tps[0]._big_w3j.detach().float().cpu().numpy()  # (35, 9, 9)
    w3j1 = a.tps[1]._big_w3j.detach().float().cpu().numpy()  # (3, 9)
    w3j1_diag = np.array([w3j1[0, 0], w3j1[1, 1], w3j1[2, 4]], dtype=np.float32)

    two_body = _fold_mlp(a.latents[0])
    lat1 = _fold_mlp(a.latents[1])
    final_lat = _fold_mlp(a.final_latent)
    env0 = _fold_mlp(a.env_embed_mlps[0])
    env1 = _fold_mlp(a.env_embed_mlps[1])
    edge_mlp = _fold_mlp(encoder.edge_eng._module)
    lin0_groups = _extract_linear0_groups(a.linears[0])

    assert two_body[0].shape == (82, 128)
    tensors = {
        "w_lat0_center": np.ascontiguousarray(two_body[0][:37, :], dtype=np.float32),     # [37, 128]
        "w_lat0_neighbor": np.ascontiguousarray(two_body[0][37:74, :], dtype=np.float32), # [37, 128]
        "w_lat0_rad": np.ascontiguousarray(two_body[0][74:82, :], dtype=np.float32),      # [8, 128]
        "w_lat0_1": _to_nk(two_body[1]),   # [256, 128]
        "w_lat0_2": _to_nk(two_body[2]),   # [512, 256]
        "w_lat0_3": _to_nk(two_body[3]),   # [1024, 512]
        "w_env0": _permute_env_cols(env0[0], 2),  # [384, 1024]
        "w_lin0_g0": lin0_groups[0][3],    # [64, 192]
        "w_lin0_g1": lin0_groups[1][3],    # [64, 256]
        "w_lin0_g2": lin0_groups[2][3],    # [64, 256]
        "w_lat1_0": _permute_latent_rows(lat1[0]),  # [1024, 1216]
        "w_lat1_1": _to_nk(lat1[1]),       # [1024, 1024]
        "w_lat1_2": _to_nk(lat1[2]),       # [1024, 1024]
        "w_lat1_3": _to_nk(lat1[3]),       # [1024, 1024]
        "w_env1": _permute_env_cols(env1[0], 1),  # [192, 1024]
        "w_final_0": _permute_latent_rows(final_lat[0]),  # [1024, 1216]
        "w_final_1": _to_nk(final_lat[1]), # [1024, 1024]
        "w_final_2": _to_nk(final_lat[2]), # [1024, 1024]
        "w_final_3": _to_nk(final_lat[3]), # [1024, 1024]
        "w_edge_0": _to_nk(edge_mlp[0]),   # [1024, 1024]
        "w_edge_1": _to_nk(edge_mlp[1]),   # [128, 1024]
    }

    meta = {
        "r_max": r_max,
        "poly_p": poly_p,
        "bessel_prefactor": bessel_prefactor,
        "bessel_weights": bessel_weights,
        "rb_mean": rb_mean,
        "rb_inv_std": rb_inv_std,
        "per_layer_cutoffs": per_layer_cutoffs,
        "res_old": res_old,
        "res_new": res_new,
        "w3j0": w3j0,
        "w3j1_diag": w3j1_diag,
    }

    if not skip_check:
        _self_check(encoder, tensors, meta)

    # Extract sparse w3j0 entries
    w3j0_entries = []
    for k in range(35):
        for i in range(9):
            for j in range(9):
                val = float(w3j0[k, i, j])
                if val != 0.0:
                    w3j0_entries.append((k, i, j, val))
    assert len(w3j0_entries) == 83

    ckpt_sha = _sha256_file(ckpt_path)

    # Ordered tensor list (fixed ABI order read by Rust weights.rs)
    tensor_order = [
        "w_lat0_center", "w_lat0_neighbor", "w_lat0_rad",
        "w_lat0_1", "w_lat0_2", "w_lat0_3",
        "w_env0",
        "w_lin0_g0", "w_lin0_g1", "w_lin0_g2",
        "w_lat1_0", "w_lat1_1", "w_lat1_2", "w_lat1_3",
        "w_env1",
        "w_final_0", "w_final_1", "w_final_2", "w_final_3",
        "w_edge_0", "w_edge_1",
    ]

    # Build header
    buf = bytearray()
    buf += MAGIC
    buf += struct.pack("<II", VERSION, 0)  # version, flags
    buf += ckpt_sha  # 32 bytes
    buf += struct.pack("<fff", r_max, poly_p, bessel_prefactor)
    buf += struct.pack("<3f", *per_layer_cutoffs.tolist())
    buf += struct.pack("<2f", *res_old.tolist())
    buf += struct.pack("<2f", *res_new.tolist())
    buf += struct.pack("<8f", *bessel_weights.tolist())
    buf += struct.pack("<8f", *rb_mean.tolist())
    buf += struct.pack("<8f", *rb_inv_std.tolist())
    buf += struct.pack("<3f", *w3j1_diag.tolist())
    buf += struct.pack("<I", len(w3j0_entries))
    for k, i, j, val in w3j0_entries:
        buf += struct.pack("<BBBf", k, i, j, val)
    # Pad header to 64-byte alignment
    pad = (ALIGN - (len(buf) % ALIGN)) % ALIGN
    buf += b"\x00" * pad

    # Tensor table: n_tensors (u32), then per tensor (offset u64, rows u32, cols u32)
    n_tensors = len(tensor_order)
    table_start = len(buf)
    table_size = 4 + n_tensors * 16
    data_start = ((table_start + table_size + ALIGN - 1) // ALIGN) * ALIGN

    table_buf = bytearray()
    table_buf += struct.pack("<I", n_tensors)
    cur_off = data_start
    data_chunks = []
    for name in tensor_order:
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        rows, cols = arr.shape
        raw = arr.tobytes()
        table_buf += struct.pack("<QII", cur_off, rows, cols)
        data_chunks.append((cur_off, raw))
        cur_off = ((cur_off + len(raw) + ALIGN - 1) // ALIGN) * ALIGN

    buf += table_buf
    buf += b"\x00" * (data_start - len(buf))
    for off, raw in data_chunks:
        assert len(buf) == off
        buf += raw
        pad = (ALIGN - (len(buf) % ALIGN)) % ALIGN
        if pad:
            buf += b"\x00" * pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + f".{os.getpid()}.tmp")
    tmp.write_bytes(buf)
    os.replace(tmp, out_path)
    print(f"Wrote {out_path} ({len(buf) / 1e6:.2f} MB, {n_tensors} tensors, ckpt_sha256={ckpt_sha.hex()[:16]})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True, help="Path to SLAE .ckpt file")
    ap.add_argument("--out", type=Path, required=True, help="Output .slae binary file")
    ap.add_argument("--slae-src", type=Path, required=True, help="Path to upstream SLAE/src directory")
    ap.add_argument("--skip-check", action="store_true")
    args = ap.parse_args()
    export_checkpoint(args.ckpt, args.out, args.slae_src, skip_check=args.skip_check)


if __name__ == "__main__":
    main()
