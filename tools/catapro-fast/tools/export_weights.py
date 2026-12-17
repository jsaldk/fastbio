#!/usr/bin/env python3
"""Export ProtT5-XL, MolT5-base, and CataPro 10-fold heads into compact 64-byte-aligned binary files.

Outputs (written to --out-dir, default ~/.cache/fastbio/catapro-fast):
  - prot_t5_xl_u50.t5enc   (T5EN v1, FP16 matrices + FP32 norms/biases, fused QKV)
  - molt5_base.t5enc       (T5EN v1, FP32 weights + embedded SentencePiece Unigram vocab, fused QKV & wi_0/wi_1)
  - catapro_heads.cphd     (CPHD v1, FP32 algebraically fused 10-fold kcat/Km/act heads)
"""
import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch


def align64(f):
    pos = f.tell()
    rem = pos & 63
    if rem:
        f.write(b"\x00" * (64 - rem))


def write_array(f, arr: np.ndarray):
    align64(f)
    arr_c = np.ascontiguousarray(arr)
    f.write(arr_c.tobytes())


def extract_spiece_vocab(model_dir: Path):
    """Extract exact SentencePiece Unigram vocab [(piece_str, score_f32, piece_type)] from spiece.model."""
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.load(str(model_dir / "spiece.model"))
    n = sp.get_piece_size()
    pieces = []
    for i in range(n):
        piece = sp.id_to_piece(i)
        score = float(sp.get_score(i))
        flags = 0
        if sp.is_control(i):
            flags = 1
        elif sp.is_unknown(i):
            flags = 2
        elif sp.is_unused(i):
            flags = 3
        pieces.append((piece, score, flags))
    return pieces


def export_t5_encoder(
    model_dir: Path,
    out_path: Path,
    weight_dtype: str = "fp16",
    include_vocab: bool = False,
):
    t0 = time.perf_counter()
    with open(model_dir / "config.json") as f:
        cfg = json.load(f)

    vocab_size = int(cfg["vocab_size"])
    d_model = int(cfg["d_model"])
    d_kv = int(cfg["d_kv"])
    num_heads = int(cfg["num_heads"])
    d_ff = int(cfg["d_ff"])
    num_layers = int(cfg["num_layers"])
    num_buckets = int(cfg.get("relative_attention_num_buckets", 32))
    max_distance = int(cfg.get("relative_attention_max_distance", 128))
    rms_eps = float(cfg.get("layer_norm_epsilon", 1e-6))
    ffn_proj = cfg.get("feed_forward_proj", "relu")
    ffn_type = 1 if "gated" in ffn_proj else 0
    dtype_code = 1 if weight_dtype == "fp16" else 0
    np_dt = np.float16 if weight_dtype == "fp16" else np.float32

    print(
        f"[export_t5] {model_dir.name} -> {out_path} "
        f"(layers={num_layers}, d_model={d_model}, H={num_heads}, D={d_kv}, d_ff={d_ff}, "
        f"ffn_type={ffn_type}, dtype={weight_dtype})"
    )

    sd = torch.load(model_dir / "pytorch_model.bin", map_location="cpu")

    def get_tensor(key: str, dtype=np_dt) -> np.ndarray:
        t = sd[key].detach().cpu()
        if dtype == np.float16:
            return t.to(torch.float16).numpy()
        return t.to(torch.float32).numpy()

    embed_key = "encoder.embed_tokens.weight" if "encoder.embed_tokens.weight" in sd else "shared.weight"
    embed = get_tensor(embed_key, np_dt)
    assert embed.shape == (vocab_size, d_model), f"embed shape mismatch: {embed.shape}"

    # Transpose rel_attn_bias from [num_buckets, num_heads] -> [num_heads, num_buckets] FP32
    rel_bias = get_tensor("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", np.float32)
    assert rel_bias.shape == (num_buckets, num_heads), f"rel_bias shape: {rel_bias.shape}"
    rel_bias_hb = np.ascontiguousarray(rel_bias.T)

    vocab_pieces = extract_spiece_vocab(model_dir) if include_vocab else []

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        # Placeholder 64-byte header
        f.write(b"\x00" * 64)

        write_array(f, embed)
        write_array(f, rel_bias_hb)

        for l in range(num_layers):
            pfx = f"encoder.block.{l}"
            attn_ln = get_tensor(f"{pfx}.layer.0.layer_norm.weight", np.float32)
            q = get_tensor(f"{pfx}.layer.0.SelfAttention.q.weight", np_dt)
            k = get_tensor(f"{pfx}.layer.0.SelfAttention.k.weight", np_dt)
            v = get_tensor(f"{pfx}.layer.0.SelfAttention.v.weight", np_dt)
            o = get_tensor(f"{pfx}.layer.0.SelfAttention.o.weight", np_dt)
            qkv = np.concatenate([q, k, v], axis=0)  # [3*H*D, d_model]

            ffn_ln = get_tensor(f"{pfx}.layer.1.layer_norm.weight", np.float32)
            write_array(f, attn_ln)
            write_array(f, qkv)
            write_array(f, o)
            write_array(f, ffn_ln)

            if ffn_type == 0:
                wi = get_tensor(f"{pfx}.layer.1.DenseReluDense.wi.weight", np_dt)
                wo = get_tensor(f"{pfx}.layer.1.DenseReluDense.wo.weight", np_dt)
                write_array(f, wi)
                write_array(f, wo)
            else:
                wi0 = get_tensor(f"{pfx}.layer.1.DenseReluDense.wi_0.weight", np_dt)
                wi1 = get_tensor(f"{pfx}.layer.1.DenseReluDense.wi_1.weight", np_dt)
                wi01 = np.concatenate([wi0, wi1], axis=0)  # [2*d_ff, d_model]
                wo = get_tensor(f"{pfx}.layer.1.DenseReluDense.wo.weight", np_dt)
                write_array(f, wi01)
                write_array(f, wo)

        final_ln = get_tensor("encoder.final_layer_norm.weight", np.float32)
        write_array(f, final_ln)

        vocab_offset = 0
        if vocab_pieces:
            align64(f)
            vocab_offset = f.tell()
            for piece, score, flags in vocab_pieces:
                b = piece.encode("utf-8")
                f.write(struct.pack("<fHH", score, len(b), flags))
                f.write(b)

        # Write 64-byte header
        f.seek(0)
        header = struct.pack(
            "<4s11IfIQ",
            b"T5EN",
            1,  # version
            vocab_size,
            d_model,
            d_kv,
            num_heads,
            d_ff,
            num_layers,
            num_buckets,
            max_distance,
            ffn_type,
            dtype_code,
            rms_eps,
            len(vocab_pieces),
            vocab_offset,
        )
        assert len(header) == 64, f"header len={len(header)}"
        f.write(header)

    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"  wrote {out_path} ({sz_mb:.2f} MB) in {time.perf_counter() - t0:.2f}s")


def fuse_branch_fp64(sd: dict, pfx: str = "", bn_eps: float = 1e-5):
    """Algebraically fuse prot_norm + molt5_norm + decoder.0 (Linear) + decoder.1 (BN) in FP64 -> FP32."""
    p_w = sd[f"{pfx}prot_norm.weight"].double().numpy()
    p_b = sd[f"{pfx}prot_norm.bias"].double().numpy()
    p_m = sd[f"{pfx}prot_norm.running_mean"].double().numpy()
    p_v = sd[f"{pfx}prot_norm.running_var"].double().numpy()
    a_p = p_w / np.sqrt(p_v + bn_eps)
    b_p = p_b - p_m * a_p

    m_w = sd[f"{pfx}molt5_norm.weight"].double().numpy()
    m_b = sd[f"{pfx}molt5_norm.bias"].double().numpy()
    m_m = sd[f"{pfx}molt5_norm.running_mean"].double().numpy()
    m_v = sd[f"{pfx}molt5_norm.running_var"].double().numpy()
    a_m = m_w / np.sqrt(m_v + bn_eps)
    b_m = m_b - m_m * a_m

    a_in = np.concatenate([a_p, a_m, np.ones(167, dtype=np.float64)], axis=0)  # [1959]
    b_in = np.concatenate([b_p, b_m, np.zeros(167, dtype=np.float64)], axis=0)  # [1959]

    w0 = sd[f"{pfx}decoder.0.weight"].double().numpy()  # [256, 1959]
    b0 = sd[f"{pfx}decoder.0.bias"].double().numpy()    # [256]

    d_w = sd[f"{pfx}decoder.1.weight"].double().numpy()
    d_b = sd[f"{pfx}decoder.1.bias"].double().numpy()
    d_m = sd[f"{pfx}decoder.1.running_mean"].double().numpy()
    d_v = sd[f"{pfx}decoder.1.running_var"].double().numpy()
    s_d = d_w / np.sqrt(d_v + bn_eps)

    # Combined: z = s_d * (w0 @ (a_in * x + b_in) + b0 - d_m) + d_b
    w_fused = (s_d[:, None] * w0) * a_in[None, :]  # [256, 1959]
    b_fused = s_d * (b0 + w0 @ b_in - d_m) + d_b   # [256]

    w_prot = w_fused[:, :1024].astype(np.float32)
    w_sbt = w_fused[:, 1024:].astype(np.float32)
    b_dec = b_fused.astype(np.float32)

    if f"{pfx}out.0.weight" in sd:
        w_out = sd[f"{pfx}out.0.weight"].float().numpy().reshape(256)
        b_out = float(sd[f"{pfx}out.0.bias"].float().numpy().reshape(()))
    else:
        w_out = sd[f"{pfx}out.weight"].float().numpy().reshape(256)
        b_out = float(sd[f"{pfx}out.bias"].float().numpy().reshape(()))

    return w_prot, w_sbt, b_dec, w_out, b_out


def export_catapro_heads(models_dir: Path, out_path: Path, verify: bool = True):
    t0 = time.perf_counter()
    w_prot_list = []
    w_sbt_list = []
    b_dec_list = []
    w_out_list = []
    b_out_list = []
    w_attn_list = []
    b_attn_list = []

    kcat_sds = [torch.load(models_dir / "kcat_models" / f"{i}_bestmodel.pth", map_location="cpu") for i in range(10)]
    km_sds = [torch.load(models_dir / "Km_models" / f"{i}_bestmodel.pth", map_location="cpu") for i in range(10)]
    act_sds = [torch.load(models_dir / "act_models" / f"{i}_bestmodel.pth", map_location="cpu") for i in range(10)]

    # Branches 0..10: kcat_models
    for sd in kcat_sds:
        wp, ws, bd, wo, bo = fuse_branch_fp64(sd, "")
        w_prot_list.append(wp); w_sbt_list.append(ws); b_dec_list.append(bd); w_out_list.append(wo); b_out_list.append(bo)
    # Branches 10..20: Km_models
    for sd in km_sds:
        wp, ws, bd, wo, bo = fuse_branch_fp64(sd, "")
        w_prot_list.append(wp); w_sbt_list.append(ws); b_dec_list.append(bd); w_out_list.append(wo); b_out_list.append(bo)
    # Branches 20..30: act_models.kcat_model
    for sd in act_sds:
        wp, ws, bd, wo, bo = fuse_branch_fp64(sd, "kcat_model.")
        w_prot_list.append(wp); w_sbt_list.append(ws); b_dec_list.append(bd); w_out_list.append(wo); b_out_list.append(bo)
    # Branches 30..40: act_models.Km_model
    for sd in act_sds:
        wp, ws, bd, wo, bo = fuse_branch_fp64(sd, "Km_model.")
        w_prot_list.append(wp); w_sbt_list.append(ws); b_dec_list.append(bd); w_out_list.append(wo); b_out_list.append(bo)
    # Branches 40..50: act_models main
    for sd in act_sds:
        wp, ws, bd, wo, bo = fuse_branch_fp64(sd, "")
        w_prot_list.append(wp); w_sbt_list.append(ws); b_dec_list.append(bd); w_out_list.append(wo); b_out_list.append(bo)
        w_attn_list.append(sd["attn.0.weight"].float().numpy())
        b_attn_list.append(sd["attn.0.bias"].float().numpy())

    w_prot_all = np.concatenate(w_prot_list, axis=0)   # [50*256, 1024]
    w_sbt_all = np.concatenate(w_sbt_list, axis=0)     # [50*256, 935]
    b_dec_all = np.concatenate(b_dec_list, axis=0)     # [50*256]
    w_out_all = np.stack(w_out_list, axis=0)           # [50, 256]
    b_out_all = np.array(b_out_list, dtype=np.float32) # [50]
    w_attn_act = np.stack(w_attn_list, axis=0)         # [10, 256, 256]
    b_attn_act = np.stack(b_attn_list, axis=0)         # [10, 256]

    if verify:
        import torch.nn.functional as F

        def eval_sub_pt(sd, pfx, ezy_t, sbt_t):
            p = F.batch_norm(ezy_t, sd[f"{pfx}prot_norm.running_mean"], sd[f"{pfx}prot_norm.running_var"],
                             sd[f"{pfx}prot_norm.weight"], sd[f"{pfx}prot_norm.bias"], False, 0.1, 1e-5)
            m = F.batch_norm(sbt_t[:, :768], sd[f"{pfx}molt5_norm.running_mean"], sd[f"{pfx}molt5_norm.running_var"],
                             sd[f"{pfx}molt5_norm.weight"], sd[f"{pfx}molt5_norm.bias"], False, 0.1, 1e-5)
            c = torch.cat([p, m, sbt_t[:, 768:]], dim=1)
            h = F.linear(c, sd[f"{pfx}decoder.0.weight"], sd[f"{pfx}decoder.0.bias"])
            h = F.batch_norm(h, sd[f"{pfx}decoder.1.running_mean"], sd[f"{pfx}decoder.1.running_var"],
                             sd[f"{pfx}decoder.1.weight"], sd[f"{pfx}decoder.1.bias"], False, 0.1, 1e-5)
            h = F.relu(h)
            if f"{pfx}out.0.weight" in sd:
                out = F.linear(h, sd[f"{pfx}out.0.weight"], sd[f"{pfx}out.0.bias"])
            else:
                att = F.softmax(F.linear(h, sd[f"{pfx}attn.0.weight"], sd[f"{pfx}attn.0.bias"]), dim=1)
                out = F.linear(att * h, sd[f"{pfx}out.weight"], sd[f"{pfx}out.bias"])
            return out.numpy()[:, 0]

        rng = np.random.default_rng(42)
        ezy = rng.standard_normal((16, 1024)).astype(np.float32) * 0.1
        mol = rng.standard_normal((16, 768)).astype(np.float32) * 0.1
        mac = rng.integers(0, 2, size=(16, 167)).astype(np.float32)
        sbt = np.concatenate([mol, mac], axis=1)

        ezy_t = torch.from_numpy(ezy)
        sbt_t = torch.from_numpy(sbt)
        ref_k, ref_m, ref_a = [], [], []
        with torch.no_grad():
            for f in range(10):
                ref_k.append(eval_sub_pt(kcat_sds[f], "", ezy_t, sbt_t))
                ref_m.append(eval_sub_pt(km_sds[f], "", ezy_t, sbt_t))
                ak_pt = eval_sub_pt(act_sds[f], "kcat_model.", ezy_t, sbt_t)
                am_pt = eval_sub_pt(act_sds[f], "Km_model.", ezy_t, sbt_t)
                a2_pt = eval_sub_pt(act_sds[f], "", ezy_t, sbt_t)
                ref_a.append((ak_pt - am_pt) * 0.6 + a2_pt * 0.4)
        ref_k = np.mean(ref_k, axis=0)
        ref_m = np.mean(ref_m, axis=0)
        ref_a = np.mean(ref_a, axis=0)

        # Fused numpy eval
        p_proj = ezy @ w_prot_all.T  # [16, 12800]
        s_proj = sbt @ w_sbt_all.T   # [16, 12800]
        h_all = np.maximum(p_proj + s_proj + b_dec_all[None, :], 0.0).reshape(16, 50, 256)
        pk = np.mean(np.einsum("nfd,fd->nf", h_all[:, 0:10, :], w_out_all[0:10]) + b_out_all[None, 0:10], axis=1)
        pm = np.mean(np.einsum("nfd,fd->nf", h_all[:, 10:20, :], w_out_all[10:20]) + b_out_all[None, 10:20], axis=1)
        ak = np.einsum("nfd,fd->nf", h_all[:, 20:30, :], w_out_all[20:30]) + b_out_all[None, 20:30]
        am_ = np.einsum("nfd,fd->nf", h_all[:, 30:40, :], w_out_all[30:40]) + b_out_all[None, 30:40]
        h_act = h_all[:, 40:50, :]  # [16, 10, 256]
        logits = np.einsum("nfd,fed->nfe", h_act, w_attn_act) + b_attn_act[None, :, :]
        logits -= logits.max(axis=-1, keepdims=True)
        att = np.exp(logits)
        att /= att.sum(axis=-1, keepdims=True)
        a2 = np.einsum("nfd,fd->nf", att * h_act, w_out_all[40:50]) + b_out_all[None, 40:50]
        pa = np.mean((ak - am_) * 0.6 + a2 * 0.4, axis=1)

        dk = float(np.max(np.abs(pk - ref_k)))
        dm = float(np.max(np.abs(pm - ref_m)))
        da = float(np.max(np.abs(pa - ref_a)))
        print(f"[verify heads] max abs diff vs PyTorch: kcat={dk:.2e}, Km={dm:.2e}, act={da:.2e}")
        assert max(dk, dm, da) < 1e-5, f"Fused head error too large: {dk}, {dm}, {da}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        header = struct.pack(
            "<4s6If32s",
            b"CPHD",
            1,     # version
            10,    # n_folds
            1024,  # prot_dim
            768,   # molt5_dim
            167,   # maccs_dim
            256,   # hidden_dim
            0.4,   # alpha
            b"\x00" * 32,
        )
        assert len(header) == 64
        f.write(header)
        write_array(f, w_prot_all)
        write_array(f, w_sbt_all)
        write_array(f, b_dec_all)
        write_array(f, w_out_all)
        write_array(f, b_out_all)
        write_array(f, w_attn_act)
        write_array(f, b_attn_act)

    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"  wrote {out_path} ({sz_mb:.2f} MB) in {time.perf_counter() - t0:.2f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prott5-dir", type=Path, required=True, help="Path to local ProtT5-XL-U50 encoder directory")
    ap.add_argument("--molt5-dir", type=Path, required=True, help="Path to local MolT5-base directory")
    ap.add_argument("--catapro-models", type=Path, required=True, help="Path to upstream CataPro/models directory")
    ap.add_argument("--out-dir", type=Path, default=Path.home() / ".cache" / "fastbio" / "catapro-fast")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    export_catapro_heads(args.catapro_models, args.out_dir / "catapro_heads.cphd", verify=args.verify)
    export_t5_encoder(args.molt5_dir, args.out_dir / "molt5_base.t5enc", weight_dtype="fp32", include_vocab=True)
    export_t5_encoder(args.prott5_dir, args.out_dir / "prot_t5_xl_u50.t5enc", weight_dtype="fp16", include_vocab=False)


if __name__ == "__main__":
    main()
