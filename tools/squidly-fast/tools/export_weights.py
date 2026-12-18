#!/usr/bin/env python3
"""Export ESM2-3B (.pt) and Squidly 3B 5-model ensemble (.pt/.pth) to 64-byte aligned mmap packs."""

import argparse
import os
import pathlib
import struct
import time
import numpy as np
import torch


ALIGN = 64


def align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) & ~(a - 1)


def write_pack(out_path: pathlib.Path, header_bytes: bytes, tensors: list[tuple[str, bytes]]) -> None:
    assert len(header_bytes) == 64
    num_tensors = len(tensors)
    table_off = 64
    data_off = align_up(table_off + num_tensors * 64)

    offsets = []
    cur = data_off
    for name, raw in tensors:
        offsets.append((name, cur, len(raw)))
        cur = align_up(cur + len(raw))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(header_bytes)
        for name, off, length in offsets:
            nb = name.encode("ascii")
            assert len(nb) <= 48, f"Tensor name too long: {name}"
            f.write(nb.ljust(48, b"\x00"))
            f.write(struct.pack("<QQ", off, length))
        pad = data_off - f.tell()
        if pad > 0:
            f.write(b"\x00" * pad)
        for (_, off, _), (_, raw) in zip(offsets, tensors):
            assert f.tell() == off
            f.write(raw)
            next_off = align_up(f.tell())
            if next_off > f.tell():
                f.write(b"\x00" * (next_off - f.tell()))
    os.replace(tmp_path, out_path)


def export_esm2(ckpt_path: pathlib.Path, out_path: pathlib.Path) -> None:
    t0 = time.time()
    print(f"[export_esm2] Loading {ckpt_path} ...")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model"]

    def get_t(key: str) -> torch.Tensor:
        if key in sd:
            return sd[key]
        alt = key.replace("encoder.sentence_encoder.", "")
        if alt in sd:
            return sd[alt]
        raise KeyError(f"Missing key {key}")

    emb = get_t("encoder.sentence_encoder.embed_tokens.weight")
    vocab_size, d_model = emb.shape
    num_layers = 0
    while f"encoder.sentence_encoder.layers.{num_layers}.fc1.weight" in sd:
        num_layers += 1
    d_ff = get_t("encoder.sentence_encoder.layers.0.fc1.weight").shape[0]
    inv_freq = get_t("encoder.sentence_encoder.layers.0.self_attn.rot_emb.inv_freq")
    head_dim = inv_freq.shape[0] * 2
    num_heads = d_model // head_dim
    print(f"[export_esm2] Detected vocab={vocab_size}, d_model={d_model}, layers={num_layers}, heads={num_heads}, head_dim={head_dim}, d_ff={d_ff}")

    tensors: list[tuple[str, bytes]] = []

    def add_f32(name: str, t: torch.Tensor) -> None:
        arr = np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype=np.float32)
        tensors.append((name, arr.tobytes()))

    def add_f16(name: str, t: torch.Tensor) -> None:
        arr = np.ascontiguousarray(t.detach().cpu().half().numpy(), dtype=np.float16)
        tensors.append((name, arr.tobytes()))

    add_f32("embed_tokens.weight", emb)
    add_f32("emb_layer_norm_after.weight", get_t("encoder.sentence_encoder.emb_layer_norm_after.weight"))
    add_f32("emb_layer_norm_after.bias", get_t("encoder.sentence_encoder.emb_layer_norm_after.bias"))

    for l in range(num_layers):
        p = f"encoder.sentence_encoder.layers.{l}"
        add_f32(f"layers.{l}.attn_ln.weight", get_t(f"{p}.self_attn_layer_norm.weight"))
        add_f32(f"layers.{l}.attn_ln.bias", get_t(f"{p}.self_attn_layer_norm.bias"))

        qw = get_t(f"{p}.self_attn.q_proj.weight")
        kw = get_t(f"{p}.self_attn.k_proj.weight")
        vw = get_t(f"{p}.self_attn.v_proj.weight")
        qkv_w = torch.cat([qw, kw, vw], dim=0)
        add_f16(f"layers.{l}.qkv.weight", qkv_w)

        qb = get_t(f"{p}.self_attn.q_proj.bias")
        kb = get_t(f"{p}.self_attn.k_proj.bias")
        vb = get_t(f"{p}.self_attn.v_proj.bias")
        qkv_b = torch.cat([qb, kb, vb], dim=0)
        add_f32(f"layers.{l}.qkv.bias", qkv_b)

        add_f16(f"layers.{l}.o_proj.weight", get_t(f"{p}.self_attn.out_proj.weight"))
        add_f32(f"layers.{l}.o_proj.bias", get_t(f"{p}.self_attn.out_proj.bias"))

        add_f32(f"layers.{l}.ffn_ln.weight", get_t(f"{p}.final_layer_norm.weight"))
        add_f32(f"layers.{l}.ffn_ln.bias", get_t(f"{p}.final_layer_norm.bias"))

        add_f16(f"layers.{l}.fc1.weight", get_t(f"{p}.fc1.weight"))
        add_f32(f"layers.{l}.fc1.bias", get_t(f"{p}.fc1.bias"))
        add_f16(f"layers.{l}.fc2.weight", get_t(f"{p}.fc2.weight"))
        add_f32(f"layers.{l}.fc2.bias", get_t(f"{p}.fc2.bias"))

    header = struct.pack(
        "<8sIIIIIIIIIfI12s",
        b"ESM2PACK",
        1,              # version
        vocab_size,
        d_model,
        num_heads,
        head_dim,
        d_ff,
        num_layers,
        1,              # weight_dtype = 1 (FP16)
        1,              # token_dropout = 1 (True)
        1e-5,           # ln_eps
        len(tensors),
        b"\x00" * 12,
    )
    # Wait: verify header size is 64 bytes
    assert len(header) == 64, f"Unexpected header size: {len(header)}"
    write_pack(out_path, header, tensors)
    sz_gb = out_path.stat().st_size / (1024**3)
    print(f"[export_esm2] Wrote {out_path} ({sz_gb:.2f} GiB, {len(tensors)} tensors) in {time.time() - t0:.1f}s")


def export_squidly_heads(model_dir: pathlib.Path, out_path: pathlib.Path) -> None:
    t0 = time.time()
    cr_paths = sorted(model_dir.glob("*.pt"), key=lambda x: int(x.stem.split("_")[-1]))
    lstm_paths = sorted(model_dir.glob("*.pth"), key=lambda x: int(x.stem.split("_")[-1]))
    assert len(cr_paths) == len(lstm_paths) and len(cr_paths) > 0, "Mismatched CR / LSTM checkpoints"
    num_models = len(cr_paths)

    tensors: list[tuple[str, bytes]] = []

    def add_f32(name: str, t: torch.Tensor) -> None:
        arr = np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype=np.float32)
        tensors.append((name, arr.tobytes()))

    embed_dim = cr_h1 = cr_h2 = cr_out = lstm_hidden = 0
    for m, (cr_p, lstm_p) in enumerate(zip(cr_paths, lstm_paths)):
        cr = torch.load(cr_p, map_location="cpu", weights_only=False)
        lstm = torch.load(lstm_p, map_location="cpu", weights_only=False)

        if m == 0:
            cr_h1, embed_dim = cr["fc1.weight"].shape
            cr_h2 = cr["fc2.weight"].shape[0]
            cr_out = cr["fc3.weight"].shape[0]
            lstm_hidden = lstm["lstm.weight_hh_l0"].shape[1]

        add_f32(f"m{m}.cr.fc1.weight", cr["fc1.weight"])
        add_f32(f"m{m}.cr.fc1.bias", cr["fc1.bias"])
        add_f32(f"m{m}.cr.fc2.weight", cr["fc2.weight"])
        add_f32(f"m{m}.cr.fc2.bias", cr["fc2.bias"])
        add_f32(f"m{m}.cr.fc3.weight", cr["fc3.weight"])
        add_f32(f"m{m}.cr.fc3.bias", cr["fc3.bias"])

        for suffix in ("l0", "l0_reverse", "l1", "l1_reverse"):
            short = suffix.replace("_reverse", "_rev")
            add_f32(f"m{m}.lstm.w_ih_{short}", lstm[f"lstm.weight_ih_{suffix}"])
            add_f32(f"m{m}.lstm.w_hh_{short}", lstm[f"lstm.weight_hh_{suffix}"])
            b_sum = lstm[f"lstm.bias_ih_{suffix}"].float() + lstm[f"lstm.bias_hh_{suffix}"].float()
            add_f32(f"m{m}.lstm.b_{short}", b_sum)

        add_f32(f"m{m}.lstm.out.weight", lstm["hidden2out.weight"].reshape(-1))
        add_f32(f"m{m}.lstm.out.bias", lstm["hidden2out.bias"].reshape(-1))

    header = struct.pack(
        "<8sIIIIIIIIII16s",
        b"SQDYPACK",
        1,              # version
        num_models,
        embed_dim,
        cr_h1,
        cr_h2,
        cr_out,
        lstm_hidden,
        2,              # lstm_layers
        1024,           # lstm_pad_len
        len(tensors),
        b"\x00" * 16,
    )
    assert len(header) == 64, f"Unexpected header size: {len(header)}"
    write_pack(out_path, header, tensors)
    sz_mb = out_path.stat().st_size / (1024**2)
    print(f"[export_squidly_heads] Wrote {out_path} ({sz_mb:.2f} MiB, {num_models} models, {len(tensors)} tensors) in {time.time() - t0:.1f}s")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--esm2-ckpt", type=pathlib.Path, default=pathlib.Path.home() / ".cache/torch/hub/checkpoints/esm2_t36_3B_UR50D.pt")
    p.add_argument("--squidly-dir", type=pathlib.Path, required=True)
    p.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path.home() / ".cache/fastbio/squidly-fast")
    p.add_argument("--skip-esm2", action="store_true")
    p.add_argument("--skip-heads", action="store_true")
    args = p.parse_args()

    if not args.skip_esm2:
        export_esm2(args.esm2_ckpt, args.out_dir / "esm2_3b_fp16.esm2")
    if not args.skip_heads:
        export_squidly_heads(args.squidly_dir, args.out_dir / "squidly_3b_ensemble.sqdy")


if __name__ == "__main__":
    main()
