#!/usr/bin/env python3
"""Build precomputed .catasub substrate feature cache (MolT5-base 768 + RDKit MACCS 167)
for all public BRENDA/SABIO-RK CataPro substrates, plus exact reference parity fixtures.
"""
import argparse
import glob
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import MACCSkeys
from transformers import T5EncoderModel, T5Tokenizer


def align64(f):
    pos = f.tell()
    rem = pos & 63
    if rem:
        f.write(b"\x00" * (64 - rem))


def write_catasub(out_path: Path, smiles_sorted: list, feats_f32: np.ndarray):
    """Write CSUB v1 binary file sorted lexicographically by SMILES UTF-8 bytes."""
    n = len(smiles_sorted)
    assert feats_f32.shape == (n, 935) and feats_f32.dtype == np.float32
    out_path.parent.mkdir(parents=True, exist_ok=True)

    encoded = [s.encode("utf-8") for s in smiles_sorted]
    # Ensure strict UTF-8 byte order
    order = sorted(range(n), key=lambda i: encoded[i])
    encoded = [encoded[i] for i in order]
    feats_sorted = np.ascontiguousarray(feats_f32[order], dtype=np.float32)

    with open(out_path, "wb") as f:
        f.write(b"\x00" * 64)
        # Index table: n * (str_off: u32, str_len: u32)
        str_off = 0
        for b in encoded:
            f.write(struct.pack("<II", str_off, len(b)))
            str_off += len(b)
        align64(f)
        strings_offset = f.tell()
        for b in encoded:
            f.write(b)
        align64(f)
        feats_offset = f.tell()
        f.write(feats_sorted.tobytes())

        f.seek(0)
        header = struct.pack(
            "<4s4IQQ28s",
            b"CSUB",
            1,
            n,
            768,
            167,
            strings_offset,
            feats_offset,
            b"\x00" * 28,
        )
        assert len(header) == 64
        f.write(header)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--molt5-dir", type=Path, required=True, help="Path to local MolT5-base directory")
    ap.add_argument("--prott5-dir", type=Path, required=True, help="Path to local ProtT5-XL-U50 directory")
    ap.add_argument("--catapro-dir", type=Path, required=True, help="Path to upstream CataPro checkout")
    ap.add_argument("--out-cache", type=Path, default=Path.home() / ".cache" / "fastbio" / "catapro-fast" / "substrates_default.catasub")
    ap.add_argument("--fixture-dir", type=Path, default=Path.home() / ".cache" / "fastbio" / "catapro-fast" / "fixtures")
    args = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[build_substrate_cache] device={device}")

    # 1. Collect all unique public SMILES across CataPro datasets + samples
    all_smi = set()
    for p in sorted(glob.glob(str(args.catapro_dir / "datasets" / "*.csv")) + [str(args.catapro_dir / "samples" / "sample_inp.csv")]):
        df = pd.read_csv(p)
        col = "smiles" if "smiles" in df.columns else [c for c in df.columns if "smi" in c.lower()][0]
        for s in df[col].dropna().astype(str):
            s = s.strip()
            if s:
                all_smi.add(s)

    smiles_list = sorted(all_smi)
    print(f"Collected {len(smiles_list)} unique public SMILES")

    # 2. Compute RDKit MACCS keys (167 bits)
    t0 = time.perf_counter()
    valid_smiles = []
    maccs_rows = []
    bad = 0
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            bad += 1
            continue
        fp = MACCSkeys.GenMACCSKeys(mol)
        arr = np.fromiter((1.0 if ch == "1" else 0.0 for ch in fp.ToBitString()), dtype=np.float32, count=167)
        valid_smiles.append(s)
        maccs_rows.append(arr)
    maccs_mat = np.stack(maccs_rows, axis=0)
    print(f"RDKit MACCS computed for {len(valid_smiles)} valid SMILES (skipped {bad} invalid) in {time.perf_counter()-t0:.2f}s")

    # 3. Compute exact FP32 MolT5-base embeddings (batched on GPU, matching reference mean(last_hidden_state[:-1]))
    t0 = time.perf_counter()
    tok_m = T5Tokenizer.from_pretrained(str(args.molt5_dir))
    mod_m = T5EncoderModel.from_pretrained(str(args.molt5_dir)).to(device).eval()

    # Also save tokenized IDs for the first 256 SMILES to verify our Rust Unigram tokenizer!
    molt5_rows = np.zeros((len(valid_smiles), 768), dtype=np.float32)
    bs = 128
    with torch.no_grad():
        for i in range(0, len(valid_smiles), bs):
            chunk = valid_smiles[i : i + bs]
            enc = tok_m(chunk, return_tensors="pt", padding=True)
            input_ids = enc.input_ids.to(device)
            attn_mask = enc.attention_mask.to(device)
            out = mod_m(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
            for j in range(len(chunk)):
                slen = int(attn_mask[j].sum().item())
                # Reference utils.py: torch.mean(last_hidden_states[0][:-1, :], axis=0)
                emb = out[j, : slen - 1, :].mean(dim=0).float().cpu().numpy()
                molt5_rows[i + j] = emb
    print(f"MolT5-base FP32 embeddings computed for {len(valid_smiles)} SMILES in {time.perf_counter()-t0:.2f}s")

    # Verify batched vs single-SMILES exact parity on first 10 SMILES
    with torch.no_grad():
        max_b_diff = 0.0
        for j in range(10):
            ids = tok_m(valid_smiles[j], return_tensors="pt").input_ids.to(device)
            o1 = mod_m(input_ids=ids).last_hidden_state[0, :-1, :].mean(dim=0).cpu().numpy()
            max_b_diff = max(max_b_diff, float(np.max(np.abs(o1 - molt5_rows[j]))))
    print(f"MolT5 batched vs single max abs diff: {max_b_diff:.2e}")

    feats_all = np.concatenate([molt5_rows, maccs_mat], axis=1).astype(np.float32)
    write_catasub(args.out_cache, valid_smiles, feats_all)
    print(f"Wrote {args.out_cache} ({args.out_cache.stat().st_size / (1024*1024):.2f} MB)")

    # 4. Check ProtT5-XL FP32 vs FP16 vs BF16 parity + max activations on sample_inp.csv
    args.fixture_dir.mkdir(parents=True, exist_ok=True)
    sample_df = pd.read_csv(args.catapro_dir / "samples" / "sample_inp.csv", index_col=0)
    tok_p = T5Tokenizer.from_pretrained(str(args.prott5_dir), do_lower_case=False)

    def run_prott5(seqs, dtype):
        m = T5EncoderModel.from_pretrained(str(args.prott5_dir), torch_dtype=dtype).to(device).eval()
        max_act = 0.0
        def hook(_mod, _inp, out):
            nonlocal max_act
            t = out[0] if isinstance(out, tuple) else out
            max_act = max(max_act, float(t.abs().max().item()))
        handles = [blk.register_forward_hook(hook) for blk in m.encoder.block]
        embs = []
        with torch.no_grad():
            for seq in seqs:
                if len(seq) > 1000:
                    seq = seq[:500] + seq[-500:]
                s_sp = " ".join(list(seq))
                for c in "UZOB":
                    s_sp = s_sp.replace(c, "X")
                ids = tok_p(s_sp, return_tensors="pt", add_special_tokens=True).input_ids.to(device)
                h = m(input_ids=ids).last_hidden_state[0, :-1, :].float().cpu().numpy()
                embs.append(h.mean(axis=0, dtype=np.float64).astype(np.float32))
        for h in handles:
            h.remove()
        del m
        torch.cuda.empty_cache()
        return np.stack(embs, axis=0), max_act

    uniq_sample_seqs = list(dict.fromkeys(sample_df["sequence"].tolist()))
    emb_f32, max_f32 = run_prott5(uniq_sample_seqs, torch.float32)
    emb_f16, max_f16 = run_prott5(uniq_sample_seqs, torch.float16)
    emb_bf16, max_bf16 = run_prott5(uniq_sample_seqs, torch.bfloat16)

    def cos_sim(a, b):
        return [float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))) for x, y in zip(a, b)]

    print(f"ProtT5-XL max hidden abs: f32={max_f32:.2f}, f16={max_f16:.2f}, bf16={max_bf16:.2f}")
    print(f"ProtT5-XL FP16 vs FP32: min_cos={min(cos_sim(emb_f16, emb_f32)):.7f}, max_abs={np.max(np.abs(emb_f16-emb_f32)):.2e}")
    print(f"ProtT5-XL BF16 vs FP32: min_cos={min(cos_sim(emb_bf16, emb_f32)):.7f}, max_abs={np.max(np.abs(emb_bf16-emb_f32)):.2e}")

    # 5. Build public 64-pair and 256-pair BRENDA/SABIO-RK benchmark CSVs (including >1000aa sequences!)
    src_df = pd.read_csv(args.catapro_dir / "datasets" / "kcat-over-Km-data_0.4simi-10fold.csv")
    src_df = src_df.dropna(subset=["Sequence", "Smiles", "UniProtID", "EnzymeType"]).copy()
    # Keep only valid RDKit SMILES
    valid_set = set(valid_smiles)
    src_df = src_df[src_df["Smiles"].str.strip().isin(valid_set)].reset_index(drop=True)
    # Include a mix of normal lengths and long (>1000aa) sequences deterministically
    long_df = src_df[src_df["Sequence"].str.len() > 1000].head(8)
    short_df = src_df[src_df["Sequence"].str.len() <= 1000].head(248)
    bench256 = pd.concat([long_df, short_df], ignore_index=True).head(256)
    out256 = pd.DataFrame({
        "Enzyme_id": bench256["UniProtID"].astype(str).values,
        "type": bench256["EnzymeType"].astype(str).values,
        "sequence": bench256["Sequence"].astype(str).values,
        "smiles": bench256["Smiles"].str.strip().values,
    })
    out256.to_csv(args.fixture_dir / "public_bench_256.csv")
    out256.head(64).to_csv(args.fixture_dir / "public_bench_64.csv")

    # Save sample_inp reference ProtT5 embeddings + MolT5 tokenizations for Rust unit tests
    np.save(args.fixture_dir / "sample_prott5_f32.npy", emb_f32)
    sample_toks = []
    for s in valid_smiles[:200]:
        ids = tok_m(s, return_tensors="pt").input_ids[0].tolist()
        sample_toks.append({"smiles": s, "ids": ids})
    with open(args.fixture_dir / "molt5_tokens_200.json", "w") as f:
        json.dump(sample_toks, f)
    print(f"Saved public benchmarks and fixtures to {args.fixture_dir}")


if __name__ == "__main__":
    main()
