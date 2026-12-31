#!/usr/bin/env python
"""Fast CatPred kinetics predictor (kcat and Km) with a single in-memory ESM-2 650M pass.

Drop-in replacement for catpred_run.py (same TSV schema, standard-AA filter, SMILES canonicalization,
and 10-model MVE ensemble statistics), eliminating upstream bottlenecks:
  * Runs ONE ESM-2 650M pass in bf16/fp16 with RoPE-preserving SDPA attention and length-sorted
    token-budgeted batches (skipping unused lm_head), feeding BOTH kcat and Km ensembles
  * Keeps per-residue ESM-2 embeddings in memory (no per-sequence .pt disk serialization or reload)
  * Encodes the shared substrate SMILES through each MoleculeModel's MPN ONCE per model
  * Groups proteins by exact sequence length inside MoleculeModel (zero padding in CatPred's
    unmasked MultiheadAttention + AttentivePooling -> zero batch-partner padding leakage)
  * Deduplicates identical sequences

Output TSV: key, kcat, log10_kcat, sd_log10_kcat, km, log10_km, sd_log10_km
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import time
import types
from collections import defaultdict
from pathlib import Path

import numpy as np

STANDARD = set("ACDEFGHIKLMNPQRSTVWY")
ESM_MODEL_NAME = "esm2_t33_650M_UR50D"
ESM_MAX_LENGTH = 2048
MAX_RESIDUE_TOKENS = ESM_MAX_LENGTH - 1  # 2047, matching catpred/data/esm_utils.py:183
LETTER_TO_NUM = {
    "C": 4, "D": 3, "S": 15, "Q": 5, "K": 11, "I": 9,
    "P": 14, "T": 16, "F": 13, "A": 0, "G": 7, "H": 8,
    "E": 6, "L": 10, "R": 1, "W": 17, "V": 19,
    "N": 2, "Y": 18, "M": 12,
}


def read_fasta(path: Path) -> list[tuple[str, str]]:
    mode = os.environ.get("NEXTLIB_FASTA", "auto")
    if mode == "auto":
        try:
            from nextlib.fasta import BACKEND as mode
        except ImportError:
            mode = None
    if mode in ("native", "1"):
        from nextlib.fasta import records as stream_records
        with path.open() as source:
            return [(name, seq.upper())
                    for name, seq in stream_records(source, header="id", splitlines=True)]
    records: list[tuple[str, str]] = []
    key: str | None = None
    chunks: list[str] = []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if key is not None:
                records.append((key, "".join(chunks)))
            key, chunks = line[1:].split()[0], []
        elif line.strip():
            chunks.append(line.strip().upper())
    if key is not None:
        records.append((key, "".join(chunks)))
    return records


def canonicalize_smiles(raw_smiles: str, parameter: str) -> str:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(raw_smiles)
    if mol is None:
        raise ValueError(f'Invalid SMILES input: "{raw_smiles}"')
    smiles = Chem.MolToSmiles(mol)
    if parameter == "kcat" and "." in smiles:
        smiles = ".".join(sorted(smiles.split(".")))
    return smiles


def _patch_esm2_sdpa(model) -> None:
    import torch
    import torch.nn.functional as F

    def _sdpa_forward(
        self,
        query,
        key=None,
        value=None,
        key_padding_mask=None,
        incremental_state=None,
        need_weights=True,
        static_kv=False,
        attn_mask=None,
        before_softmax=False,
        need_head_weights=False,
    ):
        tgt_len, bsz, embed_dim = query.size()
        q = self.q_proj(query)
        k = self.k_proj(query)
        v = self.v_proj(query)
        q = q.contiguous().view(tgt_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        k = k.contiguous().view(tgt_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        v = v.contiguous().view(tgt_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        if self.rot_emb is not None:
            if self.rot_emb.inv_freq.dtype != torch.float32:
                self.rot_emb.inv_freq = self.rot_emb.inv_freq.float()
                self.rot_emb._seq_len_cached = None
            q, k = self.rot_emb(q.float(), k.float())
            q = q.to(v.dtype)
            k = k.to(v.dtype)
        q = q.view(bsz, self.num_heads, tgt_len, self.head_dim)
        k = k.view(bsz, self.num_heads, tgt_len, self.head_dim)
        v = v.view(bsz, self.num_heads, tgt_len, self.head_dim)
        sdpa_mask = None
        if key_padding_mask is not None and key_padding_mask.any():
            sdpa_mask = ~key_padding_mask[:, None, None, :].to(torch.bool)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, dropout_p=0.0, is_causal=False)
        attn = attn.permute(2, 0, 1, 3).contiguous().view(tgt_len, bsz, embed_dim)
        return self.out_proj(attn), None

    for layer in model.layers:
        if layer.self_attn.rot_emb is not None:
            layer.self_attn.rot_emb.inv_freq = layer.self_attn.rot_emb.inv_freq.float()
            layer.self_attn.rot_emb._seq_len_cached = None
        layer.self_attn.forward = types.MethodType(_sdpa_forward, layer.self_attn)


def _esm2_trunk(model, tokens):
    padding_mask = tokens.eq(model.padding_idx)
    x = model.embed_scale * model.embed_tokens(tokens)
    if model.token_dropout:
        x.masked_fill_((tokens == model.mask_idx).unsqueeze(-1), 0.0)
        mask_ratio_train = 0.15 * 0.8
        src_lengths = (~padding_mask).sum(-1)
        mask_ratio_observed = (tokens == model.mask_idx).sum(-1).to(x.dtype) / src_lengths
        x = x * (1 - mask_ratio_train) / (1 - mask_ratio_observed)[:, None, None]
    if padding_mask is not None:
        x = x * (1 - padding_mask.unsqueeze(-1).type_as(x))
    x = x.transpose(0, 1)
    layer_pad_mask = padding_mask if padding_mask.any() else None
    for layer in model.layers:
        x, _ = layer(x, self_attn_padding_mask=layer_pad_mask, need_head_weights=False)
    x = model.emb_layer_norm_after(x)
    return x.transpose(0, 1)


def make_batches_desc(lengths: list[int], token_budget: int, max_batch: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    i, n = 0, len(lengths)
    while i < n:
        width = min(lengths[i] + 2, ESM_MAX_LENGTH)
        j = i + 1
        while j < n and (j + 1 - i) <= max_batch and (j + 1 - i) * width <= token_budget:
            j += 1
        out.append((i, j))
        i = j
    return out


def compute_esm2_embeddings(
    unique_seqs: list[str],
    device,
    precision: str,
    token_budget: int,
    max_batch: int,
):
    import torch
    import esm

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    if device.type == "cuda":
        esm_dtype = dtype_map[precision]
    else:
        cpu_bf16 = hasattr(torch.ops.mkldnn, "_is_mkldnn_bf16_supported") and torch.ops.mkldnn._is_mkldnn_bf16_supported()
        esm_dtype = torch.bfloat16 if (precision == "bf16" and cpu_bf16) else torch.float32
    actual_precision = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}[esm_dtype]

    t0 = time.perf_counter()
    ckpt = Path(torch.hub.get_dir()) / "checkpoints" / f"{ESM_MODEL_NAME}.pt"
    model = None
    alphabet = None
    if ckpt.exists():
        try:
            from esm.model.esm2 import ESM2

            model_data = torch.load(str(ckpt), map_location="cpu", mmap=True, weights_only=False)
            cfg = model_data["cfg"]["model"]
            pattern = re.compile(r"^(?:encoder\.sentence_encoder\.|encoder\.)")
            alphabet = esm.data.Alphabet.from_architecture("ESM-1b")
            with torch.device("meta"):
                model = ESM2(
                    num_layers=cfg.encoder_layers,
                    embed_dim=cfg.encoder_embed_dim,
                    attention_heads=cfg.encoder_attention_heads,
                    alphabet=alphabet,
                    token_dropout=cfg.token_dropout,
                )
            sd = {}
            for raw_k, v in model_data["model"].items():
                k = pattern.sub("", raw_k)
                if k.endswith(".rot_emb.inv_freq"):
                    sd[k] = v.to(device=device, dtype=torch.float32)
                elif torch.is_floating_point(v):
                    sd[k] = v.to(device=device, dtype=esm_dtype)
                else:
                    sd[k] = v.to(device=device)
            for k, t in model.state_dict().items():
                if k not in sd:
                    sd[k] = torch.zeros(t.shape, dtype=esm_dtype if torch.is_floating_point(t) else t.dtype, device=device)
            model.load_state_dict(sd, strict=True, assign=True)
            del model_data, sd
            model.eval()
        except Exception as exc:
            print(f"[catpred_fast] mmap ESM-2 load fallback: {exc}", file=sys.stderr)
            model = None

    if model is None:
        model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        model.eval()
        if esm_dtype != torch.float32:
            model = model.to(dtype=esm_dtype)
        model = model.to(device)
    _patch_esm2_sdpa(model)
    batch_converter = alphabet.get_batch_converter()
    t_load = time.perf_counter() - t0

    order = sorted(range(len(unique_seqs)), key=lambda idx: -len(unique_seqs[idx]))
    ordered_seqs = [unique_seqs[i] for i in order]
    ordered_lens = [len(s) for s in ordered_seqs]
    batches = make_batches_desc(ordered_lens, token_budget=token_budget, max_batch=max_batch)

    embeddings: list[torch.Tensor | None] = [None] * len(unique_seqs)
    t_inf0 = time.perf_counter()
    with torch.inference_mode():
        for start, end in batches:
            batch_seqs = ordered_seqs[start:end]
            _, _, toks = batch_converter([(f"p{i}", s) for i, s in enumerate(batch_seqs)])
            if toks.shape[1] > ESM_MAX_LENGTH:
                toks = toks[:, :ESM_MAX_LENGTH]
            toks = toks.to(device, non_blocking=(device.type == "cuda"))
            reps = _esm2_trunk(model, toks)
            for bi, (orig_idx, seq) in enumerate(zip(order[start:end], batch_seqs)):
                rlen = min(len(seq), MAX_RESIDUE_TOKENS)
                # Keep per-residue reps in CPU RAM (half precision if AMP, else fp32) — zero disk writes.
                embeddings[orig_idx] = reps[bi, 1 : rlen + 1].detach().to(device="cpu")
            del reps, toks

    del model
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    print(
        f"[catpred_fast] esm2 unique={len(unique_seqs)} batches={len(batches)} device={device} precision={actual_precision} "
        f"load={t_load:.2f}s infer={time.perf_counter() - t_inf0:.2f}s",
        file=sys.stderr,
    )
    return embeddings


def run_parameter_ensemble(
    parameter: str,
    smiles: str,
    unique_seqs: list[str],
    embeddings: list,
    checkpoint_dir: Path,
    device,
    max_head_batch: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Run all checkpoints in checkpoint_dir for one parameter (kcat or km).

    Returns (log10_pred, sd_total) arrays of shape (len(unique_seqs),).
    """
    import torch
    from catpred.args import PredictArgs
    from catpred.data import MoleculeDataset, MoleculeDatapoint
    from catpred.features import featurization_session
    from catpred.train.make_predictions import set_features
    from catpred.utils import load_args, load_checkpoint, load_scalers, update_prediction_args

    t0 = time.perf_counter()
    ckpt_paths = sorted(str(p.resolve()) for p in checkpoint_dir.rglob("model.pt"))
    if not ckpt_paths:
        raise FileNotFoundError(f"No model.pt checkpoints found in {checkpoint_dir}")

    predict_args = PredictArgs()
    predict_args.checkpoint_paths = ckpt_paths
    predict_args.no_cuda = device.type != "cuda"
    predict_args.uncertainty_method = "mve"
    predict_args.smiles_columns = ["SMILES"]
    train_args = load_args(ckpt_paths[0])
    update_prediction_args(predict_args=predict_args, train_args=train_args)

    # Group sequences by exact effective length (min(len(seq), MAX_RESIDUE_TOKENS)) so MoleculeModel
    # runs with ZERO padding (preventing any batch-partner leakage in unmasked AttentivePooling).
    by_len: dict[int, list[int]] = defaultdict(list)
    seq_tensors: list[torch.Tensor] = []
    for idx, seq in enumerate(unique_seqs):
        eff_len = min(len(seq), embeddings[idx].shape[0])
        by_len[eff_len].append(idx)
        seq_tensors.append(torch.tensor([LETTER_TO_NUM[a] for a in seq[:eff_len]], dtype=torch.long))

    groups: list[tuple[list[int], torch.Tensor]] = []
    for _eff_len, idxs in sorted(by_len.items(), key=lambda kv: -kv[0]):
        for start in range(0, len(idxs), max_head_batch):
            chunk_idxs = idxs[start : start + max_head_batch]
            seq_batch = torch.stack([seq_tensors[i] for i in chunk_idxs], dim=0)
            groups.append((chunk_idxs, seq_batch))

    n_seqs = len(unique_seqs)
    n_models = len(ckpt_paths)
    sum_preds = np.zeros(n_seqs, dtype=np.float64)
    sum_sq = np.zeros(n_seqs, dtype=np.float64)
    sum_vars = np.zeros(n_seqs, dtype=np.float64)

    with featurization_session():
        set_features(predict_args, train_args)
        dp = MoleculeDatapoint(smiles=[smiles], features_generator=predict_args.features_generator)
        single_ds = MoleculeDataset([dp])

        with torch.inference_mode():
            for ckpt_path in ckpt_paths:
                model = load_checkpoint(
                    ckpt_path,
                    pretrained_egnn_feats_path=train_args.pretrained_egnn_feats_path,
                    device=device,
                )
                model.eval()
                scaler, feat_scaler, atom_scaler, bond_scaler, _ = load_scalers(ckpt_path)

                if feat_scaler is not None or atom_scaler is not None or bond_scaler is not None:
                    single_ds.reset_features_and_targets()
                    if feat_scaler is not None:
                        single_ds.normalize_features(feat_scaler)
                    if atom_scaler is not None:
                        single_ds.normalize_features(atom_scaler, scale_atom_descriptors=True)
                    if bond_scaler is not None:
                        single_ds.normalize_features(bond_scaler, scale_bond_descriptors=True)

                # Encode the shared substrate graph ONCE per model.
                mol_enc = model.encoder(
                    single_ds.batch_graph(),
                    single_ds.features(),
                    single_ds.atom_descriptors(),
                    single_ds.atom_features(),
                    single_ds.bond_descriptors(),
                    single_ds.bond_features(),
                )  # (1, enc_dim)

                model_preds = np.empty(n_seqs, dtype=np.float64)
                model_vars = np.empty(n_seqs, dtype=np.float64)

                for chunk_idxs, seq_batch in groups:
                    bsz = len(chunk_idxs)
                    seq_arr = seq_batch.to(device, non_blocking=(device.type == "cuda"))
                    seq_outs = model.seq_embedder(seq_arr)
                    q = model.rotary_embedder.rotate_queries_or_keys(seq_outs, seq_dim=1)
                    k = model.rotary_embedder.rotate_queries_or_keys(seq_outs, seq_dim=1)
                    seq_outs, _ = model.multihead_attn(q, k, seq_outs, need_weights=False)

                    if model.args.add_esm_feats:
                        esm_batch = torch.stack(
                            [embeddings[i][: seq_arr.shape[1]] for i in chunk_idxs], dim=0
                        ).to(device=device, dtype=torch.float32, non_blocking=(device.type == "cuda"))
                        seq_outs = torch.cat([esm_batch, seq_outs], dim=-1)

                    if not model.args.skip_attentive_pooling:
                        seq_pooled, _ = model.attentive_pooler(seq_outs)
                    else:
                        seq_pooled = seq_outs.mean(dim=1)

                    if not model.args.skip_substrate:
                        total_outs = torch.cat([seq_pooled, mol_enc.expand(bsz, -1)], dim=-1)
                    else:
                        total_outs = seq_pooled

                    raw = model.readout(total_outs)
                    means, variances = torch.split(raw, raw.shape[1] // 2, dim=1)
                    variances = model.softplus(variances)

                    m_np = means.cpu().numpy()
                    v_np = variances.cpu().numpy()
                    if scaler is not None:
                        m_np = scaler.inverse_transform(m_np)
                        v_np = v_np * (scaler.stds**2)

                    for bi, orig_idx in enumerate(chunk_idxs):
                        model_preds[orig_idx] = float(m_np[bi, 0])
                        model_vars[orig_idx] = float(v_np[bi, 0])

                sum_preds += model_preds
                sum_sq += np.square(model_preds)
                sum_vars += model_vars
                del model

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

    mean_pred = sum_preds / n_models
    alea_var = sum_vars / n_models
    epi_var = sum_sq / n_models - np.square(mean_pred)
    total_var = alea_var + epi_var
    sd_total = np.sqrt(np.maximum(total_var, 0.0))
    print(f"[catpred_fast] {parameter} ({n_models} models) time={time.perf_counter() - t0:.2f}s", file=sys.stderr)
    return mean_pred, sd_total


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--substrate", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--catpred", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="fp16")
    parser.add_argument("--token-budget", type=int, default=0, help="max B*(Lmax+2) tokens per batch (0 = 12288 GPU / 4096 CPU)")
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0 = PyTorch/OMP default)")
    args = parser.parse_args()

    t_total0 = time.perf_counter()
    if str(args.catpred) not in sys.path:
        sys.path.insert(0, str(args.catpred))

    raw_smiles = args.substrate.read_text().strip()
    records = read_fasta(args.fasta)
    usable: list[tuple[str, str]] = []
    for key, seq in records:
        if seq and set(seq) <= STANDARD:
            usable.append((key, seq))
        else:
            print(
                f"skip {key}: non-standard residues {''.join(sorted(set(seq) - STANDARD)) or '(empty)'}",
                file=sys.stderr,
            )

    values: dict[str, dict[str, float]] = {key: {} for key, _ in usable}
    if usable:
        import torch

        device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda:0")
        if device.type == "cuda":
            torch.cuda.set_device(device)
            torch.empty(0, device=device)
            torch.cuda.reset_peak_memory_stats(device)
        elif args.threads > 0:
            torch.set_num_threads(args.threads)

        smiles_kcat = canonicalize_smiles(raw_smiles, "kcat")
        smiles_km = canonicalize_smiles(raw_smiles, "km")

        unique_seqs = list(dict.fromkeys(seq for _k, seq in usable))
        seq_to_idx = {s: i for i, s in enumerate(unique_seqs)}

        token_budget = args.token_budget if args.token_budget > 0 else (12288 if device.type == "cuda" else 4096)
        embeddings = compute_esm2_embeddings(
            unique_seqs=unique_seqs,
            device=device,
            precision=args.precision,
            token_budget=token_budget,
            max_batch=args.max_batch,
        )

        kcat_log10, kcat_sd = run_parameter_ensemble(
            parameter="kcat",
            smiles=smiles_kcat,
            unique_seqs=unique_seqs,
            embeddings=embeddings,
            checkpoint_dir=args.checkpoints / "kcat",
            device=device,
        )
        km_log10, km_sd = run_parameter_ensemble(
            parameter="km",
            smiles=smiles_km,
            unique_seqs=unique_seqs,
            embeddings=embeddings,
            checkpoint_dir=args.checkpoints / "km",
            device=device,
        )

        for key, seq in usable:
            i = seq_to_idx[seq]
            lk, sk = float(kcat_log10[i]), float(kcat_sd[i])
            lm, sm = float(km_log10[i]), float(km_sd[i])
            values[key] = {
                "kcat": 10.0 ** lk,
                "log10_kcat": lk,
                "sd_log10_kcat": sk,
                "km": 10.0 ** lm,
                "log10_km": lm,
                "sd_log10_km": sm,
            }

        if device.type == "cuda":
            peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        else:
            peak_gib = 0.0
        print(
            f"[catpred_fast] total={time.perf_counter() - t_total0:.2f}s rows={len(values)} peak_vram={peak_gib:.2f}GiB",
            file=sys.stderr,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    columns = ["kcat", "log10_kcat", "sd_log10_kcat", "km", "log10_km", "sd_log10_km"]
    tmp = args.out.with_name(args.out.name + ".tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["key", *columns])
        for key, row in values.items():
            writer.writerow([key, *(row.get(c, "") for c in columns)])
    tmp.replace(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
