"""Enzyme optimal temperature for every sequence of one FASTA chunk with Seq2Topt (ESM2-8M embeddings + a multi-attention head).

Writes OUT: key, t_opt (degrees C).
Uses the authors' model weights (code/model.py MultiAttModel) with length-sorted token-budgeted batching and exact
padding masks on both the ESM2-8M encoder and the MultiAttModel conv/attention/pooling head so every sequence gets
the exact same value as when scored alone (zero batch-partner padding leakage), while keeping input order.
ESM2 reads at most 1022 residues; a longer sequence is cut there and the app flags it truncated.
Needs torch and fair-esm (the Seq2Topt environment) and the authors' code directory on --code.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import os
import sys
import time
from pathlib import Path

MAX_LEN = 1022
T_OPT_MAX = 120  # the head predicts Topt / 120, as upstream rescales it
EMB_DIM, WINDOW, N_HEAD, N_RD = 320, 3, 4, 4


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
            return [(name, seq.upper().replace("*", ""))
                    for name, seq in stream_records(source, header="id", splitlines=True)]
    records, key, chunks = [], None, []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if key is not None:
                records.append((key, "".join(chunks)))
            key, chunks = line[1:].split()[0], []
        elif line.strip():
            chunks.append(line.strip().upper().replace("*", ""))
    if key is not None:
        records.append((key, "".join(chunks)))
    return records


def make_batches(lens: list[int], token_budget: int, max_batch: int) -> list[tuple[int, int]]:
    """Greedy consecutive batches over ascending sequence lengths with B * (Lmax + 2) <= token_budget."""
    batches: list[tuple[int, int]] = []
    i, n = 0, len(lens)
    while i < n:
        j = i + 1
        while j < n and (j - i) < max_batch and (j + 1 - i) * (lens[j] + 2) <= token_budget:
            j += 1
        batches.append((i, j))
        i = j
    return batches


def encode_esm2_sdpa(encoder, tokens):
    """Run ESM-2 up to layer-6 emb_layer_norm_after using PyTorch SDPA (skips unused lm_head and O(T^2) attention matrix)."""
    import torch.nn.functional as F

    bsz, width = tokens.shape
    pad_mask = tokens.eq(encoder.padding_idx)
    non_pad = ~pad_mask
    x = encoder.embed_scale * encoder.embed_tokens(tokens)
    if encoder.token_dropout:
        x = x.masked_fill((tokens == encoder.mask_idx).unsqueeze(-1), 0.0)
        src_lengths = non_pad.sum(-1)
        mask_ratio_observed = (tokens == encoder.mask_idx).sum(-1).to(x.dtype) / src_lengths
        x = x * (1.0 - 0.15 * 0.8) / (1.0 - mask_ratio_observed)[:, None, None]
    x = x * non_pad.unsqueeze(-1).to(x.dtype)
    attn_mask = non_pad[:, None, None, :] if bool(pad_mask.any().item()) else None

    for layer in encoder.layers:
        h = layer.self_attn_layer_norm(x)
        sa = layer.self_attn
        n_heads, h_dim = sa.num_heads, sa.head_dim
        q = sa.q_proj(h).view(bsz, width, n_heads, h_dim).permute(0, 2, 1, 3)
        k = sa.k_proj(h).view(bsz, width, n_heads, h_dim).permute(0, 2, 1, 3)
        v = sa.v_proj(h).view(bsz, width, n_heads, h_dim).permute(0, 2, 1, 3)
        if sa.rot_emb is not None:
            q_flat, k_flat = sa.rot_emb(
                q.reshape(bsz * n_heads, width, h_dim),
                k.reshape(bsz * n_heads, width, h_dim),
            )
            q = q_flat.view(bsz, n_heads, width, h_dim)
            k = k_flat.view(bsz, n_heads, width, h_dim)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + sa.out_proj(out.transpose(1, 2).reshape(bsz, width, sa.embed_dim))
        h = layer.final_layer_norm(x)
        x = x + layer.fc2(F.gelu(layer.fc1(h), approximate="none"))

    return encoder.emb_layer_norm_after(x)


def forward_head_masked(head, emb, valid_lens):
    """Exact padding-masked forward pass through MultiAttModel.

    emb: (B, D, T) float32 tensor from ESM2 layer 6 transposed.
    valid_lens: (B,) int64 tensor of valid token counts (len(seq) + 2 for BOS + residues + EOS).

    Zeroing emb at positions >= valid_lens before Conv1d guarantees every valid position sees
    the exact same zero-padded boundary as bs=1. Masking attention logits and max-pool inputs
    at positions >= valid_lens prevents padding bias from leaking into softmax, sum, or max.
    """
    import torch
    import torch.nn.functional as F

    _, _, width = emb.shape
    pos = torch.arange(width, device=emb.device).unsqueeze(0)
    valid = (pos < valid_lens.unsqueeze(1)).unsqueeze(1)  # (B, 1, T)
    emb = emb.masked_fill(~valid, 0.0)

    values = head.cnn_v(emb)
    xsum_parts = []
    xmax_parts = []
    for i in range(head.n_head):
        logits = head.W_cnns[i](emb).masked_fill(~valid, float("-inf"))
        weights = F.softmax(logits, dim=-1)
        vw = (values * weights).masked_fill(~valid, 0.0)
        xsum_parts.append(torch.sum(vw, dim=-1))
        xmax_parts.append(torch.max(vw.masked_fill(~valid, float("-inf")), dim=-1).values)

    cat_f = torch.cat(xsum_parts + xmax_parts, dim=1)
    for rd in head.RDs:
        cat_f = rd(cat_f)
    return head.output(cat_f).reshape(-1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True, help="the Seq2Topt checkout's code directory")
    parser.add_argument("--weights", type=Path, required=True, help="model_topt_window.3_r2.0.57.pth")
    parser.add_argument("--esm", type=Path, required=True, help="esm2_t6_8M_UR50D.pt, with its contact-regression file beside it")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--token-budget", type=int, default=0, help="max B*(Lmax+2) tokens per batch (0 = 16384 GPU / 2048 CPU)")
    parser.add_argument("--max-batch", type=int, default=256, help="max sequences per batch")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument("--cpu", action="store_true", help="force CPU execution")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0 = PyTorch/OMP default)")
    args = parser.parse_args()

    t0 = time.time()
    records = [(key, seq[:MAX_LEN]) for key, seq in read_fasta(args.fasta) if seq]
    rows = []
    if records:
        import esm
        import torch
        sys.path.insert(0, str(args.code))
        from model import MultiAttModel

        use_cuda = (not args.cpu) and torch.cuda.is_available()
        device = torch.device("cuda" if use_cuda else "cpu")
        if device.type == "cuda":
            amp_dtype = (
                torch.float16 if args.precision == "fp16"
                else torch.bfloat16 if args.precision == "bf16"
                else None
            )
            token_budget = args.token_budget or 16384
        else:
            if args.threads > 0:
                torch.set_num_threads(args.threads)
            cpu_bf16 = hasattr(torch.ops.mkldnn, "_is_mkldnn_bf16_supported") and torch.ops.mkldnn._is_mkldnn_bf16_supported()
            amp_dtype = torch.bfloat16 if (args.precision == "bf16" and cpu_bf16) else None
            token_budget = args.token_budget or 2048

        head = MultiAttModel(EMB_DIM, WINDOW, N_HEAD, N_RD).to(device)
        head.load_state_dict(torch.load(args.weights, map_location=device))
        head.eval()
        # Meta's checkpoint stores an argparse.Namespace, which torch 2.6+ refuses by default. This is a local file we trust.
        plain_load = torch.load
        torch.load = lambda *a, **k: plain_load(*a, **{**k, "weights_only": False})
        try:
            encoder, alphabet = esm.pretrained.load_model_and_alphabet_local(str(args.esm))
        finally:
            torch.load = plain_load
        encoder = encoder.to(device).eval()
        convert = alphabet.get_batch_converter()

        n = len(records)
        order = sorted(range(n), key=lambda idx: len(records[idx][1]))
        sorted_records = [records[idx] for idx in order]
        sorted_lens = [len(seq) for _, seq in sorted_records]
        batches = make_batches(sorted_lens, token_budget, args.max_batch)

        t_load = time.time() - t0
        t_inf0 = time.time()
        preds_sorted = [0.0] * n

        def run_slice(i: int, j: int) -> None:
            batch = sorted_records[i:j]
            _, _, tokens = convert(batch)
            tokens = tokens.to(device, non_blocking=device.type == "cuda")
            valid_lens = torch.tensor(
                [len(seq) + 2 for _, seq in batch], dtype=torch.int64, device=device
            )
            try:
                amp_ctx = (
                    torch.autocast(device.type, dtype=amp_dtype)
                    if amp_dtype is not None
                    else contextlib.nullcontext()
                )
                with amp_ctx:
                    layer6 = encode_esm2_sdpa(encoder, tokens)
                values = forward_head_masked(head, layer6.float().transpose(1, 2), valid_lens)
            except torch.cuda.OutOfMemoryError:
                if j - i == 1:
                    raise
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                mid = (i + j) // 2
                run_slice(i, mid)
                run_slice(mid, j)
                return
            for offset, val in enumerate(values.float().cpu().tolist()):
                preds_sorted[i + offset] = val

        with torch.inference_mode():
            for i, j in batches:
                run_slice(i, j)

        preds = [0.0] * n
        for sorted_pos, orig_idx in enumerate(order):
            preds[orig_idx] = preds_sorted[sorted_pos]
        rows = [[records[idx][0], preds[idx] * T_OPT_MAX] for idx in range(n)]

        t_inf = time.time() - t_inf0
        vram = f" peak_vram_gib={torch.cuda.max_memory_allocated() / 2**30:.2f}" if device.type == "cuda" else ""
        print(
            f"seq2topt n={n} batches={len(batches)} device={device} "
            f"load_s={t_load:.2f} inf_s={t_inf:.2f} total_s={time.time() - t0:.2f}{vram}",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["key", "t_opt"])
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
