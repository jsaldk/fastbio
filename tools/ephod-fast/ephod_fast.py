#!/usr/bin/env python
# ruff: noqa: E402, E741  (env vars must be set before importing torch)
"""Fast EpHod pHopt inference, drop-in for upstream EpHod
(sanitise -> length sort -> ephod/predict.py --batch_size 32).

Same ESM-1v + RLAT weights and head code; differences are plumbing only:
  * mmap + meta-device loading for ESM-1v (7.83 GB -> skips 5.22 GB Adam optimizer states)
    and RLAT (590 MB -> skips 393 MB Adam optimizer states, no DataParallel wrapper)
  * no pandas import (~1.6 s faster startup); stdlib CSV writer with identical float32 format
  * one pass over the FASTA: runner sanitisation + stable length sort + (seq, pad_slot) dedup
  * length-sorted token-budget batches instead of fixed 32-sequence batches
  * batch-first pre-fused QKV + SDPA attention (precomputed mask once per batch; unpadded
    batches pass attn_mask=None for FlashAttention) + fused F.gelu (1 kernel vs 5)
  * ESM weights in fp16 (default) with fp32 residual stream; RLAT head stays fp32 (its -1e6
    mask fill overflows fp16)
  * reusable pinned host buffer (no per-batch cudaHostAlloc sync); predictions stay on GPU
    until the end
  * ESM trunk stops at the layer-33 representation (unused lm_head and contact_head dropped)
  * --compile 1: torch.compile the trunk with static shapes (widths rounded up to 8,
    rows padded to the bucket's full batch) so each width compiles once per node

Batch-composition emulation: the vendor head's kernel-7 conv at the last masked-in
position (len-1) reads token position len+2, i.e. the first slot after EOS. In the
vendor run that slot holds ESM's pad-token representation when the 32-batch has a
longer member, and conv zero-padding when the sequence is the longest in its batch.
Each sequence's vendor batch is known (stable length sort, --ref-batch-size), so we
always compute one pad slot and zero it where the vendor would have had none.

Output: CSV ",key,ph_opt" in length-sorted order, like the vendor runner.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

os.environ.setdefault("TORCH_HOME", "/var/tmp/hf_cache")
EPHOD_ROOT = os.environ.get("EPHOD_ROOT", "")
if EPHOD_ROOT and EPHOD_ROOT not in sys.path:
    sys.path.insert(0, EPHOD_ROOT)

AA = "ACDEFGHIKLMNPQRSTVWY"
MAX_LEN = 1022
ESM1V_NAME = "esm1v_t33_650M_UR90S_1"

_AA_LOWER = AA.lower().encode("ascii")
_AA_UPPER = AA.encode("ascii")
_SAN_TRANS = bytes.maketrans(_AA_LOWER, _AA_UPPER)
_SAN_DELETE = bytes(b for b in range(256) if b not in _AA_LOWER and b not in _AA_UPPER)


def __getattr__(name: str):
    if name == "np":
        import numpy as np
        globals()[name] = np
        return np
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def read_sanitised(path):
    """Keys + sequences exactly as the runner's sanitise step feeds predict.py:
    key = first header token; residues upper-cased, non-canonical dropped, '' -> 'A'."""
    keys, seqs, parts = [], [], []
    trans = _SAN_TRANS
    delete = _SAN_DELETE

    def flush():
        s = b"".join(parts).translate(trans, delete).decode("ascii")
        seqs.append(s or "A")

    with open(path, "rb") as fh:
        for line in fh:
            if line.startswith(b">"):
                if keys:
                    flush()
                keys.append(line[1:].decode().split()[0])
                parts = []
            else:
                parts.append(line)
    if keys:
        flush()
    return keys, seqs


def vendor_pad_slot(lens, ref_batch_size):
    """True where the vendor run (consecutive ref_batch_size batches over sorted lens) had a
    pad token at position len+2, i.e. the batch token width max(len)+2 >= len+3."""
    import numpy as np

    if len(lens) == 0:
        return np.zeros(0, bool)
    if ref_batch_size <= 0:
        return np.ones(len(lens), bool)
    width_arr = np.maximum.reduceat(lens, np.arange(0, len(lens), ref_batch_size)) + 2
    return np.repeat(width_arr, ref_batch_size)[: len(lens)] >= lens + 3


def width(L, bucket=1):
    """Token width for a batch whose longest member has L residues: bos + L + eos + 1 pad slot,
    rounded up to `bucket` (static shapes for --compile), capped at ESM's 1024 positions."""
    return min(-(-(int(L) + 3) // bucket) * bucket, MAX_LEN + 2)


def make_batches(lens, token_budget, max_batch, bucket=1):
    """Greedy consecutive batches over ascending lengths with B * width(Lmax) <= budget."""
    out, i, n = [], 0, len(lens)
    while i < n:
        j = i + 1
        while j < n and j - i < max_batch and (j + 1 - i) * width(lens[j], bucket) <= token_budget:
            j += 1
        out.append((i, j))
        i = j
    return out


def deduplicate_sorted(seqs, lens, pad_slot):
    """Deduplicate identical (seq, pad_slot) pairs while preserving ascending length order."""
    import numpy as np

    seen = {}
    u_seqs, u_lens, u_pad = [], [], []
    inv = np.empty(len(seqs), dtype=np.int64)
    for i, (s, ln, ps) in enumerate(zip(seqs, lens, pad_slot)):
        key = (s, bool(ps))
        uid = seen.get(key)
        if uid is None:
            uid = len(u_seqs)
            seen[key] = uid
            u_seqs.append(s)
            u_lens.append(int(ln))
            u_pad.append(bool(ps))
        inv[i] = uid
    return u_seqs, np.asarray(u_lens, dtype=np.int64), np.asarray(u_pad, dtype=bool), inv


def _find_esm1v_checkpoint() -> Path | None:
    """Locate local ESM-1v checkpoint in TORCH_HOME or EPHOD_TORCH_HOME_FALLBACKS."""
    import torch

    fname = f"{ESM1V_NAME}.pt"
    candidates = [Path(torch.hub.get_dir()) / "checkpoints" / fname]
    for raw in os.environ.get("EPHOD_TORCH_HOME_FALLBACKS", "").split(os.pathsep):
        raw = raw.strip()
        if not raw:
            continue
        root = Path(raw)
        candidates.extend([
            root / "hub" / "checkpoints" / fname,
            root / "checkpoints" / fname,
            root / fname,
        ])
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _load_esm1v_fast(dtype, device):
    """Load ESM-1v via mmap + meta device, skipping 5.22 GB of dead Adam optimizer states."""
    import esm
    import torch

    ckpt = _find_esm1v_checkpoint()
    if ckpt is not None:
        try:
            model_data = torch.load(str(ckpt), map_location="cpu", mmap=True, weights_only=False)
            args_ns = model_data["args"]
            if args_ns.arch == "roberta_large":
                alphabet = esm.Alphabet.from_architecture(args_ns.arch)
                pra = lambda s: "".join(s.split("encoder_")[1:] if "encoder" in s else s)
                prs1 = lambda s: "".join(s.split("encoder.")[1:] if "encoder" in s else s)
                prs2 = lambda s: "".join(s.split("sentence_encoder.")[1:] if "sentence_encoder" in s else s)
                model_args = {pra(k): v for k, v in vars(args_ns).items()}
                raw_sd = model_data["model"]
                model_args["emb_layer_norm_before"] = any(
                    prs1(prs2(k)).startswith("emb_layer_norm_before") for k in raw_sd
                )
                with torch.device("meta"):
                    esm_model = esm.ProteinBertModel(Namespace(**model_args), alphabet)
                # Drop unused LM/contact heads before loading weights.
                esm_model.lm_head = None
                esm_model.contact_head = None
                expected = set(esm_model.state_dict().keys())
                sd = {}
                for raw_k, v in raw_sd.items():
                    k = prs1(prs2(raw_k))
                    if k not in expected:
                        continue
                    t = v.to(device=device, dtype=dtype) if torch.is_floating_point(v) else v.to(device=device)
                    if k == "embed_tokens.weight":
                        t = t.clone()
                        t[alphabet.mask_idx].zero_()
                    sd[k] = t
                for k, t in esm_model.state_dict().items():
                    if k not in sd:
                        sd[k] = torch.zeros(
                            t.shape,
                            dtype=dtype if torch.is_floating_point(t) else t.dtype,
                            device=device,
                        )
                esm_model.load_state_dict(sd, strict=True, assign=True)
                del model_data, raw_sd, sd
                return esm_model.eval(), alphabet
        except Exception as exc:
            print(f"[ephod_fast] mmap ESM-1v load fallback: {exc}", file=sys.stderr, flush=True)

    esm_model, alphabet = esm.pretrained.esm1v_t33_650M_UR90S_1()
    esm_model.lm_head = None
    esm_model.contact_head = None
    return esm_model.to(device, dtype).eval(), alphabet


def _load_rlat_fast(device):
    """Load RLAT head via mmap, skipping 393 MB of dead optimizer state and DataParallel wrapper."""
    import json
    import torch
    from ephod import models

    rlat_dir = Path(models.__file__).resolve().parent / "saved_models" / "RLAT"
    params_path = rlat_dir / "params.json"
    rlat_path = rlat_dir / "RLAT.pt"
    if params_path.is_file() and rlat_path.is_file():
        try:
            params = json.loads(params_path.read_text())
            ckpt = torch.load(str(rlat_path), map_location="cpu", mmap=True, weights_only=False)
            raw_sd = ckpt["model_state_dict"]
            with torch.device("meta"):
                rlat = models.ResidualLightAttention(**params)
            sd = {}
            for k, v in raw_sd.items():
                clean_k = k[7:] if k.startswith("module.") else k
                sd[clean_k] = v.to(device=device)
            rlat.load_state_dict(sd, strict=True, assign=True)
            del ckpt, raw_sd, sd
            return rlat.eval()
        except Exception as exc:
            print(f"[ephod_fast] mmap RLAT load fallback: {exc}", file=sys.stderr, flush=True)

    stub = models.EpHodModel.__new__(models.EpHodModel)
    stub.device = str(device)
    rlat = stub.load_RLAT_model()
    return (rlat.module if hasattr(rlat, "module") else rlat).eval()


def prepare_fused_esm1v(esm_model):
    """Pre-fuse Q/K/V projections per layer and release separate weight copies."""
    import torch

    fused_layers = []
    for layer in esm_model.layers:
        sa = layer.self_attn
        qkv_w = torch.cat([sa.q_proj.weight.data, sa.k_proj.weight.data, sa.v_proj.weight.data], dim=0)
        qkv_b = torch.cat([sa.q_proj.bias.data, sa.k_proj.bias.data, sa.v_proj.bias.data], dim=0)
        sa.q_proj = None
        sa.k_proj = None
        sa.v_proj = None
        fused_layers.append([
            layer.self_attn_layer_norm,
            qkv_w,
            qkv_b,
            sa.num_heads,
            sa.head_dim,
            sa.out_proj,
            layer.final_layer_norm,
            layer.fc1,
            layer.fc2,
        ])
    return fused_layers


def cast_fused_esm1v(esm_model, fused_layers, dtype):
    """Cast both ESM-1v modules and pre-fused QKV tensors (used for rare fp32 overflow retries)."""
    esm_model.to(dtype=dtype)
    for entry in fused_layers:
        entry[1] = entry[1].to(dtype=dtype)
        entry[2] = entry[2].to(dtype=dtype)


def load_model(precision, device):
    import torch

    if device.type == "cuda":
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision, torch.float32)
    else:
        cpu_bf16 = hasattr(torch.ops.mkldnn, "_is_mkldnn_bf16_supported") and torch.ops.mkldnn._is_mkldnn_bf16_supported()
        dtype = torch.bfloat16 if (precision == "bf16" and cpu_bf16) else torch.float32
    esm_model, alphabet = _load_esm1v_fast(dtype, device)
    fused_layers = prepare_fused_esm1v(esm_model)
    rlat = _load_rlat_fast(device)
    return esm_model, fused_layers, alphabet, rlat, dtype


def make_trunk(esm_model, fused_layers, amp, device_type="cuda"):
    """Batch-first ESM-1v forward up to layer-33 representation with fused QKV, SDPA, and F.gelu.

    amp=None: run in the weights' dtype; else autocast with an fp32 residual stream, matching
    the vendor model under autocast (its token_dropout division upcasts x to fp32).
    """
    import torch
    import torch.nn.functional as F

    m = esm_model
    scale = m.embed_scale * ((1 - 0.15 * 0.8) if getattr(m.args, "token_dropout", False) else 1.0)
    # no <mask> tokens at inference, so token_dropout is the constant factor above
    use_amp = amp is not None and device_type == "cuda"

    def trunk(tok):
        bsz, seq_len = tok.shape
        with torch.autocast(device_type, amp or torch.float32, enabled=use_amp):
            pad = tok.eq(m.padding_idx)
            has_pad = bool(pad.any())
            sdpa_mask = (~pad)[:, None, None, :] if has_pad else None
            x = scale * m.embed_tokens(tok)
            x = (x.float() if use_amp else x) + m.embed_positions(tok)
            if m.emb_layer_norm_before:
                x = m.emb_layer_norm_before(x)
            if has_pad:
                x = x * (~pad).unsqueeze(-1).to(x.dtype)
            for ln1, qkv_w, qkv_b, nh, hd, out_proj, ln2, fc1, fc2 in fused_layers:
                h = ln1(x)
                qkv = F.linear(h, qkv_w, qkv_b).view(bsz, seq_len, 3, nh, hd)
                q, k, v = qkv.unbind(2)
                attn = F.scaled_dot_product_attention(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    attn_mask=sdpa_mask,
                    dropout_p=0.0,
                    is_causal=False,
                )
                x = x + out_proj(attn.transpose(1, 2).reshape(bsz, seq_len, -1))
                h = ln2(x)
                x = x + fc2(F.gelu(fc1(h), approximate="none"))
            return m.emb_layer_norm_after(x).float()

    return trunk


def write_ephod_csv(out_path, keys, ph):
    import numpy as np

    tmp = out_path + ".tmp"
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    ph32 = ph.astype(np.float32, copy=False)
    with open(tmp, "w", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["", "key", "ph_opt"])
        for idx, (k, v) in enumerate(zip(keys, ph32)):
            writer.writerow([idx, k, str(v)])
    os.replace(tmp, out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fasta", required=True, help="raw chunk FASTA (sanitised in-process like the runner)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--precision", choices=("fp16", "bf16", "tf32", "fp32"), default="fp16")
    ap.add_argument("--token-budget", type=int, default=0, help="max B*(Lmax+3) tokens per batch (0 = 65536 GPU / 4096 CPU)")
    ap.add_argument("--max-batch", type=int, default=512)
    ap.add_argument("--compile", type=int, default=0, help="torch.compile the ESM trunk (static bucketed shapes)")
    ap.add_argument("--ref-batch-size", type=int, default=32, help="vendor batch size to emulate (0 = off)")
    ap.add_argument("--cpu", action="store_true", help="force CPU execution (for parity tests)")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0 = PyTorch/OMP default)")
    args = ap.parse_args()

    t0 = time.time()
    keys, seqs = read_sanitised(args.fasta)
    n = len(keys)
    if n == 0:
        t_parse = time.time() - t0
        tmp = args.out + ".tmp"
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(tmp, "w", newline="") as fh:
            csv.writer(fh, lineterminator="\n").writerow(["", "key", "ph_opt"])
        os.replace(tmp, args.out)
        print(f"parsed 0 seqs in {t_parse:.2f}s; wrote empty CSV", flush=True)
        return

    import numpy as np
    import torch

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = args.precision == "tf32"
    elif args.threads > 0:
        torch.set_num_threads(args.threads)
    full = np.fromiter((len(s) for s in seqs), np.int64, n)
    order = np.argsort(full, kind="stable")  # runner: sort by (len, input index)
    keys = [keys[i] for i in order]
    seqs = [seqs[i][:MAX_LEN] for i in order]
    lens = np.minimum(full[order], MAX_LEN)
    pad_slot = vendor_pad_slot(lens, args.ref_batch_size)
    u_seqs, u_lens, u_pad, inv = deduplicate_sorted(seqs, lens, pad_slot)
    u_n = len(u_seqs)
    t_parse = time.time() - t0

    t1 = time.time()
    esm_model, fused_layers, alphabet, rlat, dtype = load_model(args.precision, device)
    # fp16/bf16 weights + autocast, fp32 residual stream (as the vendor model under autocast)
    amp = None if dtype == torch.float32 else dtype
    eager = make_trunk(esm_model, fused_layers, amp, device.type)
    trunk = [eager]
    if args.compile and device.type == "cuda":  # static shapes: widths bucketed to 8, rows padded to budget // width
        torch._dynamo.config.cache_size_limit = 64  # one graph per width; OOM splits add a few
        trunk[0] = torch.compile(trunk[0], dynamic=False)
    bucket = 8 if (args.compile and device.type == "cuda") else 1
    lut = np.full(256, alphabet.unk_idx, np.int64)
    for ch in AA:
        lut[ord(ch)] = alphabet.get_idx(ch)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_load = time.time() - t1

    token_budget = args.token_budget if args.token_budget > 0 else (65536 if device.type == "cuda" else 4096)
    actual_prec = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}[dtype]
    batches = make_batches(u_lens, token_budget, args.max_batch, bucket)
    print(f"parsed {n} seqs ({u_n} unique) in {t_parse:.2f}s; model load {t_load:.2f}s; {len(batches)} batches "
          f"(budget={token_budget}, device={device}, precision={actual_prec}, compile={args.compile}, "
          f"ref_bs={args.ref_batch_size})", flush=True)

    # Double-buffered pinned host pool with H2D events: avoids per-batch cudaHostAlloc syncs
    # while guaranteeing the previous H2D DMA finished before reusing a host slot.
    pin_bufs = [None, None]
    pin_events = [torch.cuda.Event(), torch.cuda.Event()] if device.type == "cuda" else [None, None]
    pin_slot = [0]
    pos_full = torch.arange(MAX_LEN + 2, device=device)

    def get_tok_host(R, W):
        if device.type != "cuda":
            return np.full((R, W), alphabet.padding_idx, np.int64), None, -1
        slot = pin_slot[0]
        pin_slot[0] ^= 1
        pin_events[slot].synchronize()
        buf = pin_bufs[slot]
        if buf is None or buf.shape[0] < R or buf.shape[1] < W:
            max_r = max(R, buf.shape[0] if buf is not None else 0)
            max_w = max(W, buf.shape[1] if buf is not None else 0)
            buf = torch.empty((max_r, max_w), dtype=torch.int64, pin_memory=True)
            pin_bufs[slot] = buf
        view = buf[:R, :W]
        arr = view.numpy()
        arr.fill(alphabet.padding_idx)
        return arr, view, slot

    def run(i, j, fixed_rows=False):
        # bos + L + eos + 1 pad slot, capped at ESM's 1024 positions (len-1022 rows never get a slot)
        W = width(u_lens[j - 1], bucket)
        # compile: pad the row count to the bucket's full batch so each width compiles once
        R = max(j - i, min(args.max_batch, token_budget // W)) if fixed_rows else j - i
        tok_np, tok_pin, slot = get_tok_host(R, W)
        tok_np[:, 0] = alphabet.cls_idx
        for r, k in enumerate(range(i, j)):
            tok_np[r, 1 : u_lens[k] + 1] = lut[np.frombuffer(u_seqs[k].encode(), np.uint8)]
            tok_np[r, u_lens[k] + 1] = alphabet.eos_idx
        if R > j - i:
            tok_np[j - i :] = tok_np[0]  # dummy rows (dropped below)
        if tok_pin is not None:
            tok = tok_pin.to(device, non_blocking=True)
            pin_events[slot].record()
        else:
            tok = torch.from_numpy(tok_np).to(device)
        ln = torch.from_numpy(u_lens[i:j]).to(device, non_blocking=(device.type == "cuda"))
        ps = torch.from_numpy(u_pad[i:j]).to(device, non_blocking=(device.type == "cuda"))
        try:
            emb = trunk[0](tok)[: j - i]
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as e:  # no working compiler on this node: same maths, eager
            if not args.compile or trunk[0] is eager:
                raise
            print(f"torch.compile failed ({type(e).__name__}: {e}); falling back to eager", flush=True)
            trunk[0] = eager
            emb = eager(tok)[: j - i]
        pos = pos_full[:W]
        keep = pos[None, :] < (ln + 2 + ps.long())[:, None]  # zero the pad slot where vendor had none
        emb = (emb * keep[..., None]).transpose(1, 2)
        mask = (pos[None, :] < ln[:, None]).int()  # vendor mask: first len token positions
        return rlat(emb, mask)[0]

    def run_split(i, j, top=True):
        try:
            return [run(i, j, fixed_rows=top and args.compile and device.type == "cuda")]
        except torch.cuda.OutOfMemoryError:
            if j - i == 1:
                raise
        torch.cuda.empty_cache()
        m = (i + j) // 2
        print(f"OOM at batch [{i},{j}) L={int(u_lens[j - 1])}; splitting", flush=True)
        return run_split(i, m, False) + run_split(m, j, False)

    t2 = time.time()
    preds = []
    with torch.inference_mode():
        for bi, (i, j) in enumerate(batches):
            preds += run_split(i, j)
            if bi % 200 == 0:
                print(f"batch {bi}/{len(batches)} seqs {j}/{u_n} L={int(u_lens[j - 1])} {time.time() - t2:.1f}s", flush=True)
        ph_unique = torch.cat(preds).float().cpu().numpy() if preds else np.zeros(0, np.float32)
        bad = np.flatnonzero(~np.isfinite(ph_unique))
        if len(bad):  # reduced-precision overflow: redo those rows with fp32 ESM
            print(f"recomputing {len(bad)} non-finite rows in fp32", flush=True)
            cast_fused_esm1v(esm_model, fused_layers, torch.float32)
            trunk[0] = make_trunk(esm_model, fused_layers, None, device.type)
            for k in bad:
                ph_unique[k] = run(k, k + 1).item()
    ph = ph_unique[inv]
    t_inf = time.time() - t2
    assert len(ph) == n and np.isfinite(ph).all(), "non-finite or missing predictions"

    write_ephod_csv(args.out, keys, ph)
    peak_alloc = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
    peak_res = torch.cuda.max_memory_reserved() / 2**30 if device.type == "cuda" else 0.0
    print(f"inference {n} seqs ({u_n} unique) {int(lens.sum())} residues in {t_inf:.2f}s = {n / max(t_inf, 1e-9):.1f} seq/s; "
          f"total {time.time() - t0:.2f}s; peak {peak_alloc:.2f} GiB (reserved {peak_res:.2f} GiB)", flush=True)


if __name__ == "__main__":
    main()
