#!/usr/bin/env python
# ruff: noqa: E402  (env vars must be set before importing torch)
"""Fast NetSolP (distilled ESM-1b Solubility + Usability) inference.

Drop-in replacement for NetSolP-1.0/predict.py --MODEL_TYPE Distilled --PREDICTION_TYPE SU --IGNOREDL --TOKS_PER_BATCH 1.

Root causes eliminated:
  1. Upstream ONNX models use 264 DynamicQuantizeLinear + MatMulInteger ops which fall back to CPU
     on ORT CUDAExecutionProvider with host-device transfers on every layer.
  2. Upstream ONNX graphs were traced at bs=1 without self_attn_padding_mask, forcing
     --TOKS_PER_BATCH 1 to avoid batch-partner padding leakage.
  3. Direct conda-env python invocation removes `mamba run` and pandas/datalake startup overhead.

This script parses both quantized ONNX models directly via protobuf wire decoding, dequantizes
their weights once at load time into native PyTorch fp16/bf16 ESM-1b + linear head, applies
exact self-attention padding masks via PyTorch SDPA (zero batch-partner leakage), and runs
length-sorted token-budgeted batches sequentially per head (one model in VRAM at a time).

Output: TSV with columns `sid`, `predicted_solubility`, `predicted_usability` in original FASTA order.
"""
from __future__ import annotations

import argparse
import csv
import os
import struct
import sys
import time
from pathlib import Path

MAX_LEN = 1022
EMBED_DIM = 1280
NUM_LAYERS = 33
NUM_HEADS = 20
HEAD_DIM = EMBED_DIM // NUM_HEADS

# Exact ESM12_alphabet.pkl token mapping used by NetSolP predict.py:
# prepend_bos=True, append_eos=False, padding_idx=1, eos_idx=2, unk_idx=3, cls_idx=32
PADDING_IDX = 1
EOS_IDX = 2
UNK_IDX = 3
CLS_IDX = 32
TOKEN_TO_IDX = {
    "L": 4, "A": 5, "G": 6, "V": 7, "S": 8, "E": 9, "R": 10, "T": 11,
    "I": 12, "D": 13, "P": 14, "K": 15, "Q": 16, "N": 17, "F": 18, "Y": 19,
    "M": 20, "H": 21, "W": 22, "C": 23, "X": 24, "B": 25, "U": 26, "Z": 27,
    "O": 28, ".": 29, "-": 30,
}

_NP_DTYPES_CACHE: dict[int, object] | None = None
_NETSOLP_CLS: type | None = None


def _get_np_dtypes():
    global _NP_DTYPES_CACHE
    if _NP_DTYPES_CACHE is None:
        import numpy as np
        _NP_DTYPES_CACHE = {
            1: np.float32,
            2: np.uint8,
            3: np.int8,
            6: np.int32,
            7: np.int64,
            10: np.float16,
            11: np.float64,
        }
    return _NP_DTYPES_CACHE


# ---------------------------------------------------------------------------
# Minimal zero-copy ONNX protobuf reader (no `onnx` package dependency)
# ---------------------------------------------------------------------------

def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    res = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7


def _iter_fields(buf: memoryview, start: int = 0, end: int | None = None):
    pos = start
    end = len(buf) if end is None else end
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field = tag >> 3
        wire = tag & 7
        if wire == 0:
            val, pos = _read_varint(buf, pos)
            yield field, wire, val
        elif wire == 1:
            yield field, wire, (pos, pos + 8)
            pos += 8
        elif wire == 2:
            ln, pos = _read_varint(buf, pos)
            yield field, wire, (pos, pos + ln)
            pos += ln
        elif wire == 5:
            yield field, wire, (pos, pos + 4)
            pos += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")


def _parse_tensor_proto(buf: memoryview, start: int, end: int) -> tuple[str, np.ndarray]:
    name = ""
    dtype_code = 0
    dims: list[int] = []
    raw_span: tuple[int, int] | None = None
    float_vals: list[float] = []
    int32_vals: list[int] = []
    int64_vals: list[int] = []

    for f, w, v in _iter_fields(buf, start, end):
        if f == 1:  # dims
            if w == 0:
                dims.append(v)
            elif w == 2:
                p, e = v
                while p < e:
                    d, p = _read_varint(buf, p)
                    dims.append(d)
        elif f == 2:  # data_type
            dtype_code = v
        elif f == 4:  # float_data
            if w == 2:
                p, e = v
                cnt = (e - p) // 4
                float_vals.extend(struct.unpack(f"<{cnt}f", buf[p:e]))
            else:
                float_vals.append(struct.unpack("<f", buf[v[0]:v[1]])[0])
        elif f == 5:  # int32_data (stores int32, uint8, int8, int16, uint16)
            if w == 2:
                p, e = v
                while p < e:
                    d, p = _read_varint(buf, p)
                    int32_vals.append(d)
            else:
                int32_vals.append(v)
        elif f == 7:  # int64_data
            if w == 2:
                p, e = v
                while p < e:
                    d, p = _read_varint(buf, p)
                    int64_vals.append(d)
            else:
                int64_vals.append(v)
        elif f == 8:  # name
            name = bytes(buf[v[0]:v[1]]).decode("utf-8")
        elif f == 9:  # raw_data
            raw_span = v

    import numpy as np

    np_dtype = _get_np_dtypes().get(dtype_code)
    if np_dtype is None:
        return name, np.empty(0, dtype=np.float32)

    if raw_span is not None:
        arr = np.frombuffer(buf[raw_span[0]:raw_span[1]], dtype=np_dtype)
    elif float_vals:
        arr = np.asarray(float_vals, dtype=np_dtype)
    elif int32_vals:
        arr = np.asarray(int32_vals, dtype=np_dtype)
    elif int64_vals:
        arr = np.asarray(int64_vals, dtype=np_dtype)
    else:
        arr = np.zeros(dims or [1], dtype=np_dtype)

    if dims:
        arr = arr.reshape(dims)
    elif arr.size == 1:
        arr = arr.reshape(())
    return name, arr


def _parse_node_proto(buf: memoryview, start: int, end: int) -> tuple[str, str, list[str], list[str]]:
    ins: list[str] = []
    outs: list[str] = []
    name = ""
    op = ""
    for f, w, v in _iter_fields(buf, start, end):
        if f == 1:
            ins.append(bytes(buf[v[0]:v[1]]).decode("utf-8"))
        elif f == 2:
            outs.append(bytes(buf[v[0]:v[1]]).decode("utf-8"))
        elif f == 3:
            name = bytes(buf[v[0]:v[1]]).decode("utf-8")
        elif f == 4:
            op = bytes(buf[v[0]:v[1]]).decode("utf-8")
    return op, name, ins, outs


def _parse_onnx_graph(path: Path) -> tuple[list[tuple[str, str, list[str], list[str]]], dict[str, np.ndarray]]:
    raw = path.read_bytes()
    buf = memoryview(raw)
    graph_span = None
    for f, w, v in _iter_fields(buf):
        if f == 7 and w == 2:
            graph_span = v
            break
    if graph_span is None:
        raise ValueError(f"ONNX file has no graph: {path}")

    nodes: list[tuple[str, str, list[str], list[str]]] = []
    inits: dict[str, np.ndarray] = {}
    for f, w, v in _iter_fields(buf, *graph_span):
        if f == 1 and w == 2:
            nodes.append(_parse_node_proto(buf, *v))
        elif f == 5 and w == 2:
            tname, arr = _parse_tensor_proto(buf, *v)
            inits[tname] = arr
    return nodes, inits


# ---------------------------------------------------------------------------
# PyTorch ESM-1b + NetSolP Linear Head
# ---------------------------------------------------------------------------

class _LayerWeights:
    __slots__ = (
        "attn_ln_w", "attn_ln_b",
        "qkv_w", "qkv_b",
        "out_w", "out_b",
        "ffn_ln_w", "ffn_ln_b",
        "fc1_w", "fc1_b",
        "fc2_w", "fc2_b",
    )

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def _get_netsolp_cls() -> type:
    global _NETSOLP_CLS
    if _NETSOLP_CLS is not None:
        return _NETSOLP_CLS
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class NetSolPESM1b(nn.Module):
        """Exact dequantized ESM-1b + linear classification head loaded from a NetSolP quantized ONNX."""

        def __init__(self, onnx_path: Path, device: torch.device, dtype: torch.dtype):
            super().__init__()
            self.device = device
            self.dtype = dtype
            nodes, inits = _parse_onnx_graph(onnx_path)

            producer = {out: node for node in nodes for out in node[3]}
            consumers: dict[str, list[tuple[str, str, list[str], list[str]]]] = {}
            for node in nodes:
                for inp in node[2]:
                    consumers.setdefault(inp, []).append(node)

            def deq(w_name: str, s_name: str, zp_name: str, transpose: bool = False, out_dtype: torch.dtype = dtype) -> torch.Tensor:
                w_np = inits[w_name]
                scale = float(inits[s_name].reshape(()))
                zp = float(inits[zp_name].reshape(()))
                t = torch.from_numpy(np.array(w_np, copy=True)).to(device)
                t = (t.float() - zp) * scale
                if transpose:
                    t = t.t().contiguous()
                return t.to(out_dtype)

            def f32(name: str, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
                return torch.from_numpy(np.array(inits[name], copy=True)).to(device=device, dtype=out_dtype)

            self.embed_tokens = deq(
                "model.embed_tokens.weight_quantized",
                "model.embed_tokens.weight_scale",
                "model.embed_tokens.weight_zero_point",
                transpose=False,
                out_dtype=torch.float32,
            )
            self.embed_positions = deq(
                "model.embed_positions.weight_quantized",
                "model.embed_positions.weight_scale",
                "model.embed_positions.weight_zero_point",
                transpose=False,
                out_dtype=torch.float32,
            )
            self.emb_ln_before_w = f32("model.emb_layer_norm_before.weight")
            self.emb_ln_before_b = f32("model.emb_layer_norm_before.bias")
            self.emb_ln_after_w = f32("model.emb_layer_norm_after.weight")
            self.emb_ln_after_b = f32("model.emb_layer_norm_after.bias")
            self.clf_w = f32("clf_head.weight")
            self.clf_b = f32("clf_head.bias")

            # Collect the 198 weight MatMulInteger nodes (6 per transformer layer: Q, K, V, out, fc1, fc2)
            weight_mms = [n for n in nodes if n[0] == "MatMulInteger" and n[2][1] in inits]
            if len(weight_mms) != NUM_LAYERS * 6:
                raise ValueError(f"expected {NUM_LAYERS * 6} weight MatMulInteger nodes, found {len(weight_mms)} in {onnx_path}")

            def _find_qkv_bias(mm_node) -> str:
                # Trace MatMulInteger -> Cast -> Mul -> Add(out, Slice(in_proj_bias, ...))
                cur = mm_node[3][0]
                for _ in range(5):
                    nxt = consumers.get(cur, [])
                    if not nxt:
                        break
                    op, _, ins, outs = nxt[0]
                    if op == "Add":
                        other = ins[1] if ins[0] == cur else ins[0]
                        src = producer.get(other)
                        if src and src[0] == "Slice" and src[2][0] in inits:
                            return src[2][0]
                        raise ValueError(f"unexpected QKV bias producer for {mm_node[1]}: {src}")
                    cur = outs[0]
                raise ValueError(f"could not trace in_proj_bias from {mm_node[1]}")

            def _mm_weight(mm_node) -> torch.Tensor:
                w_name = mm_node[2][1]
                zp_name = mm_node[2][3]
                # Scale is the 2nd input of `<name>_scales_mul` or `<base>_scale`
                base = w_name[:-len("_quantized")] if w_name.endswith("_quantized") else w_name
                s_name = f"{base}_scale"
                return deq(w_name, s_name, zp_name, transpose=True, out_dtype=dtype)

            self.layers: list[_LayerWeights] = []
            for idx in range(NUM_LAYERS):
                mm_q, mm_k, mm_v, mm_o, mm_1, mm_2 = weight_mms[idx * 6 : (idx + 1) * 6]
                in_proj_bias_name = _find_qkv_bias(mm_q)
                assert in_proj_bias_name == _find_qkv_bias(mm_k) == _find_qkv_bias(mm_v)
                assert inits[in_proj_bias_name].shape == (3 * EMBED_DIM,)

                wq = _mm_weight(mm_q)
                wk = _mm_weight(mm_k)
                wv = _mm_weight(mm_v)
                assert wq.shape == wk.shape == wv.shape == (EMBED_DIM, EMBED_DIM)
                qkv_w = torch.cat((wq, wk, wv), dim=0).contiguous()
                del wq, wk, wv

                wo = _mm_weight(mm_o)
                w1 = _mm_weight(mm_1)
                w2 = _mm_weight(mm_2)
                assert wo.shape == (EMBED_DIM, EMBED_DIM)
                assert w1.shape == (4 * EMBED_DIM, EMBED_DIM)
                assert w2.shape == (EMBED_DIM, 4 * EMBED_DIM)

                pfx = f"model.layers.{idx}"
                self.layers.append(_LayerWeights(
                    attn_ln_w=f32(f"{pfx}.self_attn_layer_norm.weight"),
                    attn_ln_b=f32(f"{pfx}.self_attn_layer_norm.bias"),
                    qkv_w=qkv_w,
                    qkv_b=f32(in_proj_bias_name, dtype),
                    out_w=wo,
                    out_b=f32(f"{pfx}.self_attn.out_proj.bias", dtype),
                    ffn_ln_w=f32(f"{pfx}.final_layer_norm.weight"),
                    ffn_ln_b=f32(f"{pfx}.final_layer_norm.bias"),
                    fc1_w=w1,
                    fc1_b=f32(f"{pfx}.fc1.bias", dtype),
                    fc2_w=w2,
                    fc2_b=f32(f"{pfx}.fc2.bias", dtype),
                ))

            del nodes, inits

        def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
            """tokens: (B, T) int64; lengths: (B,) int64. Returns sigmoid probabilities (B,) float32."""
            bsz, width = tokens.shape
            pad_mask = tokens.eq(PADDING_IDX)
            non_pad = ~pad_mask

            # Embeddings + ESM-1b token_dropout (exact match to ONNX nodes 0..33 where cls_idx=32 == mask_idx=32)
            x = F.embedding(tokens, self.embed_tokens)
            mask_tok = tokens.eq(CLS_IDX)
            x = x.masked_fill(mask_tok.unsqueeze(-1), 0.0)
            src_lengths = non_pad.sum(dim=-1).float().clamp(min=1.0)
            mask_ratio = mask_tok.sum(dim=-1).float() / src_lengths
            scale = 0.88 / (1.0 - mask_ratio).clamp(min=1e-6)
            x = x * scale[:, None, None]

            # Learned positional embeddings (padding_idx=1 -> valid positions are 2, 3, ..., L+2)
            non_pad_i = non_pad.to(torch.int64)
            pos_idx = torch.cumsum(non_pad_i, dim=1) * non_pad_i + PADDING_IDX
            x = x + F.embedding(pos_idx, self.embed_positions)
            x = F.layer_norm(x, (EMBED_DIM,), self.emb_ln_before_w, self.emb_ln_before_b, eps=1e-5)
            x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)

            # Proper attention padding mask (eliminates upstream ONNX batch-partner padding leakage)
            has_pad = bool(pad_mask.any().item())
            attn_mask = non_pad[:, None, None, :] if has_pad else None

            # 33 Transformer layers: fp32 residual stream + LayerNorm, fp16/bf16 Linear + SDPA
            for layer in self.layers:
                h = F.layer_norm(x, (EMBED_DIM,), layer.attn_ln_w, layer.attn_ln_b, eps=1e-5).to(self.dtype)
                qkv = F.linear(h, layer.qkv_w, layer.qkv_b).view(bsz, width, 3, NUM_HEADS, HEAD_DIM)
                q = qkv[:, :, 0].transpose(1, 2)
                k = qkv[:, :, 1].transpose(1, 2)
                v = qkv[:, :, 2].transpose(1, 2)
                attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
                attn_out = attn_out.transpose(1, 2).reshape(bsz, width, EMBED_DIM)
                x = x + F.linear(attn_out, layer.out_w, layer.out_b).float()

                h = F.layer_norm(x, (EMBED_DIM,), layer.ffn_ln_w, layer.ffn_ln_b, eps=1e-5).to(self.dtype)
                h = F.gelu(F.linear(h, layer.fc1_w, layer.fc1_b), approximate="none")
                x = x + F.linear(h, layer.fc2_w, layer.fc2_b).float()

            x = F.layer_norm(x, (EMBED_DIM,), self.emb_ln_after_w, self.emb_ln_after_b, eps=1e-5)
            pool_mask = non_pad & (~tokens.eq(CLS_IDX)) & (~tokens.eq(EOS_IDX))
            x_mean = (x * pool_mask.unsqueeze(-1).float()).sum(dim=1) / lengths.unsqueeze(-1).float().clamp(min=1.0)
            logits = F.linear(x_mean, self.clf_w, self.clf_b).squeeze(-1)
            return torch.sigmoid(logits)

    _NETSOLP_CLS = NetSolPESM1b
    return NetSolPESM1b


def __getattr__(name: str):
    if name == "NetSolPESM1b":
        cls = _get_netsolp_cls()
        globals()[name] = cls
        return cls
    if name == "_NP_DTYPES":
        val = _get_np_dtypes()
        globals()[name] = val
        return val
    if name == "np":
        import numpy as np
        globals()[name] = np
        return np
    if name == "torch":
        import torch
        globals()[name] = torch
        return torch
    if name == "nn":
        import torch.nn as nn
        globals()[name] = nn
        return nn
    if name == "F":
        import torch.nn.functional as F
        globals()[name] = F
        return F
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------------------
# FASTA I/O, tokenisation, and token-budgeted batching
# ---------------------------------------------------------------------------

def read_fasta(path: Path) -> tuple[list[str], list[str]]:
    """Read FASTA preserving order and trimming sequences to MAX_LEN (1022), matching data.py."""
    sids: list[str] = []
    seqs: list[str] = []
    sid: str | None = None
    parts: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if sid is not None:
                    sids.append(sid)
                    seqs.append("".join(parts)[:MAX_LEN])
                sid = line[1:].strip()
                parts = []
            else:
                parts.append(line)
    if sid is not None:
        sids.append(sid)
        seqs.append("".join(parts)[:MAX_LEN])
    return sids, seqs


def build_lut() -> np.ndarray:
    import numpy as np

    lut = np.full(256, UNK_IDX, dtype=np.int64)
    for ch, idx in TOKEN_TO_IDX.items():
        lut[ord(ch)] = idx
    return lut


def make_batches(lens: np.ndarray, token_budget: int, max_batch: int) -> list[tuple[int, int]]:
    batches: list[tuple[int, int]] = []
    i, n = 0, len(lens)
    while i < n:
        j = i + 1
        while j < n and (j - i) < max_batch and (j + 1 - i) * (int(lens[j]) + 1) <= token_budget:
            j += 1
        batches.append((i, j))
        i = j
    return batches


def score_model(
    onnx_path: Path,
    sorted_seqs: list[str],
    sorted_lens: np.ndarray,
    batches: list[tuple[int, int]],
    lut: np.ndarray,
    device: torch.device,
    dtype: torch.dtype,
    label: str,
) -> tuple[np.ndarray, float, float]:
    import numpy as np
    import torch

    netsolp_cls = _get_netsolp_cls()
    t0 = time.time()
    model = netsolp_cls(onnx_path, device=device, dtype=dtype).eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_load = time.time() - t0

    def run_slice(i: int, j: int) -> list[torch.Tensor]:
        bsz = j - i
        width = int(sorted_lens[j - 1]) + 1
        tok = np.full((bsz, width), PADDING_IDX, dtype=np.int64)
        tok[:, 0] = CLS_IDX
        for r, k in enumerate(range(i, j)):
            ln = int(sorted_lens[k])
            if ln > 0:
                tok[r, 1 : ln + 1] = lut[np.frombuffer(sorted_seqs[k].encode("latin1"), dtype=np.uint8)]
        tok_t = torch.from_numpy(tok)
        if device.type == "cuda":
            tok_t = tok_t.pin_memory().to(device, non_blocking=True)
        lens_t = torch.from_numpy(sorted_lens[i:j]).to(device, non_blocking=device.type == "cuda")
        try:
            return [model(tok_t, lens_t)]
        except torch.cuda.OutOfMemoryError:
            if j - i == 1:
                raise
            torch.cuda.empty_cache()
            mid = (i + j) // 2
            print(f"[{label}] OOM at batch [{i},{j}) L={int(sorted_lens[j - 1])}; splitting", flush=True)
            return run_slice(i, mid) + run_slice(mid, j)

    t1 = time.time()
    out_chunks: list[torch.Tensor] = []
    with torch.inference_mode():
        for i, j in batches:
            out_chunks.extend(run_slice(i, j))
        preds = torch.cat(out_chunks, dim=0).float().cpu().numpy()

        bad = np.flatnonzero(~np.isfinite(preds))
        if len(bad):
            print(f"[{label}] recomputing {len(bad)} non-finite rows in fp32", flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            model = netsolp_cls(onnx_path, device=device, dtype=torch.float32).eval()
            for k in bad:
                preds[k] = run_slice(int(k), int(k) + 1)[0].float().cpu().numpy()[0]

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_inf = time.time() - t1

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return preds, t_load, t_inf


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fasta", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models-dir", type=Path, default=Path(os.environ.get("NETSOLP_MODELS", "./models")))
    ap.add_argument("--precision", choices=("fp16", "bf16", "fp32", "auto"), default="fp16")
    ap.add_argument("--token-budget", type=int, default=0, help="max B*(Lmax+1) tokens per batch (0 = 32768 GPU / 4096 CPU)")
    ap.add_argument("--max-batch", type=int, default=256)
    ap.add_argument("--cpu", action="store_true", help="force CPU execution")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0 = PyTorch/OMP default)")
    ap.add_argument("--require-gpu", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    sids, seqs = read_fasta(args.fasta)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not sids:
        tmp = args.out.with_name(args.out.name + f".tmp.{os.getpid()}")
        with tmp.open("w", encoding="utf-8", newline="") as handle:
            csv.writer(handle, delimiter="\t").writerow(["sid", "predicted_solubility", "predicted_usability"])
        tmp.replace(args.out)
        return 0

    import numpy as np
    import torch

    if args.require_gpu and (args.cpu or not torch.cuda.is_available()):
        raise SystemExit("CUDA unavailable; refusing CPU fallback for NetSolP")

    use_cuda = (not args.cpu) and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if device.type == "cuda":
        if args.precision == "auto":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.precision]
    else:
        if args.threads > 0:
            torch.set_num_threads(args.threads)
        cpu_bf16 = hasattr(torch.ops.mkldnn, "_is_mkldnn_bf16_supported") and torch.ops.mkldnn._is_mkldnn_bf16_supported()
        dtype = torch.bfloat16 if (args.precision == "bf16" and cpu_bf16) else torch.float32

    n = len(sids)
    raw_lens = np.fromiter((len(s) for s in seqs), dtype=np.int64, count=n)
    order = np.argsort(raw_lens, kind="stable")
    sorted_seqs = [seqs[i] for i in order]
    sorted_lens = raw_lens[order]
    token_budget = args.token_budget if args.token_budget > 0 else (32768 if device.type == "cuda" else 4096)
    batches = make_batches(sorted_lens, token_budget, args.max_batch)
    lut = build_lut()

    sol_onnx = args.models_dir / "Solubility_ESM1b_distilled_quantized.onnx"
    usa_onnx = args.models_dir / "Usability_ESM1b_distilled_quantized.onnx"

    sol_sorted, t_load_s, t_inf_s = score_model(
        sol_onnx, sorted_seqs, sorted_lens, batches, lut, device, dtype, "solubility"
    )
    usa_sorted, t_load_u, t_inf_u = score_model(
        usa_onnx, sorted_seqs, sorted_lens, batches, lut, device, dtype, "usability"
    )

    assert len(sol_sorted) == n and np.isfinite(sol_sorted).all(), "non-finite solubility predictions"
    assert len(usa_sorted) == n and np.isfinite(usa_sorted).all(), "non-finite usability predictions"

    sol = np.empty(n, dtype=np.float32)
    usa = np.empty(n, dtype=np.float32)
    sol[order] = sol_sorted
    usa[order] = usa_sorted

    tmp = args.out.with_name(args.out.name + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["sid", "predicted_solubility", "predicted_usability"])
        for sid, ps, pu in zip(sids, sol.tolist(), usa.tolist()):
            writer.writerow([sid, f"{ps:.7g}", f"{pu:.7g}"])
    tmp.replace(args.out)

    vram = (
        f" peak_alloc_gib={torch.cuda.max_memory_allocated() / 2**30:.2f}"
        f" peak_res_gib={torch.cuda.max_memory_reserved() / 2**30:.2f}"
        if device.type == "cuda"
        else ""
    )
    print(
        f"netsolp n={n} residues={int(raw_lens.sum())} batches={len(batches)} precision={dtype} "
        f"load_s={t_load_s + t_load_u:.2f} inf_s={t_inf_s + t_inf_u:.2f} total_s={time.time() - t0:.2f} "
        f"seq_per_s={n / max(t_inf_s + t_inf_u, 1e-9):.1f}{vram}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
