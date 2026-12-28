#!/usr/bin/env python
"""Fast ESMC-MonoYield predictor (ESMC-6B + 5-fold LoRA r=4 + MLP head).

Drop-in replacement for monoyield_run.py (same TSV schema and truncation/ensemble semantics),
eliminating upstream and first-gen bottlenecks:
  * Standalone pure-PyTorch ESMC encoder + 33-token AA LUT tokenizer + direct local safetensors
    shard loader: zero transformers, huggingface_hub, xformers, peft, or training-module imports
    on the fast path (eliminates 45-125 s of Ceph/NFS Python import overhead and variance)
  * Verified native bf16 serving snapshot auto-discovery (halves checkpoint bytes to 12.4 GB and
    skips F32->bf16 cast, with strict serving_provenance.json validation and fallback)
  * Native FlashAttention-2 varlen unpadded execution on Ampere+ GPUs (sm_80+): zero padding
    compute across all 80 layers, exact fp32 RoPE (pure-PyTorch or Triton), and precomputed
    cu_seqlens/max_seqlen on CPU (eliminates 80x .item() CUDA syncs per forward pass)
  * 5-fold lockstep stacked-LoRA inference: runs all 5 folds in one pass over the 80 shared base
    layers with batched bmm LoRA adapters (5, T, D) @ (5, D, 4) @ (5, 4, D) and batched 5-fold MLP
    heads (with OOM split/fold fallback)
  * Unpadded direct fp32 index_add_ pooling (no pad_input roundtrip), deduplication, and single
    end-of-run GPU->CPU sync

Output TSV: key, log10_yield, sd_log10_yield, yield_mgl
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

BASE_MODEL = "biohub/ESMC-6B"
BASE_REVISION = "45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a"
DEFAULT_BF16_SNAPSHOT = os.environ.get("MONOYIELD_BF16_SNAPSHOT", "")
_PINNED_DEFAULT_BF16_SHA256SUMS = "7a7db6835c0b2b8b3597faeac69d662440ae314ce8f21ec4f066bd9cb4ea8510"
_PINNED_DEFAULT_BF16_CONFIG_SHA256 = "c5566fab6a17fd674141331fe75de917b7904d99fb7a410d2b1593c21e576913"
_PINNED_DEFAULT_BF16_INDEX_SHA256 = "ede3223de9d7bd5a7ae23e923100f28361d0895b27883fae1c00e48b341abf28"
FOLDS = ["group_1", "group_2", "group_3", "group_4", "group_5"]

# Exact ESMC character vocabulary (matches biohub/ESMC-6B tokenizer.json).
_ESMC_SEQUENCE_VOCAB = (
    "<cls>",  # 0
    "<pad>",  # 1
    "<eos>",  # 2
    "<unk>",  # 3
    "L",      # 4
    "A",      # 5
    "G",      # 6
    "V",      # 7
    "S",      # 8
    "E",      # 9
    "R",      # 10
    "T",      # 11
    "I",      # 12
    "D",      # 13
    "P",      # 14
    "K",      # 15
    "Q",      # 16
    "N",      # 17
    "F",      # 18
    "Y",      # 19
    "M",      # 20
    "H",      # 21
    "W",      # 22
    "C",      # 23
    "X",      # 24
    "B",      # 25
    "U",      # 26
    "Z",      # 27
    "O",      # 28
    ".",      # 29
    "-",      # 30
    "|",      # 31
    "<mask>", # 32
)
_ESMC_CHAR_TO_ID = {tok: idx for idx, tok in enumerate(_ESMC_SEQUENCE_VOCAB) if len(tok) == 1}
_ESMC_CLS_ID = 0
_ESMC_PAD_ID = 1
_ESMC_EOS_ID = 2
_ESMC_UNK_ID = 3
_ESMC_SPECIAL_SET = frozenset((_ESMC_CLS_ID, _ESMC_PAD_ID, _ESMC_EOS_ID))

_FLASH_ATTN_FUNC = None
_TRITON_ROTARY_FUNC = None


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


def _checkpoint_path(model_dir: str, folder: str, checkpoint_name: str = "best_model.pt") -> str:
    """Resolve training-layout or released flat-layout MonoYield adapter checkpoint."""
    p = os.path.join(model_dir, folder, checkpoint_name)
    if os.path.exists(p):
        return p
    m = re.search(r"(\d+)$", folder)
    if m:
        flat = os.path.join(model_dir, f"{os.path.basename(os.path.normpath(model_dir))}_{m.group(1)}.pt")
        if os.path.exists(flat):
            return flat
    return p


def _infer_hidden_size(sd: dict, model_name: str) -> int:
    head_w = sd.get("regression_head.net.0.weight")
    if head_w is not None and head_w.ndim == 2:
        return int(head_w.shape[1])
    name = model_name.lower()
    if "6b" in name:
        return 2560
    if "600m" in name:
        return 1152
    if "300m" in name:
        return 960
    raise ValueError(f"Cannot infer ESMC hidden size for {model_name!r}")


def _tokenize_esmc_fast(unique_seqs: list[str], max_length: int, model_name: str, model_revision: str | None):
    """Exact character-level ESMC tokenization without importing transformers/tokenizers."""
    import torch

    use_fast = ("esmc" in model_name.lower()) and int(max_length) >= 2 and all("<" not in s for s in unique_seqs)
    if use_fast:
        char_map = _ESMC_CHAR_TO_ID
        unk = _ESMC_UNK_ID
        cls_id = _ESMC_CLS_ID
        eos_id = _ESMC_EOS_ID
        body_max = max(0, int(max_length) - 2)
        enc_ids = [
            torch.tensor([cls_id, *(char_map.get(ch, unk) for ch in seq[:body_max]), eos_id], dtype=torch.long)
            for seq in unique_seqs
        ]
        return enc_ids, _ESMC_PAD_ID, set(_ESMC_SPECIAL_SET)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=model_revision, trust_remote_code=True)
    special_set = {
        tok_id
        for tok_id in (
            tokenizer.pad_token_id,
            tokenizer.cls_token_id,
            tokenizer.eos_token_id,
            tokenizer.bos_token_id,
            tokenizer.sep_token_id,
        )
        if tok_id is not None
    }
    pad_id = int(tokenizer.pad_token_id)
    enc_all = tokenizer(
        unique_seqs,
        padding=False,
        truncation=True,
        max_length=max_length,
        return_tensors=None,
    )
    enc_ids = [torch.tensor(ids, dtype=torch.long) for ids in enc_all["input_ids"]]
    return enc_ids, pad_id, special_set


def make_batches_desc(lengths: list[int], token_budget: int, max_batch: int, unpadded: bool = False) -> list[tuple[int, int]]:
    """Partition descending-sorted lengths into batches.
    When unpadded=True (FlashAttention-2 varlen), budget is sum of actual tokens; otherwise B * max_len."""
    out: list[tuple[int, int]] = []
    i, n = 0, len(lengths)
    while i < n:
        if unpadded:
            tok_sum = lengths[i]
            j = i + 1
            while j < n and (j + 1 - i) <= max_batch and tok_sum + lengths[j] <= token_budget:
                tok_sum += lengths[j]
                j += 1
        else:
            width = lengths[i]
            j = i + 1
            while j < n and (j + 1 - i) <= max_batch and (j + 1 - i) * width <= token_budget:
                j += 1
        out.append((i, j))
        i = j
    return out


def _get_flash_attn_varlen():
    global _FLASH_ATTN_FUNC
    if _FLASH_ATTN_FUNC is None:
        from flash_attn import flash_attn_varlen_qkvpacked_func

        _FLASH_ATTN_FUNC = flash_attn_varlen_qkvpacked_func
    return _FLASH_ATTN_FUNC


def _get_triton_rotary():
    global _TRITON_ROTARY_FUNC
    if _TRITON_ROTARY_FUNC is None:
        from flash_attn.ops.triton.rotary import apply_rotary

        _TRITON_ROTARY_FUNC = apply_rotary
    return _TRITON_ROTARY_FUNC


def _rope_mode() -> str:
    env = os.environ.get("ENZO_MONOYIELD_ROPE", "triton").strip().lower()
    if env == "triton":
        try:
            _get_triton_rotary()
            return "triton"
        except Exception:
            return "torch"
    return env


def _can_use_flash_attn(device, dtype) -> bool:
    import torch

    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return False
    major, _minor = torch.cuda.get_device_capability(device)
    if major < 8:
        return False
    try:
        _get_flash_attn_varlen()
        return True
    except Exception:
        return False


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_bf16_snapshot(
    snap_dir: Path,
    model_name: str,
    model_revision: str | None,
    dtype,
    *,
    require_pinned_default: bool = False,
) -> tuple[Path, dict[str, str]]:
    import torch

    prov_path = snap_dir / "serving_provenance.json"
    if not prov_path.is_file():
        raise ValueError(f"MonoYield serving snapshot is missing serving_provenance.json: {snap_dir}")
    provenance = json.loads(prov_path.read_text())
    if (
        dtype != torch.bfloat16
        or provenance.get("revision") != model_revision
        or provenance.get("dtype") != "bfloat16"
        or provenance.get("model") != model_name
    ):
        raise ValueError("MonoYield serving snapshot does not match the requested model, revision and dtype")
    index_path = snap_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise ValueError("MonoYield serving snapshot is missing its weight index")
    config_path = snap_dir / "config.json"
    if not config_path.is_file():
        raise ValueError("MonoYield serving snapshot is missing config.json")
    sums_path = snap_dir / "SHA256SUMS.json"
    if not sums_path.is_file():
        raise ValueError("MonoYield serving snapshot is missing SHA256SUMS.json")
    is_pinned_default = require_pinned_default or (
        snap_dir.resolve() == Path(DEFAULT_BF16_SNAPSHOT).resolve()
    )
    if is_pinned_default:
        if _sha256_file(sums_path) != _PINNED_DEFAULT_BF16_SHA256SUMS:
            raise ValueError("Default MonoYield serving snapshot SHA256SUMS.json digest mismatch")
        if _sha256_file(config_path) != _PINNED_DEFAULT_BF16_CONFIG_SHA256:
            raise ValueError("Default MonoYield serving snapshot config.json digest mismatch")
        if _sha256_file(index_path) != _PINNED_DEFAULT_BF16_INDEX_SHA256:
            raise ValueError("Default MonoYield serving snapshot index digest mismatch")
    sums = json.loads(sums_path.read_text())
    if not isinstance(sums, dict):
        raise ValueError("MonoYield serving snapshot SHA256SUMS.json is malformed")
    for meta_name in ("config.json", "model.safetensors.index.json"):
        expected_meta = sums.get(meta_name)
        if expected_meta is None:
            if not is_pinned_default:
                raise ValueError(f"MonoYield serving snapshot SHA256SUMS.json missing {meta_name} digest")
        elif _sha256_file(snap_dir / meta_name) != expected_meta:
            raise ValueError(f"MonoYield serving snapshot {meta_name} sha256 mismatch")
    index_data = json.loads(index_path.read_text())
    needed_shards = set(index_data.get("weight_map", {}).values())
    if not needed_shards:
        raise ValueError("MonoYield serving snapshot weight_map is empty")
    missing_hashes = [s for s in sorted(needed_shards) if not isinstance(sums.get(s), str) or not sums[s]]
    if missing_hashes:
        raise ValueError(f"MonoYield serving snapshot SHA256SUMS.json missing shard digests: {missing_hashes[:3]}")
    return snap_dir, {s: sums[s] for s in needed_shards}


def _resolve_local_snapshot(
    model_name: str, model_revision: str | None, dtype
) -> tuple[Path | None, bool, dict[str, str] | None]:
    """Resolve local ESMC safetensors snapshot without importing huggingface_hub.
    Returns (snapshot_dir_or_None, explicit_serving_snapshot, expected_shard_sha256_map)."""
    import torch

    env_val = os.environ.get("ENZO_MONOYIELD_BF16_SNAPSHOT")
    if env_val is not None:
        cleaned = env_val.strip()
        if cleaned and cleaned.lower() not in ("0", "false", "off", "none"):
            snap, shard_shas = _validate_bf16_snapshot(Path(cleaned), model_name, model_revision, dtype)
            return snap, True, shard_shas
    elif dtype == torch.bfloat16 and model_name == BASE_MODEL and model_revision == BASE_REVISION:
        default_dir = Path(DEFAULT_BF16_SNAPSHOT)
        if (default_dir / "serving_provenance.json").is_file():
            try:
                snap, shard_shas = _validate_bf16_snapshot(
                    default_dir, model_name, model_revision, dtype, require_pinned_default=True
                )
                return snap, False, shard_shas
            except ValueError:
                pass

    # Local directory passed directly as model_name
    direct = Path(model_name)
    if (direct / "model.safetensors.index.json").is_file():
        return direct, False, None

    if not model_revision:
        return None, False, None

    repo_folder = "models--" + model_name.replace("/", "--")
    roots: list[Path] = []
    for var in ("MONOYIELD_BASE", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        v = os.environ.get(var)
        if v:
            roots.append(Path(v))
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        roots.append(Path(hf_home) / "hub")
        roots.append(Path(hf_home))
    for _r in os.environ.get("MONOYIELD_CACHE_ROOTS", "").split(os.pathsep):
        if _r:
            roots.append(Path(_r))
    roots.append(Path("/var/tmp/hf_cache/hub"))

    seen: set[Path] = set()
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        cand = root / repo_folder / "snapshots" / model_revision
        if (cand / "model.safetensors.index.json").is_file():
            return cand, False, None
    return None, False, None


def _build_standalone_esmc_classes():
    """Construct standalone pure-PyTorch ESMC classes matching HF ESMCModel state_dict and math."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def _swiglu_hidden_dim(expansion_ratio: float, d_model: int) -> int:
        return int(((expansion_ratio * d_model) + 255) // 256 * 256)

    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    class _RotaryEmbedding(nn.Module):
        def __init__(self, dim: int, base: float = 10000.0):
            super().__init__()
            self.dim = dim
            self.base = base
            self._seq_len_cached = 0
            self._cos_cached: torch.Tensor | None = None
            self._sin_cached: torch.Tensor | None = None
            self.reset_parameters()

        def _compute_inv_freq(self, device=None) -> torch.Tensor:
            return 1.0 / (self.base ** (torch.arange(0, self.dim, 2, device=device, dtype=torch.float32) / self.dim))

        def reset_parameters(self, device=None):
            self.register_buffer("inv_freq", self._compute_inv_freq(device=device), persistent=False)
            self._seq_len_cached = 0
            self._cos_cached = None
            self._sin_cached = None

        def _update_cos_sin_cache(self, seqlen: int, device, dtype):
            if self.inv_freq.is_meta or self.inv_freq.device != device:
                self.reset_parameters(device=device)
            if (
                seqlen > self._seq_len_cached
                or self._cos_cached is None
                or self._cos_cached.device != device
                or self._cos_cached.dtype != dtype
            ):
                self._seq_len_cached = seqlen
                t = torch.arange(seqlen, device=device, dtype=torch.float32)
                freqs = torch.outer(t, self.inv_freq.to(torch.float32))
                self._cos_cached = torch.cos(freqs).to(dtype)
                self._sin_cached = torch.sin(freqs).to(dtype)

        def forward(self, q: torch.Tensor, k: torch.Tensor):
            seqlen = q.shape[1]
            self._update_cos_sin_cache(seqlen, device=q.device, dtype=q.dtype)
            cos = self._cos_cached[:seqlen].unsqueeze(1).repeat(1, 1, 2)
            sin = self._sin_cached[:seqlen].unsqueeze(1).repeat(1, 1, 2)
            return (q * cos + _rotate_half(q) * sin), (k * cos + _rotate_half(k) * sin)

    class _LayerNormLinear(nn.Module):
        def __init__(self, d_in: int, d_out: int, eps: float = 1e-5):
            super().__init__()
            self.d_in = d_in
            self.eps = eps
            self.layer_norm_weight = nn.Parameter(torch.ones(d_in))
            self.layer_norm_bias = nn.Parameter(torch.zeros(d_in))
            self.weight = nn.Parameter(torch.empty(d_out, d_in))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = F.layer_norm(x, (self.d_in,), self.layer_norm_weight, self.layer_norm_bias, self.eps)
            return F.linear(x, self.weight)

    class _LayerNormMLP(nn.Module):
        def __init__(self, hidden_size: int, ffn_hidden_size: int, eps: float = 1e-5):
            super().__init__()
            self.hidden_size = hidden_size
            self.ffn_hidden_size = ffn_hidden_size
            self.eps = eps
            self.layer_norm_weight = nn.Parameter(torch.ones(hidden_size))
            self.layer_norm_bias = nn.Parameter(torch.zeros(hidden_size))
            self.fc1_weight = nn.Parameter(torch.empty(2 * ffn_hidden_size, hidden_size))
            self.fc2_weight = nn.Parameter(torch.empty(hidden_size, ffn_hidden_size))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = F.layer_norm(x, (self.hidden_size,), self.layer_norm_weight, self.layer_norm_bias, self.eps)
            x = F.linear(x, self.fc1_weight)
            x1, x2 = x.chunk(2, dim=-1)
            return F.linear(F.silu(x1) * x2, self.fc2_weight)

    class _MultiHeadAttention(nn.Module):
        def __init__(self, d_model: int, n_heads: int):
            super().__init__()
            self.d_model = d_model
            self.n_heads = n_heads
            self.d_head = d_model // n_heads
            self.layernorm_qkv = _LayerNormLinear(d_model, d_model * 3)
            self.out_proj = nn.Linear(d_model, d_model, bias=False)
            self.q_ln = nn.LayerNorm(d_model, bias=False)
            self.k_ln = nn.LayerNorm(d_model, bias=False)
            self.rotary = _RotaryEmbedding(self.d_head)

        def _apply_rotary(self, q: torch.Tensor, k: torch.Tensor):
            q = q.unflatten(-1, (self.n_heads, self.d_head))
            k = k.unflatten(-1, (self.n_heads, self.d_head))
            q, k = self.rotary(q, k)
            return q.flatten(-2, -1), k.flatten(-2, -1)

    class _TransformerBlock(nn.Module):
        def __init__(self, d_model: int, n_heads: int, residue_scaling_factor: float):
            super().__init__()
            self.attn = _MultiHeadAttention(d_model, n_heads)
            self.ffn = _LayerNormMLP(d_model, _swiglu_hidden_dim(8 / 3, d_model))
            self.scaling_factor = residue_scaling_factor

    class _TransformerStack(nn.Module):
        def __init__(self, d_model: int, n_heads: int, n_layers: int):
            super().__init__()
            scale = math.sqrt(n_layers / 36)
            self.blocks = nn.ModuleList([_TransformerBlock(d_model, n_heads, scale) for _ in range(n_layers)])
            self.norm = nn.LayerNorm(d_model, bias=False)

    class _StandaloneESMCModel(nn.Module):
        def __init__(self, vocab_size: int, d_model: int, n_heads: int, n_layers: int):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, d_model)
            self.transformer = _TransformerStack(d_model, n_heads, n_layers)

    return _StandaloneESMCModel


def _load_esmc_base_fast(model_name: str, model_revision: str | None, dtype, device, use_flash_attn: bool):
    """Load bare ESMC encoder directly from local safetensors shards onto meta->device with zero
    transformers/huggingface_hub/xformers imports; falls back cleanly to AutoModel if unavailable."""
    import torch

    snap_dir, explicit_serving, shard_shas = _resolve_local_snapshot(model_name, model_revision, dtype)
    if snap_dir is not None:
        try:
            from safetensors import safe_open

            cfg = json.loads((snap_dir / "config.json").read_text())
            if cfg.get("model_type") != "esmc":
                raise ValueError(f"Unsupported model_type for standalone ESMC loader: {cfg.get('model_type')!r}")

            esmc_cls = _build_standalone_esmc_classes()
            with torch.device("meta"):
                model = esmc_cls(
                    vocab_size=int(cfg["vocab_size"]),
                    d_model=int(cfg["d_model"]),
                    n_heads=int(cfg["n_heads"]),
                    n_layers=int(cfg["n_layers"]),
                )
            expected = set(model.state_dict().keys())

            weight_map = json.loads((snap_dir / "model.safetensors.index.json").read_text())["weight_map"]
            by_shard: dict[str, list[tuple[str, str]]] = {}
            for raw_k, shard_name in weight_map.items():
                if raw_k.endswith("._extra_state"):
                    continue
                target_k = raw_k[5:] if raw_k.startswith("esmc.") else raw_k
                if target_k in expected:
                    by_shard.setdefault(shard_name, []).append((raw_k, target_k))

            def _verify_shard_sha(shard_name: str, shard_path: Path) -> None:
                if shard_shas is not None:
                    expected_sha = shard_shas.get(shard_name)
                    if not expected_sha or _sha256_file(shard_path) != expected_sha:
                        raise ValueError(f"MonoYield serving snapshot shard sha256 mismatch: {shard_path}")

            direct_cuda = (
                device.type == "cuda"
                and os.environ.get("ENZO_MONOYIELD_DIRECT_CUDA_LOAD", "0").strip() == "1"
            )
            sd: dict[str, torch.Tensor] = {}
            if direct_cuda:
                dev_str = f"cuda:{device.index or 0}"
                for shard_name, pairs in by_shard.items():
                    shard_path = snap_dir / shard_name
                    _verify_shard_sha(shard_name, shard_path)
                    with safe_open(str(shard_path), framework="pt", device=dev_str) as sf:
                        for raw_k, target_k in pairs:
                            t = sf.get_tensor(raw_k)
                            if torch.is_floating_point(t) and t.dtype != dtype:
                                t = t.to(dtype=dtype)
                            sd[target_k] = t
            else:
                def _read_shard(item: tuple[str, list[tuple[str, str]]]) -> dict[str, torch.Tensor]:
                    shard_name, pairs = item
                    shard_path = snap_dir / shard_name
                    _verify_shard_sha(shard_name, shard_path)
                    local_sd: dict[str, torch.Tensor] = {}
                    with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
                        for raw_k, target_k in pairs:
                            t = sf.get_tensor(raw_k)
                            if torch.is_floating_point(t) and t.dtype != dtype:
                                t = t.to(dtype=dtype)
                            local_sd[target_k] = t
                    return local_sd

                workers = min(6, max(1, len(by_shard)))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = [pool.submit(_read_shard, item) for item in by_shard.items()]
                    for fut in as_completed(futs):
                        part = fut.result()
                        for k, t in part.items():
                            sd[k] = t.to(device=device, non_blocking=(device.type == "cuda"))
                        part.clear()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)

            model.load_state_dict(sd, strict=True, assign=True)
            del sd
            for block in model.transformer.blocks:
                block.attn.rotary.reset_parameters(device=device)
            return model.eval().requires_grad_(False)
        except Exception as exc:
            if explicit_serving:
                raise
            print(f"[monoyield_fast] direct safetensors load fallback: {exc}", file=sys.stderr, flush=True)

    from transformers import AutoModel

    attn_impl = "flash_attention_2" if use_flash_attn else "sdpa"
    load_kwargs = {
        "revision": model_revision,
        "trust_remote_code": True,
        "attn_implementation": attn_impl,
    }
    try:
        model = AutoModel.from_pretrained(model_name, dtype=dtype, **load_kwargs)
    except TypeError:
        model = AutoModel.from_pretrained(model_name, torch_dtype=dtype, **load_kwargs)
    if dtype != torch.float32:
        model = model.to(dtype=dtype)
    return model.to(device).eval().requires_grad_(False)


def stack_fold_adapters(
    fold_sds: list[dict],
    n_layers: int,
    lora_r: int,
    lora_alpha: int,
    dtype,
    device,
) -> dict:
    """Stack K folds' LoRA out_proj A/B matrices and MLP head weights onto device for batched bmm execution."""
    import torch

    lora_a_t = []
    lora_b_t = []
    for li in range(n_layers):
        ka = f"esm.base_model.model.transformer.blocks.{li}.attn.out_proj.lora_A.default.weight"
        kb = f"esm.base_model.model.transformer.blocks.{li}.attn.out_proj.lora_B.default.weight"
        lora_a_t.append(
            torch.stack([sd[ka].to(dtype=dtype).t() for sd in fold_sds], dim=0).contiguous().to(device)
        )
        lora_b_t.append(
            torch.stack([sd[kb].to(dtype=dtype).t() for sd in fold_sds], dim=0).contiguous().to(device)
        )

    h_w0_t = torch.stack(
        [sd["regression_head.net.0.weight"].to(dtype=dtype).t() for sd in fold_sds], dim=0
    ).contiguous().to(device)
    h_b0 = torch.stack(
        [sd["regression_head.net.0.bias"].to(dtype=dtype) for sd in fold_sds], dim=0
    ).unsqueeze(1).contiguous().to(device)
    h_w2_t = torch.stack(
        [sd["regression_head.net.2.weight"].to(dtype=dtype).t() for sd in fold_sds], dim=0
    ).contiguous().to(device)
    h_b2 = torch.stack(
        [sd["regression_head.net.2.bias"].to(dtype=dtype) for sd in fold_sds], dim=0
    ).contiguous().to(device)

    return {
        "k": len(fold_sds),
        "scale": float(lora_alpha) / float(lora_r),
        "lora_a_t": lora_a_t,
        "lora_b_t": lora_b_t,
        "h_w0_t": h_w0_t,
        "h_b0": h_b0,
        "h_w2_t": h_w2_t,
        "h_b2": h_b2,
    }


def _slice_adapters(adapters: dict, fi: int) -> dict:
    return {
        "k": 1,
        "scale": adapters["scale"],
        "lora_a_t": [t[fi : fi + 1] for t in adapters["lora_a_t"]],
        "lora_b_t": [t[fi : fi + 1] for t in adapters["lora_b_t"]],
        "h_w0_t": adapters["h_w0_t"][fi : fi + 1],
        "h_b0": adapters["h_b0"][fi : fi + 1],
        "h_w2_t": adapters["h_w2_t"][fi : fi + 1],
        "h_b2": adapters["h_b2"][fi : fi + 1],
    }


def _varlen_cos_sin_fp32(rotary, cu_seqlens_k, max_seqlen: int, total_tokens: int, device, dtype):
    """Precompute per-token fp32 (cos, sin) tables matching _TritonRotaryEmbedding (bf16 cache -> fp32)."""
    import torch

    rotary._update_cos_sin_cache(max_seqlen, device=device, dtype=dtype)
    seqlens = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).to(torch.long)
    starts = torch.repeat_interleave(cu_seqlens_k[:-1].to(torch.long), seqlens)
    pos_ids = torch.arange(total_tokens, device=device, dtype=torch.long) - starts
    cos_f = rotary._cos_cached.index_select(0, pos_ids).unsqueeze(1).float()
    sin_f = rotary._sin_cached.index_select(0, pos_ids).unsqueeze(1).float()
    return cos_f, sin_f


def forward_lockstep_flash(
    base_model,
    adapters: dict,
    ids_flat,
    cu_seqlens_k,
    max_seqlen: int,
    res_indices,
    res_seq_idx,
    denom,
    n_seqs: int,
):
    """Run all K folds in lockstep on unpadded varlen tokens via FlashAttention-2 + exact fp32 RoPE.
    Zero padding tokens, zero per-layer .item() syncs, zero pad_input roundtrip. Returns (K, n_seqs) tensor."""
    import torch
    import torch.nn.functional as F

    k_folds = adapters["k"]
    scale = adapters["scale"]
    lora_a_t = adapters["lora_a_t"]
    lora_b_t = adapters["lora_b_t"]

    x0 = base_model.embed(ids_flat)  # (T, D)
    t_len, d_model = x0.shape
    kt = k_folds * t_len
    x = x0.unsqueeze(0).expand(k_folds, t_len, d_model).reshape(kt, d_model).contiguous()
    del x0

    blocks = base_model.transformer.blocks
    if blocks:
        flash_varlen = _get_flash_attn_varlen()
        use_triton_rope = _rope_mode() == "triton"
        if use_triton_rope:
            apply_triton_rotary = _get_triton_rotary()
            rot0 = blocks[0].attn.rotary
            rot0._update_cos_sin_cache(max_seqlen, device=x.device, dtype=x.dtype)
            cos_c, sin_c = rot0._cos_cached, rot0._sin_cached
            cos_f = sin_f = None
        else:
            apply_triton_rotary = None
            cos_c = sin_c = None
            cos_f, sin_f = _varlen_cos_sin_fp32(
                blocks[0].attn.rotary, cu_seqlens_k, max_seqlen, kt, x.device, x.dtype
            )

        for li, block in enumerate(blocks):
            attn = block.attn
            qkv = attn.layernorm_qkv(x)
            q, k, v = torch.chunk(qkv, 3, dim=-1)
            q = attn.q_ln(q).to(q.dtype)
            k = attn.k_ln(k).to(q.dtype)
            if use_triton_rope:
                qkv_packed = torch.stack([q, k, v], dim=1).view(kt, 3, attn.n_heads, attn.d_head)
                apply_triton_rotary(
                    qkv_packed[:, 0], cos_c, sin_c, cu_seqlens=cu_seqlens_k, max_seqlen=max_seqlen, inplace=True
                )
                apply_triton_rotary(
                    qkv_packed[:, 1], cos_c, sin_c, cu_seqlens=cu_seqlens_k, max_seqlen=max_seqlen, inplace=True
                )
            else:
                q0, q1 = q.view(kt, attn.n_heads, attn.d_head).float().chunk(2, dim=-1)
                k0, k1 = k.view(kt, attn.n_heads, attn.d_head).float().chunk(2, dim=-1)
                q_rot = torch.cat((q0 * cos_f - q1 * sin_f, q0 * sin_f + q1 * cos_f), dim=-1).to(q.dtype)
                k_rot = torch.cat((k0 * cos_f - k1 * sin_f, k0 * sin_f + k1 * cos_f), dim=-1).to(k.dtype)
                v_h = v.view(kt, attn.n_heads, attn.d_head)
                qkv_packed = torch.stack((q_rot, k_rot, v_h), dim=1)
            ctx = flash_varlen(
                qkv_packed, cu_seqlens_k, max_seqlen, softmax_scale=attn.d_head**-0.5
            ).reshape(kt, d_model)
            base_out = attn.out_proj(ctx)
            lora_out = torch.bmm(torch.bmm(ctx.view(k_folds, t_len, d_model), lora_a_t[li]), lora_b_t[li]).view(
                kt, d_model
            )
            x = x + (base_out + lora_out * scale) / block.scaling_factor
            x = x + block.ffn(x) / block.scaling_factor

    x = base_model.transformer.norm(x).view(k_folds, t_len, d_model)
    # Accumulate in fp32 so bf16 index_add_ cannot saturate for sequences >256 aa.
    pooled = torch.zeros((k_folds, n_seqs, d_model), device=x.device, dtype=torch.float32)
    pooled.index_add_(1, res_seq_idx, x[:, res_indices].float())
    pooled = (pooled / denom.float()).to(dtype=x.dtype)

    h1 = F.relu(torch.bmm(pooled, adapters["h_w0_t"]) + adapters["h_b0"])
    return torch.bmm(h1, adapters["h_w2_t"]).squeeze(-1) + adapters["h_b2"]


def forward_lockstep_sdpa(
    base_model,
    adapters: dict,
    input_ids,
    attention_mask,
    residue_mask,
):
    """Run all K folds in lockstep on padded tensors via pure-PyTorch SDPA (CPU / pre-Ampere fallback).
    Returns (K, B) tensor."""
    import torch
    import torch.nn.functional as F

    k_folds = adapters["k"]
    scale = adapters["scale"]
    lora_a_t = adapters["lora_a_t"]
    lora_b_t = adapters["lora_b_t"]

    bsz, seq_len = input_ids.shape
    bool_mask = attention_mask.bool()
    if bool_mask.all():
        seq_id_k = None
    else:
        seq_id = bool_mask.to(torch.long) - 1
        seq_id_k = seq_id.unsqueeze(0).expand(k_folds, bsz, seq_len).reshape(k_folds * bsz, seq_len)

    x0 = base_model.embed(input_ids)  # (B, L, D)
    d_model = x0.shape[-1]
    kb = k_folds * bsz
    x = x0.unsqueeze(0).expand(k_folds, bsz, seq_len, d_model).reshape(kb, seq_len, d_model).contiguous()
    del x0

    attn_mask = None if seq_id_k is None else (seq_id_k.unsqueeze(-1) == seq_id_k.unsqueeze(-2)).unsqueeze(1)

    for li, block in enumerate(base_model.transformer.blocks):
        attn = block.attn
        qkv = attn.layernorm_qkv(x)
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        q = attn.q_ln(q).to(q.dtype)
        k = attn.k_ln(k).to(q.dtype)
        q, k = attn._apply_rotary(q, k)
        q4 = q.view(kb, seq_len, attn.n_heads, attn.d_head).transpose(1, 2)
        k4 = k.view(kb, seq_len, attn.n_heads, attn.d_head).transpose(1, 2)
        v4 = v.view(kb, seq_len, attn.n_heads, attn.d_head).transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q4, k4, v4, attn_mask).transpose(1, 2).reshape(kb, seq_len, d_model)
        base_out = attn.out_proj(ctx)
        lora_out = torch.bmm(
            torch.bmm(ctx.view(k_folds, bsz * seq_len, d_model), lora_a_t[li]), lora_b_t[li]
        ).view(kb, seq_len, d_model)
        x = x + (base_out + lora_out * scale) / block.scaling_factor
        x = x + block.ffn(x) / block.scaling_factor

    x = base_model.transformer.norm(x).view(k_folds, bsz, seq_len, d_model)
    m = residue_mask.unsqueeze(0).unsqueeze(-1).float()
    denom = m.sum(dim=2).clamp(min=1)
    pooled = ((x.float() * m).sum(dim=2) / denom).to(dtype=x.dtype)

    h1 = F.relu(torch.bmm(pooled, adapters["h_w0_t"]) + adapters["h_b0"])
    return torch.bmm(h1, adapters["h_w2_t"]).squeeze(-1) + adapters["h_b2"]


def _build_flash_batch(idxs: list[int], enc_ids: list, special_set: set[int], k_folds: int, pin: bool):
    import torch

    seqs = [enc_ids[i] for i in idxs]
    seqlens = [len(t) for t in seqs]
    max_seqlen = max(seqlens)
    ids_flat = torch.cat(seqs, dim=0)

    seqlens_k = torch.tensor(seqlens * k_folds, dtype=torch.int32)
    cu_seqlens_k = torch.zeros(len(seqlens_k) + 1, dtype=torch.int32)
    torch.cumsum(seqlens_k, dim=0, out=cu_seqlens_k[1:])

    res_mask = torch.ones_like(ids_flat, dtype=torch.bool)
    for sid in special_set:
        res_mask &= ids_flat != sid
    seq_idx = torch.repeat_interleave(torch.arange(len(idxs), dtype=torch.long), torch.tensor(seqlens, dtype=torch.long))
    res_indices = torch.nonzero(res_mask, as_tuple=False).squeeze(-1)
    res_seq_idx = seq_idx[res_indices]
    counts = torch.bincount(res_seq_idx, minlength=len(idxs)).clamp(min=1).to(torch.float32).view(1, len(idxs), 1)

    if pin:
        ids_flat = ids_flat.pin_memory()
        cu_seqlens_k = cu_seqlens_k.pin_memory()
        res_indices = res_indices.pin_memory()
        res_seq_idx = res_seq_idx.pin_memory()
        counts = counts.pin_memory()
    return (idxs, ids_flat, cu_seqlens_k, max_seqlen, res_indices, res_seq_idx, counts)


def _build_sdpa_batch(idxs: list[int], enc_ids: list, pad_id: int, special_set: set[int], pin: bool):
    import torch

    seqs = [enc_ids[i] for i in idxs]
    ids_b = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=pad_id)
    mask_b = (ids_b != pad_id).long()
    rm_b = mask_b.bool()
    for sid in special_set:
        rm_b &= ids_b != sid
    if pin:
        ids_b = ids_b.pin_memory()
        mask_b = mask_b.pin_memory()
        rm_b = rm_b.pin_memory()
    return (idxs, ids_b, mask_b, rm_b)


def _run_batch_with_oom_fallback(
    base_model,
    adapters: dict,
    idxs: list[int],
    enc_ids: list,
    pad_id: int,
    special_set: set[int],
    use_flash: bool,
    device,
):
    """Run one micro-batch across all K folds; splits on OOM, and falls back to 1-fold-at-a-time for B=1 OOM."""
    import torch

    k_folds = adapters["k"]
    pin = device.type == "cuda"
    nb = pin
    try:
        if use_flash:
            _, ids_flat, cu_k, max_sl, res_idx, res_sidx, denom = _build_flash_batch(
                idxs, enc_ids, special_set, k_folds, pin
            )
            return forward_lockstep_flash(
                base_model,
                adapters,
                ids_flat.to(device, non_blocking=nb),
                cu_k.to(device, non_blocking=nb),
                max_sl,
                res_idx.to(device, non_blocking=nb),
                res_sidx.to(device, non_blocking=nb),
                denom.to(device, non_blocking=nb),
                len(idxs),
            )
        _, ids_b, mask_b, rm_b = _build_sdpa_batch(idxs, enc_ids, pad_id, special_set, pin)
        return forward_lockstep_sdpa(
            base_model,
            adapters,
            ids_b.to(device, non_blocking=nb),
            mask_b.to(device, non_blocking=nb),
            rm_b.to(device, non_blocking=nb),
        )
    except torch.OutOfMemoryError:
        if len(idxs) <= 1 and k_folds <= 1:
            raise
    # Retry outside the except block so the failed forward's traceback frames and GPU activations are released first.
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if len(idxs) > 1:
        half = len(idxs) // 2
        left = _run_batch_with_oom_fallback(
            base_model, adapters, idxs[:half], enc_ids, pad_id, special_set, use_flash, device
        )
        right = _run_batch_with_oom_fallback(
            base_model, adapters, idxs[half:], enc_ids, pad_id, special_set, use_flash, device
        )
        return torch.cat([left, right], dim=1)
    parts = [
        _run_batch_with_oom_fallback(
            base_model, _slice_adapters(adapters, fi), idxs, enc_ids, pad_id, special_set, use_flash, device
        )
        for fi in range(k_folds)
    ]
    return torch.cat(parts, dim=0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--tool", type=Path, required=True, help="the monoyield checkout")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-name", default=BASE_MODEL)
    parser.add_argument("--model-revision", default=BASE_REVISION)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--token-budget", type=int, default=16384)
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--cpu", action="store_true", help="force CPU execution")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0 = PyTorch/OMP default)")
    args = parser.parse_args()

    t_total0 = time.perf_counter()
    records = [(key, seq) for key, seq in read_fasta(args.fasta) if seq]

    rows: list[list] = []
    if records:
        t_imp0 = time.perf_counter()
        import torch

        use_cuda = (not args.cpu) and torch.cuda.is_available()
        device = torch.device("cuda:0" if use_cuda else "cpu")
        if device.type == "cuda":
            dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
            torch.cuda.set_device(device)
            torch.empty(0, device=device)
            torch.cuda.reset_peak_memory_stats(device)
        else:
            if args.threads > 0:
                torch.set_num_threads(args.threads)
            cpu_bf16 = hasattr(torch.ops.mkldnn, "_is_mkldnn_bf16_supported") and torch.ops.mkldnn._is_mkldnn_bf16_supported()
            dtype = torch.bfloat16 if (args.dtype == "bfloat16" and cpu_bf16) else torch.float32
        t_imp = time.perf_counter() - t_imp0

        model_dir = str(args.tool / "weights" / "esmc_monoyield")
        fold_sds: list[dict] = []
        base_meta: tuple | None = None
        t_ckpt0 = time.perf_counter()
        for fold in FOLDS:
            ckpt_p = _checkpoint_path(model_dir, fold, "best_model.pt")
            if not os.path.exists(ckpt_p):
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            if not bool(ckpt.get("adapter_only", False)):
                raise ValueError(f"Expected adapter_only checkpoint at {ckpt_p}")
            saved_args = ckpt.get("args", {})
            use_deltag = not bool(saved_args.get("no_deltag", False))
            if use_deltag:
                raise ValueError(f"Checkpoint {ckpt_p} requires deltaG input")
            mname = saved_args.get("model_name", args.model_name)
            sd = ckpt["model_state_dict"]
            hsize = saved_args.get("hidden_size") or _infer_hidden_size(sd, mname)
            meta = (
                mname,
                hsize,
                saved_args.get("lora_r", 4),
                saved_args.get("lora_alpha", 8),
                saved_args.get("lora_dropout", 0.05),
            )
            if base_meta is None:
                base_meta = meta
            elif meta != base_meta:
                raise ValueError(f"Fold {fold} config {meta} differs from {base_meta}")
            fold_sds.append(sd)

        assert base_meta is not None
        mname, _hsize, lora_r, lora_alpha, _lora_dropout = base_meta

        # Deduplicate and tokenize unique sequences once, then sort descending by length.
        unique_seqs = list(dict.fromkeys(seq for _k, seq in records))
        seq_to_uidx = {s: i for i, s in enumerate(unique_seqs)}
        enc_ids, pad_id, special_set = _tokenize_esmc_fast(
            unique_seqs, args.max_length, mname, args.model_revision
        )

        use_flash = _can_use_flash_attn(device, dtype)
        k_folds = len(FOLDS)
        per_fold_budget = max(args.max_length, args.token_budget // k_folds)
        order = sorted(range(len(unique_seqs)), key=lambda idx: -len(enc_ids[idx]))
        ordered_lens = [len(enc_ids[i]) for i in order]
        batch_ranges = make_batches_desc(
            ordered_lens,
            token_budget=per_fold_budget,
            max_batch=args.max_batch,
            unpadded=use_flash,
        )

        base_model = _load_esmc_base_fast(
            model_name=mname,
            model_revision=args.model_revision,
            dtype=dtype,
            device=device,
            use_flash_attn=use_flash,
        )
        adapters = stack_fold_adapters(
            fold_sds=fold_sds,
            n_layers=len(base_model.transformer.blocks),
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            dtype=dtype,
            device=device,
        )
        del fold_sds
        t_load = time.perf_counter() - t_ckpt0

        t_inf0 = time.perf_counter()
        batch_preds: list[torch.Tensor] = []
        batch_indices: list[list[int]] = []
        with torch.inference_mode():
            for start, end in batch_ranges:
                idxs = order[start:end]
                preds_kb = _run_batch_with_oom_fallback(
                    base_model, adapters, idxs, enc_ids, pad_id, special_set, use_flash, device
                )
                batch_preds.append(preds_kb)
                batch_indices.append(idxs)

        all_preds = torch.cat(batch_preds, dim=1).float().cpu().numpy()  # (K, N_unique)
        flat_order = [uidx for idxs in batch_indices for uidx in idxs]
        pred_mat = np.empty((k_folds, len(unique_seqs)), dtype=np.float32)
        pred_mat[:, flat_order] = all_preds

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        else:
            peak_gib = 0.0
        t_inf = time.perf_counter() - t_inf0

        means = np.mean(pred_mat, axis=0)
        stds = np.std(pred_mat, axis=0)
        for key, seq in records:
            uidx = seq_to_uidx[seq]
            mean_v = float(means[uidx])
            sd_v = float(stds[uidx])
            rows.append([key, mean_v, sd_v, 10.0 ** mean_v])

        print(
            f"[monoyield_fast] unique={len(unique_seqs)} batches={len(batch_ranges)} device={device} attn={'flash2' if use_flash else 'sdpa'} "
            f"rope={_rope_mode() if use_flash else 'sdpa'} lockstep_k={k_folds} dtype={str(dtype).split('.')[-1]} "
            f"import={t_imp:.2f}s load={t_load:.2f}s infer={t_inf:.2f}s "
            f"total={time.perf_counter() - t_total0:.2f}s peak_vram={peak_gib:.2f}GiB",
            file=sys.stderr,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["key", "log10_yield", "sd_log10_yield", "yield_mgl"])
        writer.writerows(rows)
    tmp.replace(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
