"""Transmembrane segments for every sequence of one FASTA chunk with TMbed, summarised per protein.

Writes OUT: key, tm_class, n_tm_helices, n_tm_strands, tm_segments.
TMbed labels each residue: H/h a transmembrane helix, B/b a transmembrane beta strand (the case gives the direction),
S a signal peptide and . anything else. A segment is a run of one label. Positions are 1-based.

TMbed runs in this process: ProtT5 embeddings come from embed_all below, and everything after the encoder is TMbed's
own `predict`. embed_all is shared with localisation_run.py and unizyme_run.py. With ENZO_PROTT5_CACHE_DIR set, the
per-residue fp16 embeddings are read from and written to that directory (in parallel / asynchronously), so whichever
of TMbed, Light Attention and UniZyme runs next on the same sequences does not run ProtT5 again. Unset, nothing is
read or written there.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import itertools
import os
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

# TMbed's batch size for its post-encoder CNN + Viterbi (tmbed.utils.make_batches). ProtT5 runs separately in
# embed_all, so a larger batch amortises TMbed's Python Viterbi loop ~10x while keeping per-protein SeqNorm exact.
BATCH_SIZE = 32000
# ProtT5 dynamic padded-token budget (len(batch) * pad_to_8(max_len + 1) <= EMBED_TOKENS); a longer sequence goes
# alone. Length-sorted descending so peak allocations happen first and OOM halves the batch cleanly.
EMBED_TOKENS = int(os.environ.get("ENZO_PROTT5_TOKENS", "12000"))
EMBED_RESIDUES = EMBED_TOKENS
ENCODER_TF32 = False
EMBEDDING_DIM = 1024
CACHE_ENV = "ENZO_PROTT5_CACHE_DIR"
NATIVE_PROTT5_BIN_ENV = "CATAPRO_FAST_BIN"
import shutil
DEFAULT_NATIVE_PROTT5_BIN = shutil.which("catapro-fast") or "catapro-fast"
NATIVE_PROTT5_MAX_TOKENS = int(os.environ.get("ENZO_PROTT5_NATIVE_MAX_TOKENS", "16384"))
# T5Encoder reads every letter outside the 20 (and X) as X.
AA_MAP = str.maketrans("BJOUZ", "XXXXX")


def read_fasta(path: Path) -> list[tuple[str, str]]:
    records, key, chunks = [], None, []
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


def segments(labels: str) -> list[tuple[str, int, int]]:
    """(kind, start, end) for every helix (H) or strand (B) run, 1-based and inclusive."""
    found, pos = [], 0
    for label, run in itertools.groupby(labels):
        length = len(list(run))
        if label.upper() in "HB":
            found.append((label.upper(), pos + 1, pos + length))
        pos += length
    return found


def summarise(labels: str) -> tuple[str, int, int, str]:
    found = segments(labels)
    helices = sum(kind == "H" for kind, _, _ in found)
    strands = sum(kind == "B" for kind, _, _ in found)
    tm_class = "Beta barrel" if strands else "Helical" if helices else "Soluble"
    return tm_class, helices, strands, " ".join(f"{kind}{start}-{end}" for kind, start, end in found)


# ProtT5 embeddings, shared with localisation_run.py and unizyme_run.py

def encoder_input(sequence: str) -> str:
    """The string ProtT5 actually reads for a sequence, so equal inputs share one embedding."""
    return sequence.upper().translate(AA_MAP)


def warn(message: str) -> None:
    print(f"prott5: {message}", file=sys.stderr, flush=True)


class EmbeddingCache:
    """Per-residue fp16 ProtT5 embeddings on disk, one file per encoder input: ROOT/ab/<sha256>.pt holding a
    (length, 1024) float16 tensor, stored only when computed in fp16 on a GPU. Files appear by atomic rename, so
    concurrent runners never read a partial file; two runners embedding the same sequence at once both write it and
    the last rename wins. Any read or write problem is a miss, never a failure."""

    def __init__(self, root: Path, model_tag: str):
        self.root, self.model_tag = Path(root), model_tag

    def path(self, key: str) -> Path:
        digest = hashlib.sha256(f"{self.model_tag}\n{key}".encode()).hexdigest()
        return self.root / digest[:2] / f"{digest}.pt"

    def get(self, key: str):
        import torch

        path = self.path(key)
        try:
            tensor = torch.load(path, map_location="cpu", weights_only=True)
        except FileNotFoundError:
            return None
        except Exception as exc:  # a torn or foreign file is a miss
            warn(f"unreadable cache entry {path}: {str(exc).splitlines()[0] if str(exc) else type(exc).__name__}")
            return None
        if not (isinstance(tensor, torch.Tensor) and tensor.dtype == torch.float16
                and tuple(tensor.shape) == (len(key), EMBEDDING_DIM)):
            warn(f"ignoring cache entry {path} of the wrong shape or type")
            return None
        if not bool(torch.isfinite(tensor).all()):
            warn(f"ignoring non-finite cache entry {path}")
            return None
        return tensor

    def put(self, key: str, tensor) -> None:
        import torch

        path = self.path(key)
        partial = path.with_name(f".{path.name}.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex}")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # clone(): a view would save the whole batch it was sliced from.
            torch.save(tensor.contiguous().clone(), partial)
            os.replace(partial, path)
        except (OSError, RuntimeError) as exc:  # torch.save reports a failed write as RuntimeError
            warn(f"could not write {path}: {exc}")
            try:
                partial.unlink(missing_ok=True)
            except OSError:
                pass


def _prott5_flex_requested() -> bool:
    return os.environ.get("ENZO_PROTT5_FLEX", "1").strip() not in {"0", "false", "False"}


def _prott5_native_requested() -> bool:
    return os.environ.get("ENZO_PROTT5_NATIVE", "1").strip() not in {"0", "false", "False"}


def _native_prott5_bin() -> str | None:
    if not _prott5_native_requested():
        return None
    candidate = os.environ.get(NATIVE_PROTT5_BIN_ENV, DEFAULT_NATIVE_PROTT5_BIN).strip()
    if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
        return candidate
    return None


def cache_from_env(model_dir: str) -> EmbeddingCache | None:
    """The cache under ENZO_PROTT5_CACHE_DIR, or None when it is unset. The key names the model and precision/backend
    recipe, so native catapro-fast, FlexAttention, and SDPA embeddings never mix, while tmbed, localisation and
    unizyme share hits."""
    root = os.environ.get(CACHE_ENV, "").strip()
    if not root:
        return None
    if _native_prott5_bin() is not None:
        recipe = f"{Path(model_dir).name} fp16_catapro_native"
    else:
        backend = "fp16_flex_wo16" if _prott5_flex_requested() else "fp16_sdpa_wo16"
        recipe = f"{Path(model_dir).name} {backend} tokens={EMBED_TOKENS}"
    return EmbeddingCache(Path(root), recipe)


def _padded_width(seq_len: int) -> int:
    # +1 for </s>, rounded up to a multiple of 8 for 16-byte SDPA mask stride alignment and Tensor Core GEMMs.
    return ((seq_len + 1 + 7) // 8) * 8


def embedding_batches(inputs: list[str], token_budget: int = EMBED_TOKENS) -> list[list[str]]:
    """Length-sorted descending dynamic padded-token batches; a sequence exceeding token_budget runs alone."""
    batches, current, width = [], [], 0
    for text in sorted(inputs, key=len, reverse=True):
        if not current:
            current = [text]
            width = _padded_width(len(text))
            continue
        if (len(current) + 1) * width <= token_budget:
            current.append(text)
        else:
            batches.append(current)
            current = [text]
            width = _padded_width(len(text))
    if current:
        batches.append(current)
    return batches


def _prepare_t5_encoder(model) -> None:
    """Fuse Q/K/V weights per encoder block (48 fewer GEMMs per batch) and drop redundant weight copies."""
    import torch

    for block in model.encoder.block:
        attn = block.layer[0].SelfAttention
        qkv = torch.cat([attn.q.weight.data, attn.k.weight.data, attn.v.weight.data], dim=0).contiguous()
        attn.register_buffer("_qkv_weight", qkv, persistent=False)
        attn.q = None
        attn.k = None
        attn.v = None


_T5_FLEX_COMPILED = None
_T5_FLEX_FAILED = False


def _prott5_flex_enabled(device) -> bool:
    if device.type != "cuda" or _T5_FLEX_FAILED:
        return False
    return _prott5_flex_requested()


def _get_t5_flex_fn():
    global _T5_FLEX_COMPILED
    if _T5_FLEX_COMPILED is None:
        import torch
        from torch.nn.attention.flex_attention import flex_attention

        _T5_FLEX_COMPILED = torch.compile(flex_attention, dynamic=True)
    return _T5_FLEX_COMPILED


def _get_t5_rel_bias_1d(model, max_width: int, device):
    import torch

    cached_off = getattr(model, "_flex_bias_offset", 0)
    cached_tbl = getattr(model, "_flex_bias_1d", None)
    if cached_tbl is not None and cached_off >= max_width and cached_tbl.device == device:
        return cached_tbl, cached_off
    first_attn = model.encoder.block[0].layer[0].SelfAttention
    rel_pos = torch.arange(-max_width, max_width + 1, device=device, dtype=torch.long)
    rel_buckets = first_attn._relative_position_bucket(
        rel_pos,
        bidirectional=True,
        num_buckets=first_attn.relative_attention_num_buckets,
        max_distance=first_attn.relative_attention_max_distance,
    )
    bias_1d = first_attn.relative_attention_bias(rel_buckets).transpose(0, 1).contiguous()
    model._flex_bias_1d = bias_1d
    model._flex_bias_offset = max_width
    return bias_1d, max_width


def _encode_t5_flex(model, input_ids, attention_mask):
    """FlexAttention T5 encoder forward with 1D relative-position bias LUT (eliminates O(B*H*L^2) pos_bias HBM reads)."""
    import torch
    import torch.nn.functional as F
    from torch.nn.attention.flex_attention import create_block_mask

    enc = model.encoder
    bsz, orig_len = input_ids.shape
    pad_len = ((orig_len + 127) // 128) * 128
    if attention_mask is None:
        mask_bool = torch.arange(pad_len, device=input_ids.device)[None, :] < orig_len
        mask_bool = mask_bool.expand(bsz, pad_len).contiguous()
    else:
        mask_bool = attention_mask.to(torch.bool)
        if pad_len > orig_len:
            mask_bool = F.pad(mask_bool, (0, pad_len - orig_len), value=False)
        else:
            mask_bool = mask_bool.contiguous()
    if pad_len > orig_len:
        input_ids = F.pad(input_ids, (0, pad_len - orig_len), value=0)

    x = enc.embed_tokens(input_ids)
    _, seq_len, d_model = x.shape
    dim = (d_model,)
    bias_1d, offset = _get_t5_rel_bias_1d(model, seq_len, x.device)
    compiled_flex = _get_t5_flex_fn()

    def score_mod(score, b, h, q_idx, kv_idx):
        return score + bias_1d[h, kv_idx - q_idx + offset]

    def mask_mod(b, h, q_idx, kv_idx):
        return mask_bool[b, kv_idx]

    bm = create_block_mask(mask_mod, B=bsz, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=x.device, BLOCK_SIZE=128)

    is_fp16 = x.dtype == torch.float16
    if is_fp16:
        max_f16 = torch.finfo(torch.float16).max
        clamp_hi = torch.tensor(max_f16 - 1000, device=x.device, dtype=x.dtype)
        clamp_max = torch.tensor(max_f16, device=x.device, dtype=x.dtype)

    for block in enc.block:
        sa_layer = block.layer[0]
        attn = sa_layer.SelfAttention
        ln0 = sa_layer.layer_norm
        h = F.rms_norm(x, dim, ln0.weight, ln0.variance_epsilon)
        q, k, v = F.linear(h, attn._qkv_weight).chunk(3, dim=-1)
        q = q.view(bsz, seq_len, attn.n_heads, attn.key_value_proj_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, attn.n_heads, attn.key_value_proj_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, attn.n_heads, attn.key_value_proj_dim).transpose(1, 2)
        attn_out = compiled_flex(q, k, v, score_mod=score_mod, block_mask=bm, scale=1.0)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, attn.inner_dim)
        x = x + attn.o(attn_out)
        if is_fp16:
            clamp_value = torch.where(torch.isinf(x).any(), clamp_hi, clamp_max)
            x = torch.clamp(x, min=-clamp_value, max=clamp_value)

        ff_layer = block.layer[1]
        ln1 = ff_layer.layer_norm
        h = F.rms_norm(x, dim, ln1.weight, ln1.variance_epsilon)
        ff = ff_layer.DenseReluDense
        if hasattr(ff, "wi"):
            h = ff.act(ff.wi(h))
        else:
            h = ff.act(ff.wi_0(h)) * ff.wi_1(h)
        if h.dtype != ff.wo.weight.dtype:
            h = h.to(ff.wo.weight.dtype)
        x = x + ff.wo(h)
        if is_fp16:
            clamp_value = torch.where(torch.isinf(x).any(), clamp_hi, clamp_max)
            x = torch.clamp(x, min=-clamp_value, max=clamp_value)

    final_ln = enc.final_layer_norm
    out = F.rms_norm(x, dim, final_ln.weight, final_ln.variance_epsilon)
    return out[:, :orig_len] if pad_len > orig_len else out


def _encode_t5(model, input_ids, attention_mask):
    """Fast version-independent T5 encoder forward: FlexAttention 1D-LUT on CUDA (with clean SDPA fallback),
    fused QKV, fused F.rms_norm, zero dropout/tuple dispatch overhead across all 24 blocks."""
    global _T5_FLEX_FAILED
    import torch
    import torch.nn.functional as F

    if _prott5_flex_enabled(input_ids.device):
        try:
            return _encode_t5_flex(model, input_ids, attention_mask)
        except torch.OutOfMemoryError:
            raise
        except Exception as exc:
            _T5_FLEX_FAILED = True
            warn(f"FlexAttention fallback to SDPA ({exc!r})")

    enc = model.encoder
    x = enc.embed_tokens(input_ids)
    bsz, seq_len, d_model = x.shape
    dim = (d_model,)

    first_attn = enc.block[0].layer[0].SelfAttention
    pos_bias = first_attn.compute_bias(seq_len, seq_len, device=x.device).to(x.dtype)
    if attention_mask is not None:
        ext_mask = (1.0 - attention_mask[:, None, None, :].to(x.dtype)) * torch.finfo(x.dtype).min
        pos_bias = pos_bias + ext_mask

    is_fp16 = x.dtype == torch.float16
    if is_fp16:
        max_f16 = torch.finfo(torch.float16).max
        clamp_hi = torch.tensor(max_f16 - 1000, device=x.device, dtype=x.dtype)
        clamp_max = torch.tensor(max_f16, device=x.device, dtype=x.dtype)

    for block in enc.block:
        sa_layer = block.layer[0]
        attn = sa_layer.SelfAttention
        ln0 = sa_layer.layer_norm
        h = F.rms_norm(x, dim, ln0.weight, ln0.variance_epsilon)
        q, k, v = F.linear(h, attn._qkv_weight).chunk(3, dim=-1)
        q = q.view(bsz, seq_len, attn.n_heads, attn.key_value_proj_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, attn.n_heads, attn.key_value_proj_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, attn.n_heads, attn.key_value_proj_dim).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=pos_bias, dropout_p=0.0, scale=1.0)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, attn.inner_dim)
        x = x + attn.o(attn_out)
        if is_fp16:
            clamp_value = torch.where(torch.isinf(x).any(), clamp_hi, clamp_max)
            x = torch.clamp(x, min=-clamp_value, max=clamp_value)

        ff_layer = block.layer[1]
        ln1 = ff_layer.layer_norm
        h = F.rms_norm(x, dim, ln1.weight, ln1.variance_epsilon)
        ff = ff_layer.DenseReluDense
        if hasattr(ff, "wi"):
            h = ff.act(ff.wi(h))
        else:
            h = ff.act(ff.wi_0(h)) * ff.wi_1(h)
        if h.dtype != ff.wo.weight.dtype:
            h = h.to(ff.wo.weight.dtype)
        x = x + ff.wo(h)
        if is_fp16:
            clamp_value = torch.where(torch.isinf(x).any(), clamp_hi, clamp_max)
            x = torch.clamp(x, min=-clamp_value, max=clamp_value)

    final_ln = enc.final_layer_norm
    return F.rms_norm(x, dim, final_ln.weight, final_ln.variance_epsilon)


def _load_t5_encoder(model_dir: str, dtype, device):
    """Load T5EncoderModel with mmap=True when pytorch_model.bin exists, keeping native fp16 (including wo) on GPU."""
    import torch
    from transformers import T5Config, T5EncoderModel

    path = Path(model_dir)
    bin_path = path / "pytorch_model.bin"
    if bin_path.is_file():
        try:
            config = T5Config.from_pretrained(str(path))
            with torch.device("meta"):
                model = T5EncoderModel(config)
            raw_sd = torch.load(str(bin_path), map_location="cpu", mmap=True, weights_only=True)
            enc_sd = {}
            for k, v in raw_sd.items():
                if k == "shared.weight" or k.startswith("encoder."):
                    enc_sd[k] = v.to(dtype=dtype) if v.dtype != dtype else v
            if "encoder.embed_tokens.weight" not in enc_sd and "shared.weight" in enc_sd:
                enc_sd["encoder.embed_tokens.weight"] = enc_sd["shared.weight"]
            model.load_state_dict(enc_sd, strict=True, assign=True)
            model.tie_weights()
            del raw_sd, enc_sd
            model = model.to(device).eval().requires_grad_(False)
            _prepare_t5_encoder(model)
            return model
        except Exception as exc:
            warn(f"mmap load fallback for {path.name}: {exc}")

    try:
        model = T5EncoderModel.from_pretrained(str(path), dtype=dtype)
    except TypeError:
        model = T5EncoderModel.from_pretrained(str(path), torch_dtype=dtype)
    # HF keeps T5DenseActDense.wo in fp32 for flan-t5-xxl 8-bit; prot_t5_xl_half is natively fp16 on disk.
    model = model.to(device=device, dtype=dtype).eval().requires_grad_(False)
    _prepare_t5_encoder(model)
    return model


class FastProtT5Encoder:
    """Standalone fast ProtT5-XL encoder (no dependency on tmbed.embed) with LUT tokenization, pinned H2D,
    fused QKV + native SDPA + F.rms_norm + native fp16 wo."""

    def __init__(self, model_dir: str, use_gpu: bool = True):
        import numpy as np
        import torch
        from transformers import T5Tokenizer

        self.use_gpu = bool(use_gpu and torch.cuda.is_available())
        self.device_ = torch.device("cuda" if self.use_gpu else "cpu")
        dtype = torch.float16 if self.use_gpu else torch.float32
        self.tokenizer = T5Tokenizer.from_pretrained(model_dir, do_lower_case=False, legacy=True)
        self.encoder_model = _load_t5_encoder(model_dir, dtype=dtype, device=self.device_)

        # Build fast 256-entry ASCII lookup table verified directly against the loaded SentencePiece tokenizer.
        lut = np.full(256, -1, dtype=np.int64)
        for ch in "ACDEFGHIKLMNPQRSTVWYX":
            ids = self.tokenizer.encode(ch, add_special_tokens=False)
            if len(ids) == 1:
                lut[ord(ch)] = ids[0]
        self._lut = lut
        self._eos_id = int(self.tokenizer.eos_token_id)
        self._pad_id = int(self.tokenizer.pad_token_id)

    def device(self):
        return self.encoder_model.device

    def to_cpu(self):
        import torch

        self.device_ = torch.device("cpu")
        self.encoder_model = self.encoder_model.to(device=self.device_, dtype=torch.float32)

    def to_cuda(self):
        import torch

        self.device_ = torch.device("cuda")
        self.encoder_model = self.encoder_model.to(device=self.device_, dtype=torch.float16)

    def _tokenize(self, sequences: list[str]):
        import numpy as np
        import torch

        bsz = len(sequences)
        max_len = max(len(s) for s in sequences)
        width = _padded_width(max_len)
        ids_np = np.full((bsz, width), self._pad_id, dtype=np.int64)
        mask_np = np.zeros((bsz, width), dtype=np.int64)
        fast_ok = True
        lut = self._lut
        eos_id = self._eos_id
        for i, seq in enumerate(sequences):
            raw = seq.encode("ascii", errors="replace")
            mapped = lut[np.frombuffer(raw, dtype=np.uint8)]
            if (mapped < 0).any():
                fast_ok = False
                break
            n = len(seq)
            ids_np[i, :n] = mapped
            ids_np[i, n] = eos_id
            mask_np[i, : n + 1] = 1

        if fast_ok:
            input_ids = torch.from_numpy(ids_np)
            attention_mask = torch.from_numpy(mask_np)
        else:
            enc = self.tokenizer.batch_encode_plus(
                [" ".join(s) for s in sequences], padding="longest", add_special_tokens=True
            )
            input_ids = torch.tensor(enc["input_ids"], dtype=torch.long)
            attention_mask = torch.tensor(enc["attention_mask"], dtype=torch.long)
            pad_extra = (-input_ids.shape[1]) % 8
            if pad_extra:
                import torch.nn.functional as F

                input_ids = F.pad(input_ids, (0, pad_extra), value=self._pad_id)
                attention_mask = F.pad(attention_mask, (0, pad_extra), value=0)

        dev = self.encoder_model.device
        if dev.type == "cuda":
            input_ids = input_ids.pin_memory().to(dev, non_blocking=True)
            attention_mask = attention_mask.pin_memory().to(dev, non_blocking=True)
        else:
            input_ids = input_ids.to(dev)
            attention_mask = attention_mask.to(dev)
        return input_ids, attention_mask

    def embed(self, sequences: list[str]):
        sequences = [encoder_input(s) for s in sequences]
        input_ids, attention_mask = self._tokenize(sequences)
        return _encode_t5(self.encoder_model, input_ids, attention_mask)


def _embed_native(encoder, sequences: list[str], device, on_cpu: set[str] | None = None):
    """Run encoder.embed with OOM batch-halving and single-sequence CPU fallback, preserving native dtype
    (float16 on GPU, float32 on CPU) to avoid redundant GPU upcasts and 2x PCIe transfers."""
    import torch
    import torch.nn.functional as F

    try:
        return encoder.embed(sequences)
    except torch.OutOfMemoryError:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if len(sequences) > 1:
        half = len(sequences) // 2
        parts = [_embed_native(encoder, part, device, on_cpu) for part in (sequences[:half], sequences[half:])]
        dtype = torch.float32 if any(p.dtype == torch.float32 for p in parts) else parts[0].dtype
        width = max(p.shape[1] for p in parts)
        return torch.cat([F.pad(p.to(device=device, dtype=dtype), (0, 0, 0, width - p.shape[1])) for p in parts])
    encoder.to_cpu()
    try:
        hidden = encoder.embed(sequences).float().to(device)
    finally:
        if device.type == "cuda":
            encoder.to_cuda()
    if on_cpu is not None:
        on_cpu.update(sequences)
    return hidden


def embed(encoder, sequences: list[str], device, on_cpu: set[str] | None = None):
    """ProtT5 embeddings as float32, padded to the longest. A batch the GPU has no room for is split in half and
    retried; a single sequence that still does not fit runs on the CPU, as TMbed does, and the encoder goes back to
    the GPU. Sequences embedded on the CPU are added to `on_cpu`."""
    return _embed_native(encoder, sequences, device, on_cpu).float()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _companion_digests(binary):
    """Fingerprint installed CataPro candidates without loading shared objects.

    The native loader may fall through from CUDA 13 to CUDA 12. Hash all
    candidates in search order, including optional deployment-specific paths.
    """
    base = Path(binary).resolve().parent
    dirs = [base, base.parent, Path.home() / ".local/share/fastbio/catapro-fast/lib"]
    if "LD_LIBRARY_PATH" in os.environ:
        dirs.extend(Path(p) for p in os.environ["LD_LIBRARY_PATH"].split(os.pathsep))
    names = ("libcatapro_cuda.so", "libcatapro_cuda_cu12.so", "libcatapro_fast.so")
    candidates = []
    override = os.environ.get("CATAPRO_CUDA_LIB")
    if override:
        # A bare soname is searched via the system loader. Require a specific
        # path for unambiguous resolution in exact mode.
        if not Path(override).is_absolute():
            raise ValueError("use an absolute CATAPRO_CUDA_LIB in exact mode")
        candidates.append(Path(override))
    candidates.extend(d / name for d in dirs for name in names if (d / name).is_file())
    candidates.extend(Path(p) for p in os.environ.get("ENZO_PROTT5_EXACT_LIBS", "").split(os.pathsep) if p)
    paths = dict.fromkeys(p.resolve(strict=True) for p in candidates)
    return [(str(p), _sha256_file(p)) for p in paths]


def _exact_recipe(binary, weights, max_tokens, runtime, device, inputs):
    # Include the ordered request. Filtering individual hits changes batch shapes
    # and can change fp16 rounding in the remaining rows.
    import json

    controls = [os.environ.get(name) for name in (
        "CATAPRO_CUDA_MAX_TOKENS", "CATAPRO_DISABLE_GRAPHS", "CATAPRO_DISABLE_AUTOTUNE",
        "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE")]
    recipe = ["native-v3", controls, "cuda", "auto", "fp16", EMBEDDING_DIM, max_tokens,
              _sha256_file(Path(binary)), _sha256_file(weights), _companion_digests(binary),
              runtime, device, inputs]
    return hashlib.sha256(json.dumps(recipe, separators=(",", ":")).encode()).hexdigest()


def _audit_rows(inputs, table):
    """Distinguish a changed order, a changed input set and changed FP16 values."""
    if os.environ.get("ENZO_PROTT5_AUDIT") == "1":
        ordered = hashlib.sha256()
        unordered = hashlib.sha256()
        values = hashlib.sha256()
        for seq in inputs:
            ordered.update(hashlib.sha256(seq.encode()).digest())
        for seq in sorted(inputs):
            key = hashlib.sha256(seq.encode()).digest()
            unordered.update(key)
            values.update(key)
            values.update(table[seq].contiguous().numpy())
        warn(f"audit inputs={ordered.hexdigest()} unordered={unordered.hexdigest()} "
             f"embeddings={values.hexdigest()}")
    return table


def _check_native_mode(stderr):
    if os.environ.get("CATAPRO_DISABLE_AUTOTUNE") == "1":
        if "[catapro-fast] autotune=off bucket=" not in stderr:
            raise RuntimeError("native library did not confirm disabled autotuning")
    if "FP16 overflow detected" in stderr:
        raise RuntimeError("native encoder retried with a different precision")
    if os.environ.get("ENZO_PROTT5_AUDIT") == "1":
        label = next((line.split("backend=", 1)[1].split()[0] for line in stderr.splitlines()
                      if line.startswith("[catapro-fast embed] backend=")), "unreported")
        warn(f"audit_backend={label}")


def _read_exact(path, key, inputs):
    """Fixed-size fp16 rows followed by a digest binding both request and bytes."""
    import numpy as np
    import torch

    digest = hashlib.sha256(bytes.fromhex(key))
    rows = {}
    try:
        with path.open("rb") as src:
            expected = 2 * EMBEDDING_DIM * sum(map(len, inputs)) + digest.digest_size
            if os.fstat(src.fileno()).st_size != expected:
                return None
            for seq in inputs:
                size = len(seq) * EMBEDDING_DIM
                row = np.fromfile(src, dtype="<f2", count=size)
                if row.size != size or not np.isfinite(row).all():
                    return None
                digest.update(row)
                rows[seq] = torch.from_numpy(row.reshape(len(seq), EMBEDDING_DIM))
            if digest.digest() == src.read(digest.digest_size):
                return rows
    except FileNotFoundError:
        pass
    return None


def _write_exact(path, key, inputs, rows):
    import numpy as np

    digest = hashlib.sha256(bytes.fromhex(key))
    partial = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    try:
        with partial.open("xb") as dest:
            for seq in inputs:
                row = rows[seq].contiguous().numpy()
                if (row.dtype != np.dtype("<f2") or row.shape != (len(seq), EMBEDDING_DIM)
                        or not np.isfinite(row).all()):
                    raise ValueError("invalid native embedding for exact cache")
                digest.update(row)
                dest.write(row)
            dest.write(digest.digest())
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def _exact_native(inputs, root, binary):
    """Share one native call across processes for an identical input and runtime."""
    import fcntl
    import torch

    runtime = os.environ.get("ENZO_PROTT5_EXACT_RUNTIME")
    weights_dir = os.environ.get("CATAPRO_WEIGHTS_DIR")
    if not runtime or not weights_dir:
        raise ValueError("exact mode requires ENZO_PROTT5_EXACT_RUNTIME and CATAPRO_WEIGHTS_DIR")
    weights = Path(weights_dir) / "prot_t5_xl_u50.t5enc"
    max_tokens = int(os.environ.get("ENZO_PROTT5_NATIVE_MAX_TOKENS", NATIVE_PROTT5_MAX_TOKENS))
    device = (torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    key = _exact_recipe(binary, weights, max_tokens, runtime, device, inputs)
    path = root / "exact-v1" / key[:2] / (key + ".fp16")
    # Atomic replacement lets warm readers run concurrently.
    rows = _read_exact(path, key, inputs)
    if rows is not None:
        warn(f"exact hit n={len(inputs)}")
        return rows
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the lock inode stable across replacements. Process exit releases
    # flock even if the encoder crashes. Independent requests never share a lock.
    with path.with_suffix(".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = _read_exact(path, key, inputs)
        if rows is not None:
            warn(f"exact hit n={len(inputs)}")
            return rows
        warn(f"exact miss n={len(inputs)}")
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        rows = _embed_missing_native(inputs, binary, True, None, weights=weights, max_tokens=max_tokens)
        _write_exact(path, key, inputs, rows)
        return rows


def _embed_missing_native(
    missing: list[str],
    binary: str,
    use_gpu: bool,
    cache: EmbeddingCache | None,
    threads: int | None = None,
    *,
    weights: Path | None = None,
    max_tokens: int | None = None,
) -> dict:
    """Embed missing sequences with native Rust+C+CUDA catapro-fast (`--per-residue --out-dtype fp16`).

    Uses safe numeric FASTA IDs (`>s0`..`>sN-1`) in a private temp directory and verifies exact shape,
    dtype, and finiteness before returning. Writes cache entries asynchronously only for GPU fp16 outputs.
    """
    import numpy as np
    import shutil
    import torch

    t0 = time.perf_counter()
    work_dir = Path(os.environ.get("PROTT5_NATIVE_TMPDIR") or os.environ.get("TMPDIR") or "/var/tmp") / f"prott5_native_{os.getpid()}_{uuid.uuid4().hex}"
    in_fa = work_dir / "in.fasta"
    out_dir = work_dir / "emb"
    work_dir.mkdir(parents=True, exist_ok=True)
    writer_pool = ThreadPoolExecutor(max_workers=4) if (cache is not None and use_gpu) else None
    write_futs = []
    result: dict = {}
    try:
        in_fa.write_text("".join(f">s{i}\n{seq}\n" for i, seq in enumerate(missing)), encoding="utf-8")
        if max_tokens is None:
            max_tokens = int(os.environ.get("ENZO_PROTT5_NATIVE_MAX_TOKENS", NATIVE_PROTT5_MAX_TOKENS))
        cmd = [
            binary, "embed",
            "-i", str(in_fa),
            "-o", str(out_dir),
            "--per-residue",
            "--out-dtype", "fp16",
            "--device", "cuda" if use_gpu else "cpu",
            "--precision", "auto",
            "--max-tokens", str(max_tokens),
        ]
        if weights is not None:
            cmd.extend(["--prott5-weights", str(weights)])
        if not use_gpu:
            n_thr = threads if (threads and threads > 0) else max(1, min(os.cpu_count() or 4, 16))
            cmd.extend(["--threads", str(n_thr)])
        t_inf0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        t_inf = time.perf_counter() - t_inf0
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd, proc.stdout, proc.stderr)
        if use_gpu and (weights is not None or os.environ.get("ENZO_PROTT5_AUDIT") == "1"):
            _check_native_mode(proc.stderr)
        for i, seq in enumerate(missing):
            npy_path = out_dir / f"s{i}.npy"
            if not npy_path.is_file():
                raise FileNotFoundError(f"catapro-fast embed did not write {npy_path.name}")
            arr = np.load(npy_path)
            if arr.dtype != np.float16 or arr.shape != (len(seq), EMBEDDING_DIM):
                raise ValueError(
                    f"catapro-fast embed returned {arr.shape} {arr.dtype} for len={len(seq)} sequence {i}"
                )
            if not bool(np.isfinite(arr).all()):
                raise ValueError(f"catapro-fast embed returned non-finite values for sequence {i}")
            tensor = torch.from_numpy(arr.copy())
            result[seq] = tensor
            if writer_pool is not None:
                write_futs.append(writer_pool.submit(cache.put, seq, tensor))
        for fut in write_futs:
            fut.result()
        warn(f"native catapro-fast ({'cuda' if use_gpu else 'cpu'}) n={len(missing)} "
             f"max_tokens={max_tokens} infer={t_inf:.2f}s total={time.perf_counter() - t0:.2f}s")
        return result
    finally:
        if writer_pool is not None:
            writer_pool.shutdown(wait=True)
        shutil.rmtree(work_dir, ignore_errors=True)


def embed_all(
    sequences: list[str],
    model_dir: str,
    cache: EmbeddingCache | None,
    use_gpu: bool | None = None,
    threads: int | None = None,
) -> dict:
    """{encoder_input(s): (len(s), 1024) CPU tensor} for every sequence, float16 unless it had to be embedded on the
    CPU. Cache hits are read in parallel; misses use native catapro-fast when enabled and available, else fall back
    to FastProtT5Encoder without polluting the native cache recipe."""
    import torch

    t0 = time.perf_counter()
    inputs = list(dict.fromkeys(encoder_input(s) for s in sequences))
    if inputs and os.environ.get("ENZO_PROTT5_EXACT") == "1":
        binary = _native_prott5_bin()
        if cache is None or binary is None or use_gpu is False or not torch.cuda.is_available():
            raise ValueError("exact mode requires a cache directory, catapro-fast and CUDA")
        return _audit_rows(inputs, _exact_native(inputs, cache.root, binary))

    table = {}
    if cache is not None and inputs:
        if len(inputs) == 1:
            hit = cache.get(inputs[0])
            if hit is not None:
                table[inputs[0]] = hit
        else:
            workers = min(8, len(inputs))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for text, hit in zip(inputs, pool.map(cache.get, inputs)):
                    if hit is not None:
                        table[text] = hit

    missing = [text for text in inputs if text not in table]
    warn(f"{len(inputs)} sequences, {len(table)} from the cache, {len(missing)} to embed"
         + ("" if cache is not None else f" ({CACHE_ENV} unset)"))
    if not missing:
        return table

    gpu = torch.cuda.is_available() if use_gpu is None else (bool(use_gpu) and torch.cuda.is_available())
    if not gpu and threads and threads > 0:
        torch.set_num_threads(threads)
    native_bin = _native_prott5_bin()
    native_failed = False
    if native_bin is not None:
        if gpu and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        try:
            native_table = _embed_missing_native(missing, native_bin, gpu, cache, threads=threads)
            table.update(native_table)
            return _audit_rows(inputs, table)
        except (OSError, subprocess.CalledProcessError, ValueError, FileNotFoundError) as exc:
            native_failed = True
            detail = ""
            if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
                detail = f": {exc.stderr.strip().splitlines()[-1]}"
            warn(f"native catapro-fast embed failed ({type(exc).__name__}{detail}), falling back to FastProtT5Encoder")

    device = torch.device("cuda" if gpu else "cpu")
    t_load0 = time.perf_counter()
    encoder = FastProtT5Encoder(model_dir, use_gpu=gpu)
    t_load = time.perf_counter() - t_load0

    on_cpu: set[str] = set()
    tf32 = torch.backends.cuda.matmul.allow_tf32 if gpu else False
    if gpu:
        torch.backends.cuda.matmul.allow_tf32 = ENCODER_TF32
    # Never write PyTorch fallback tensors into a fp16_catapro_native cache entry.
    allow_cache_write = cache is not None and gpu and not native_failed
    writer_pool = ThreadPoolExecutor(max_workers=4) if allow_cache_write else None
    write_futs = []
    t_inf0 = time.perf_counter()
    try:
        batches = embedding_batches(missing)
        with torch.inference_mode():
            for batch in batches:
                # The encoder appends </s> (and optional 8-alignment pad); per-residue embeddings are [:len(seq)].
                hidden = _embed_native(encoder, batch, device, on_cpu).cpu()
                for i, text in enumerate(batch):
                    exact = gpu and text not in on_cpu and hidden.dtype == torch.float16
                    tensor = hidden[i, :len(text)].to(torch.float16 if exact else torch.float32).contiguous().clone()
                    table[text] = tensor
                    cache_matches_backend = not (_prott5_flex_requested() and _T5_FLEX_FAILED)
                    if writer_pool is not None and exact and cache_matches_backend and bool(torch.isfinite(tensor).all()):
                        write_futs.append(writer_pool.submit(cache.put, text, tensor))
        for fut in write_futs:
            fut.result()
    finally:
        if writer_pool is not None:
            writer_pool.shutdown(wait=True)
        if gpu:
            torch.backends.cuda.matmul.allow_tf32 = tf32
    t_inf = time.perf_counter() - t_inf0
    del encoder
    if gpu:
        warn(f"fast prott5 load={t_load:.2f}s infer={t_inf:.2f}s total={time.perf_counter() - t0:.2f}s "
             f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB allocated, "
             f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved")
        torch.cuda.empty_cache()
    else:
        warn(f"fast prott5 (cpu) load={t_load:.2f}s infer={t_inf:.2f}s total={time.perf_counter() - t0:.2f}s")
    return table


class TableEncoder:
    """Stands in for tmbed.embed.T5Encoder inside `tmbed predict`, serving embeddings from embed_all's table in the
    shape T5Encoder.embed returns, padded with zeros to the longest sequence plus the </s> position. Transfers in
    fp16 when available (TMbed casts to float32 on GPU straight away)."""

    def __init__(self, table: dict, use_gpu: bool | None = None):
        import torch

        self.table = table
        gpu = torch.cuda.is_available() if use_gpu is None else (bool(use_gpu) and torch.cuda.is_available())
        self.device_ = torch.device("cuda" if gpu else "cpu")

    def device(self):
        return self.device_

    def embed(self, sequences):
        import torch

        rows = [self.table[encoder_input(s)] for s in sequences]
        all_fp16 = self.device_.type == "cuda" and all(r.dtype == torch.float16 for r in rows)
        dtype = torch.float16 if all_fp16 else torch.float32
        out = torch.zeros(len(rows), max(len(r) for r in rows) + 1, EMBEDDING_DIM, dtype=dtype)
        for i, row in enumerate(rows):
            out[i, :len(row)] = row
        if self.device_.type == "cuda":
            return out.pin_memory().to(self.device_, non_blocking=True)
        return out.to(self.device_)

    def to_cpu(self):
        pass

    def to_cuda(self):
        pass


def predict(
    query: Path,
    predicted: Path,
    model_dir: str,
    cache: EmbeddingCache | None,
    use_gpu: bool | None = None,
    threads: int | None = None,
) -> None:
    """`tmbed predict -f QUERY -p PREDICTED --out-format 0`, run in this process with ProtT5 embeddings from
    embed_all. Everything after the encoder is TMbed's own code."""
    import torch
    from tmbed import tmbed as upstream
    from tmbed.utils import OutFmt

    gpu = torch.cuda.is_available() if use_gpu is None else (bool(use_gpu) and torch.cuda.is_available())
    n_threads = threads if (threads and threads > 0) else min(os.cpu_count() or 4, 16)
    if not gpu:
        torch.set_num_threads(n_threads)
    table = embed_all([seq for _, seq in read_fasta(query)], model_dir, cache, use_gpu=gpu, threads=n_threads)
    upstream.load_encoder = lambda _use_gpu, _model_path: TableEncoder(table, use_gpu=gpu)
    with torch.inference_mode():
        upstream.predict(fasta_file=query, embeddings_file=None, output_file=predicted, out_format=OutFmt.F0,
                         batch_size=BATCH_SIZE, use_gpu=gpu, cpu_fallback=True, num_threads=n_threads,
                         model_path=None)
    if gpu:
        warn(f"peak GPU memory after TMbed {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--tmbed", help="a tmbed command to run instead, split on spaces; ProtT5 is then not shared")
    parser.add_argument("--model-dir", required=True, help="directory holding the ProtT5 half-precision encoder")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu", action="store_true", help="force CPU execution")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads for ProtT5/TMbed (0 = auto capped <=16)")
    args = parser.parse_args()

    records = [(key, seq) for key, seq in read_fasta(args.fasta) if seq]
    args.work.mkdir(parents=True, exist_ok=True)
    labels: dict[str, str] = {}
    if records:
        query, predicted = args.work / "query.fasta", args.work / "predictions.3line"
        query.write_text("".join(f">{key}\n{seq}\n" for key, seq in records))
        if args.tmbed:
            cmd = [*args.tmbed.split(), "predict", "-f", str(query), "-p", str(predicted), "--out-format",
                   "0", "--model-dir", args.model_dir]
            if args.cpu:
                cmd.append("--no-use-gpu")
            subprocess.run(cmd, check=True)
        else:
            predict(
                query,
                predicted,
                args.model_dir,
                cache_from_env(args.model_dir),
                use_gpu=not args.cpu,
                threads=(args.threads or None),
            )
        lines = predicted.read_text().splitlines()
        for header, _, prediction in zip(lines[0::3], lines[1::3], lines[2::3]):
            labels[header[1:].split()[0]] = prediction

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["key", "tm_class", "n_tm_helices", "n_tm_strands", "tm_segments"])
        for key, _ in records:
            if key in labels:
                writer.writerow([key, *summarise(labels[key])])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
