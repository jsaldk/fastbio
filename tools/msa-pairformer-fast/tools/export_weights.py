#!/usr/bin/env python3
"""Export MSA-Pairformer PyTorch weights into a 64-byte-aligned MPFW0001 binary pack.

Header layout (little-endian, 80 bytes fixed):
  offset  0: char[8]  magic         = b"MPFW0001"
  offset  8: u32      version       = 1
  offset 12: u32      n_tensors     = 1020
  offset 16: u64      header_size   = unpadded JSON tensor table byte length (starts at byte 80)
  offset 24: u64      data_offset   = 64-byte-aligned file offset where tensor payloads begin
  offset 32: u32      depth         = 22
  offset 36: u32      dim_msa       = 464
  offset 40: u32      dim_pair      = 256
  offset 44: u32      dim_logits    = 26
  offset 48: u32      dim_msa_in    = 28
  offset 52: u32      dim_opm       = 16
  offset 56: u32      dim_qk        = 128
  offset 60: u32      heads         = 8
  offset 64: u32      head_dim      = 32
  offset 68: u32      contact_layer = 15
  offset 72: u32      confind_layer = 18
  offset 76: u32      pad           = 0

Immediately at byte 80: UTF-8 JSON array of tensor descriptors:
  [{"name": str, "dtype": "bf16"|"f32", "shape": [int, ...], "offset": int, "nbytes": int}, ...]
where `offset` is relative to `data_offset` and 64-byte aligned.
Zero padding follows the JSON table up to `data_offset`.
Each tensor payload is written as raw little-endian bytes (zero precision loss) and padded to 64B.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np
import torch

MAGIC = b"MPFW0001"
VERSION = 1
ALIGN = 64
HEADER_FMT = "<8sIIQQ12I"
HEADER_BYTES = struct.calcsize(HEADER_FMT)
assert HEADER_BYTES == 80, HEADER_BYTES

DEFAULT_SNAPSHOT = os.environ.get("MSA_PAIRFORMER_WEIGHTS_DIR")
DEFAULT_OUTPUT = Path("/var/tmp/msa-pairformer-fast/msa_pairformer.mpf")
DEFAULT_MANIFEST = Path("/var/tmp/msa-pairformer-fast/baseline/mpf_manifest.json")

MODEL_META = dict(
    depth=22,
    dim_msa=464,
    dim_pair=256,
    dim_logits=26,
    dim_msa_in=28,
    dim_opm=16,
    dim_qk=128,
    heads=8,
    head_dim=32,
    contact_layer=15,
    confind_layer=18,
    pad=0,
)


def align_up(n: int, align: int = ALIGN) -> int:
    return (n + align - 1) & ~(align - 1)


def tensor_to_raw_bytes(t: torch.Tensor) -> tuple[str, bytes]:
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        dtype_str = "bf16"
        raw = t.view(torch.uint16).numpy().tobytes()
    elif t.dtype == torch.float32:
        dtype_str = "f32"
        raw = t.numpy().astype("<f4", copy=False).tobytes()
    else:
        raise ValueError(f"Unsupported tensor dtype: {t.dtype}")
    return dtype_str, raw


def verify_roundtrip(mpf_path: Path, state_dict: dict[str, torch.Tensor]) -> dict:
    with mpf_path.open("rb") as f:
        hdr = f.read(HEADER_BYTES)
        unpacked = struct.unpack(HEADER_FMT, hdr)
        magic, version, n_tensors, header_size, data_offset = unpacked[:5]
        if magic != MAGIC:
            raise ValueError(f"Bad magic: {magic!r}")
        if version != VERSION:
            raise ValueError(f"Bad version: {version}")
        if n_tensors != len(state_dict):
            raise ValueError(f"Tensor count mismatch: {n_tensors} != {len(state_dict)}")
        if data_offset % ALIGN != 0:
            raise ValueError(f"data_offset not {ALIGN}B-aligned: {data_offset}")

        meta_json = f.read(header_size)
        table = json.loads(meta_json.decode("utf-8"))
        if len(table) != n_tensors:
            raise ValueError(f"Table len mismatch: {len(table)} != {n_tensors}")

        # Pick deterministic sample covering bf16 first/mid/last + all contact head f32 tensors
        by_name = {entry["name"]: entry for entry in table}
        keys = list(state_dict.keys())
        sample_names = [
            keys[0],
            keys[len(keys) // 3],
            keys[2 * len(keys) // 3],
            "lm_head.pre_logit_norm.weight",
            "lm_head.pre_logit_norm.bias",
            "contact_head.weight",
            "contact_head.bias",
            "contact_head.init_ln.weight",
            "confind_contact_head.weight",
            "confind_contact_head.bias",
        ]
        # Verify alignment of every entry and bit-exact roundtrip for sample tensors
        for entry in table:
            if entry["offset"] % ALIGN != 0:
                raise ValueError(f"Tensor {entry['name']} offset not {ALIGN}B-aligned: {entry['offset']}")

        checked = []
        for name in sample_names:
            entry = by_name[name]
            ref = state_dict[name].detach().cpu().contiguous()
            f.seek(data_offset + entry["offset"])
            raw = f.read(entry["nbytes"])
            if len(raw) != entry["nbytes"]:
                raise ValueError(f"Short read for {name}")
            if entry["dtype"] == "bf16":
                arr = np.frombuffer(raw, dtype="<u2").copy().reshape(entry["shape"])
                got = torch.from_numpy(arr).view(torch.bfloat16)
                exact = bool(torch.equal(ref.view(torch.uint16), got.view(torch.uint16)))
            elif entry["dtype"] == "f32":
                arr = np.frombuffer(raw, dtype="<f4").copy().reshape(entry["shape"])
                got = torch.from_numpy(arr)
                exact = bool(torch.equal(ref.view(torch.uint32), got.view(torch.uint32)))
            else:
                raise ValueError(f"Unexpected dtype {entry['dtype']} for {name}")
            if not exact:
                raise AssertionError(f"Roundtrip mismatch for {name}")
            checked.append({"name": name, "dtype": entry["dtype"], "shape": entry["shape"], "bit_exact": True})

    return {
        "n_tensors": n_tensors,
        "header_bytes": HEADER_BYTES,
        "header_size": header_size,
        "data_offset": data_offset,
        "all_offsets_aligned_64": True,
        "sample_checked": checked,
    }


def export_pack(snapshot_dir: Path, output_path: Path, manifest_path: Path) -> dict:
    files = [("model.bin", "bf16"), ("contact.bin", "f32"), ("confind_contact.bin", "f32")]
    state_dict: dict[str, torch.Tensor] = {}
    file_stats: dict[str, dict] = {}
    for fname, expected_dtype in files:
        fpath = (snapshot_dir / fname).resolve()
        sd = torch.load(fpath, weights_only=True, map_location="cpu")
        n_params = sum(int(v.numel()) for v in sd.values())
        file_stats[fname] = {
            "source_path": str(fpath),
            "n_tensors": len(sd),
            "n_params": n_params,
            "expected_dtype": expected_dtype,
        }
        for k, v in sd.items():
            if k in state_dict:
                raise ValueError(f"Duplicate tensor name: {k}")
            state_dict[k] = v

    # Build tensor table and buffers
    table = []
    chunks: list[tuple[int, bytes]] = []
    cur_offset = 0
    dtype_counts: dict[str, int] = {}
    total_params = 0
    total_raw_bytes = 0

    for name, t in state_dict.items():
        dtype_str, raw = tensor_to_raw_bytes(t)
        shape = [int(d) for d in t.shape]
        nbytes = len(raw)
        offset = align_up(cur_offset, ALIGN)
        table.append(
            {
                "name": name,
                "dtype": dtype_str,
                "shape": shape,
                "offset": offset,
                "nbytes": nbytes,
            }
        )
        chunks.append((offset, raw))
        cur_offset = offset + nbytes
        dtype_counts[dtype_str] = dtype_counts.get(dtype_str, 0) + 1
        total_params += int(t.numel())
        total_raw_bytes += nbytes

    total_data_padded = align_up(cur_offset, ALIGN)
    table_bytes = json.dumps(table, separators=(",", ":")).encode("utf-8")
    header_size = len(table_bytes)
    data_offset = align_up(HEADER_BYTES + header_size, ALIGN)

    header = struct.pack(
        HEADER_FMT,
        MAGIC,
        VERSION,
        len(table),
        header_size,
        data_offset,
        MODEL_META["depth"],
        MODEL_META["dim_msa"],
        MODEL_META["dim_pair"],
        MODEL_META["dim_logits"],
        MODEL_META["dim_msa_in"],
        MODEL_META["dim_opm"],
        MODEL_META["dim_qk"],
        MODEL_META["heads"],
        MODEL_META["head_dim"],
        MODEL_META["contact_layer"],
        MODEL_META["confind_layer"],
        MODEL_META["pad"],
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    hasher = hashlib.sha256()

    def write_all(f, b: bytes) -> None:
        f.write(b)
        hasher.update(b)

    with tmp_path.open("wb") as f:
        write_all(f, header)
        write_all(f, table_bytes)
        hdr_pad = data_offset - (HEADER_BYTES + header_size)
        if hdr_pad > 0:
            write_all(f, b"\x00" * hdr_pad)
        pos = 0
        for offset, raw in chunks:
            if offset > pos:
                write_all(f, b"\x00" * (offset - pos))
                pos = offset
            write_all(f, raw)
            pos += len(raw)
        if total_data_padded > pos:
            write_all(f, b"\x00" * (total_data_padded - pos))
            pos = total_data_padded

    tmp_path.replace(output_path)
    file_size = output_path.stat().st_size
    assert file_size == data_offset + total_data_padded, (file_size, data_offset + total_data_padded)
    sha256 = hasher.hexdigest()

    rt = verify_roundtrip(output_path, state_dict)

    manifest = {
        "format": "MPFW0001",
        "version": VERSION,
        "output_path": str(output_path),
        "file_size_bytes": file_size,
        "file_size_mib": round(file_size / (1024 * 1024), 4),
        "sha256": sha256,
        "align_bytes": ALIGN,
        "header_struct": HEADER_FMT,
        "header_fixed_bytes": HEADER_BYTES,
        "header_size_json_bytes": header_size,
        "data_offset": data_offset,
        "data_padded_bytes": total_data_padded,
        "raw_tensor_bytes": total_raw_bytes,
        "n_tensors": len(table),
        "total_params": total_params,
        "dtype_counts": dtype_counts,
        "model_meta": {k: v for k, v in MODEL_META.items() if k != "pad"},
        "sources": file_stats,
        "roundtrip_verification": rt,
        "tensors": table,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--snapshot-dir",
        type=Path,
        default=Path(DEFAULT_SNAPSHOT) if DEFAULT_SNAPSHOT else None,
        required=DEFAULT_SNAPSHOT is None,
        help="Local MSA-Pairformer PyTorch snapshot directory (or set MSA_PAIRFORMER_WEIGHTS_DIR).",
    )
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = ap.parse_args()

    manifest = export_pack(args.snapshot_dir, args.output, args.manifest)
    print(
        json.dumps(
            {
                "output_path": manifest["output_path"],
                "file_size_bytes": manifest["file_size_bytes"],
                "sha256": manifest["sha256"],
                "n_tensors": manifest["n_tensors"],
                "total_params": manifest["total_params"],
                "dtype_counts": manifest["dtype_counts"],
                "data_offset": manifest["data_offset"],
                "roundtrip_checked": len(manifest["roundtrip_verification"]["sample_checked"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
