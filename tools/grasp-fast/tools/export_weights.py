#!/usr/bin/env python3
"""Export upstream GrASP PyTorch checkpoint (epoch_49) to 64-byte-aligned .grsp binary."""

import argparse
import hashlib
import struct
import sys
from pathlib import Path

import numpy as np
import torch

MAGIC = b"GRSP0001"
VERSION = 1
HEADER_SIZE = 64
ENTRY_SIZE = 96
ALIGN = 64


def align_up(offset: int, align: int = ALIGN) -> int:
    return (offset + align - 1) & ~(align - 1)


def export_weights(ckpt_path: Path, out_path: Path) -> None:
    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    keys = list(state.keys())
    num_tensors = len(keys)

    # Validate expected GrASP GATv2 architecture dimensions
    input_dim = int(state["pre_norm.weight"].shape[0])
    hidden_dim = int(state["encoder.0.weight"].shape[0])
    output_dim = int(state["decoder.10.weight"].shape[0])
    num_layers = sum(1 for k in keys if k.startswith("message_layers.") and k.endswith(".GAT.att"))
    num_heads = int(state["message_layers.0.GAT.att"].shape[1])
    edge_dim = int(state["message_layers.0.GAT.lin_edge.weight"].shape[1])

    table_start = HEADER_SIZE
    data_start = align_up(table_start + num_tensors * ENTRY_SIZE, ALIGN)

    entries = []
    payloads = []
    cur_offset = data_start

    for k in keys:
        t = state[k].detach().cpu().contiguous().to(torch.float32)
        arr = t.numpy()
        raw = arr.tobytes(order="C")
        shape = list(arr.shape)
        if len(shape) > 4:
            raise ValueError(f"Tensor {k} has >4 dims: {shape}")
        padded_shape = shape + [0] * (4 - len(shape))
        name_bytes = k.encode("utf-8")
        if len(name_bytes) > 64:
            raise ValueError(f"Tensor name too long (>64 bytes): {k}")
        name_padded = name_bytes + b"\x00" * (64 - len(name_bytes))

        entries.append(
            struct.pack(
                "<64sI4IQI",
                name_padded,
                len(shape),
                padded_shape[0],
                padded_shape[1],
                padded_shape[2],
                padded_shape[3],
                cur_offset,
                int(arr.size),
            )
        )
        payloads.append((cur_offset, raw))
        cur_offset = align_up(cur_offset + len(raw), ALIGN)

    header = struct.pack(
        "<8s8I24s",
        MAGIC,
        VERSION,
        num_tensors,
        input_dim,
        hidden_dim,
        output_dim,
        num_layers,
        num_heads,
        edge_dim,
        b"\x00" * 24,
    )
    assert len(header) == HEADER_SIZE

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        for e in entries:
            assert len(e) == ENTRY_SIZE
            f.write(e)
        for off, raw in payloads:
            cur = f.tell()
            if off > cur:
                f.write(b"\x00" * (off - cur))
            f.write(raw)
        end_cur = f.tell()
        end_aligned = align_up(end_cur, ALIGN)
        if end_aligned > end_cur:
            f.write(b"\x00" * (end_aligned - end_cur))

    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(
        f"Exported {num_tensors} tensors to {out_path} ({out_path.stat().st_size} bytes, sha256={sha[:16]}...)\n"
        f"  dims: input={input_dim}, hidden={hidden_dim}, output={output_dim}, "
        f"layers={num_layers}, heads={num_heads}, edge={edge_dim}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Export GrASP checkpoint to .grsp binary")
    p.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path.home() / ".cache/fastbio/grasp-fast/grasp_full_cv0.grsp",
    )
    args = p.parse_args()
    export_weights(args.checkpoint, args.out)


if __name__ == "__main__":
    main()
