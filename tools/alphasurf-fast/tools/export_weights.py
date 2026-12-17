#!/usr/bin/env python3
"""Export AlphaSurf clean-room PyTorch checkpoint to 64-byte-aligned .asurf v1 binary."""

from __future__ import annotations

import argparse
import hashlib
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

MAGIC = b"ASRF0001"
VERSION = 1


def write_aligned_f32(buf: bytearray, arr: np.ndarray) -> None:
    rem = len(buf) % 64
    if rem:
        buf.extend(b"\x00" * (64 - rem))
    buf.extend(np.ascontiguousarray(arr, dtype="<f4").tobytes())


def export_checkpoint(ckpt_path: Path, out_path: Path, verify: bool = False) -> None:
    raw_bytes = ckpt_path.read_bytes()
    sha256_bytes = hashlib.sha256(raw_bytes).digest()
    sha256_hex = sha256_bytes.hex()

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if payload.get("format") != "nsurf.cleanroom_encoder.v1":
        raise ValueError(f"Unsupported checkpoint format: {payload.get('format')!r}")

    settings = payload["model_settings"]
    state = payload["encoder"]

    dim = int(settings["dim"])
    depth = int(settings["depth"])
    eigenvectors = int(settings["eigenvectors"])
    stem_in_dim = int(state["stem.0.weight"].shape[1])
    point_in_dim = stem_in_dim + 3
    output_dim = int(state["output.1.weight"].shape[0])

    buf = bytearray()
    header = struct.pack(
        "<8sIIIIII32s",
        MAGIC,
        VERSION,
        point_in_dim,
        dim,
        depth,
        eigenvectors,
        output_dim,
        sha256_bytes,
    )
    assert len(header) == 64
    buf.extend(header)

    def get_np(key: str, expected_shape: tuple[int, ...]) -> np.ndarray:
        t = state[key].detach().cpu().to(torch.float32).contiguous().numpy()
        if tuple(t.shape) != expected_shape:
            raise ValueError(f"{key}: expected {expected_shape}, got {t.shape}")
        return t

    write_aligned_f32(buf, get_np("stem.0.weight", (dim, stem_in_dim)))
    write_aligned_f32(buf, get_np("stem.0.bias", (dim,)))
    write_aligned_f32(buf, get_np("stem.2.weight", (dim, dim)))
    write_aligned_f32(buf, get_np("stem.2.bias", (dim,)))

    for b in range(depth):
        log_time_t = state[f"blocks.{b}.log_time"].detach().cpu().to(torch.float32)
        time_t = F.softplus(log_time_t) + 1e-4
        write_aligned_f32(buf, log_time_t.numpy())
        write_aligned_f32(buf, time_t.numpy())
        write_aligned_f32(buf, get_np(f"blocks.{b}.update.0.weight", (2 * dim, 3 * dim)))
        write_aligned_f32(buf, get_np(f"blocks.{b}.update.0.bias", (2 * dim,)))
        write_aligned_f32(buf, get_np(f"blocks.{b}.update.2.weight", (dim, 2 * dim)))
        write_aligned_f32(buf, get_np(f"blocks.{b}.update.2.bias", (dim,)))
        write_aligned_f32(buf, get_np(f"blocks.{b}.norm.weight", (dim,)))
        write_aligned_f32(buf, get_np(f"blocks.{b}.norm.bias", (dim,)))

    write_aligned_f32(buf, get_np("output.0.weight", (dim,)))
    write_aligned_f32(buf, get_np("output.0.bias", (dim,)))
    write_aligned_f32(buf, get_np("output.1.weight", (output_dim, dim)))
    write_aligned_f32(buf, get_np("output.1.bias", (output_dim,)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)
    print(
        f"Exported {out_path} ({len(buf):,} bytes) | dim={dim} depth={depth} "
        f"k={eigenvectors} out={output_dim} ckpt_sha256={sha256_hex[:16]}..."
    )

    if verify:
        data = out_path.read_bytes()
        magic, ver, p_in, d, dep, eig, od, sha = struct.unpack("<8sIIIIII32s", data[:64])
        assert magic == MAGIC and ver == VERSION
        assert (p_in, d, dep, eig, od) == (point_in_dim, dim, depth, eigenvectors, output_dim)
        assert sha == sha256_bytes
        print("Header verification OK.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export AlphaSurf .pt checkpoint to .asurf v1")
    parser.add_argument(
        "--ckpt",
        type=Path,
        required=True,
        help="Path to upstream AlphaSurf .pt checkpoint",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path.home() / ".cache" / "fastbio" / "alphasurf-fast" / "alphasurf_cleanroom_seed2.asurf",
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    export_checkpoint(args.ckpt, args.out, verify=args.verify)


if __name__ == "__main__":
    main()
