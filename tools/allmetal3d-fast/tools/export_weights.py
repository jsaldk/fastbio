#!/usr/bin/env python3
"""Export AllMetal3D 0.7.3 PyTorch checkpoints (.pth) to compact binary .am3d packs."""

import argparse
import os
import struct
import sys
import torch

MAGIC = b"AM3D"
VERSION = 1

MODELS = [
    (
        "metal_0.5A_allmetal_one3dchannel_16Abox_filter6_epoch6.pth",
        "allmetal3d_location.am3d",
        1,
    ),
    (
        "identity_vacancy_geometry_model_2024-03-01_train_lessclasses_skipconnect_hyperparametertuned_geometry_identity_all_g09_300epoch_p01_epoch300.pth",
        "allmetal3d_identity.am3d",
        2,
    ),
    (
        "water_0.5A_allmetal_one3dchannel_epoch9.pth",
        "allmetal3d_water.am3d",
        3,
    ),
]


def export_one(src_path: str, dst_path: str, model_type: int) -> None:
    sd = torch.load(src_path, map_location="cpu", weights_only=True)
    items = []
    for k, v in sd.items():
        name = k[7:] if k.startswith("module.") else k
        arr = v.detach().cpu().contiguous().float().numpy()
        items.append((name, arr))

    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    with open(dst_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<III", VERSION, model_type, len(items)))
        for name, arr in items:
            name_b = name.encode("utf-8")
            f.write(struct.pack("<I", len(name_b)))
            f.write(name_b)
            dims = arr.shape
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<I", d))
            raw = arr.tobytes(order="C")
            f.write(struct.pack("<Q", len(raw)))
            f.write(raw)

    sz_mb = os.path.getsize(dst_path) / (1024 * 1024)
    print(f"Exported {dst_path} ({len(items)} tensors, {sz_mb:.2f} MiB)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Export AllMetal3D weights to .am3d format")
    ap.add_argument(
        "--src-dir",
        default=os.path.expanduser("~/.local/share/allmetal3d/weights"),
        help="Upstream AllMetal3D weights directory",
    )
    ap.add_argument(
        "--out-dir",
        default=os.path.expanduser("~/.cache/fastbio/allmetal3d-fast"),
        help="Output directory for .am3d weight packs",
    )
    args = ap.parse_args()

    for src_name, dst_name, mtype in MODELS:
        src = os.path.join(args.src_dir, src_name)
        if not os.path.exists(src):
            print(f"ERROR: missing {src}", file=sys.stderr)
            sys.exit(1)
        export_one(src, os.path.join(args.out_dir, dst_name), mtype)


if __name__ == "__main__":
    main()
