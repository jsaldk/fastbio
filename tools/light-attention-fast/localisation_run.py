"""Subcellular localisation for every sequence of one FASTA chunk with Light Attention on ProtT5 embeddings.

Writes OUT: key, location, location_probability, p_extracellular.
The published Light Attention checkpoint (Stärk et al. 2021, 10 DeepLoc compartments) reads per-residue embeddings
from the shared ProtT5 half-precision encoder, so TMbed, Light Attention and UniZyme embed the same way. Runs under
TMbed's Python. The embeddings come from tmbed_run.embed_all, and with ENZO_PROTT5_CACHE_DIR set, from the cache
shared by tmbed, localisation and unizyme so later predictors skip ProtT5.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from tmbed_run import cache_from_env, embed_all, encoder_input
from tmbed_run import embed  # noqa: F401  re-exported: tests/test_tmbed_localisation_runners.py imports it from here

# Class order of the checkpoint (protein-localization utils/general.py LOCALIZATION).
COMPARTMENTS = ("Cell membrane", "Cytoplasm", "Endoplasmic reticulum", "Golgi apparatus", "Lysosome/vacuole",
                "Mitochondrion", "Nucleus", "Peroxisome", "Plastid", "Extracellular")
# Residues per Light Attention batch; long sequences go alone.
BATCH_RESIDUES = 4000

_LIGHT_ATTENTION_CLS: type | None = None


def _get_light_attention_cls() -> type:
    global _LIGHT_ATTENTION_CLS
    if _LIGHT_ATTENTION_CLS is not None:
        return _LIGHT_ATTENTION_CLS
    import torch
    import torch.nn as nn

    class LightAttention(nn.Module):
        """Inference-only copy of protein-localization models/light_attention.py (MIT), same parameter names."""

        def __init__(self, embeddings_dim=1024, output_dim=10, kernel_size=9):
            super().__init__()
            self.feature_convolution = nn.Conv1d(embeddings_dim, embeddings_dim, kernel_size, padding=kernel_size // 2)
            self.attention_convolution = nn.Conv1d(embeddings_dim, embeddings_dim, kernel_size, padding=kernel_size // 2)
            self.linear = nn.Sequential(nn.Linear(2 * embeddings_dim, 32), nn.Dropout(), nn.ReLU(), nn.BatchNorm1d(32))
            self.output = nn.Linear(32, output_dim)

        def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            o = self.feature_convolution(x)
            attention = self.attention_convolution(x).masked_fill(~mask[:, None, :], -1e9)
            pooled = torch.sum(o * torch.softmax(attention, dim=-1), dim=-1)
            # Padding must not win the max either.
            peak, _ = torch.max(o.masked_fill(~mask[:, None, :], -1e9), dim=-1)
            return self.output(self.linear(torch.cat([pooled, peak], dim=-1)))

    _LIGHT_ATTENTION_CLS = LightAttention
    return LightAttention


def __getattr__(name: str):
    if name == "LightAttention":
        cls = _get_light_attention_cls()
        globals()[name] = cls
        return cls
    if name == "torch":
        import torch
        globals()[name] = torch
        return torch
    if name == "nn":
        import torch.nn as nn
        globals()[name] = nn
        return nn
    if name == "pad_sequence":
        from torch.nn.utils.rnn import pad_sequence
        globals()[name] = pad_sequence
        return pad_sequence
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def read_fasta(path: Path) -> list[tuple[str, str]]:
    records, key, chunks = [], None, []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith(">"):
                if key is not None:
                    records.append((key, "".join(chunks)))
                key, chunks = line[1:].split()[0], []
            else:
                s = line.strip()
                if s:
                    chunks.append(s.upper())
    if key is not None:
        records.append((key, "".join(chunks)))
    return records


def batches(records: list[tuple[str, str]]) -> list[list[tuple[str, str]]]:
    out, current, size = [], [], 0
    for record in sorted(records, key=lambda r: len(r[1])):
        if current and size + len(record[1]) > BATCH_RESIDUES:
            out.append(current)
            current, size = [], 0
        current.append(record)
        size += len(record[1])
    return out + ([current] if current else [])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--model-dir", required=True, help="directory holding the ProtT5 half-precision encoder")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Light Attention checkpoint.pt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu", action="store_true", help="force CPU execution")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads for ProtT5/torch (0 = auto)")
    args = parser.parse_args()

    all_records = read_fasta(args.fasta)
    records = [(k, s) for k, s in all_records if s]
    probabilities: dict[str, list[float]] = {}
    if records:
        import torch
        from torch.nn.utils.rnn import pad_sequence

        use_cuda = (not args.cpu) and torch.cuda.is_available()
        device = torch.device("cuda" if use_cuda else "cpu")
        if device.type == "cpu" and args.threads > 0:
            torch.set_num_threads(args.threads)
        table = embed_all(
            [s for _, s in records],
            args.model_dir,
            cache_from_env(args.model_dir),
            use_gpu=use_cuda,
            threads=(args.threads or None),
        )

        model = _get_light_attention_cls()()
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
        model.load_state_dict(state)
        model = model.to(device).eval()

        batch_keys: list[str] = []
        batch_probs: list[torch.Tensor] = []
        with torch.inference_mode():
            for batch in batches(records):
                rows = [table[encoder_input(s)] for _, s in batch]
                hidden = pad_sequence(rows, batch_first=True)
                if device.type == "cuda":
                    hidden = hidden.pin_memory().to(device, non_blocking=True).float()
                else:
                    hidden = hidden.to(device).float()
                lengths = torch.tensor([len(s) for _, s in batch], device=device)
                width = hidden.shape[1]
                mask = torch.arange(width, device=device)[None, :] < lengths[:, None]
                x = (hidden * mask[..., None]).permute(0, 2, 1)
                batch_probs.append(torch.softmax(model(x, mask), dim=-1))
                batch_keys.extend(key for key, _ in batch)
        if batch_probs:
            all_probs = torch.cat(batch_probs, dim=0).cpu().tolist()
            for key, p in zip(batch_keys, all_probs):
                probabilities[key] = p

    args.out.parent.mkdir(parents=True, exist_ok=True)
    extra_idx = COMPARTMENTS.index("Extracellular")
    with args.out.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["key", "location", "location_probability", "p_extracellular"])
        for key, _ in all_records:
            if key in probabilities:
                p = probabilities[key]
                best = max(range(len(p)), key=p.__getitem__)
                writer.writerow([key, COMPARTMENTS[best], p[best], p[extra_idx]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
