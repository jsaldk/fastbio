"""Aggregation scores for every sequence of one FASTA chunk with CANYA, summarised per protein.

Writes OUT: key, canya_median, canya_max, hotspot_start, hotspot_end.
CANYA scores every 20-residue window. A letter outside the 20 standard residues splits the sequence, and only
stretches of at least 20 standard residues are scored, so one X does not cost the whole protein its score.
Positions are 1-based on the original sequence.
"""
from __future__ import annotations

import argparse
import csv
from itertools import islice
import os
import re
import statistics
import sys
from pathlib import Path

WINDOW = 20
STRETCH = re.compile(f"[ACDEFGHIKLMNPQRSTVWY]{{{WINDOW},}}")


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu", action="store_true", help="force CPU execution (default; CANYA is CPU TensorFlow)")
    parser.add_argument("--threads", type=int, default=0, help="CPU intra-op threads for TensorFlow (0 = TF default)")
    args = parser.parse_args()

    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    segments: list[tuple[str, int, str]] = []
    for key, seq in read_fasta(args.fasta):
        found = list(STRETCH.finditer(seq))
        if not found:
            print(f"skip {key}: no stretch of {WINDOW} standard residues", file=sys.stderr)
        for match in found:
            segments.append((key, match.start(), match.group()))

    windows: dict[str, list[tuple[float, int]]] = {}
    if segments:
        import numpy as np
        if args.threads > 0:
            import tensorflow as tf
            tf.config.threading.set_intra_op_parallelism_threads(args.threads)
            tf.config.threading.set_inter_op_parallelism_threads(min(2, args.threads))
        from canya import modeling

        model = modeling.get_canya("models/model_weights1.h5")
        alphabet = np.frombuffer(modeling.aas.encode("ascii"), dtype=np.uint8)
        lookup = np.zeros(256, dtype=np.uint8)
        lookup[alphabet] = np.arange(len(alphabet))
        one_hot = np.eye(len(alphabet))
        pending = (
            (key, offset + i + 1, seq[i:i + WINDOW])
            for key, offset, seq in segments
            for i in range(len(seq) - WINDOW + 1)
        )
        while batch := list(islice(pending, 10000)):
            encoded = np.frombuffer("".join(seq for _, _, seq in batch).encode("ascii"), dtype=np.uint8)
            # Match upstream's float64 one-hot encoding and two zero rows on each side.
            embedded = np.zeros((len(batch), WINDOW + 4, len(alphabet)))
            embedded[:, 2:-2] = one_hot[lookup[encoded.reshape(-1, WINDOW)]]
            predictions = modeling.get_predictions(model, embedded)
            for (key, start, _), score in zip(batch, predictions):
                windows.setdefault(key, []).append((score, start))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["key", "canya_median", "canya_max", "hotspot_start", "hotspot_end"])
        for key, scored in windows.items():
            top, start = max(scored, key=lambda w: (w[0], -w[1]))
            writer.writerow([key, statistics.median(s for s, _ in scored), top, start, start + WINDOW - 1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
