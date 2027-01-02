#!/usr/bin/env python
# ruff: noqa: E402, E741  (env vars must be set before importing torch)
"""Fast ProteinferTorch EC inference, output-equivalent to bin/inference.py with
--precision fp16 --ignore-labels --best-ec [--save-ec-fasta] --threshold T.

Same model weights/vocab/parenthood/math; differences are only in plumbing:
  * self-contained FastProteInfer + direct safetensors mmap load into meta->device
    (eliminates ~22.4 s startup from proteinfertorch/transformers/Bio/pandas imports)
  * eliminates 17/23 redundant full-tensor padding masks per batch (BatchNorm1d, ReLU,
    1x1 conv2, and residual add are purely pointwise; only 6 in-place masked_fill_ calls
    before spatial 9-wide conv1 blocks and final pooling are needed — bit-exact parity)
  * in-place ReLU and residual addition + precomputed fp16 one-hot LUT in contiguous NCL layout
  * vectorised FASTA parse + AA cleaning (byte LUT) + sequence deduplication
  * length-sorted, token-budget batches + torch.inference_mode()
  * parenthood max-propagation + threshold + best-EC selection on GPU (one sync at the end)
  * optional --out-faa (skipped when unused, e.g. in ec.sbatch)

Outputs: TSV (sequence_id, ec_number, specificity_level, class, probability,
description) sorted stably by sequence_id, and optional EC FASTA (input order) with headers
">{description} ec={EC} ec_prob={p:.2f}" followed by the original sequence lines.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import json
import math
import os
import time

os.environ.setdefault("PROTEINFERTORCH_SKIP_PERPLEXITY", "1")
PFT_ROOT = os.environ.get("PROTEINFER_ROOT", ".")

SNAP = "models--samirchar--proteinfertorch-ec-clustered-13704042/snapshots/1d7e430ba835a03136496249e51ec1e4aedf332c"
DEFAULT_WEIGHTS = f"{PFT_ROOT}/models/{SNAP}"

# Identical to proteinfertorch.data.AMBIGUOUS_AA_MAPPING
AMBIGUOUS_AA_MAPPING = {
    "X": "A",
    "B": "N",
    "Z": "Q",
    "J": "L",
    "U": "C",
    "O": "K",
    "*": "",
    "-": "",
    ".": "",
}

_MODEL_CLASSES: tuple[type, type] | None = None


def _get_model_classes() -> tuple[type, type]:
    global _MODEL_CLASSES
    if _MODEL_CLASSES is not None:
        return _MODEL_CLASSES
    import torch
    import torch.nn as nn

    class FastResidual(nn.Module):
        """Exact math of proteinfertorch.proteinfer.Residual without redundant pointwise padding masks."""

        def __init__(self, input_channels: int, kernel_size: int, dilation: int, bottleneck_factor: float):
            super().__init__()
            bottleneck_out = int(math.floor(input_channels * bottleneck_factor))
            self.bn_activation_1 = nn.Sequential(
                nn.BatchNorm1d(input_channels, eps=0.001, momentum=0.01),
                nn.ReLU(inplace=True),
            )
            self.masked_conv1 = nn.Conv1d(
                in_channels=input_channels,
                out_channels=bottleneck_out,
                padding="same",
                kernel_size=kernel_size,
                stride=1,
                dilation=dilation,
            )
            self.bn_activation_2 = nn.Sequential(
                nn.BatchNorm1d(bottleneck_out, eps=0.001, momentum=0.01),
                nn.ReLU(inplace=True),
            )
            self.masked_conv2 = nn.Conv1d(
                in_channels=bottleneck_out,
                out_channels=input_channels,
                padding="same",
                kernel_size=1,
                stride=1,
                dilation=1,
            )

        def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
            out = self.bn_activation_1(x)
            out.masked_fill_(pad_mask, 0.0)
            out = self.masked_conv1(out)
            out = self.bn_activation_2(out)
            out = self.masked_conv2(out)
            out.add_(x)
            return out

    class FastProteInfer(nn.Module):
        """Bit-exact standalone ProteInfer ResNet-V2 with 6 in-place masks instead of 23 torch.where copies."""

        def __init__(
            self,
            num_labels: int = 32102,
            input_channels: int = 20,
            output_channels: int = 1100,
            kernel_size: int = 9,
            dilation_base: int = 3,
            num_resnet_blocks: int = 5,
            bottleneck_factor: float = 0.5,
        ):
            super().__init__()
            self.conv1 = nn.Conv1d(
                in_channels=input_channels,
                out_channels=output_channels,
                padding="same",
                kernel_size=kernel_size,
                stride=1,
                dilation=1,
            )
            self.resnet_blocks = nn.ModuleList([
                FastResidual(
                    input_channels=output_channels,
                    kernel_size=kernel_size,
                    dilation=dilation_base**i,
                    bottleneck_factor=bottleneck_factor,
                )
                for i in range(num_resnet_blocks)
            ])
            self.output_layer = nn.Linear(in_features=output_channels, out_features=num_labels)

        def forward(self, x_ncl: torch.Tensor, seq_lens: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
            # x_ncl is (B, input_channels, L) with padding slots already 0.0.
            features = self.conv1(x_ncl)
            for blk in self.resnet_blocks:
                features = blk(features, pad_mask)
            features.masked_fill_(pad_mask, 0.0)
            features_sum = torch.sum(features, dim=-1)
            seq_lens_f = torch.clamp(seq_lens.unsqueeze(-1).float(), min=1.0)
            pooled = features_sum / seq_lens_f
            return self.output_layer(pooled)

    _MODEL_CLASSES = (FastResidual, FastProteInfer)
    return _MODEL_CLASSES


def __getattr__(name: str):
    if name == "FastResidual":
        cls = _get_model_classes()[0]
        globals()[name] = cls
        return cls
    if name == "FastProteInfer":
        cls = _get_model_classes()[1]
        globals()[name] = cls
        return cls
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
    if name == "load_file":
        from safetensors.torch import load_file
        globals()[name] = load_file
        return load_file
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def load_fast_proteinfer(weights_dir: str, device, dtype):
    import torch
    from safetensors.torch import load_file

    _, fast_proteinfer_cls = _get_model_classes()
    with open(os.path.join(weights_dir, "config.json"), "r") as fh:
        cfg = json.load(fh)
    model_kwargs = {
        k: cfg[k]
        for k in (
            "num_labels",
            "input_channels",
            "output_channels",
            "kernel_size",
            "dilation_base",
            "num_resnet_blocks",
            "bottleneck_factor",
        )
        if k in cfg
    }
    with torch.device("meta"):
        model = fast_proteinfer_cls(**model_kwargs)
    sd = load_file(os.path.join(weights_dir, "model.safetensors"), device=str(device))
    if dtype != torch.float32:
        sd = {k: (v.to(dtype=dtype) if torch.is_floating_point(v) else v) for k, v in sd.items()}
    model.load_state_dict(sd, strict=True, assign=True)
    return model.eval()


def reverse_map(applicable_label_dict, label_vocab=None):
    """Exact equivalent of proteinfertorch.utils.reverse_map."""
    children = collections.defaultdict(set)
    for child, parents in applicable_label_dict.items():
        if label_vocab is None or child in label_vocab:
            for parent in parents:
                children[parent].add(child)
    frozen = {k: frozenset(v) for k, v in children.items()}
    return collections.defaultdict(frozenset, frozen.items())


def parse_fasta(path, aa_vocab):
    """Returns descriptions, raw sequence-block (start, end) byte offsets, flat uint8
    residue codes, per-record cleaned lengths. Mirrors read_fasta + clean_amino_acid_sequence:
    upper-case, ambiguous->mapped, '*-.', whitespace and any other char dropped."""
    import numpy as np

    lut = np.full(256, 255, dtype=np.uint8)
    for i, aa in enumerate(aa_vocab):
        lut[ord(aa)] = lut[ord(aa.lower())] = i
    for src, dst in AMBIGUOUS_AA_MAPPING.items():
        if dst:
            lut[ord(src)] = lut[ord(src.lower())] = aa_vocab.index(dst)
    with open(path, "rb") as fh:
        data = fh.read()
    buf = np.frombuffer(data, dtype=np.uint8)
    descs, blocks = [], []
    pos, n = 0, len(data)
    # records start at '>' at line start (read_fasta strips lines; leading-space headers not supported)
    while pos < n:
        nl = data.find(b"\n", pos)
        nl = n if nl < 0 else nl
        if data.startswith(b">", pos):
            descs.append(data[pos:nl].decode().strip()[1:])
            nxt = data.find(b"\n>", nl)
            end = n if nxt < 0 else nxt + 1
            blocks.append((nl + 1 if nl < n else n, end))
            pos = end
        else:
            pos = nl + 1
    codes = [lut[buf[s:e]] for s, e in blocks]
    codes = [c[c != 255] for c in codes]
    lengths = np.fromiter((len(c) for c in codes), dtype=np.int64, count=len(codes))
    flat = np.concatenate(codes) if codes else np.zeros(0, np.uint8)
    return data, descs, blocks, flat, lengths


def deduplicate_kept(keep, starts, lengths, flat):
    """Deduplicate identical cleaned sequences among kept indices; returns (unique_orig_indices, inv_for_keep)."""
    import numpy as np

    seen = {}
    uniq_orig = []
    inv = np.empty(len(keep), dtype=np.int64)
    for pos_i, orig_i in enumerate(keep):
        s = int(starts[orig_i])
        ln = int(lengths[orig_i])
        key = flat[s : s + ln].tobytes()
        uid = seen.get(key)
        if uid is None:
            uid = len(uniq_orig)
            seen[key] = uid
            uniq_orig.append(int(orig_i))
        inv[pos_i] = uid
    return np.asarray(uniq_orig, dtype=np.int64), inv


def make_batches(sorted_lens, token_budget, max_batch, pad_multiple):
    """Greedy batches over ascending lengths; B * padded_Lmax <= token_budget."""
    out, i, n = [], 0, len(sorted_lens)
    while i < n:
        j = min(n, i + max_batch)
        while j - i > 1:
            L = -(-int(sorted_lens[j - 1]) // pad_multiple) * pad_multiple
            if (j - i) * L <= token_budget:
                break
            j = i + max(1, min(j - i - 1, token_budget // L))
        L = -(-int(sorted_lens[j - 1]) // pad_multiple) * pad_multiple
        out.append((i, j, L))
        i = j
    return out


def ec_specificity(ec):
    if ec.startswith("EC:"):
        parts = ec[3:].split(".")
    elif ec.startswith("EC "):
        parts = ec[3:].split(".")
    else:
        return 0
    return sum(1 for p in parts if p and p != "-")


def ec_class(ec, ec_info):
    if not ec.startswith("EC:"):
        return "Unknown"
    first = ec[3:].split(".")[0]
    return ec_info.get(f"EC {first}", "Unknown") if first.isdigit() else "Unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-tsv", required=True)
    ap.add_argument("--out-faa", default=None, help="optional EC FASTA output path (omitted when unused)")
    ap.add_argument("--weights-dir", default=DEFAULT_WEIGHTS)
    ap.add_argument("--vocabulary-path", default=f"{PFT_ROOT}/data/random_split/vocabularies/full_EC.json")
    ap.add_argument("--parenthood-path", default=f"{PFT_ROOT}/data/parenthood/parenthood_jul_2019.json")
    ap.add_argument("--ec-terms-file", default=f"{PFT_ROOT}/data/enzyme_ec_terms.tsv")
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--max-sequence-length", type=int, default=2000)
    ap.add_argument("--token-budget", type=int, default=131072, help="max B*L per batch (v1 worst case: 64*2000=128000)")
    ap.add_argument("--max-batch", type=int, default=1024)
    ap.add_argument("--pad-multiple", type=int, default=16, help="round padded length up (masked; output-neutral)")
    ap.add_argument("--cudnn-benchmark", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N records")
    ap.add_argument("--cpu", action="store_true", help="force CPU execution (for parity tests)")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0 = PyTorch/OMP default)")
    args = ap.parse_args()

    t0 = time.time()
    import numpy as np
    import torch
    import torch.nn.functional as F

    use_cuda = (not args.cpu) and torch.cuda.is_available()
    dev = torch.device("cuda:0" if use_cuda else "cpu")
    model_dtype = torch.float16 if use_cuda else torch.float32
    if use_cuda:
        torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)
    elif args.threads > 0:
        torch.set_num_threads(args.threads)

    with open(args.vocabulary_path, "r") as fh:
        vocab = json.load(fh)
    aa_vocab, labels = list(vocab["amino_acid_vocab"]), list(vocab["label_vocab"])
    with open(args.ec_terms_file, "r", newline="") as fh:
        ec_info = {row["EC Class"]: row["Category"] for row in csv.DictReader(fh, delimiter="\t")}

    data, descs, blocks, flat, lengths = parse_fasta(args.input, aa_vocab)
    if args.limit:
        descs, blocks = descs[: args.limit], blocks[: args.limit]
        lengths = lengths[: args.limit]
        flat = flat[: int(lengths.sum())]
    starts = np.zeros(len(lengths), np.int64)
    if len(lengths) > 1:
        np.cumsum(lengths[:-1], out=starts[1:])
    keep = np.nonzero((lengths >= 1) & (lengths <= args.max_sequence_length))[0]
    uniq_orig, keep_inv = deduplicate_kept(keep, starts, lengths, flat)
    uniq_sort_perm = np.argsort(lengths[uniq_orig], kind="stable")
    sorted_uniq_orig = uniq_orig[uniq_sort_perm]
    t_parse = time.time() - t0
    print(
        f"parsed {len(descs)} records ({len(keep)} kept, {len(sorted_uniq_orig)} unique, "
        f"{int(lengths[keep].sum())} residues) in {t_parse:.2f}s",
        flush=True,
    )

    t_load0 = time.time()
    model = load_fast_proteinfer(args.weights_dir, dev, model_dtype)
    assert model.output_layer.out_features == len(labels)

    # parenthood: parent prob = max over descendants incl. self (== probability_normalizer)
    vidx = {v: i for i, v in enumerate(labels)}
    with open(args.parenthood_path, "r") as fh:
        parenthood = json.load(fh)
    children = reverse_map(parenthood, set(vidx))
    seg, kid = [], []
    for j, lab in enumerate(labels):
        ch = children[lab]
        if len(ch) > 1:  # probability_normalizer leaves size<=1 labels as-is
            for c in ch:
                seg.append(j)
                kid.append(vidx[c])
    seg_t = torch.tensor(seg, dtype=torch.long, device=dev)
    kid_t = torch.tensor(kid, dtype=torch.long, device=dev)
    spec_np = np.array([ec_specificity(l) for l in labels], dtype=np.int16)
    spec_t = torch.tensor(spec_np, device=dev)
    t_load = time.time() - t_load0

    oh_lut = torch.zeros((len(aa_vocab) + 1, len(aa_vocab)), device=dev, dtype=model_dtype)
    oh_lut[: len(aa_vocab)].fill_diagonal_(1.0)

    codes_d = torch.from_numpy(np.append(flat, np.uint8(len(aa_vocab)))).to(dev)  # trailing pad code
    pad_code = codes_d.numel() - 1
    starts_d = torch.from_numpy(starts[sorted_uniq_orig]).to(dev)
    lens_d = torch.from_numpy(lengths[sorted_uniq_orig]).to(dev)
    batches = make_batches(lengths[sorted_uniq_orig], args.token_budget, args.max_batch, args.pad_multiple)
    print(f"loaded model in {t_load:.2f}s; {len(batches)} batches (token_budget={args.token_budget}, max_batch={args.max_batch})", flush=True)

    best_i, best_p = [], []
    t1 = time.time()
    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if use_cuda else contextlib.nullcontext()
    with torch.inference_mode(), amp_ctx:
        for i, j, L in batches:
            s, ln = starts_d[i:j], lens_d[i:j]
            ar = torch.arange(L, device=dev)
            pad_2d = ar[None, :] >= ln[:, None]
            pos = torch.where(pad_2d, pad_code, s[:, None] + ar[None, :])
            x_ncl = F.embedding(codes_d[pos].long(), oh_lut).permute(0, 2, 1).contiguous()
            p = torch.sigmoid(model(x_ncl, ln, pad_2d.unsqueeze(1)))
            if seg_t.numel():
                p = p.scatter_reduce(1, seg_t.expand(p.shape[0], -1), p[:, kid_t], "amax", include_self=True)
            m = p.float() > args.threshold
            sp = torch.where(m, spec_t, -1)
            cand = m & (sp == sp.amax(1, keepdim=True))
            pc = torch.where(cand, p, -1.0)
            bp = pc.amax(1, keepdim=True)
            bi = (cand & (pc == bp)).to(torch.int8).argmax(1)  # first max -> lowest vocab idx (pandas stable sort)
            best_i.append(torch.where(m.any(1), bi, -1).to(torch.int16))
            best_p.append(bp.squeeze(1))
    bi_sorted = torch.cat(best_i).cpu().numpy() if best_i else np.zeros(0, np.int16)
    bp_sorted = torch.cat(best_p).float().cpu().numpy() if best_p else np.zeros(0, np.float32)
    t_gpu = time.time() - t1
    print(f"inference {len(keep)} seqs ({len(sorted_uniq_orig)} unique) in {t_gpu:.2f}s = {len(keep) / max(t_gpu, 1e-9):.0f} seq/s", flush=True)

    uniq_bi = np.empty(len(uniq_orig), dtype=np.int32)
    uniq_bp = np.empty(len(uniq_orig), dtype=np.float32)
    uniq_bi[uniq_sort_perm] = bi_sorted
    uniq_bp[uniq_sort_perm] = bp_sorted

    best_idx = np.full(len(descs), -1, np.int32)
    best_prob = np.zeros(len(descs), np.float32)
    if len(keep):
        best_idx[keep] = uniq_bi[keep_inv]
        best_prob[keep] = uniq_bp[keep_inv]
    hit = np.nonzero(best_idx >= 0)[0]

    ec_cls = [ec_class(l, ec_info) for l in labels]
    out_rows = []
    for k in hit:
        idx_ec = int(best_idx[k])
        desc = descs[k]
        seq_id = desc.split()[0] if desc.split() else ""
        out_rows.append((
            seq_id,
            labels[idx_ec],
            int(spec_np[idx_ec]),
            ec_cls[idx_ec],
            str(np.float32(best_prob[k])),
            desc,
        ))
    out_rows.sort(key=lambda r: r[0])  # Python Timsort is stable, matching pandas sort_values(..., kind="stable")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_tsv)), exist_ok=True)
    tmp_tsv = args.out_tsv + ".tmp"
    with open(tmp_tsv, "w", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        writer.writerow(["sequence_id", "ec_number", "specificity_level", "class", "probability", "description"])
        writer.writerows(out_rows)
    os.replace(tmp_tsv, args.out_tsv)

    if args.out_faa:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_faa)), exist_ok=True)
        tmp_faa = args.out_faa + ".tmp"
        with open(tmp_faa, "wb") as fh:
            for k in hit:
                s, e = blocks[k]
                fh.write(f">{descs[k]} ec={labels[best_idx[k]]} ec_prob={best_prob[k]:.2f}\n".encode())
                fh.write(data[s:e])
        os.replace(tmp_faa, args.out_faa)

    peak_gib = torch.cuda.max_memory_allocated() / 2**30 if use_cuda else 0.0
    print(
        f"wrote {len(hit)} EC hits; total {time.time() - t0:.2f}s "
        f"(parse {t_parse:.2f}s, load {t_load:.2f}s, infer {t_gpu:.2f}s, peak {peak_gib:.2f} GiB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
