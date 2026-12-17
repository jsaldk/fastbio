"""Drop-in ``FastSLAEEncoder`` backed by Rust + C AMX/AVX-512 + CUDA."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from slae_fast.native import NativeSLAEEncoder


class FastSLAEEncoder:
    """Drop-in ``FastSLAEEncoder`` compatible with upstream SLAE continuous and discrete pipelines.

    Supports:
    - ``forward(pos, atom_type, edge_index, graph_index, residue_index, n_residues, chunk_edges=...)``
      returning continuous residue embeddings in ``out_dtype`` (``torch.float32`` default for
      reference test parity, or ``torch.bfloat16`` / ``"bf16"``).
    - ``encode_tokens(...)`` returning **just discrete tokens** (``int8`` for ``slae_code64``,
      ``int16`` for ``slae_k512``).
    """

    def __init__(
        self,
        encoder: Any = None,
        *,
        mlp_dtype: Any = None,
        tp_backend: str = "native",
        weights: str | Path | None = None,
        codebook: str | Path | None = None,
        device: str = "auto",
        precision: Any = None,
        out_dtype: Any = "fp32",
        radius: float = 6.0,
        threads: int = 0,
        gpu: int = 0,
    ) -> None:
        self.enc = encoder
        self.tp_backend = tp_backend
        self.mlp_dtype = mlp_dtype
        self.out_dtype = out_dtype

        # Infer device from passed PyTorch encoder if device == "auto"
        if device == "auto" and encoder is not None and hasattr(encoder, "parameters"):
            try:
                p0 = next(encoder.parameters())
                device = "cuda" if p0.is_cuda else "cpu"
                if p0.is_cuda and p0.device.index is not None:
                    gpu = int(p0.device.index)
            except StopIteration:
                pass

        if precision is None:
            if mlp_dtype is not None:
                precision = mlp_dtype
            else:
                precision = "fp32" if encoder is not None else "auto"

        self.native = NativeSLAEEncoder(
            weights=weights,
            codebook=codebook,
            device=device,
            precision=precision,
            threads=threads,
            gpu=gpu,
            radius=radius,
        )
        self.backend_name = self.native.backend_name

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(
        self,
        pos,
        atom_type,
        edge_index,
        graph_index,
        residue_index,
        n_residues: int,
        chunk_edges: int = 1 << 17,  # kept for signature compatibility; native tiling is fixed-VRAM
    ):
        del chunk_edges
        return self.native.encode_arrays(
            pos,
            atom_type,
            residue_index,
            int(n_residues),
            edge_index=edge_index,
            graph_index=graph_index,
            output_mode="continuous",
            out_dtype=self.out_dtype,
            as_torch=True,
        )

    def encode_tokens(
        self,
        pos,
        atom_type,
        edge_index,
        graph_index,
        residue_index,
        n_residues: int,
        *,
        plddt=None,
        min_plddt: float | None = None,
        as_torch: bool = False,
    ):
        """Discrete-only token output (no continuous embeddings returned)."""
        return self.native.encode_arrays(
            pos,
            atom_type,
            residue_index,
            int(n_residues),
            edge_index=edge_index,
            graph_index=graph_index,
            plddt=plddt,
            min_plddt=min_plddt,
            output_mode="discrete",
            as_torch=as_torch,
        )
