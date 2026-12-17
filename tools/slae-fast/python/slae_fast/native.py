"""ctypes bindings to libslae_fast.so (pure Rust + C AMX/AVX-512 + CUDA engine)."""

from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_WEIGHTS = Path(
    os.environ.get(
        "SLAE_FAST_WEIGHTS",
        Path.home() / ".cache" / "fastbio" / "slae-fast" / "autoencoder.slae",
    )
)
FALLBACK_WEIGHTS = Path.home() / ".local" / "share" / "fastbio" / "slae-fast" / "weights" / "autoencoder.slae"
DEFAULT_CODEBOOK_64 = Path(
    os.environ.get(
        "SLAE_CODEBOOK_64",
        Path.home() / ".cache" / "fastbio" / "slae-fast" / "codebook_k64",
    )
)
DEFAULT_CODEBOOK_512 = Path(
    os.environ.get(
        "SLAE_CODEBOOK_512",
        Path.home() / ".cache" / "fastbio" / "slae-fast" / "slae_k512_v1.npy",
    )
)

SLAE_PREC_AUTO = -1
SLAE_PREC_BF16 = 0
SLAE_PREC_FP32 = 1
SLAE_PREC_TF32 = 2
SLAE_PREC_FP8 = 3
SLAE_PREC_FP16 = 4

SLAE_MODE_CONTINUOUS = 0
SLAE_MODE_DISCRETE = 1
SLAE_MODE_BOTH = 2

SLAE_OUT_FP32 = 0
SLAE_OUT_BF16 = 1
SLAE_OUT_FP16 = 2


class _SlaeFastResultEx(ct.Structure):
    _fields_ = [
        ("n_residues", ct.c_size_t),
        ("n_atoms", ct.c_size_t),
        ("avg_neighbors", ct.c_float),
        ("out_dtype", ct.c_int),
        ("output_mode", ct.c_int),
        ("residue_embeddings_f32", ct.POINTER(ct.c_float)),
        ("residue_embeddings_u16", ct.POINTER(ct.c_uint16)),
        ("protein_embedding_f32", ct.c_float * 128),
        ("protein_embedding_u16", ct.c_uint16 * 128),
        ("codes", ct.POINTER(ct.c_int16)),
        ("sequence", ct.c_char_p),
    ]


_LIB_CACHE: ct.CDLL | None = None


def _load_native_lib() -> ct.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    candidates: list[Path] = []
    if env_lib := os.environ.get("SLAE_FAST_LIB"):
        candidates.append(Path(env_lib))
    here = Path(__file__).resolve().parent
    candidates += [
        here / "libslae_fast.so",
        here.parents[1] / "target" / "release" / "libslae_fast.so",
        Path.home() / ".local" / "share" / "fastbio" / "slae-fast" / "lib" / "libslae_fast.so",
        Path("libslae_fast.so"),
    ]
    last_err: Exception | None = None
    for p in candidates:
        if p.name == "libslae_fast.so" and p.parent != Path(".") and not p.is_file():
            continue
        try:
            lib = ct.CDLL(str(p))
            _configure_signatures(lib)
            _LIB_CACHE = lib
            return lib
        except OSError as exc:
            last_err = exc
    raise RuntimeError(
        f"could not load libslae_fast.so (tried {[str(c) for c in candidates]}): {last_err}"
    )


def _configure_signatures(lib: ct.CDLL) -> None:
    lib.slae_fast_set_num_threads.argtypes = [ct.c_int]
    lib.slae_fast_set_num_threads.restype = None

    lib.slae_fast_backend_name.argtypes = [ct.c_void_p]
    lib.slae_fast_backend_name.restype = ct.c_char_p

    lib.slae_fast_create.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_int, ct.c_int, ct.c_int]
    lib.slae_fast_create.restype = ct.c_void_p

    lib.slae_fast_destroy.argtypes = [ct.c_void_p]
    lib.slae_fast_destroy.restype = None

    lib.slae_fast_codebook_k.argtypes = [ct.c_void_p]
    lib.slae_fast_codebook_k.restype = ct.c_int

    lib.slae_fast_encode_pdb_ex.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_float,
        ct.c_float,
        ct.c_int,
        ct.c_int,
        ct.POINTER(_SlaeFastResultEx),
    ]
    lib.slae_fast_encode_pdb_ex.restype = ct.c_int

    lib.slae_fast_free_result_ex.argtypes = [ct.POINTER(_SlaeFastResultEx)]
    lib.slae_fast_free_result_ex.restype = None

    lib.slae_fast_encode_arrays.argtypes = [
        ct.c_void_p,
        ct.c_int,
        ct.POINTER(ct.c_int),
        ct.POINTER(ct.c_int),
        ct.POINTER(ct.c_float),
        ct.POINTER(ct.c_uint8),
        ct.POINTER(ct.c_uint32),
        ct.POINTER(ct.c_uint32),
        ct.POINTER(ct.c_uint32),
        ct.POINTER(ct.c_int),
        ct.c_float,
        ct.POINTER(ct.c_float),
        ct.c_float,
        ct.c_int,
        ct.c_int,
        ct.POINTER(ct.c_float),
        ct.POINTER(ct.c_uint16),
        ct.POINTER(ct.c_int16),
    ]
    lib.slae_fast_encode_arrays.restype = ct.c_int


def _parse_mode(mode: str) -> int:
    m = mode.lower()
    if m == "continuous":
        return SLAE_MODE_CONTINUOUS
    if m in ("discrete", "tokens"):
        return SLAE_MODE_DISCRETE
    if m == "both":
        return SLAE_MODE_BOTH
    raise ValueError(f"unsupported output_mode {mode!r}; expected 'continuous', 'discrete', or 'both'")


def _parse_out_dtype(dtype: Any) -> int:
    if isinstance(dtype, str):
        d = dtype.lower()
        if d in ("fp32", "float32", "f32"):
            return SLAE_OUT_FP32
        if d in ("bf16", "bfloat16"):
            return SLAE_OUT_BF16
        if d in ("fp16", "float16", "f16"):
            return SLAE_OUT_FP16
    else:
        name = getattr(dtype, "__name__", str(dtype)).lower()
        if "bfloat16" in name:
            return SLAE_OUT_BF16
        if "float16" in name:
            return SLAE_OUT_FP16
        if "float32" in name:
            return SLAE_OUT_FP32
    raise ValueError(f"unsupported out_dtype {dtype!r}; expected 'bf16', 'fp32', or 'fp16'")


def _parse_precision(precision: Any) -> int:
    if isinstance(precision, str):
        p = precision.lower()
        return {
            "auto": SLAE_PREC_AUTO,
            "bf16": SLAE_PREC_BF16,
            "bfloat16": SLAE_PREC_BF16,
            "fp16": SLAE_PREC_FP16,
            "float16": SLAE_PREC_FP16,
            "fp32": SLAE_PREC_FP32,
            "float32": SLAE_PREC_FP32,
            "tf32": SLAE_PREC_TF32,
            "fp8": SLAE_PREC_FP8,
        }[p]
    name = str(precision).lower()
    if "bfloat16" in name:
        return SLAE_PREC_BF16
    if "float16" in name:
        return SLAE_PREC_FP16
    if "float32" in name:
        return SLAE_PREC_FP32
    raise ValueError(f"unsupported precision {precision!r}")


def _bf16_u16_to_output(arr_u16: np.ndarray, *, as_torch: bool):
    if as_torch:
        import torch

        return torch.from_numpy(arr_u16.copy()).view(torch.bfloat16)
    return arr_u16


def load_bf16_npy(path: str | Path, *, as_torch: bool = True):
    """Load a raw `<u2` BF16 .npy written by `slae-fast --out-dtype bf16`.

    With ``as_torch=True`` (default), returns a zero-copy ``torch.bfloat16`` tensor.
    With ``as_torch=False``, upcasts cleanly to ``np.float32`` via bit shift.
    """
    raw = np.load(path)
    if raw.dtype == np.uint16:
        if as_torch:
            import torch

            return torch.from_numpy(np.ascontiguousarray(raw)).view(torch.bfloat16)
        return (raw.astype(np.uint32) << 16).view(np.float32)
    if as_torch:
        import torch

        return torch.from_numpy(np.ascontiguousarray(raw))
    return raw


class NativeSLAEEncoder:
    """In-process handle to the pure Rust + C AMX + CUDA SLAE encoder (`libslae_fast.so`)."""

    def __init__(
        self,
        weights: str | Path | None = None,
        *,
        codebook: str | Path | None = None,
        device: str = "auto",
        precision: Any = "auto",
        threads: int = 0,
        gpu: int = 0,
        radius: float = 6.0,
    ) -> None:
        self._lib = _load_native_lib()
        if threads > 0:
            self._lib.slae_fast_set_num_threads(int(threads))
        wpath_opt = weights or os.environ.get("SLAE_FAST_WEIGHTS")
        if wpath_opt:
            wpath = Path(wpath_opt)
        elif DEFAULT_WEIGHTS.is_file():
            wpath = DEFAULT_WEIGHTS
        else:
            wpath = FALLBACK_WEIGHTS
        if not wpath.is_file():
            raise FileNotFoundError(f"SLAE weights not found: {wpath}")
        cb_str = str(codebook) if codebook is not None else os.environ.get("SLAE_FAST_CODEBOOK", "")
        dev_str = str(device).lower()
        if dev_str.startswith("cpu"):
            use_cuda = 0
        elif dev_str.startswith("cuda") or dev_str.startswith("gpu"):
            use_cuda = 1
        else:
            use_cuda = 2  # auto: CUDA if present, else CPU
        prec_code = _parse_precision(precision)
        handle = self._lib.slae_fast_create(
            str(wpath).encode("utf-8"),
            cb_str.encode("utf-8") if cb_str else None,
            int(use_cuda),
            int(gpu),
            int(prec_code),
        )
        if not handle:
            raise RuntimeError(f"slae_fast_create failed for weights={wpath}")
        self._handle = ct.c_void_p(handle)
        self.radius = float(radius)
        self.codebook_k = int(self._lib.slae_fast_codebook_k(self._handle))
        bname = self._lib.slae_fast_backend_name(self._handle)
        self.backend_name = bname.decode("utf-8") if bname else ""

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.slae_fast_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def encode_pdb(
        self,
        path: str | Path,
        *,
        output_mode: str = "both",
        out_dtype: Any = "bf16",
        radius: float | None = None,
        min_plddt: float | None = None,
        as_torch: bool = False,
    ):
        """Encode a PDB/mmCIF structure file.

        - ``output_mode="discrete"``: returns **just tokens** (`int8` for K<=127, `int16` otherwise).
        - ``output_mode="continuous"``: returns dict with `residue_embeddings` & `protein_embedding` in `out_dtype`.
        - ``output_mode="both"``: returns dict with continuous embeddings and `codes`.
        """
        mode_i = _parse_mode(output_mode)
        dt_i = _parse_out_dtype(out_dtype)
        r = self.radius if radius is None else float(radius)
        mp = float(min_plddt) if min_plddt is not None else float("nan")

        res = _SlaeFastResultEx()
        rc = self._lib.slae_fast_encode_pdb_ex(
            self._handle,
            str(path).encode("utf-8"),
            ct.c_float(r),
            ct.c_float(mp),
            ct.c_int(mode_i),
            ct.c_int(dt_i),
            ct.byref(res),
        )
        if rc != 0:
            raise RuntimeError(f"slae_fast_encode_pdb_ex failed with rc={rc} for {path}")
        try:
            n_res = int(res.n_residues)
            n_atoms = int(res.n_atoms)
            avg_nbr = float(res.avg_neighbors)
            seq = res.sequence.decode("utf-8") if res.sequence else ""

            codes = None
            if res.codes:
                raw_c = np.ctypeslib.as_array(res.codes, shape=(n_res,)).copy()
                codes = raw_c.astype(np.int8) if (0 < self.codebook_k <= 127) else raw_c
                if as_torch:
                    import torch

                    codes = torch.from_numpy(codes)

            if mode_i == SLAE_MODE_DISCRETE:
                return codes

            if dt_i == SLAE_OUT_BF16:
                res_u16 = np.ctypeslib.as_array(res.residue_embeddings_u16, shape=(n_res, 128)).copy()
                prot_u16 = np.ctypeslib.as_array(res.protein_embedding_u16, shape=(128,)).copy()
                res_emb = _bf16_u16_to_output(res_u16, as_torch=as_torch)
                prot_emb = _bf16_u16_to_output(prot_u16, as_torch=as_torch)
            elif dt_i == SLAE_OUT_FP16:
                res_emb = np.ctypeslib.as_array(res.residue_embeddings_u16, shape=(n_res, 128)).view(np.float16).copy()
                prot_emb = np.ctypeslib.as_array(res.protein_embedding_u16, shape=(128,)).view(np.float16).copy()
                if as_torch:
                    import torch

                    res_emb = torch.from_numpy(res_emb)
                    prot_emb = torch.from_numpy(prot_emb)
            else:
                res_emb = np.ctypeslib.as_array(res.residue_embeddings_f32, shape=(n_res, 128)).copy()
                prot_emb = np.ctypeslib.as_array(res.protein_embedding_f32, shape=(128,)).copy()
                if as_torch:
                    import torch

                    res_emb = torch.from_numpy(res_emb)
                    prot_emb = torch.from_numpy(prot_emb)

            out = {
                "n_residues": n_res,
                "n_atoms": n_atoms,
                "avg_neighbors": avg_nbr,
                "sequence": seq,
                "residue_embeddings": res_emb,
                "protein_embedding": prot_emb,
            }
            if mode_i == SLAE_MODE_BOTH:
                out["codes"] = codes
            return out
        finally:
            self._lib.slae_fast_free_result_ex(ct.byref(res))

    def encode_arrays(
        self,
        pos,
        atom_type,
        residue_index,
        n_residues: int,
        *,
        edge_index=None,
        graph_index=None,
        radius: float | None = None,
        plddt=None,
        min_plddt: float | None = None,
        output_mode: str = "continuous",
        out_dtype: Any = "bf16",
        as_torch: bool = True,
    ):
        """Encode one or more batched protein graphs from in-memory NumPy/Torch arrays."""
        mode_i = _parse_mode(output_mode)
        dt_i = _parse_out_dtype(out_dtype)
        r = self.radius if radius is None else float(radius)
        mp = float(min_plddt) if min_plddt is not None else float("nan")

        in_device = getattr(pos, "device", None)

        def _to_np(x, dtype):
            if hasattr(x, "detach"):
                x = x.detach().cpu().numpy()
            return np.ascontiguousarray(x, dtype=dtype)

        pos_np = _to_np(pos, np.float32).reshape(-1, 3)
        at_np = _to_np(atom_type, np.uint8).reshape(-1)
        ri_np = _to_np(residue_index, np.uint32).reshape(-1)
        n_atoms_total = int(pos_np.shape[0])

        if graph_index is None:
            n_graphs = 1
            g_atoms = np.array([n_atoms_total], dtype=np.int32)
            g_res = np.array([int(n_residues)], dtype=np.int32)
            gi_np = None
        else:
            gi_np = _to_np(graph_index, np.int64).reshape(-1)
            n_graphs = int(gi_np.max()) + 1 if n_atoms_total > 0 else 0
            g_atoms = np.bincount(gi_np, minlength=n_graphs).astype(np.int32)
            # Determine per-graph residue count from global residue_index ranges
            g_res = np.zeros(n_graphs, dtype=np.int32)
            a_off = 0
            r_cursor = 0
            for g in range(n_graphs):
                na = int(g_atoms[g])
                if g == n_graphs - 1:
                    g_res[g] = int(n_residues) - r_cursor
                else:
                    rmax = int(ri_np[a_off : a_off + na].max()) if na > 0 else (r_cursor - 1)
                    nr = max(0, rmax - r_cursor + 1)
                    g_res[g] = nr
                    r_cursor += nr
                a_off += na

        edge_src_ptr = ct.POINTER(ct.c_uint32)()
        edge_dst_ptr = ct.POINTER(ct.c_uint32)()
        g_edges_ptr = ct.POINTER(ct.c_int)()
        if edge_index is not None:
            ei_np = _to_np(edge_index, np.uint32)
            esrc = np.ascontiguousarray(ei_np[0], dtype=np.uint32)
            edst = np.ascontiguousarray(ei_np[1], dtype=np.uint32)
            if gi_np is None:
                g_edges = np.array([esrc.size], dtype=np.int32)
            else:
                e_graph = gi_np[esrc]
                order = np.argsort(e_graph, kind="stable")
                if not np.all(np.diff(e_graph) >= 0):
                    esrc = np.ascontiguousarray(esrc[order], dtype=np.uint32)
                    edst = np.ascontiguousarray(edst[order], dtype=np.uint32)
                    e_graph = e_graph[order]
                g_edges = np.bincount(e_graph, minlength=n_graphs).astype(np.int32)
            edge_src_ptr = esrc.ctypes.data_as(ct.POINTER(ct.c_uint32))
            edge_dst_ptr = edst.ctypes.data_as(ct.POINTER(ct.c_uint32))
            g_edges_ptr = g_edges.ctypes.data_as(ct.POINTER(ct.c_int))

        plddt_ptr = ct.POINTER(ct.c_float)()
        if plddt is not None:
            plddt_np = _to_np(plddt, np.float32).reshape(-1)
            plddt_ptr = plddt_np.ctypes.data_as(ct.POINTER(ct.c_float))

        out_f32 = None
        out_u16 = None
        out_f32_ptr = ct.POINTER(ct.c_float)()
        out_u16_ptr = ct.POINTER(ct.c_uint16)()
        if mode_i != SLAE_MODE_DISCRETE:
            if dt_i == SLAE_OUT_FP32:
                out_f32 = np.empty((int(n_residues), 128), dtype=np.float32)
                out_f32_ptr = out_f32.ctypes.data_as(ct.POINTER(ct.c_float))
            else:
                out_u16 = np.empty((int(n_residues), 128), dtype=np.uint16)
                out_u16_ptr = out_u16.ctypes.data_as(ct.POINTER(ct.c_uint16))

        codes_np = None
        codes_ptr = ct.POINTER(ct.c_int16)()
        if mode_i != SLAE_MODE_CONTINUOUS:
            codes_np = np.empty((int(n_residues),), dtype=np.int16)
            codes_ptr = codes_np.ctypes.data_as(ct.POINTER(ct.c_int16))

        rc = self._lib.slae_fast_encode_arrays(
            self._handle,
            ct.c_int(n_graphs),
            g_atoms.ctypes.data_as(ct.POINTER(ct.c_int)),
            g_res.ctypes.data_as(ct.POINTER(ct.c_int)),
            pos_np.ctypes.data_as(ct.POINTER(ct.c_float)),
            at_np.ctypes.data_as(ct.POINTER(ct.c_uint8)),
            ri_np.ctypes.data_as(ct.POINTER(ct.c_uint32)),
            edge_src_ptr,
            edge_dst_ptr,
            g_edges_ptr,
            ct.c_float(r),
            plddt_ptr,
            ct.c_float(mp),
            ct.c_int(mode_i),
            ct.c_int(dt_i),
            out_f32_ptr,
            out_u16_ptr,
            codes_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"slae_fast_encode_arrays failed with rc={rc}")

        codes_ret = None
        if codes_np is not None:
            codes_ret = codes_np.astype(np.int8) if (0 < self.codebook_k <= 127) else codes_np
            if as_torch:
                import torch

                codes_ret = torch.from_numpy(codes_ret)
                if in_device is not None:
                    codes_ret = codes_ret.to(in_device)

        if mode_i == SLAE_MODE_DISCRETE:
            return codes_ret

        if dt_i == SLAE_OUT_BF16:
            emb_ret = _bf16_u16_to_output(out_u16, as_torch=as_torch)
        elif dt_i == SLAE_OUT_FP16:
            emb_ret = out_u16.view(np.float16)
            if as_torch:
                import torch

                emb_ret = torch.from_numpy(emb_ret)
        else:
            emb_ret = out_f32
            if as_torch:
                import torch

                emb_ret = torch.from_numpy(emb_ret)

        if as_torch and in_device is not None and hasattr(emb_ret, "to"):
            emb_ret = emb_ret.to(in_device)

        if mode_i == SLAE_MODE_BOTH:
            return emb_ret, codes_ret
        return emb_ret
