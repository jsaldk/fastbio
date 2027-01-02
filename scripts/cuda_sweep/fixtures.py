"""Small deterministic inputs and independent integer oracles for actual CUDA ABIs."""
import ctypes as C
from dataclasses import dataclass

import numpy as np


class Ungapped(C.Structure):
    """tools/mmseqs-fast/cuda/ungapped.cu takes this struct by value."""
    _fields_ = [
        ("tres", C.c_uint64), ("toff", C.c_uint64), ("tlen", C.c_uint64),
        ("tkey", C.c_uint64), ("nt", C.c_uint32), ("qprof", C.c_uint64),
        ("qprof_off", C.c_uint64), ("qlen", C.c_uint64), ("qcap", C.c_uint64),
        ("tile_start", C.c_uint32), ("first_tile", C.c_uint32),
        ("last_tile", C.c_uint32), ("bnd", C.c_uint64),
        ("scores", C.c_uint64), ("score_stride", C.c_uint64),
    ]


@dataclass
class Fixture:
    symbol: str
    grid: tuple
    inputs: tuple
    expected: np.ndarray
    params: object  # fn(device pointers including output) -> by-value launch args


def ungapped_reference(t, profile, caps):
    # Independent row-major dynamic program. Code 21 is target padding.
    n, _, width = profile.shape
    padded = np.pad(profile.astype(np.int16), ((0, 0), (0, 1), (0, 0)),
                    constant_values=-1024)
    h = np.zeros((n, len(t), width + 1), np.int16)
    best = np.zeros(h.shape[:2], np.int16)
    for col in t.T:
        h[:, :, 1:] = np.maximum(0, h[:, :, :-1] + padded[:, col, :])
        np.maximum(best, h.max(axis=2), out=best)
    return np.minimum(best, caps[:, None]).astype(np.uint8)


def mmseqs(k):
    rng = np.random.default_rng(42 + k)
    nq, nt, width, length = 4, 8195, 64 * k - 5, 264
    # Reuse 31 independent patterns to keep CPU oracle cost bounded while
    # filling a large grid. Test tail padding, short final block and key order.
    bank = rng.integers(0, 21, size=(31, length), dtype=np.uint8)
    for i, row in enumerate(bank):
        row[length - i % 4:] = 21
    idx = np.arange(nt) % len(bank)
    keys = np.arange(nt, dtype=np.uint32)[::-1].copy()
    profiles = rng.integers(-5, 5, size=(nq, 21, width), dtype=np.int8)
    profiles[0, :, :] = 4  # guaranteed saturation
    caps = np.array([250, 250, 249, 247], dtype=np.uint8)
    expected = np.empty((nq, nt), np.uint8)
    expected[:, keys] = ungapped_reference(bank, profiles, caps)[:, idx]

    def params(tres, toff, tlen, tkey, qprof, qoff, qlen, qcap, out):
        return [Ungapped(tres, toff, tlen, tkey, nt, qprof, qoff, qlen,
                         qcap, 0, 1, 1, 0, out, nt)]

    return Fixture(f"mmsf_ungapped_k{k}", ((nt + 7) // 8, nq),
                   (bank[idx], np.arange(nt, dtype=np.uint32) * (length // 4),
                    np.full(nt, length, np.uint32), keys, profiles,
                    np.arange(nq, dtype=np.uint64) * (21 * width),
                    np.full(nq, width, np.uint32), caps), expected, params)


def pair_reference(rows, table):
    i, j = np.triu_indices(rows.shape[1], 1)
    out = np.empty((len(rows), len(i), 2), np.int32)
    for task, batch in enumerate(rows):
        a, b = batch[i], batch[j]
        ok = (a < 23) & (b < 23)
        out[task, :, 0] = np.where(ok, table[a % 24, b % 24], 0).sum(axis=1)
        out[task, :, 1] = ok.sum(axis=1)
    return out


def jet2():
    rng = np.random.default_rng(17)
    m, width = 17, 257
    rows = rng.integers(0, 25, size=(257, m, width), dtype=np.uint8)
    table = rng.integers(-9, 12, size=(24, 24), dtype=np.int32)
    reference = pair_reference(rows, table)
    tasks, pairs, _ = reference.shape
    count = tasks * pairs

    def params(data, lut, output):
        return [C.c_uint64(data), C.c_int(count), C.c_int(m), C.c_int(width),
                C.c_int(pairs), C.c_uint64(lut), C.c_uint64(output)]

    return Fixture("score_pairs", ((count + 7) // 8, 1), (rows, table), reference, params)
