"""Offline byte comparison of two CPU kernels with a pinned official source tree."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import scipy.sparse
from scipy.spatial import ConvexHull

import fast_ops
from native_components import load_components

PINS = json.loads(Path(__file__).with_name("pins.json").read_text())


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sources(repo, version):
    files = {}
    for name, digest in PINS[version]["files"].items():
        path = repo / "alphasurf/protein" / name
        if sha256(path) != digest:
            raise ValueError(f"{path} differs from the {version} pin")
        files[name] = path
    return files


def upstream(repo, version):
    # Only the two SHA-checked functions are compiled. Neither uses torch or CGAL.
    env = {"np": np, "scipy": scipy}
    for path in sources(repo, version).values():
        tree = ast.parse(path.read_bytes())
        tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef)
                     and f.name in ("build_grad", "cluster_triangles_by_vertex_sharing")]
        exec(compile(tree, str(path), "exec"), env)
    return env["build_grad"], env["cluster_triangles_by_vertex_sharing"]


def exact(a, b):
    if scipy.sparse.issparse(a):
        return (type(a) is type(b) and a.shape == b.shape and
                all(exact(getattr(a, k), getattr(b, k)) for k in ("data", "indptr", "indices")))
    if isinstance(a, tuple):
        return type(b) is tuple and len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b))
    return bool(a.shape == b.shape and a.dtype == b.dtype and np.isfinite(a).all()
                and a.tobytes() == b.tobytes())


def measure(pair, args, repeats):
    times = [[], []]
    for index in range(-1, repeats):
        results = [None, None]
        for j in ((0, 1) if index % 2 == 0 else (1, 0)):
            t = perf_counter_ns()
            results[j] = pair[j](*args)
            ms = (perf_counter_ns() - t) / 1e6
            if index >= 0:
                times[j].append(ms)
        if not exact(*results):
            raise AssertionError(f"mismatch or non-finite value on pair {index}")
    base, fast = map(median, times)
    return dict(reference_ms=base, candidate_ms=fast, speedup=base/fast,
                paired_ms=list(zip(*times)), bitwise=True)


def check(repo, version, native, repeats):
    if repeats < 1:
        raise ValueError("need a positive number of pairs")
    grad, cluster = upstream(repo, version)
    components = load_components(native) if native else fast_ops.cluster_triangles_by_vertex_sharing
    rng = np.random.default_rng(42)
    for n in (1, 4, 17, 79, 701):
        for degree in (1, 3, 7, 17):
            for dtype in (np.float32, np.float64):
                args = (np.zeros((n, 3)), rng.integers(n, size=(2, degree*n)),
                        rng.standard_normal((2, degree*n)).T.astype(dtype))
                if not exact(grad(*args), fast_ops.build_grad(*args)):
                    raise AssertionError(f"random gradient mismatch with {n} vertices")
        faces = rng.integers(n, size=(n, 3))
        if not exact(cluster(faces), components(faces)):
            raise AssertionError("random component mismatch")

    v = rng.normal(size=(1600, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    f = ConvexHull(v).simplices
    pairs = np.concatenate([f[:, [i, (i+1) % 3]] for i in range(3)])
    edges = np.unique(np.vstack((pairs, pairs[:, ::-1])), axis=0).T
    tangent = rng.normal(size=(edges.shape[1], 2))
    return dict(pin=PINS[version]["revision"], native=bool(native),
                fixture="synthetic unit sphere, 1600 vertices, random tangent vectors",
                gradient=measure((grad, fast_ops.build_grad), (v, edges, tangent), repeats),
                components=measure((cluster, components), (f,), repeats))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--version", choices=PINS, required=True)
    p.add_argument("--native", type=Path)
    p.add_argument("--repeats", type=int, default=20)
    a = p.parse_args()
    print(json.dumps(check(a.repo, a.version, a.native, a.repeats), indent=2))
