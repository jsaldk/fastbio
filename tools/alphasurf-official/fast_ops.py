"""Batched versions of two AlphaSurf operators. See LICENSE."""
import numpy as np
import scipy.sparse

def build_grad(verts, edges, edge_tangent_vectors):
    """Same local systems as the scalar loop, batched by outgoing degree."""
    n = len(verts)
    if n == 0:
        return scipy.sparse.csc_matrix((0, 0), dtype=np.float64)
    tail, tip = edges
    keep = np.flatnonzero(tail != tip)
    # Stable ordering preserves both floating-point accumulation and duplicates.
    order = keep[np.argsort(tail[keep], kind="stable")]
    degree = np.bincount(tail[order].astype(np.intp), minlength=n)
    start = degree.cumsum() - degree
    rows = np.repeat(np.arange(n, dtype=np.int32), degree + 1)
    cols = np.empty_like(rows)
    values = np.empty(rows.size, dtype=np.complex128)
    reg = 1e-5 * np.eye(2)
    for d in np.unique(degree):
        ids = np.flatnonzero(degree == d)
        pos = (start[ids] + ids)[:, None] + np.arange(d + 1)
        cols[pos[:, 0]] = ids
        if d == 0:
            values[pos[:, 0]] = 0.0
            continue
        ix = order[start[ids, None] + np.arange(d)]
        cols[pos[:, 1:]] = tip[ix]
        lhs = np.ascontiguousarray(edge_tangent_vectors[ix], dtype=np.float64)
        lt = lhs.swapaxes(1, 2)
        inv = np.linalg.inv(lt @ lhs + reg) @ lt
        # Keep the original BLAS multiplication, including the diagonal column.
        rhs = np.eye(d, d + 1, k=1)
        rhs[:, 0] = -1.0
        sol = inv @ rhs
        values[pos] = sol[:, 0] + 1j * sol[:, 1]
    return scipy.sparse.coo_matrix((values, (rows, cols)), shape=(n, n)).tocsc()


def cluster_triangles_by_vertex_sharing(faces):
    """Label components by first face, including vertex-only contacts."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if len(faces) == 0:
        return np.empty(0, np.int32), np.empty(0, np.int32)
    # In a bipartite graph the face nodes come first. Compress vertex IDs
    # only if the indexing is sparse (or negative), bounding memory by O(F).
    n = len(faces)
    flat = np.asarray(faces, dtype=np.int64).ravel()
    if flat.min() < 0 or flat.max() > 3 * n:
        flat = np.unique(flat, return_inverse=True)[1]
    m = n + int(flat.max()) + 1
    graph = coo_matrix((np.ones(flat.size, np.int8),
                        (np.repeat(np.arange(n), 3), n + flat)), shape=(m, m))
    labels = connected_components(graph, directed=False)[1][:n]
    # Explicit remapping protects output order across SciPy versions.
    _, first, groups, counts = np.unique(
        labels, return_index=True, return_inverse=True, return_counts=True
    )
    by_first = np.argsort(first)
    remap = np.empty(len(first), dtype=np.int32)
    remap[by_first] = np.arange(len(first))
    return remap[groups], counts[by_first].astype(np.int32)
