"""Opt-in sparse vertex reordering with a bounded structural cache.

The default ``sparse_layout="csr"`` performs no reordering.  ``"rcm"`` uses
SciPy's reverse Cuthill-McKee ordering; ``"community"`` prefers
igraph/leidenalg and falls back to deterministic NetworkX Louvain.  All
operations are ``O(nnz)`` and never materialize a dense coupling matrix.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .errors import ConfigurationError, ProblemValidationError

__all__ = [
    "Permutation",
    "IDENTITY_PERMUTATION",
    "validate_csr",
    "structural_hash",
    "weighted_structural_hash",
    "permute_matrix",
    "permute_vector",
    "permute_batch",
    "unpermute_vector",
    "unpermute_batch",
    "rcm_permutation",
    "community_permutation",
    "prepare_permutation",
    "get_permutation",
    "clear_layout_cache",
]

_CACHE_LIMIT = 64
_CACHE: "OrderedDict[tuple, Permutation]" = OrderedDict()
_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True)
class Permutation:
    """Vertex permutation: ``permutation[new_index] = old_index``."""

    permutation: np.ndarray
    inverse: np.ndarray
    layout: str = "csr"

    @property
    def inv_permutation(self) -> np.ndarray:
        return self.inverse

    def __len__(self) -> int:
        return int(self.permutation.shape[0])

    def apply_matrix(self, J):
        order = self.permutation
        if sp.issparse(J):
            out = J[order][:, order]
            return sp.csr_array(out)
        return np.asarray(J)[order][:, order]

    def apply_vector(self, vector):
        return np.asarray(vector)[self.permutation]

    def unpermute_vector(self, vector):
        arr = np.asarray(vector)
        out = np.empty_like(arr)
        out[self.permutation] = arr
        return out

    def apply_batch(self, batch):
        return np.asarray(batch)[self.permutation, :]

    def unpermute_batch(self, batch):
        arr = np.asarray(batch)
        out = np.empty_like(arr)
        out[self.permutation, :] = arr
        return out


def _identity_permutation(n: int, layout: str = "csr") -> Permutation:
    idx = np.arange(int(n), dtype=np.int64)
    idx.setflags(write=False)
    return Permutation(permutation=idx, inverse=idx, layout=layout)


IDENTITY_PERMUTATION = _identity_permutation(0, "csr")


def _make_permutation(order, layout: str) -> Permutation:
    order = np.asarray(order, dtype=np.int64).reshape(-1)
    n = int(order.shape[0])
    if n and not np.array_equal(np.sort(order), np.arange(n, dtype=np.int64)):
        raise ConfigurationError(
            "internal reordering produced an invalid permutation",
            remedy="report this as a bug; the identity layout remains available",
        )
    inv = np.empty(n, dtype=np.int64)
    inv[order] = np.arange(n, dtype=np.int64)
    order.setflags(write=False)
    inv.setflags(write=False)
    return Permutation(permutation=order, inverse=inv, layout=layout)


def validate_csr(J):
    """Validate a CSR coupling matrix against the frozen coupling contract.

    Returns a canonical, read-only ``csr_array`` copy.  Dense input is
    rejected (use the dense frontend instead).
    """
    from .problem import _sparse_coupling_copy

    if not sp.issparse(J):
        raise ProblemValidationError(
            f"sparse layout requires a SciPy CSR matrix, got {type(J).__name__}",
            remedy="convert the coupling matrix with J.tocsr()",
        )
    if not isinstance(J, (sp.csr_matrix, sp.csr_array)):
        raise ProblemValidationError(
            f"sparse coupling matrices must be CSR, got {type(J).__name__}",
            remedy="convert the matrix with J.tocsr()",
        )
    return _sparse_coupling_copy(J)


def structural_hash(J) -> str:
    """SHA-256 of the CSR structure (indptr + indices + shape), ``O(nnz)``."""
    digest = hashlib.sha256()
    digest.update(np.asarray(J.shape, dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(J.indptr, dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(J.indices, dtype=np.int64).tobytes())
    return digest.hexdigest()


def weighted_structural_hash(J) -> str:
    """SHA-256 of CSR shape, structure, and values in ``O(nnz)`` time."""
    digest = hashlib.sha256()
    digest.update(np.asarray(J.shape, dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(J.indptr, dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(J.indices, dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(J.data).tobytes())
    return digest.hexdigest()


def permute_matrix(J, permutation: Permutation):
    return permutation.apply_matrix(J)


def permute_vector(vector, permutation: Permutation):
    return permutation.apply_vector(vector)


def permute_batch(batch, permutation: Permutation):
    return permutation.apply_batch(batch)


def unpermute_vector(vector, permutation: Permutation):
    return permutation.unpermute_vector(vector)


def unpermute_batch(batch, permutation: Permutation):
    return permutation.unpermute_batch(batch)


def _rcm_order(J) -> np.ndarray:
    from scipy.sparse.csgraph import reverse_cuthill_mckee

    n = int(J.shape[0])
    if J.nnz == 0:
        return np.arange(n, dtype=np.int64)
    graph = sp.csr_array(J)
    order = reverse_cuthill_mckee(graph, symmetric_mode=True)
    return np.asarray(order, dtype=np.int64)


def _sorted_communities(communities, degrees) -> list[list[int]]:
    cleaned: list[list[int]] = []
    for community in communities:
        nodes = sorted(
            (int(v) for v in community),
            key=lambda v: (-float(degrees.get(v, 0.0)), v),
        )
        if nodes:
            cleaned.append(nodes)
    cleaned.sort(key=lambda nodes: (nodes[0], len(nodes)))
    return cleaned


def _community_order(J, seed: int) -> np.ndarray:
    n = int(J.shape[0])
    if J.nnz == 0:
        return np.arange(n, dtype=np.int64)
    absJ = abs(sp.csr_array(J))
    upper = sp.triu(absJ, k=1).tocoo()
    rows = upper.row.astype(np.int64)
    cols = upper.col.astype(np.int64)
    weights = upper.data.astype(np.float64)
    degrees = np.zeros(n, dtype=np.float64)
    np.add.at(degrees, rows, np.abs(weights))
    np.add.at(degrees, cols, np.abs(weights))
    degree_map = {i: float(degrees[i]) for i in range(n)}

    communities = None
    igraph_error: Exception | None = None
    try:
        import igraph as ig
        import leidenalg

        graph = ig.Graph(n=n, edges=list(zip(rows.tolist(), cols.tolist())), directed=False)
        partition = leidenalg.find_partition(
            graph,
            leidenalg.ModularityVertexPartition,
            weights=weights.tolist(),
            seed=int(seed),
        )
        communities = [list(cluster) for cluster in partition]
    except Exception as exc:  # ImportError or runtime failure -> fallback
        igraph_error = exc

    if communities is None:
        try:
            import networkx as nx
            from networkx.algorithms.community import louvain_communities

            graph = nx.Graph()
            graph.add_nodes_from(range(n))
            graph.add_weighted_edges_from(
                zip(rows.tolist(), cols.tolist(), np.abs(weights).tolist())
            )
            communities = louvain_communities(
                graph, weight="weight", seed=int(seed)
            )
        except Exception as exc:
            raise ConfigurationError(
                "sparse_layout='community' requires igraph+leidenalg or networkx; "
                f"no usable community backend was found ({igraph_error}, {exc})",
                remedy="install the 'community' extra or use sparse_layout='rcm'",
            ) from exc

    ordered = _sorted_communities(communities, degree_map)
    flat = [node for community in ordered for node in community]
    if len(flat) != n or len(set(flat)) != n:
        # Defensive: fall back to identity if a backend returned a bad partition.
        return np.arange(n, dtype=np.int64)
    return np.asarray(flat, dtype=np.int64)


def rcm_permutation(J) -> Permutation:
    """Reverse Cuthill-McKee permutation (``O(nnz)``)."""
    n = int(J.shape[0])
    if n == 0:
        return IDENTITY_PERMUTATION
    return _make_permutation(_rcm_order(J), "rcm")


def community_permutation(J, seed: int = 0) -> Permutation:
    """Community-based permutation with igraph/leidenalg or NetworkX Louvain."""
    n = int(J.shape[0])
    if n == 0:
        return IDENTITY_PERMUTATION
    return _make_permutation(_community_order(J, seed), "community")


def _cached_permutation(J, layout: str, seed: int) -> Permutation:
    if layout == "community":
        key = ("community", int(seed), weighted_structural_hash(J))
    else:
        key = ("rcm", structural_hash(J))
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            _CACHE.move_to_end(key)
            return cached
    if layout == "rcm":
        perm = rcm_permutation(J)
    elif layout == "community":
        perm = community_permutation(J, seed=seed)
    else:  # pragma: no cover - guarded by prepare_permutation
        raise ConfigurationError(
            f"unknown sparse layout {layout!r}",
            remedy='use "csr", "rcm", or "community"',
        )
    with _CACHE_LOCK:
        _CACHE[key] = perm
        _CACHE.move_to_end(key)
        while len(_CACHE) > _CACHE_LIMIT:
            _CACHE.popitem(last=False)
    return perm


def prepare_permutation(J, layout: str = "csr", seed: int = 0) -> Permutation:
    """Return the permutation for the requested layout (cached for opt-in ones)."""
    n = int(J.shape[0])
    if layout == "csr":
        return _identity_permutation(n, "csr")
    if layout not in ("rcm", "community"):
        raise ConfigurationError(
            f"unknown sparse_layout {layout!r}",
            remedy='use "csr", "rcm", or "community"',
        )
    if not sp.issparse(J):
        raise ProblemValidationError(
            "sparse layouts require a CSR coupling matrix",
            remedy='convert the problem with storage="sparse"',
        )
    return _cached_permutation(sp.csr_array(J), layout, int(seed))


get_permutation = prepare_permutation


def clear_layout_cache() -> None:
    """Clear the bounded layout cache (primarily for tests)."""
    with _CACHE_LOCK:
        _CACHE.clear()
