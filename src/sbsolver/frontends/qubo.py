"""QUBO frontend conversion wiring.

A QUBO ``z^T Q z`` over ``z in {0, 1}^N`` is converted exactly once into the
canonical Ising pair using the canonical energy convention.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..energy import qubo_to_ising

__all__ = ["prepare_qubo", "evaluate_qubo"]


def _canonical_qubo_copy(Q):
    """Validate/coerce Q and return a read-only canonical copy."""
    if sp.issparse(Q):
        if not isinstance(Q, (sp.csr_matrix, sp.csr_array)):
            from ..errors import ProblemValidationError

            raise ProblemValidationError(
                f"sparse QUBO matrices must be CSR, got {type(Q).__name__}",
                remedy="convert the matrix with Q.tocsr()",
            )
        if Q.data.dtype not in (np.float32, np.float64):
            from ..errors import ProblemValidationError

            raise ProblemValidationError(
                f"unsupported QUBO dtype {Q.data.dtype}",
                remedy="cast the QUBO data to float32 or float64",
            )
        Qc = sp.csr_array(Q, dtype=np.float64, copy=True)
        Qc.sum_duplicates()
        Qc.sort_indices()
        Qc.indices = Qc.indices.astype(np.int64)
        Qc.indptr = Qc.indptr.astype(np.int64)
        Qc.data.setflags(write=False)
        Qc.indices.setflags(write=False)
        Qc.indptr.setflags(write=False)
        return Qc
    try:
        arr = np.asarray(Q, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        from ..errors import ProblemValidationError

        raise ProblemValidationError(
            f"QUBO matrix cannot be converted to a float64 array: {exc}",
            remedy="supply a 2-D numeric QUBO matrix",
        ) from exc
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        from ..errors import ProblemValidationError

        raise ProblemValidationError(
            f"QUBO matrix must be 2-D and square, got shape {arr.shape}",
            remedy="supply an (N, N) QUBO matrix",
        )
    out = np.array(arr, dtype=np.float64, order="C", copy=True)
    out.setflags(write=False)
    return out


def prepare_qubo(Q):
    """Return ``(Q_copy, J, h, offset)`` for a validated QUBO matrix."""
    Qc = _canonical_qubo_copy(Q)
    J, h, offset = qubo_to_ising(Qc)
    return Qc, J, h, float(offset)


def evaluate_qubo(Q, values) -> float:
    """Original-domain QUBO objective ``z^T Q z`` (O(nnz) for sparse Q)."""
    from ..energy import evaluate_qubo as _evaluate

    return _evaluate(Q, values)
