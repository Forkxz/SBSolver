"""Canonical Ising energy and frontend conversions.

The canonical internal form is

``E_std(s) = -0.5 * s^T J s - h^T s`` with ``s in {-1, +1}^N``,

``J`` symmetric with a zero diagonal.  All sparse operations here are
``O(nnz)`` and never densify the coupling matrix.
"""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import scipy.sparse as sp

from .errors import NonFiniteError, ProblemValidationError

__all__ = [
    "is_sparse",
    "matvec",
    "frobenius_sq",
    "canonical_energy",
    "canonical_energies",
    "qubo_to_ising",
    "polynomial_to_ising",
    "evaluate_qubo",
    "evaluate_polynomial",
    "dimod_spin_to_ising",
    "dimod_binary_terms",
]


def is_sparse(matrix) -> bool:
    """True for SciPy sparse matrices/arrays (never coerces to dense)."""
    return sp.issparse(matrix)


def matvec(matrix, vector):
    """Native ``matrix @ vector`` for dense or CSR input (O(nnz) when sparse)."""
    if sp.issparse(matrix):
        return matrix.dot(vector)
    return np.matmul(matrix, vector)


def frobenius_sq(matrix) -> float:
    """Squared Frobenius norm in ``O(nnz)`` for sparse input."""
    if sp.issparse(matrix):
        if matrix.nnz == 0:
            return 0.0
        data = np.asarray(matrix.data, dtype=np.float64)
        return float(np.dot(data, data))
    arr = np.asarray(matrix, dtype=np.float64)
    return float(np.linalg.norm(arr) ** 2)


def _as_float64(values) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def canonical_energy(J, h, spins) -> float:
    """Evaluate ``E_std`` for one spin assignment ``spins`` with shape ``(N,)``."""
    s = _as_float64(spins).reshape(-1)
    if s.shape[0] != J.shape[0]:
        raise ProblemValidationError(
            f"spin vector length {s.shape[0]} does not match J dimension {J.shape[0]}",
            remedy="supply one spin value per variable",
        )
    field = matvec(J, s)
    return float(-0.5 * np.dot(s, field) - np.dot(_as_float64(h), s))


def canonical_energies(J, h, spins) -> np.ndarray:
    """Evaluate ``E_std`` for every column of ``spins`` with shape ``(N, B)``."""
    S = _as_float64(spins)
    if S.ndim != 2:
        raise ProblemValidationError(
            "canonical_energies expects an (N, batch_size) spin array",
            remedy="reshape the spin assignment to (N, batch_size)",
        )
    field = matvec(J, S)
    return -0.5 * np.sum(S * field, axis=0) - np.asarray(h, dtype=np.float64) @ S


# ---------------------------------------------------------------------------
# QUBO conversion
# ---------------------------------------------------------------------------


def _qubo_to_ising_dense(Q: np.ndarray):
    if sp.issparse(Q):
        raise ProblemValidationError(
            "internal error: sparse input passed to the dense conversion path",
            remedy="convert the matrix explicitly before calling",
        )
    # Match the sparse conversion: always accumulate in float64 so the
    # original-domain identity stays within 1e-6 on large models.
    Q = np.asarray(Q, dtype=np.float64)
    sym = Q + Q.T
    h = -0.25 * sym.sum(axis=1)
    J = -0.25 * sym
    np.fill_diagonal(J, 0.0)
    offset = 0.25 * (float(Q.sum()) + float(np.trace(Q)))
    return J, h, float(offset)


def _qubo_to_ising_sparse(Q: sp.spmatrix):
    Q = sp.csr_array(Q, dtype=np.float64, copy=True)
    Q.sum_duplicates()
    Q.sort_indices()
    n = Q.shape[0]
    S = sp.csr_array(Q + Q.T, copy=True)
    S.sum_duplicates()
    S.sort_indices()
    diag = Q.diagonal()
    h = -0.25 * np.asarray(S.sum(axis=1)).ravel()
    # Build J = -0.25 * S with all diagonal entries removed (zero diagonal).
    row_of_entry = np.repeat(np.arange(n, dtype=np.int64), np.diff(S.indptr))
    keep = S.indices != row_of_entry
    counts = np.bincount(row_of_entry[keep], minlength=n)
    indptr = np.empty(n + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    J = sp.csr_array(
        (
            -0.25 * np.asarray(S.data[keep], dtype=np.float64),
            np.asarray(S.indices[keep], dtype=np.int64),
            indptr,
        ),
        shape=(n, n),
    )
    offset = 0.25 * (float(Q.sum()) + float(np.sum(diag)))
    return J, h, float(offset)


def qubo_to_ising(Q):
    """Convert a QUBO matrix ``Q`` (dense or CSR) to canonical ``(J, h, offset)``.

    The conversion uses only the symmetric part of ``Q``; the antisymmetric
    part contributes zero to ``z^T Q z``.
    """
    if sp.issparse(Q):
        if not isinstance(Q, (sp.csr_matrix, sp.csr_array)):
            raise ProblemValidationError(
                f"sparse QUBO matrices must be CSR, got {type(Q).__name__}",
                remedy="convert the matrix with Q.tocsr()",
            )
        if Q.shape[0] != Q.shape[1]:
            raise ProblemValidationError(
                f"QUBO matrix must be square, got shape {Q.shape}",
                remedy="supply an (N, N) QUBO matrix",
            )
        if Q.data.dtype not in (np.float32, np.float64):
            raise ProblemValidationError(
                f"unsupported QUBO dtype {Q.data.dtype}",
                remedy="cast the QUBO data to float32 or float64",
            )
        if not np.all(np.isfinite(Q.data)):
            raise NonFiniteError(
                "QUBO matrix contains NaN or inf",
                remedy="remove or replace non-finite QUBO entries",
            )
        return _qubo_to_ising_sparse(Q)
    arr = np.asarray(Q, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ProblemValidationError(
            f"QUBO matrix must be 2-D and square, got shape {arr.shape}",
            remedy="supply an (N, N) QUBO matrix",
        )
    if not np.all(np.isfinite(arr)):
        raise NonFiniteError(
            "QUBO matrix contains NaN or inf",
            remedy="remove or replace non-finite QUBO entries",
        )
    return _qubo_to_ising_dense(arr)


def evaluate_qubo(Q, values) -> float:
    """Evaluate the original QUBO objective ``z^T Q z`` in ``O(nnz)``."""
    z = _as_float64(values).reshape(-1)
    Qz = Q.dot(z) if sp.issparse(Q) else np.asarray(Q, dtype=np.float64) @ z
    return float(np.dot(z, Qz))


# ---------------------------------------------------------------------------
# Polynomial conversion
# ---------------------------------------------------------------------------


def _bit_offsets(n_vars: int, widths: Iterable[int]) -> np.ndarray:
    widths_arr = np.asarray(tuple(widths), dtype=np.int64)
    offsets = np.zeros(n_vars, dtype=np.int64)
    if n_vars > 1:
        offsets[1:] = np.cumsum(widths_arr[:-1])
    return offsets


def _expand_monomial_bits(mono: tuple[int, ...], lengths: tuple[int, ...], offsets: np.ndarray):
    """Expand one monomial into ``(bit, bit)``/``(bit,)`` coefficient terms.

    Only total degree 0, 1 or 2 is supported.  Repeated indices in a degree-2
    monomial are expanded as ``x_i**2`` over the variable's bits.
    """
    if len(mono) == 0:
        return [((), 1.0)]
    if len(mono) == 1:
        i = mono[0]
        start = offsets[i]
        return [((start + b,), float(2 ** b)) for b in range(lengths[i])]
    if len(mono) == 2:
        i, j = mono
        terms = []
        if i == j:
            start = offsets[i]
            for b in range(lengths[i]):
                terms.append(((start + b,), float(2 ** (2 * b))))
            for b in range(lengths[i]):
                for bp in range(b + 1, lengths[i]):
                    terms.append(
                        ((start + b, start + bp), float(2 ** (b + bp + 1)))
                    )
        else:
            si, sj = offsets[i], offsets[j]
            for b in range(lengths[i]):
                for bp in range(lengths[j]):
                    terms.append(((si + b, sj + bp), float(2 ** (b + bp))))
        return terms
    raise ProblemValidationError(
        f"polynomial monomial {mono!r} has degree {len(mono)}",
        remedy="only degrees 0, 1, and 2 are supported; quadratize higher-degree terms",
    )


def _accumulate_binary_term(J, h, degree, bits, coefficient):
    if degree == 0:
        return coefficient
    if degree == 1:
        (b,) = bits
        h[b] -= 0.5 * coefficient
        return 0.5 * coefficient
    b1, b2 = bits
    if b1 == b2:  # defensive: should have been collapsed to a linear term
        h[b1] -= 0.5 * coefficient
        return 0.5 * coefficient
    # a*z_b*z_bp = (a/4)(s_b s_bp + s_b + s_bp + 1); with symmetric J the
    # pair energy is -J_b,bp s_b s_bp, hence J_b,bp = -a/4.
    J[b1, b2] -= 0.25 * coefficient
    J[b2, b1] -= 0.25 * coefficient
    h[b1] -= 0.25 * coefficient
    h[b2] -= 0.25 * coefficient
    return 0.25 * coefficient


def polynomial_to_ising(
    coefficients: Mapping[tuple[int, ...], float],
    n_vars: int,
    domain: str = "binary",
    bit_widths=None,
    *,
    dense: bool = True,
):
    """Expand a degree-2 polynomial into canonical ``(J, h, offset)``.

    Returns ``(J, h, offset, widths, bit_offsets)``.  ``domain="binary"`` uses
    one bit per variable; ``domain="integer"`` uses unsigned little-endian
    binary encoding with the supplied ``bit_widths``.
    """
    if n_vars < 1:
        raise ProblemValidationError(
            f"n_vars must be >= 1, got {n_vars}",
            remedy="supply at least one variable",
        )
    if domain == "binary":
        widths = tuple([1] * n_vars)
    elif domain == "integer":
        if bit_widths is None:
            raise ProblemValidationError(
                "integer polynomial models require explicit bit_widths",
                remedy="supply bit_widths={variable_index: positive_bit_count}",
            )
        unknown = set(bit_widths) - set(range(n_vars))
        if unknown:
            raise ProblemValidationError(
                f"bit_widths refers to unknown variables {sorted(unknown)}",
                remedy=f"only variable indices 0..{n_vars - 1} are valid",
            )
        widths = []
        for i in range(n_vars):
            if i not in bit_widths:
                raise ProblemValidationError(
                    f"bit_widths is missing variable {i}",
                    remedy="supply a positive bit width for every integer variable",
                )
            w = bit_widths[i]
            if isinstance(w, bool) or not isinstance(w, (int, np.integer)) or int(w) < 1:
                raise ProblemValidationError(
                    f"bit width for variable {i} must be a positive integer, got {w!r}",
                    remedy="use bit_widths[i] >= 1",
                )
            widths.append(int(w))
        widths = tuple(widths)
    else:
        raise ProblemValidationError(
            f"unsupported polynomial domain {domain!r}",
            remedy='use domain="binary" or domain="integer"',
        )

    offsets = _bit_offsets(n_vars, widths)
    n_spins = int(sum(widths))
    J = np.zeros((n_spins, n_spins), dtype=np.float64) if dense else None
    sparse_j: dict[tuple[int, int], float] = {}
    h = np.zeros(n_spins, dtype=np.float64)
    offset = 0.0

    for monomial, coefficient in coefficients.items():
        if not isinstance(monomial, tuple):
            raise ProblemValidationError(
                f"polynomial monomial keys must be tuples, got {monomial!r}",
                remedy="use monomial tuples such as (0,) or (0, 1)",
            )
        for index in monomial:
            if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
                raise ProblemValidationError(
                    f"monomial index {index!r} is not an integer variable index",
                    remedy=f"use indices in 0..{n_vars - 1}",
                )
            if not 0 <= int(index) < n_vars:
                raise ProblemValidationError(
                    f"monomial index {index} is outside 0..{n_vars - 1}",
                    remedy=f"use indices in 0..{n_vars - 1}",
                )
        coeff = float(coefficient)
        if not np.isfinite(coeff):
            raise NonFiniteError(
                f"polynomial coefficient for {monomial!r} is not finite",
                remedy="remove or replace NaN/inf coefficients",
            )
        mono = tuple(int(i) for i in monomial)
        for bits, coef in _expand_monomial_bits(mono, widths, offsets):
            a = coeff * coef
            if J is None:
                if len(bits) == 0:
                    offset += a
                elif len(bits) == 1:
                    h[bits[0]] -= 0.5 * a
                    offset += 0.5 * a
                else:
                    b1, b2 = bits
                    lo, hi = (b1, b2) if b1 < b2 else (b2, b1)
                    sparse_j[(lo, hi)] = sparse_j.get((lo, hi), 0.0) - 0.25 * a
                    h[b1] -= 0.25 * a
                    h[b2] -= 0.25 * a
                    offset += 0.25 * a
            else:
                offset += _accumulate_binary_term(J, h, len(bits), bits, a)

    if J is None:
        J = _dict_to_csr(sparse_j, n_spins)
    return J, h, float(offset), widths, offsets


def _dict_to_csr(entries: dict[tuple[int, int], float], n: int):
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for (i, j), value in sorted(entries.items()):
        if value != 0.0:
            rows.append(i)
            cols.append(j)
            data.append(value)
            rows.append(j)
            cols.append(i)
            data.append(value)
    mat = sp.coo_array(
        (np.asarray(data, dtype=np.float64), (np.asarray(rows), np.asarray(cols))),
        shape=(n, n),
    ).tocsr()
    mat.sum_duplicates()
    mat.sort_indices()
    mat.indices = mat.indices.astype(np.int64)
    mat.indptr = mat.indptr.astype(np.int64)
    return sp.csr_array(mat)


def evaluate_polynomial(coefficients: Mapping[tuple[int, ...], float], values) -> float:
    """Evaluate the original polynomial objective for user-domain ``values``."""
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    total = 0.0
    for monomial, coefficient in coefficients.items():
        term = float(coefficient)
        for index in monomial:
            term *= vals[int(index)]
        total += term
    return float(total)


# ---------------------------------------------------------------------------
# dimod conversions
# ---------------------------------------------------------------------------


def dimod_spin_to_ising(linear: Mapping, quadratic: Mapping, n_vars: int):
    """Convert dimod's SPIN convention to canonical ``(J, h)``.

    dimod stores each quadratic term once (``i < j``) and evaluates
    ``offset + sum h_i s_i + sum J_ij s_i s_j``.  The equivalent symmetric
    ``J_d`` satisfies ``J_d[i, j] = J_d[j, i] = coefficient``; canonical
    ``J_std = -J_d`` and ``h_std = -h_d``.
    """
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    h = np.zeros(n_vars, dtype=np.float64)
    for variable, value in linear.items():
        h[int(variable)] = -float(value)
    for (u, v), value in quadratic.items():
        i, j = int(u), int(v)
        if i == j:
            # Dimod folds s_i^2 == 1 into the model constant offset.
            continue
        if i > j:
            i, j = j, i
        rows.extend((i, j))
        cols.extend((j, i))
        data.extend((-float(value), -float(value)))
    J = sp.csr_array(
        (
            np.asarray(data, dtype=np.float64),
            (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)),
        ),
        shape=(n_vars, n_vars),
    )
    J.sum_duplicates()
    J.sort_indices()
    J.indices = J.indices.astype(np.int64)
    J.indptr = J.indptr.astype(np.int64)
    return J, h


def dimod_binary_terms(linear: Mapping, quadratic: Mapping, n_vars: int) -> sp.csr_array:
    """Build a symmetric ``Q`` such that ``z^T Q z`` equals the dimod BQM energy.

    dimod's BINARY energy is ``sum a_i z_i + sum_{i<j} b_ij z_i z_j``; the
    symmetric QUBO representative uses ``Q_ii = a_i`` and
    ``Q_ij = Q_ji = b_ij / 2``.
    """
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for variable, value in linear.items():
        rows.append(int(variable))
        cols.append(int(variable))
        data.append(float(value))
    for (u, v), value in quadratic.items():
        i, j = int(u), int(v)
        if i == j:
            rows.append(i)
            cols.append(i)
            data.append(float(value))
        else:
            rows.extend((i, j))
            cols.extend((j, i))
            data.extend((0.5 * float(value), 0.5 * float(value)))
    Q = sp.csr_array(
        (np.asarray(data, dtype=np.float64), (rows, cols)), shape=(n_vars, n_vars)
    )
    Q.sum_duplicates()
    Q.sort_indices()
    return Q


def check_spin_values(spins) -> np.ndarray:
    """Validate that ``spins`` contains only ``-1``/``+1`` and return float64."""
    s = _as_float64(spins)
    if not np.all((s == 1.0) | (s == -1.0)):
        raise ProblemValidationError(
            "spin values must be exactly -1 or +1",
            remedy="map user values to spins with Problem.to_spins",
        )
    return s
