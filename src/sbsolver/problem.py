"""Immutable problem model: canonical Ising pair plus frontend metadata."""

from __future__ import annotations

from types import MappingProxyType

import numpy as np
import scipy.sparse as sp

from .energy import canonical_energy as _canonical_energy
from .energy import evaluate_polynomial, evaluate_qubo
from .errors import NonFiniteError, ProblemValidationError
from .results import compute_h_hash, compute_j_hash

__all__ = ["Problem"]

_DOMAINS = ("spin", "binary", "integer")


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _dense_coupling_copy(J) -> np.ndarray:
    if sp.issparse(J):
        raise ProblemValidationError(
            "internal error: sparse input passed to the dense coupling path",
            remedy="convert the matrix to CSR explicitly",
        )
    if isinstance(J, np.ndarray):
        if J.dtype not in (np.float32, np.float64):
            raise ProblemValidationError(
                f"unsupported dense coupling dtype {J.dtype}",
                remedy="cast the coupling matrix to float32 or float64",
            )
        arr = np.array(J, copy=True, order="C")
    else:
        try:
            arr = np.asarray(J, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ProblemValidationError(
                f"coupling matrix cannot be converted to a float64 array: {exc}",
                remedy="supply a 2-D numeric array of shape (N, N)",
            ) from exc
        if arr.ndim == 2:
            arr = np.array(arr, dtype=np.float64, order="C", copy=True)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ProblemValidationError(
            f"coupling matrix must be 2-D and square, got shape {arr.shape}",
            remedy="supply an (N, N) coupling matrix",
        )
    if arr.shape[0] < 1:
        raise ProblemValidationError(
            "coupling matrix must have at least one variable",
            remedy="supply a non-empty problem",
        )
    if not np.all(np.isfinite(arr)):
        raise NonFiniteError(
            "coupling matrix contains NaN or inf",
            remedy="remove or replace non-finite entries",
        )
    max_abs = float(np.max(np.abs(arr)))
    atol = np.finfo(arr.dtype).eps * max(1.0, max_abs) * 8.0
    if not np.allclose(arr, arr.T, rtol=0.0, atol=atol, equal_nan=False):
        raise ProblemValidationError(
            "coupling matrix J must be symmetric",
            remedy="symmetrize explicitly before calling; the library never does it for you",
        )
    if np.any(np.diagonal(arr) != 0):
        raise ProblemValidationError(
            "coupling matrix must have an exact zero diagonal",
            remedy="move diagonal terms into h",
        )
    out = np.array(arr, dtype=arr.dtype, order="C", copy=True)
    out.setflags(write=False)
    return out


def _sparse_coupling_copy(J):
    if not isinstance(J, (sp.csr_matrix, sp.csr_array)):
        raise ProblemValidationError(
            f"sparse coupling matrices must be CSR, got {type(J).__name__}",
            remedy="convert the matrix with J.tocsr()",
        )
    if J.ndim != 2 or J.shape[0] != J.shape[1]:
        raise ProblemValidationError(
            f"coupling matrix must be 2-D and square, got shape {J.shape}",
            remedy="supply an (N, N) coupling matrix",
        )
    n = int(J.shape[0])
    if n < 1:
        raise ProblemValidationError(
            "coupling matrix must have at least one variable",
            remedy="supply a non-empty problem",
        )
    if J.data.dtype not in (np.float32, np.float64):
        raise ProblemValidationError(
            f"unsupported sparse coupling dtype {J.data.dtype}",
            remedy="cast the CSR data to float32 or float64",
        )
    if J.indices.dtype not in (np.int32, np.int64) or J.indptr.dtype not in (
        np.int32,
        np.int64,
    ):
        raise ProblemValidationError(
            "CSR indices and indptr must be int32 or int64",
            remedy="normalize the CSR index dtype before calling",
        )
    if J.data.size and not np.all(np.isfinite(J.data)):
        raise NonFiniteError(
            "coupling matrix contains NaN or inf",
            remedy="remove or replace non-finite entries",
        )

    row_of_entry = np.repeat(np.arange(n, dtype=np.int64), np.diff(J.indptr))
    # Symmetry (value based, ignoring explicit zeros).
    diff = sp.csr_array(J - J.T)
    diff.eliminate_zeros()
    max_abs = float(np.max(np.abs(J.data))) if J.data.size else 0.0
    atol = np.finfo(J.data.dtype).eps * max(1.0, max_abs) * 8.0
    if diff.nnz and float(np.max(np.abs(diff.data))) > atol:
        upper_only = bool(
            np.all(J.indices >= row_of_entry)
            and (J.indices.size == 0 or np.any(J.indices > row_of_entry))
        )
        if upper_only:
            raise ProblemValidationError(
                "CSR coupling matrix appears to store only the upper triangle",
                remedy="store both (i, j) and (j, i) entries",
            )
        raise ProblemValidationError(
            "coupling matrix J must be symmetric",
            remedy="symmetrize explicitly before calling; the library never does it for you",
        )

    # Zero diagonal: diagonal entries must be absent or exactly zero.
    on_diagonal = J.indices == row_of_entry
    if np.any(on_diagonal) and np.any(J.data[on_diagonal] != 0):
        raise ProblemValidationError(
            "coupling matrix must have an exact zero diagonal",
            remedy="move diagonal terms into h",
        )

    # Canonical CSR: sorted indices within each row, no duplicate columns.
    if J.indices.size > 1:
        same_row = row_of_entry[1:] == row_of_entry[:-1]
        unsorted = same_row & (J.indices[1:] < J.indices[:-1])
        duplicated = same_row & (J.indices[1:] == J.indices[:-1])
        if np.any(unsorted) or np.any(duplicated):
            raise ProblemValidationError(
                "CSR coupling matrix is not in canonical form "
                "(indices must be sorted with no duplicates)",
                remedy="call sort_indices() and sum_duplicates() before calling",
            )

    data = np.array(J.data, dtype=J.data.dtype, copy=True)
    indices = np.array(J.indices, dtype=np.int64, copy=True)
    indptr = np.array(J.indptr, dtype=np.int64, copy=True)
    data.setflags(write=False)
    indices.setflags(write=False)
    indptr.setflags(write=False)
    return sp.csr_array((data, indices, indptr), shape=(n, n))


def _field_copy(h, n: int, dtype) -> np.ndarray:
    if h is None:
        out = np.zeros(n, dtype=dtype)
    else:
        if isinstance(h, np.ndarray):
            if h.dtype not in (np.float32, np.float64):
                raise ProblemValidationError(
                    f"unsupported field dtype {h.dtype}",
                    remedy="cast h to float32 or float64",
                )
            if h.dtype != dtype:
                raise ProblemValidationError(
                    f"field dtype {h.dtype} does not match coupling dtype {dtype}",
                    remedy="cast h to the same dtype as J",
                )
            arr = np.asarray(h)
        else:
            try:
                arr = np.asarray(h, dtype=dtype)
            except (TypeError, ValueError) as exc:
                raise ProblemValidationError(
                    f"field h cannot be converted to a {dtype} array: {exc}",
                    remedy="supply a 1-D numeric field of length N",
                ) from exc
        if arr.ndim != 1 or arr.shape[0] != n:
            raise ProblemValidationError(
                f"field h must have shape ({n},), got shape {arr.shape}",
                remedy="supply len(h) == N",
            )
        if not np.all(np.isfinite(arr)):
            raise NonFiniteError(
                "field h contains NaN or inf",
                remedy="remove or replace non-finite field entries",
            )
        out = np.array(arr, dtype=dtype, order="C", copy=True)
    out.setflags(write=False)
    return out


def _normalize_labels(labels, n_vars: int) -> tuple:
    if labels is None:
        return tuple(range(n_vars))
    try:
        tup = tuple(labels)
    except TypeError as exc:
        raise ProblemValidationError(
            "labels must be an iterable of hashable values",
            remedy="supply a sequence of unique labels",
        ) from exc
    if len(tup) != n_vars:
        raise ProblemValidationError(
            f"labels length {len(tup)} does not match variable count {n_vars}",
            remedy=f"supply exactly {n_vars} unique labels",
        )
    try:
        unique = len(set(tup))
    except TypeError as exc:
        raise ProblemValidationError(
            "labels must be hashable",
            remedy="use strings, integers, or tuples as labels",
        ) from exc
    if unique != n_vars:
        raise ProblemValidationError(
            "labels must be unique",
            remedy="make labels unique",
        )
    return tup


def _check_offset(offset) -> float:
    if isinstance(offset, bool) or not isinstance(
        offset, (int, float, np.integer, np.floating)
    ):
        raise ProblemValidationError(
            f"offset must be a finite number, got {type(offset).__name__}",
            remedy="supply a finite offset",
        )
    value = float(offset)
    if not np.isfinite(value):
        raise NonFiniteError(
            "offset is not finite",
            remedy="supply a finite offset",
        )
    return value


class Problem:
    """Validated, immutable optimization problem in canonical Ising form.

    Construct through :meth:`from_ising`, :meth:`from_qubo`,
    :meth:`from_polynomial`, or :meth:`from_dimod`.
    """

    __slots__ = (
        "_J",
        "_h",
        "_n_vars",
        "_n_spins",
        "_domain",
        "_labels",
        "_offset",
        "_frontend",
        "_bit_widths",
        "_bit_offsets",
        "_original",
        "_j_hash",
        "_h_hash",
    )

    def __init__(
        self,
        J,
        h=None,
        *,
        domain: str = "spin",
        labels=None,
        offset: float = 0.0,
        frontend: str = "ising",
        bit_widths=None,
        bit_offsets=None,
        n_vars: int | None = None,
        original=None,
    ) -> None:
        if domain not in _DOMAINS:
            raise ProblemValidationError(
                f"unsupported variable domain {domain!r}",
                remedy='use domain "spin", "binary", or "integer"',
            )
        if sp.issparse(J):
            Jc = _sparse_coupling_copy(J)
            dtype = Jc.data.dtype
        else:
            Jc = _dense_coupling_copy(J)
            dtype = Jc.dtype
        n_spins = int(Jc.shape[0])
        hc = _field_copy(h, n_spins, dtype)

        if domain == "integer":
            if n_vars is None:
                raise ProblemValidationError(
                    "integer-domain problems require an explicit n_vars",
                    remedy="pass n_vars matching the number of user integer variables",
                )
            if not _is_int(n_vars) or int(n_vars) < 1:
                raise ProblemValidationError(
                    f"n_vars must be a positive integer, got {n_vars!r}",
                    remedy="supply n_vars >= 1",
                )
            n_vars = int(n_vars)
            if bit_widths is None:
                raise ProblemValidationError(
                    "integer-domain problems require bit_widths",
                    remedy="pass bit_widths={variable_index: positive_bit_count}",
                )
            try:
                widths = tuple(int(bit_widths[i]) for i in range(n_vars))
            except (KeyError, TypeError) as exc:
                raise ProblemValidationError(
                    "bit_widths must provide a positive bit count per integer variable",
                    remedy="pass bit_widths={variable_index: positive_bit_count}",
                ) from exc
            if any(w < 1 for w in widths) or sum(widths) != n_spins:
                raise ProblemValidationError(
                    f"bit_widths {widths} are inconsistent with n_spins={n_spins}",
                    remedy="ensure sum(bit_widths.values()) equals J.shape[0]",
                )
            offsets = np.zeros(n_vars, dtype=np.int64)
            if n_vars > 1:
                offsets[1:] = np.cumsum(np.asarray(widths[:-1], dtype=np.int64))
            offsets.setflags(write=False)
            bit_widths = widths
            bit_offsets = offsets
        else:
            if n_vars is None:
                n_vars = n_spins
            if not _is_int(n_vars) or int(n_vars) != n_spins:
                raise ProblemValidationError(
                    f"n_vars={n_vars!r} must equal the spin count {n_spins} "
                    f"for domain {domain!r}",
                    remedy="supply one label per variable",
                )
            n_vars = n_spins
            bit_widths = None
            bit_offsets = None

        labels_t = _normalize_labels(labels, n_vars)
        offset_v = _check_offset(offset)

        self._J = Jc
        self._h = hc
        self._n_vars = n_vars
        self._n_spins = n_spins
        self._domain = domain
        self._labels = labels_t
        self._offset = offset_v
        self._frontend = str(frontend)
        self._bit_widths = bit_widths
        self._bit_offsets = bit_offsets
        self._original = dict(original) if original is not None else {"kind": "ising"}
        self._j_hash = compute_j_hash(Jc)
        self._h_hash = compute_h_hash(hc)

    # -- properties ------------------------------------------------------
    @property
    def J(self):
        return self._J

    @property
    def h(self) -> np.ndarray:
        return self._h

    @property
    def n_vars(self) -> int:
        return self._n_vars

    @property
    def n_spins(self) -> int:
        return self._n_spins

    @property
    def nnz(self) -> int:
        if sp.issparse(self._J):
            return int(self._J.nnz)
        return int(self._J.size)

    @property
    def domain(self) -> str:
        return self._domain

    @property
    def labels(self) -> tuple:
        return self._labels

    @property
    def offset(self) -> float:
        return self._offset

    @property
    def frontend(self) -> str:
        return self._frontend

    @property
    def bit_encoding(self) -> str | None:
        return "unsigned_le" if self._domain == "integer" else None

    @property
    def bit_widths(self):
        return self._bit_widths

    @property
    def bit_offsets(self):
        return self._bit_offsets

    @property
    def is_sparse(self) -> bool:
        return sp.issparse(self._J)

    @property
    def original_domain(self) -> dict:
        return MappingProxyType(
            {
                "frontend": self._frontend,
                "domain": self._domain,
                "bit_encoding": self.bit_encoding,
            }
        )

    @property
    def j_hash(self) -> str:
        return self._j_hash

    @property
    def h_hash(self) -> str:
        return self._h_hash

    def __repr__(self) -> str:  # pragma: no cover - presentation only
        return (
            f"Problem(n_vars={self._n_vars}, n_spins={self._n_spins}, "
            f"domain={self._domain!r}, frontend={self._frontend!r}, "
            f"storage={'sparse' if self.is_sparse else 'dense'})"
        )

    # -- construction ----------------------------------------------------
    @classmethod
    def from_ising(cls, J, h=None, *, labels=None, offset: float = 0.0) -> "Problem":
        return cls(
            J,
            h,
            domain="spin",
            labels=labels,
            offset=offset,
            frontend="ising",
            original={"kind": "ising"},
        )

    @classmethod
    def from_qubo(cls, Q, *, labels=None) -> "Problem":
        from .frontends.qubo import prepare_qubo

        Qc, J, h, offset = prepare_qubo(Q)
        return cls(
            J,
            h,
            domain="binary",
            labels=labels,
            offset=offset,
            frontend="qubo",
            n_vars=int(J.shape[0]),
            original={"kind": "qubo", "Q": Qc, "extra_offset": 0.0},
        )

    @classmethod
    def from_polynomial(
        cls,
        coefficients,
        n_vars: int,
        *,
        domain: str = "binary",
        bit_widths=None,
        labels=None,
        offset: float = 0.0,
    ) -> "Problem":
        from .frontends.polynomial import prepare_polynomial

        J, h, total_offset, widths, bit_offsets, coeffs = prepare_polynomial(
            coefficients,
            n_vars,
            domain=domain,
            bit_widths=bit_widths,
            offset=offset,
        )
        return cls(
            J,
            h,
            domain=domain,
            labels=labels,
            offset=total_offset,
            frontend="polynomial",
            bit_widths=widths,
            bit_offsets=bit_offsets,
            n_vars=int(n_vars),
            original={
                "kind": "polynomial",
                "coefficients": coeffs,
                "extra_offset": float(offset),
            },
        )

    @classmethod
    def from_dimod(cls, model, *, labels=None) -> "Problem":
        from .frontends.dimod_adapter import prepare_dimod

        data = prepare_dimod(model)
        label_values = data["labels"] if labels is None else labels
        return cls(
            data["J"],
            data["h"],
            domain=data["domain"],
            labels=label_values,
            offset=data["offset"],
            frontend="dimod",
            n_vars=data["n_vars"],
            original=data["original"],
        )

    # -- domain conversion ----------------------------------------------
    def _validate_user_values(self, values) -> np.ndarray:
        arr = np.asarray(values)
        if self._domain == "binary":
            if arr.dtype.kind == "f":
                ok = np.all((arr == 0.0) | (arr == 1.0))
            else:
                ok = np.all((arr == 0) | (arr == 1)) if arr.size else True
            if not ok:
                raise ProblemValidationError(
                    "binary-domain values must be 0 or 1",
                    remedy="pass int8 values in {0, 1}",
                )
            return arr.astype(np.int64)
        # integer domain
        if arr.dtype.kind not in "iu":
            raise ProblemValidationError(
                "integer-domain values must have an integer dtype",
                remedy="pass int64 values in the declared bit ranges",
            )
        vals = arr.astype(np.int64)
        for i, width in enumerate(self._bit_widths):
            lo, hi = 0, (1 << int(width)) - 1
            if vals.size and (np.any(vals[..., i] < lo) or np.any(vals[..., i] > hi)):
                raise ProblemValidationError(
                    f"integer value for variable {i} is outside [0, {hi}]",
                    remedy=f"use bit_widths[{i}]={width} and encode unsigned little-endian",
                )
        return vals

    def to_spins(self, values):
        """Map user-domain values to internal spin values (leading dims allowed)."""
        arr = np.asarray(values)
        if arr.ndim < 1 or arr.shape[-1] != self._n_vars:
            raise ProblemValidationError(
                f"values must have final dimension {self._n_vars}, got shape {arr.shape}",
                remedy="supply one user-domain value per variable",
            )
        if self._domain == "spin":
            if not np.all((arr == 1) | (arr == -1)):
                raise ProblemValidationError(
                    "spin-domain values must be -1 or +1",
                    remedy="map binary values with to_spins or pass spin values",
                )
            return arr.astype(np.int8)
        if self._domain == "binary":
            if not np.all((arr == 0) | (arr == 1)):
                raise ProblemValidationError(
                    "binary-domain values must be 0 or 1",
                    remedy="pass int8 values in {0, 1}",
                )
            return (2 * arr.astype(np.int8) - 1).astype(np.int8)
        vals = self._validate_user_values(arr)
        lead = vals.shape[:-1]
        bits = np.empty(lead + (self._n_spins,), dtype=np.int8)
        for i, width in enumerate(self._bit_widths):
            v = vals[..., i]
            start = int(self._bit_offsets[i])
            for b in range(int(width)):
                bits[..., start + b] = ((v >> b) & 1).astype(np.int8)
        return (2 * bits - 1).astype(np.int8)

    def from_spins(self, spins):
        """Map internal spin values back to the user domain (leading dims allowed)."""
        arr = np.asarray(spins)
        if arr.ndim < 1 or arr.shape[-1] != self._n_spins:
            raise ProblemValidationError(
                f"spins must have final dimension {self._n_spins}, got shape {arr.shape}",
                remedy="supply one spin per internal variable",
            )
        if not np.all((arr == 1) | (arr == -1)):
            raise ProblemValidationError(
                "spin values must be exactly -1 or +1",
                remedy="the solver must return valid spins",
            )
        spins_i8 = arr.astype(np.int8)
        if self._domain == "spin":
            return spins_i8
        if self._domain == "binary":
            return ((spins_i8 + 1) // 2).astype(np.int8)
        bits = (spins_i8 + 1) // 2
        lead = bits.shape[:-1]
        out = np.zeros(lead + (self._n_vars,), dtype=np.int64)
        for i, width in enumerate(self._bit_widths):
            start = int(self._bit_offsets[i])
            acc = np.zeros(lead, dtype=np.int64)
            for b in range(int(width)):
                acc += (bits[..., start + b].astype(np.int64) << b)
            out[..., i] = acc
        return out

    # -- energies --------------------------------------------------------
    def canonical_energy(self, spins) -> float:
        """Canonical ``E_std = -0.5 * s^T J s - h^T s`` for internal spins."""
        arr = np.asarray(spins)
        if arr.ndim != 1 or arr.shape[0] != self._n_spins:
            raise ProblemValidationError(
                f"canonical_energy expects shape ({self._n_spins},), got {arr.shape}",
                remedy="use Problem.to_spins for user-domain values",
            )
        if not np.all((arr == 1) | (arr == -1)):
            raise ProblemValidationError(
                "spin values must be exactly -1 or +1",
                remedy="use Problem.to_spins to convert user values",
            )
        return _canonical_energy(self._J, self._h, arr)

    def energy(self, values) -> float:
        """Original-domain objective for a single user-domain assignment."""
        arr = np.asarray(values)
        if arr.ndim != 1 or arr.shape[0] != self._n_vars:
            raise ProblemValidationError(
                f"energy expects shape ({self._n_vars},), got {arr.shape}",
                remedy="supply one user-domain value per variable",
            )
        if self._domain == "spin":
            spins = self.to_spins(arr)
            value = _canonical_energy(self._J, self._h, spins) + self._offset
        else:
            vals = self._validate_user_values(arr)
            kind = self._original.get("kind")
            if kind == "qubo":
                value = evaluate_qubo(
                    self._original["Q"], vals.astype(np.float64)
                ) + float(self._original.get("extra_offset", 0.0))
            elif kind == "polynomial":
                value = evaluate_polynomial(
                    self._original["coefficients"], vals
                ) + float(self._original.get("extra_offset", 0.0))
            else:
                spins = self.to_spins(arr)
                value = _canonical_energy(self._J, self._h, spins) + self._offset
        value = float(value)
        if not np.isfinite(value):
            raise NonFiniteError(
                "original-domain energy is not finite",
                remedy="check the problem data and energy offset",
            )
        return value
