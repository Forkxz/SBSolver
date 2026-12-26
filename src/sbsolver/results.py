"""Immutable solutions, statuses, and reproducible run receipts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, fields
from enum import StrEnum
from types import MappingProxyType

import numpy as np
import scipy.sparse as sp

from ._version import __version__

__all__ = [
    "SolutionStatus",
    "Solution",
    "SolveDiagnostics",
    "RunReceipt",
    "ENERGY_CONVENTION",
    "canonical_json",
    "compute_j_hash",
    "compute_h_hash",
]

ENERGY_CONVENTION = "-0.5*s^T*J*s - h^T*s"


class SolutionStatus(StrEnum):
    """Termination status of a solve."""

    CONVERGED = "converged"
    MAX_STEPS = "max_steps"
    TIMEOUT = "timeout"
    INTERRUPTED = "interrupted"
    DEGENERATE = "degenerate"


def _read_only_copy(array: np.ndarray) -> np.ndarray:
    out = np.array(array, copy=True, order="C")
    out.setflags(write=False)
    return out


@dataclass(frozen=True, slots=True)
class SolveDiagnostics:
    """Opt-in solver counters and auxiliary in-solver timing."""

    per_step_flips: tuple[int, ...]
    touched_nnz: int
    computed_field_rows: int
    skipped_spins: int
    initial_full_field_computed: bool
    elapsed_s: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "per_step_flips",
            tuple(int(v) for v in self.per_step_flips),
        )
        object.__setattr__(self, "touched_nnz", int(self.touched_nnz))
        object.__setattr__(
            self, "computed_field_rows", int(self.computed_field_rows)
        )
        object.__setattr__(self, "skipped_spins", int(self.skipped_spins))
        object.__setattr__(
            self,
            "initial_full_field_computed",
            bool(self.initial_full_field_computed),
        )
        object.__setattr__(self, "elapsed_s", float(self.elapsed_s))


@dataclass(frozen=True, slots=True)
class Solution:
    """Result of one solve, in the user's original variable order and domain."""

    values: np.ndarray
    energy: float
    energy_original: float
    status: SolutionStatus
    steps_run: int
    best_index: int | None
    batch_energies: np.ndarray | None
    warnings: tuple[str, ...]
    receipt: "RunReceipt"
    diagnostics: SolveDiagnostics | None = None

    def __post_init__(self) -> None:
        from .errors import NonFiniteError

        values = _read_only_copy(np.asarray(self.values))
        object.__setattr__(self, "values", values)
        status = self.status
        if not isinstance(status, SolutionStatus):
            try:
                status = SolutionStatus(str(status))
            except ValueError as exc:
                raise ValueError(f"invalid solution status {self.status!r}") from exc
        object.__setattr__(self, "status", status)
        steps_run = int(self.steps_run)
        if steps_run < 0:
            raise ValueError("steps_run must be >= 0")
        object.__setattr__(self, "steps_run", steps_run)
        best_index = None if self.best_index is None else int(self.best_index)
        object.__setattr__(self, "best_index", best_index)
        if self.batch_energies is not None:
            object.__setattr__(
                self,
                "batch_energies",
                _read_only_copy(np.asarray(self.batch_energies, dtype=np.float64)),
            )
        object.__setattr__(self, "warnings", tuple(str(w) for w in self.warnings))
        diagnostics = self.diagnostics
        if diagnostics is not None and not isinstance(diagnostics, SolveDiagnostics):
            diagnostics = SolveDiagnostics(**dict(diagnostics))
        object.__setattr__(self, "diagnostics", diagnostics)
        energy = float(self.energy)
        energy_original = float(self.energy_original)
        if not np.isfinite(energy):
            raise NonFiniteError(
                "solution energy is not finite",
                remedy="reduce the step size or check the problem data for non-finite values",
            )
        if not np.isfinite(energy_original):
            raise NonFiniteError(
                "solution original-domain energy is not finite",
                remedy="check the problem data and the chosen energy offset",
            )
        object.__setattr__(self, "energy", energy)
        object.__setattr__(self, "energy_original", energy_original)


def _canonical_json_text(payload: dict) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def canonical_json(payload) -> str:
    """Canonical compact JSON: sorted keys, no whitespace, ASCII output."""
    return _canonical_json_text(dict(payload))


_RESULT_FIELDS = frozenset({"energy", "energy_original", "steps_run", "warnings"})
_HASH_FIELDS = frozenset({"receipt_hash", "config_execution_hash"})


def _receipt_payload(receipt: "RunReceipt", *, include_hash: bool) -> dict:
    payload = {
        "receipt_schema_version": int(receipt.receipt_schema_version),
        "incremental": bool(receipt.incremental),
        "freeze_wall_spins": bool(receipt.freeze_wall_spins),
        "library_version": receipt.library_version,
        "variant": receipt.variant,
        "variant_params": dict(receipt.variant_params),
        "storage": receipt.storage,
        "device": receipt.device,
        "dtype": receipt.dtype,
        "compute_dtype": receipt.compute_dtype,
        "padding_width": int(receipt.padding_width),
        "tf32": bool(receipt.tf32),
        "sparse_layout": receipt.sparse_layout,
        "input_conversion": receipt.input_conversion,
        "operator": receipt.operator,
        "batch_size": int(receipt.batch_size),
        "seed": int(receipt.seed),
        "steps_requested": int(receipt.steps_requested),
        "steps_run": int(receipt.steps_run),
        "dt": float(receipt.dt),
        "c0": float(receipt.c0),
        "init_range": float(receipt.init_range),
        "n_vars": int(receipt.n_vars),
        "n_spins": int(receipt.n_spins),
        "nnz": int(receipt.nnz),
        "j_hash": receipt.j_hash,
        "h_hash": receipt.h_hash,
        "energy_convention": receipt.energy_convention,
        "offset": float(receipt.offset),
        "frontend": receipt.frontend,
        "bit_encoding": receipt.bit_encoding,
        "warnings": list(receipt.warnings),
        "energy": float(receipt.energy),
        "energy_original": float(receipt.energy_original),
        "config_execution_hash": receipt.config_execution_hash,
    }
    if include_hash:
        payload["receipt_hash"] = receipt.receipt_hash
    return payload


def _config_execution_payload(receipt: "RunReceipt") -> dict:
    """Configuration + resolved-execution digest payload."""

    payload = _receipt_payload(receipt, include_hash=False)
    return {
        key: value
        for key, value in payload.items()
        if key not in _RESULT_FIELDS and key not in _HASH_FIELDS
    }


def _compute_config_execution_hash(receipt: "RunReceipt") -> str:
    payload = _config_execution_payload(receipt)
    return hashlib.sha256(_canonical_json_text(payload).encode("utf-8")).hexdigest()


def _compute_receipt_hash(receipt: "RunReceipt") -> str:
    payload = _receipt_payload(receipt, include_hash=False)
    return hashlib.sha256(_canonical_json_text(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class RunReceipt:
    """Flat, reproducible audit record for one solve."""

    library_version: str
    variant: str
    variant_params: dict
    storage: str
    device: str
    dtype: str
    compute_dtype: str
    padding_width: int
    tf32: bool
    sparse_layout: str
    input_conversion: str
    operator: str
    batch_size: int
    seed: int
    steps_requested: int
    steps_run: int
    dt: float
    init_range: float
    n_vars: int
    n_spins: int
    nnz: int
    j_hash: str
    h_hash: str
    energy_convention: str
    offset: float
    frontend: str
    bit_encoding: str | None
    warnings: tuple[str, ...]
    receipt_hash: str
    energy: float = 0.0
    energy_original: float = 0.0
    c0: float = 0.0
    receipt_schema_version: int = 2
    incremental: bool = False
    freeze_wall_spins: bool = False
    config_execution_hash: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "variant_params", MappingProxyType(dict(self.variant_params))
        )
        object.__setattr__(
            self, "receipt_schema_version", int(self.receipt_schema_version)
        )
        object.__setattr__(self, "incremental", bool(self.incremental))
        object.__setattr__(self, "freeze_wall_spins", bool(self.freeze_wall_spins))
        object.__setattr__(self, "warnings", tuple(str(w) for w in self.warnings))
        object.__setattr__(self, "padding_width", int(self.padding_width))
        object.__setattr__(self, "tf32", bool(self.tf32))
        object.__setattr__(self, "batch_size", int(self.batch_size))
        object.__setattr__(self, "seed", int(self.seed))
        object.__setattr__(self, "steps_requested", int(self.steps_requested))
        object.__setattr__(self, "steps_run", int(self.steps_run))
        object.__setattr__(self, "dt", float(self.dt))
        object.__setattr__(self, "c0", float(self.c0))
        object.__setattr__(self, "init_range", float(self.init_range))
        object.__setattr__(self, "n_vars", int(self.n_vars))
        object.__setattr__(self, "n_spins", int(self.n_spins))
        object.__setattr__(self, "nnz", int(self.nnz))
        object.__setattr__(self, "offset", float(self.offset))
        object.__setattr__(self, "energy", float(self.energy))
        object.__setattr__(self, "energy_original", float(self.energy_original))
        for name in ("library_version", "variant", "storage", "device", "dtype", "j_hash", "h_hash"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"RunReceipt.{name} must be a string")
        object.__setattr__(
            self, "config_execution_hash", _compute_config_execution_hash(self)
        )
        object.__setattr__(self, "receipt_hash", _compute_receipt_hash(self))

    # -- serialization ---------------------------------------------------
    def to_json(self) -> str:
        """Return the canonical JSON encoding (stable across processes)."""
        return _canonical_json_text(_receipt_payload(self, include_hash=True))

    @classmethod
    def from_json(cls, text: str) -> "RunReceipt":
        """Validate and reconstruct a receipt from its canonical JSON."""
        from .errors import ProblemValidationError

        try:
            payload = json.loads(text)
        except (TypeError, ValueError) as exc:
            raise ProblemValidationError(
                f"receipt JSON is not valid: {exc}",
                remedy="pass a string produced by RunReceipt.to_json()",
            ) from exc
        if not isinstance(payload, dict):
            raise ProblemValidationError(
                "receipt JSON must be an object",
                remedy="pass a string produced by RunReceipt.to_json()",
            )
        field_names = {f.name for f in fields(cls)}
        unknown = set(payload) - field_names
        if unknown:
            raise ProblemValidationError(
                f"receipt JSON contains unknown fields {sorted(unknown)}",
                remedy="rebuild the receipt with the current library version",
            )
        version = payload.get("receipt_schema_version")
        if version != 2:
            raise ProblemValidationError(
                f"receipt_schema_version must be 2 (got {version!r}); schema-v1 "
                "receipts are not compatible with the current schema",
                remedy="rebuild the receipt with the current library version",
            )
        required = field_names - {"receipt_hash", "energy", "energy_original"}
        missing = required - set(payload)
        if missing:
            raise ProblemValidationError(
                f"receipt JSON is missing fields {sorted(missing)}",
                remedy="rebuild the receipt with the current library version",
            )
        stored_hash = payload.get("receipt_hash")
        if not isinstance(stored_hash, str):
            raise ProblemValidationError(
                "receipt JSON is missing receipt_hash",
                remedy="rebuild the receipt with the current library version",
            )
        stored_config_hash = payload.get("config_execution_hash")
        if not isinstance(stored_config_hash, str):
            raise ProblemValidationError(
                "receipt JSON is missing config_execution_hash",
                remedy="rebuild the receipt with the current library version",
            )
        data = dict(payload)
        data["warnings"] = tuple(data.get("warnings", ()))
        receipt = cls(**data)
        if receipt.config_execution_hash != stored_config_hash:
            raise ProblemValidationError(
                "config_execution_hash does not match the receipt contents",
                remedy="the receipt was modified or produced by a different version",
            )
        if receipt.receipt_hash != stored_hash:
            raise ProblemValidationError(
                "receipt_hash does not match the receipt contents",
                remedy="the receipt was modified or produced by a different version",
            )
        return receipt


# ---------------------------------------------------------------------------
# Structural hashing (O(nnz); never densifies sparse couplings)
# ---------------------------------------------------------------------------


def compute_j_hash(J) -> str:
    """SHA-256 over canonical coupling bytes (dense C-order / CSR arrays)."""
    digest = hashlib.sha256()
    if sp.issparse(J):
        digest.update(np.ascontiguousarray(J.indptr).tobytes())
        digest.update(np.ascontiguousarray(J.indices).tobytes())
        digest.update(np.ascontiguousarray(J.data).tobytes())
    else:
        digest.update(np.ascontiguousarray(J).tobytes(order="C"))
    return digest.hexdigest()


def compute_h_hash(h) -> str:
    return hashlib.sha256(np.ascontiguousarray(h).tobytes(order="C")).hexdigest()


__version__ = __version__  # re-export convenience (module attribute)
