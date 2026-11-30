"""Optional dimod frontend: ``BinaryQuadraticModel`` input and ``SampleSet`` output.

``dimod`` is imported lazily so that a CPU-only install without the ``dimod``
extra can still ``import sbsolver``.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..energy import dimod_spin_to_ising, qubo_to_ising
from ..errors import BackendUnavailableError, NonFiniteError, ProblemValidationError

__all__ = ["prepare_dimod", "to_sampleset"]


def _require_dimod():
    try:
        import dimod  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on optional install
        raise BackendUnavailableError(
            "dimod is not installed; the dimod frontend requires the optional "
            "'dimod' extra",
            remedy="install the dimod extra (pip install 'sbsolver[dimod]') "
            "or pass a native Ising/QUBO problem",
        ) from exc
    return dimod


def _sparse_binary_qubo(linear, quadratic, n: int) -> sp.csr_array:
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for index, value in linear.items():
        value = float(value)
        if not np.isfinite(value):
            raise NonFiniteError(
                "dimod linear coefficient is not finite",
                remedy="remove or replace non-finite coefficients",
            )
        rows.append(int(index))
        cols.append(int(index))
        data.append(value)
    for (u, v), value in quadratic.items():
        value = float(value)
        if not np.isfinite(value):
            raise NonFiniteError(
                "dimod quadratic coefficient is not finite",
                remedy="remove or replace non-finite coefficients",
            )
        i, j = int(u), int(v)
        if i == j:
            rows.append(i)
            cols.append(j)
            data.append(value)
        else:
            rows.extend((i, j))
            cols.extend((j, i))
            data.extend((0.5 * value, 0.5 * value))
    Q = sp.csr_array(
        (
            np.asarray(data, dtype=np.float64),
            (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)),
        ),
        shape=(n, n),
    )
    Q.sum_duplicates()
    Q.sort_indices()
    Q.indices = Q.indices.astype(np.int64)
    Q.indptr = Q.indptr.astype(np.int64)
    Q.data.setflags(write=False)
    Q.indices.setflags(write=False)
    Q.indptr.setflags(write=False)
    return Q


def prepare_dimod(model) -> dict:
    """Validate a dimod BQM and return canonical construction data."""
    dimod = _require_dimod()
    if not isinstance(model, dimod.BinaryQuadraticModel):
        raise ProblemValidationError(
            "from_dimod expects a dimod.BinaryQuadraticModel; a bare SampleSet "
            "is not a problem definition",
            remedy="construct a BinaryQuadraticModel or use a native frontend",
        )
    variables = list(model.variables)
    n_vars = len(variables)
    if n_vars < 1:
        raise ProblemValidationError(
            "dimod model has no variables",
            remedy="supply a non-empty BinaryQuadraticModel",
        )
    offset = float(model.offset)
    if not np.isfinite(offset):
        raise NonFiniteError(
            "dimod model offset is not finite",
            remedy="supply a finite model offset",
        )
    index = {variable: i for i, variable in enumerate(variables)}
    linear = {index[v]: float(c) for v, c in model.linear.items()}
    quadratic = {
        (index[u], index[v]): float(c) for (u, v), c in model.quadratic.items()
    }

    model_vartype = model.vartype
    vartype_name = getattr(model_vartype, "name", None)
    if vartype_name is None:
        vartype_name = str(model_vartype)
    vartype = str(vartype_name).upper()
    is_binary = model_vartype == dimod.BINARY or vartype == "BINARY"
    is_spin = model_vartype == dimod.SPIN or vartype == "SPIN"
    if is_binary:
        Q = _sparse_binary_qubo(linear, quadratic, n_vars)
        J, h, qubo_offset = qubo_to_ising(Q)
        total_offset = float(qubo_offset) + offset
        domain = "binary"
        original = {"kind": "qubo", "Q": Q, "extra_offset": offset}
    elif is_spin:
        J, h = dimod_spin_to_ising(linear, quadratic, n_vars)
        total_offset = offset
        domain = "spin"
        original = {"kind": "dimod_ising"}
    else:  # pragma: no cover - dimod exposes only BINARY/SPIN
        raise ProblemValidationError(
            f"unsupported dimod vartype {model.vartype!r}",
            remedy="use dimod.BINARY or dimod.SPIN",
        )

    return {
        "J": J,
        "h": h,
        "offset": total_offset,
        "domain": domain,
        "n_vars": n_vars,
        "labels": tuple(variables),
        "original": original,
    }


def to_sampleset(problem, solution):
    """Export a solution as a :class:`dimod.SampleSet`.

    Requires the optional ``dimod`` extra.  Integer-domain problems have no
    direct dimod variable encoding and are rejected.
    """
    dimod = _require_dimod()
    values = np.asarray(solution.values)
    if values.ndim == 2:
        index = 0 if solution.best_index is None else int(solution.best_index)
        values = values[index]
    if values.ndim != 1:
        raise ProblemValidationError(
            f"solution values must be 1-D or 2-D, got shape {values.shape}",
            remedy="pass a solved Solution",
        )
    if problem.domain == "integer":
        raise ProblemValidationError(
            "integer-domain problems cannot be exported to dimod SampleSet directly",
            remedy="expand integer variables into binary bits before export",
        )
    labels = problem.labels
    sample = {label: int(value) for label, value in zip(labels, values)}
    vartype = dimod.SPIN if problem.domain == "spin" else dimod.BINARY
    sampleset = dimod.SampleSet.from_samples(
        [sample], vartype=vartype, energy=[float(solution.energy_original)]
    )
    return sampleset
