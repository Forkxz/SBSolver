"""Binary and n-bit integer polynomial frontend.

Coefficient mappings map monomial tuples to coefficients.  Only total degrees
0, 1, and 2 are accepted; higher-degree terms require an explicit
quadratization step and are rejected.  Integer variables are expanded with
unsigned little-endian binary encoding.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from ..energy import evaluate_polynomial, polynomial_to_ising

__all__ = ["prepare_polynomial", "evaluate_polynomial"]


def prepare_polynomial(
    coefficients: Mapping[tuple[int, ...], float],
    n_vars: int,
    domain: str = "binary",
    bit_widths=None,
    offset: float = 0.0,
):
    """Return ``(J, h, total_offset, widths, bit_offsets, coefficients_copy)``."""
    from ..errors import NonFiniteError, ProblemValidationError

    if not isinstance(coefficients, Mapping):
        raise ProblemValidationError(
            "coefficients must be a mapping {monomial_tuple: coefficient}",
            remedy="pass a dict such as {(0,): -1.0, (0, 1): 2.0}",
        )
    if isinstance(n_vars, bool) or not isinstance(n_vars, (int, np.integer)) or int(n_vars) < 1:
        raise ProblemValidationError(
            f"n_vars must be a positive integer, got {n_vars!r}",
            remedy="supply n_vars >= 1",
        )
    n_vars = int(n_vars)
    if isinstance(offset, bool) or not isinstance(
        offset, (int, float, np.integer, np.floating)
    ):
        raise ProblemValidationError(
            f"offset must be a finite number, got {type(offset).__name__}",
            remedy="supply a finite offset",
        )
    offset = float(offset)
    if not np.isfinite(offset):
        raise NonFiniteError(
            "offset is not finite",
            remedy="supply a finite offset",
        )

    coeffs_list = []
    for monomial, value in coefficients.items():
        try:
            coeffs_list.append((monomial, float(value)))
        except (TypeError, ValueError) as exc:
            raise ProblemValidationError(
                f"polynomial coefficient for {monomial!r} is not numeric: {value!r}",
                remedy="supply finite numeric coefficients",
            ) from exc
    coeffs = tuple(coeffs_list)
    dense = domain == "binary"
    J, h, poly_offset, widths, bit_offsets = polynomial_to_ising(
        dict(coeffs),
        n_vars,
        domain=domain,
        bit_widths=bit_widths,
        dense=dense,
    )
    return J, h, float(poly_offset) + offset, widths, bit_offsets, dict(coeffs)


def evaluate_polynomial(coefficients, values) -> float:
    from ..energy import evaluate_polynomial as _evaluate

    return _evaluate(coefficients, values)
