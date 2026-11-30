"""Model frontends: QUBO, polynomial, and dimod conversion wiring."""

from __future__ import annotations

from .dimod_adapter import prepare_dimod, to_sampleset
from .polynomial import prepare_polynomial
from .qubo import prepare_qubo

__all__ = [
    "prepare_dimod",
    "prepare_polynomial",
    "prepare_qubo",
    "to_sampleset",
]
