"""Unified simulated bifurcation solver with explicit variant/storage/device.

The package imports without PyTorch, CUDA, dimod, igraph, or networkx; those
are optional extras imported lazily only when the corresponding feature is
requested.
"""

from __future__ import annotations

from ._version import __version__
from .api import SBSolver, solve
from .config import EarlyStopConfig, SolverConfig
from .errors import (
    BackendUnavailableError,
    ConfigurationError,
    MemoryGuardError,
    NonFiniteError,
    ProblemValidationError,
    SBSolverError,
    SolveInterruptedError,
)
from .frontends.dimod_adapter import to_sampleset
from .problem import Problem
from .results import RunReceipt, Solution, SolutionStatus, SolveDiagnostics

__all__ = [
    "__version__",
    "Problem",
    "SolverConfig",
    "EarlyStopConfig",
    "Solution",
    "SolutionStatus",
    "SolveDiagnostics",
    "RunReceipt",
    "SBSolver",
    "solve",
    "to_sampleset",
    "SBSolverError",
    "ConfigurationError",
    "BackendUnavailableError",
    "MemoryGuardError",
    "ProblemValidationError",
    "NonFiniteError",
    "SolveInterruptedError",
]
