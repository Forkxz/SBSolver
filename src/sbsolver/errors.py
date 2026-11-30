"""Public error hierarchy for :mod:`sbsolver`.

Every exception carries a human-readable ``message`` and an actionable
``remedy``.  The multiple-inheritance bases are normative:

* ``ConfigurationError`` and ``BackendUnavailableError`` subclass
  :class:`RuntimeError`;
* ``MemoryGuardError`` subclasses :class:`MemoryError`;
* ``ProblemValidationError``, ``NonFiniteError`` and ``SolveInterruptedError``
  subclass only :class:`SBSolverError`.

No error path silently switches storage, device, dtype, or precision.
"""

from __future__ import annotations


class SBSolverError(Exception):
    """Base class for all public ``sbsolver`` errors."""

    #: Class-level defaults so ``hasattr(cls, "message"/"remedy")`` is always
    #: true; instances set the real values in ``__init__``.
    message: str = ""
    remedy: str = ""

    def __init__(self, message: str, remedy: str = "") -> None:
        super().__init__(message)
        self.message = str(message)
        self.remedy = str(remedy)

    def __str__(self) -> str:  # pragma: no cover - trivial
        if self.remedy:
            return f"{self.message} Remedy: {self.remedy}"
        return self.message


class ConfigurationError(SBSolverError, RuntimeError):
    """Unknown option, invalid range, or unsupported option combination."""


class BackendUnavailableError(SBSolverError, RuntimeError):
    """The requested backend/device is unavailable in this installation."""


class MemoryGuardError(SBSolverError, MemoryError):
    """A dense allocation would exceed the effective memory budget."""


class ProblemValidationError(SBSolverError):
    """The problem violates the documented coupling/problem contract."""


class NonFiniteError(SBSolverError):
    """A non-finite input, state, or result was encountered."""


class SolveInterruptedError(SBSolverError):
    """Interrupted or timed out before any valid step completed."""


__all__ = [
    "SBSolverError",
    "ConfigurationError",
    "BackendUnavailableError",
    "MemoryGuardError",
    "ProblemValidationError",
    "NonFiniteError",
    "SolveInterruptedError",
]
