"""Variant strategy primitives and the variant catalogue metadata.

The numerical definitions here are the single semantic source shared by the
pure-NumPy reference oracle, the Tier-C reference interpreter, and the tests.
Production backends re-implement the same skeleton in their own kernels but
must obey the exact formulas used by the reference implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np

__all__ = [
    "VariantParamSpec",
    "VariantSpec",
    "VARIANT_SPECS",
    "VARIANT_NAMES",
    "get_variant_spec",
    "default_variant_params",
    "activation_values",
    "sgni",
    "identity_activation",
    "sign_activation",
    "ternary_tau",
    "ternary_activation",
    "uniform_activation",
    "log_activation",
    "pump_global",
    "heating_injection",
    "wall_reset",
    "final_spins",
]


def sgni(x):
    """Deterministic sign with ``sgni(0) = +1``.

    Returns a float array for floating input; a returned spin is never ``0``.
    """
    return np.where(np.asarray(x) >= 0, 1.0, -1.0)


def identity_activation(x, k=None, n_steps=None, **kwargs):
    """``u_i = x_i`` (ballistic / generalized ballistic variants)."""
    return np.array(x, copy=True) if isinstance(x, np.ndarray) else np.asarray(x)


def sign_activation(x, k=None, n_steps=None, **kwargs):
    """``u_i = sgni(x_i)`` (discrete variants)."""
    return sgni(x)


def ternary_tau(k: int, n_steps: int, schedule: str) -> float:
    """Step-``k`` (1-based) ternary dead-zone threshold."""
    i = int(k) - 1
    frac = i / float(n_steps)
    if schedule == "ternary_lin":
        return 0.7 * frac
    if schedule == "ternary_log":
        return 0.7 * float(np.log2(frac + 1.0))
    if schedule == "ternary_exp":
        return 0.7 * float(2.0 ** (frac - 1.0))
    raise ValueError(f"unknown ternary schedule: {schedule!r}")


def ternary_activation(x, k: int, n_steps: int, schedule: str = "ternary_lin", **kwargs):
    """Ternary dead-zone quantization used by ``tsb-log``/``tsb-lin``/``tsb-exp``."""
    tau = ternary_tau(k, n_steps, schedule)
    x = np.asarray(x)
    return np.where(np.abs(x) <= tau, 0.0, np.where(x >= 0, 1.0, -1.0))


def uniform_activation(x, threshold: int = 10, **kwargs):
    """Uniform multi-level quantization used by ``usb``."""
    tau = int(threshold)
    x = np.asarray(x, dtype=np.float64)
    sign = np.where(x >= 0, 1.0, -1.0)
    p = np.rint((2 * tau + 1) * np.abs(x) / 2.0)
    quantized = sign * (2.0 * p) / (2 * tau + 1)
    return np.where(p <= tau - 1, quantized, sign)


def log_activation(x, threshold: int = 8, **kwargs):
    """Logarithmic quantization used by ``lsb``."""
    threshold = int(threshold)
    x = np.asarray(x, dtype=np.float64)
    absx = np.abs(x)
    sign = np.where(x >= 0, 1.0, -1.0)
    level = np.zeros_like(absx)
    positive = absx > 0
    level[positive] = np.ceil(np.log2(absx[positive]))
    active = positive & (level > -threshold)
    scale = np.where(active, np.power(2.0, level), 0.0)
    return sign * scale


_ACTIVATIONS = {
    "identity": identity_activation,
    "sign": sign_activation,
    "ternary_lin": lambda x, k, n_steps, **kw: ternary_activation(
        x, k, n_steps, "ternary_lin", **kw
    ),
    "ternary_log": lambda x, k, n_steps, **kw: ternary_activation(
        x, k, n_steps, "ternary_log", **kw
    ),
    "ternary_exp": lambda x, k, n_steps, **kw: ternary_activation(
        x, k, n_steps, "ternary_exp", **kw
    ),
    "uniform": uniform_activation,
    "log": log_activation,
}


def activation_values(activation: str, x, k: int, n_steps: int, **params):
    """Apply the named activation from the frozen strategy catalogue."""
    try:
        fn = _ACTIVATIONS[activation]
    except KeyError as exc:  # pragma: no cover - guarded by the catalogue
        raise ValueError(f"unknown activation strategy: {activation!r}") from exc
    return fn(x, k=k, n_steps=n_steps, **params)


def pump_global(x, k: int, n_steps: int, delta: float = 1.0):
    """Budget-aligned global restoring term ``-(delta - p_k) * x``."""
    p_k = float(k) / float(n_steps)
    return -(float(delta) - p_k) * np.asarray(x)


def heating_injection(y, y_prev, gamma: float, dt: float):
    """Return ``y + gamma * dt * y_prev`` (applied before the wall reset)."""
    return np.asarray(y) + (float(gamma) * float(dt)) * np.asarray(y_prev)


def wall_reset(x, y):
    """In-place inelastic wall: ``|x| > 1 -> x = sgni(x), y = 0``.

    The reset is the final operation of a step.  Values exactly at ``+-1`` are
    left untouched; ``x == 0`` maps to ``+1``.
    """
    mask = np.abs(x) > 1.0
    if np.any(mask):
        x[mask] = sgni(np.asarray(x)[mask])
        y[mask] = 0.0
    return x, y


def final_spins(x):
    """Final spin assignment as ``int8`` in ``{-1, +1}`` with ``sgni(0) = +1``."""
    return np.where(np.asarray(x) >= 0, 1, -1).astype(np.int8)


@dataclass(frozen=True, slots=True)
class VariantParamSpec:
    """Schema for one accepted ``variant_params`` entry."""

    kind: str  # "float" | "int"
    default: float | int
    minimum: float | int
    exclusive_min: bool = False

    def check(self, name: str, value) -> float | int:
        """Validate and normalize a user-supplied parameter value."""
        from ..errors import ConfigurationError

        if self.kind == "float":
            if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
                raise ConfigurationError(
                    f"variant parameter {name!r} must be a float, got {type(value).__name__}",
                    remedy=f"pass {name} as a finite float",
                )
            out = float(value)
            if not np.isfinite(out):
                raise ConfigurationError(
                    f"variant parameter {name!r} must be finite",
                    remedy=f"pass a finite {name}",
                )
        else:
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ConfigurationError(
                    f"variant parameter {name!r} must be an integer, got {type(value).__name__}",
                    remedy=f"pass {name} as an integer",
                )
            out = int(value)
        if self.exclusive_min:
            ok = out > self.minimum
        else:
            ok = out >= self.minimum
        if not ok:
            op = ">" if self.exclusive_min else ">="
            raise ConfigurationError(
                f"variant parameter {name!r} must be {op} {self.minimum}, got {out!r}",
                remedy=f"choose {name} {op} {self.minimum}",
            )
        return out


@dataclass(frozen=True, slots=True)
class VariantSpec:
    """Catalogue entry for one algorithm variant."""

    name: str
    tier: str
    activation: str
    pump: str
    heating: bool
    default_r0: float
    tau0: float
    params: Mapping[str, VariantParamSpec]

    @property
    def is_reference(self) -> bool:
        return self.tier == "C"


_DELTA = VariantParamSpec("float", 1.0, 0.0, exclusive_min=True)
_A = VariantParamSpec("float", 0.2, 0.0)
_GAMMA = VariantParamSpec("float", 0.06, 0.0)
_THRESHOLD = VariantParamSpec("int", 8, 1)
_K = VariantParamSpec("float", 1.0, 0.0, exclusive_min=True)
_M = VariantParamSpec("int", 4, 1)


def _spec(name, tier, activation, pump, heating, r0, tau0, params):
    return VariantSpec(
        name=name,
        tier=tier,
        activation=activation,
        pump=pump,
        heating=heating,
        default_r0=r0,
        tau0=tau0,
        params=MappingProxyType(dict(params)),
    )


VARIANT_SPECS: Mapping[str, VariantSpec] = MappingProxyType(
    {
        "dsb": _spec("dsb", "A", "sign", "global", False, 0.1, 0.0, {"delta": _DELTA}),
        "tsb-log": _spec(
            "tsb-log", "A", "ternary_log", "global", False, 0.01, 0.0, {"delta": _DELTA}
        ),
        "tsb-lin": _spec(
            "tsb-lin", "A", "ternary_lin", "global", False, 0.01, 0.0, {"delta": _DELTA}
        ),
        "tsb-exp": _spec(
            "tsb-exp", "A", "ternary_exp", "global", False, 0.8, 0.35, {"delta": _DELTA}
        ),
        "bsb": _spec("bsb", "A", "identity", "global", False, 0.01, 0.0, {"delta": _DELTA}),
        "gbsb": _spec(
            "gbsb",
            "B",
            "identity",
            "per_spin",
            False,
            0.01,
            0.0,
            {"delta": _DELTA, "A": _A},
        ),
        "hbsb": _spec(
            "hbsb",
            "B",
            "identity",
            "global",
            True,
            1.0,
            0.0,
            {"delta": _DELTA, "gamma": _GAMMA},
        ),
        "hdsb": _spec(
            "hdsb",
            "B",
            "sign",
            "global",
            True,
            1.0,
            0.0,
            {"delta": _DELTA, "gamma": _GAMMA},
        ),
        "lsb": _spec(
            "lsb",
            "B",
            "log",
            "global",
            False,
            0.01,
            0.0,
            {"delta": _DELTA, "threshold": _THRESHOLD},
        ),
        "usb": _spec(
            "usb",
            "C",
            "uniform",
            "global",
            False,
            0.1,
            0.0,
            {
                "delta": _DELTA,
                "threshold": VariantParamSpec("int", 10, 1),
            },
        ),
        "asb": _spec(
            "asb",
            "C",
            "identity",
            "global",
            False,
            0.01,
            0.0,
            {"delta": _DELTA, "K": _K, "M": _M},
        ),
    }
)

VARIANT_NAMES: tuple[str, ...] = tuple(VARIANT_SPECS)


def get_variant_spec(name: str) -> VariantSpec | None:
    return VARIANT_SPECS.get(name)


def default_variant_params(name: str) -> dict[str, float | int]:
    """Return the full resolved parameter mapping (defaults applied)."""
    spec = VARIANT_SPECS[name]
    return {key: p.default for key, p in spec.params.items()}


__all__ += ["_ACTIVATIONS"]
