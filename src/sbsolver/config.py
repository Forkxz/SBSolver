"""Immutable solver configuration with strict, explicit validation.

``SolverConfig`` and ``EarlyStopConfig`` are frozen dataclasses with
``slots=True``.  Unknown keyword arguments raise :class:`TypeError` from the
generated constructor; invalid values raise :class:`ConfigurationError`.
There is no ``"auto"`` storage/device mode and no silent dtype conversion.
Every catalogue variant, including the Tier-C variants ``usb``/``asb``, accepts
every ``(storage, device, dtype)`` combination in the backend/dtype matrix.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping, cast

import numpy as np

from .errors import ConfigurationError
from .options import validate_option_request
from .variants import VARIANT_SPECS

__all__ = ["SolverConfig", "EarlyStopConfig", "SUPPORTED_DTYPES"]

STORAGE_VALUES = ("dense", "sparse")
DEVICE_VALUES = ("cpu", "gpu")
DTYPE_VALUES = ("float32", "float64", "float16", "int8")
LAYOUT_VALUES = ("csr", "rcm", "community")
_DEFAULT_TF32 = cast(bool, object())

#: Normative backend/dtype matrix for all four explicit backends.
SUPPORTED_DTYPES: dict[tuple[str, str], frozenset[str]] = {
    ("dense", "cpu"): frozenset(DTYPE_VALUES),
    ("sparse", "cpu"): frozenset(DTYPE_VALUES),
    ("dense", "gpu"): frozenset(DTYPE_VALUES),
    ("sparse", "gpu"): frozenset(DTYPE_VALUES),
}

_COMMON_FIELDS = frozenset(
    {
        "variant",
        "storage",
        "device",
        "dtype",
        "sparse_layout",
        "n_steps",
        "dt",
        "c0",
        "x0",
        "init_range",
        "batch_size",
        "seed",
        "early_stop",
        "timeout_s",
        "max_dense_bytes",
        "tf32",
        "return_all",
        "variant_params",
        "incremental",
        "freeze_wall_spins",
        "diagnostics",
    }
)


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _check_string(name, value, allowed, remedy):
    if not isinstance(value, str) or value not in allowed:
        raise ConfigurationError(
            f"invalid {name}={value!r}; expected one of {sorted(allowed)}",
            remedy=remedy,
        )
    return value


def _check_int(name, value, minimum=0, exclusive_min=False, remedy=""):
    if not _is_int(value):
        raise ConfigurationError(
            f"{name} must be an integer, got {type(value).__name__}",
            remedy=remedy or f"pass {name} as an integer",
        )
    value = int(value)
    ok = value > minimum if exclusive_min else value >= minimum
    if not ok:
        op = ">" if exclusive_min else ">="
        raise ConfigurationError(
            f"{name} must be {op} {minimum}, got {value}",
            remedy=remedy or f"choose {name} {op} {minimum}",
        )
    return value


def _check_float(name, value, minimum=0.0, exclusive_min=False, remedy="", allow_none=False):
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ConfigurationError(
            f"{name} must be a float, got {type(value).__name__}",
            remedy=remedy or f"pass {name} as a finite float",
        )
    value = float(value)
    if not np.isfinite(value):
        raise ConfigurationError(
            f"{name} must be finite, got {value!r}",
            remedy=remedy or f"pass a finite {name}",
        )
    ok = value > minimum if exclusive_min else value >= minimum
    if not ok:
        op = ">" if exclusive_min else ">="
        raise ConfigurationError(
            f"{name} must be {op} {minimum}, got {value!r}",
            remedy=remedy or f"choose {name} {op} {minimum}",
        )
    return value


@dataclass(frozen=True, slots=True)
class EarlyStopConfig:
    """Vectorized early-stop predicate configuration."""

    sampling_period: int = 10
    convergence_threshold: float = 1e-5
    min_steps: int = 0
    patience: int = 3

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "sampling_period",
            _check_int(
                "sampling_period",
                self.sampling_period,
                1,
                remedy="sample the stop window at least every step",
            ),
        )
        object.__setattr__(
            self,
            "convergence_threshold",
            _check_float(
                "convergence_threshold",
                self.convergence_threshold,
                0.0,
                exclusive_min=True,
                remedy="choose a positive energy-change threshold",
            ),
        )
        object.__setattr__(
            self,
            "min_steps",
            _check_int(
                "min_steps",
                self.min_steps,
                0,
                remedy="min_steps must be >= 0",
            ),
        )
        object.__setattr__(
            self,
            "patience",
            _check_int(
                "patience",
                self.patience,
                1,
                remedy="require at least one consecutive converged sample",
            ),
        )


@dataclass(frozen=True, slots=True)
class SolverConfig:
    """Explicit solve request; immutable after construction.

    TF32 defaults on for GPU float32 only. Set ``tf32=False`` for full FP32.
    """

    variant: str
    storage: str
    device: str
    dtype: str = "float32"
    sparse_layout: str = "csr"
    n_steps: int = 1000
    dt: float | None = None
    x0: object | None = None
    init_range: float | None = None
    batch_size: int = 1
    seed: int = 0
    early_stop: EarlyStopConfig | None = None
    timeout_s: float | None = None
    max_dense_bytes: int = 4294967296
    tf32: bool = _DEFAULT_TF32
    return_all: bool = False
    variant_params: Mapping[str, object] = field(default_factory=dict)
    c0: object = "auto"
    incremental: bool = False
    freeze_wall_spins: bool = False
    diagnostics: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.variant, str) or self.variant not in VARIANT_SPECS:
            raise ConfigurationError(
                f"unknown variant {self.variant!r}",
                remedy=f"choose one of {sorted(VARIANT_SPECS)}",
            )
        _check_string(
            "storage",
            self.storage,
            STORAGE_VALUES,
            remedy='choose storage="dense" or storage="sparse"; there is no auto mode',
        )
        _check_string(
            "device",
            self.device,
            DEVICE_VALUES,
            remedy='choose device="cpu" or device="gpu"; there is no auto mode',
        )
        _check_string(
            "dtype",
            self.dtype,
            DTYPE_VALUES,
            remedy="choose dtype float32, float64, float16, or int8",
        )
        _check_string(
            "sparse_layout",
            self.sparse_layout,
            LAYOUT_VALUES,
            remedy='choose sparse_layout "csr", "rcm", or "community"',
        )

        object.__setattr__(self, "n_steps", _check_int("n_steps", self.n_steps, 1))
        object.__setattr__(
            self, "batch_size", _check_int("batch_size", self.batch_size, 1)
        )
        object.__setattr__(self, "seed", _check_int("seed", self.seed, 0))
        object.__setattr__(
            self,
            "max_dense_bytes",
            _check_int("max_dense_bytes", self.max_dense_bytes, 1),
        )
        object.__setattr__(
            self,
            "dt",
            _check_float(
                "dt",
                self.dt,
                0.0,
                exclusive_min=True,
                remedy="pass dt > 0 or leave dt=None to resolve a stable default",
                allow_none=True,
            ),
        )
        if isinstance(self.c0, str):
            if self.c0 != "auto":
                raise ConfigurationError(
                    f"c0 must be a finite positive float or 'auto', got {self.c0!r}",
                    remedy="pass c0 > 0 or leave c0='auto'",
                )
        else:
            object.__setattr__(
                self,
                "c0",
                _check_float(
                    "c0",
                    self.c0,
                    0.0,
                    exclusive_min=True,
                    remedy="pass c0 > 0 or leave c0='auto'",
                ),
            )
        object.__setattr__(
            self,
            "init_range",
            _check_float(
                "init_range",
                self.init_range,
                0.0,
                exclusive_min=True,
                remedy="pass a finite init_range > 0 or leave it None",
                allow_none=True,
            ),
        )
        object.__setattr__(
            self,
            "timeout_s",
            _check_float(
                "timeout_s",
                self.timeout_s,
                0.0,
                exclusive_min=True,
                remedy="pass timeout_s > 0 or leave it None",
                allow_none=True,
            ),
        )
        if self.tf32 is _DEFAULT_TF32:
            object.__setattr__(
                self, "tf32", self.device == "gpu" and self.dtype == "float32"
            )
        elif not isinstance(self.tf32, bool):
            raise ConfigurationError(
                f"tf32 must be a bool, got {type(self.tf32).__name__}",
                remedy="pass tf32=True or tf32=False",
            )
        if not isinstance(self.return_all, bool):
            raise ConfigurationError(
                f"return_all must be a bool, got {type(self.return_all).__name__}",
                remedy="pass return_all=True or return_all=False",
            )
        for _option_name in ("incremental", "freeze_wall_spins", "diagnostics"):
            _value = getattr(self, _option_name)
            if not isinstance(_value, bool):
                raise ConfigurationError(
                    f"{_option_name} must be a bool, got "
                    f"{type(_value).__name__} ({_value!r})",
                    remedy=f"pass {_option_name}=True or {_option_name}=False",
                )

        supported = SUPPORTED_DTYPES[(self.storage, self.device)]
        if self.dtype not in supported:
            raise ConfigurationError(
                f"dtype={self.dtype!r} is not supported for "
                f"storage={self.storage!r}, device={self.device!r}",
                remedy=f"choose one of {sorted(supported)} for this backend",
            )

        if self.storage == "dense" and self.sparse_layout != "csr":
            raise ConfigurationError(
                f"sparse_layout={self.sparse_layout!r} is only valid with storage='sparse'",
                remedy='use sparse_layout="csr" with dense storage',
            )
        if self.tf32 and not (self.device == "gpu" and self.dtype == "float32"):
            raise ConfigurationError(
                "tf32=True requires device='gpu' and dtype='float32'",
                remedy='set tf32=False or use device="gpu" with dtype="float32"',
            )
        validate_option_request(
            self.variant,
            self.storage,
            self.device,
            self.dtype,
            incremental=self.incremental,
            freeze_wall_spins=self.freeze_wall_spins,
            diagnostics=self.diagnostics,
        )

        spec = VARIANT_SPECS[self.variant]

        if self.early_stop is not None:
            if not isinstance(self.early_stop, EarlyStopConfig):
                raise ConfigurationError(
                    "early_stop must be an EarlyStopConfig instance or None",
                    remedy="construct EarlyStopConfig(...) or pass early_stop=None",
                )
            if self.early_stop.min_steps > self.n_steps:
                raise ConfigurationError(
                    f"early_stop.min_steps={self.early_stop.min_steps} exceeds "
                    f"n_steps={self.n_steps}",
                    remedy="choose min_steps <= n_steps",
                )

        if self.variant_params is None:
            params: dict[str, object] = {}
        elif isinstance(self.variant_params, Mapping):
            params = dict(self.variant_params)
        else:
            raise ConfigurationError(
                "variant_params must be a mapping of parameter names to values",
                remedy="pass variant_params as a dict",
            )
        resolved: dict[str, object] = {}
        for key, value in params.items():
            if not isinstance(key, str):
                raise ConfigurationError(
                    f"variant_params keys must be strings, got {type(key).__name__}",
                    remedy="use parameter names such as 'delta'",
                )
            if key in _COMMON_FIELDS:
                raise ConfigurationError(
                    f"variant_params contains the common SolverConfig field {key!r} "
                    "(duplicate key)",
                    remedy=f"pass {key!r} as a top-level SolverConfig field instead",
                )
            if key not in spec.params:
                raise ConfigurationError(
                    f"variant {self.variant!r} does not accept variant parameter {key!r}",
                    remedy=(
                        f"remove {key!r} or choose one of {sorted(spec.params)} "
                        f"for variant {self.variant!r}"
                    ),
                )
            resolved[key] = spec.params[key].check(key, value)
        object.__setattr__(self, "variant_params", MappingProxyType(resolved))

        x0 = self.x0
        if x0 is not None:
            try:
                arr = np.array(x0, dtype=np.float64, order="C", copy=True)
            except (TypeError, ValueError) as exc:
                raise ConfigurationError(
                    f"x0 cannot be converted to a float64 array: {exc}",
                    remedy="supply a finite array of shape (N,) or (N, batch_size)",
                ) from exc
            if arr.ndim not in (1, 2):
                raise ConfigurationError(
                    f"x0 must be 1-D or 2-D, got {arr.ndim}-D",
                    remedy="supply x0 with shape (N,) or (N, batch_size)",
                )
            if arr.ndim == 2 and arr.shape[1] != self.batch_size:
                raise ConfigurationError(
                    f"x0 second dimension {arr.shape[1]} does not match "
                    f"batch_size={self.batch_size}",
                    remedy="supply x0 with shape (N, batch_size)",
                )
            if not np.all(np.isfinite(arr)):
                raise ConfigurationError(
                    "x0 contains NaN or inf",
                    remedy="supply a finite initial state",
                )
            arr.setflags(write=False)
            object.__setattr__(self, "x0", arr)

    # -- helpers ---------------------------------------------------------
    @property
    def is_reference_variant(self) -> bool:
        return VARIANT_SPECS[self.variant].is_reference

    def resolved_variant_params(self) -> dict[str, float | int]:
        """Defaults for the variant schema plus validated user overrides."""
        spec = VARIANT_SPECS[self.variant]
        out = {key: p.default for key, p in spec.params.items()}
        out.update(dict(self.variant_params))
        return out

    def validate_for_problem(self, n_spins: int) -> None:
        """Validate config values that depend on the problem dimension."""
        n_spins = int(n_spins)
        if n_spins < 1:
            raise ConfigurationError(
                f"problem has invalid spin dimension {n_spins}",
                remedy="supply a problem with at least one variable",
            )
        x0 = self.x0
        if x0 is not None and x0.ndim >= 1 and x0.shape[0] != n_spins:
            raise ConfigurationError(
                f"x0 first dimension {x0.shape[0]} does not match the problem "
                f"spin count {n_spins}",
                remedy="supply x0 with shape (N,) or (N, batch_size)",
            )
