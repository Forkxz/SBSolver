"""Internal validation and accumulator types for dSB options.

Configure incremental updates and wall-spin freezing through SolverConfig.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Mapping

from .errors import ConfigurationError

__all__ = [
    "OptionState",
    "option_state",
    "validate_option_request",
    "assert_pump_monotonic",
    "ACCUMULATOR_DTYPE_BY_PATH",
    "UNSUPPORTED_OPTION_COMBINATIONS",
    "OPTION_FIELD_NAMES",
    "accumulator_dtype",
]


class OptionState(StrEnum):
    """Derived option state of one solve request."""

    OFF = "off"
    INCREMENTAL = "incremental"
    FREEZE = "freeze"
    BOTH = "both"


OPTION_FIELD_NAMES = ("incremental", "freeze_wall_spins")

#: Documented internal registry: ``(storage, device, dtype, option)``
#: -> reason. All backend/precision combinations support the dSB options.
UNSUPPORTED_OPTION_COMBINATIONS: dict[tuple[str, str, str, str], str] = {}

#: Maintained coupling-field accumulator by storage, device and precision.
ACCUMULATOR_DTYPE_BY_PATH: dict[tuple[str, str, str], str] = {
    ("dense", "cpu", "float32"): "float32",
    ("dense", "cpu", "float64"): "float64",
    ("dense", "cpu", "float16"): "float16",
    ("dense", "cpu", "int8"): "int32",
    ("sparse", "cpu", "float32"): "float32",
    ("sparse", "cpu", "float64"): "float64",
    ("sparse", "cpu", "float16"): "float16",
    ("sparse", "cpu", "int8"): "int32",
    ("dense", "gpu", "float32"): "float32",
    ("dense", "gpu", "float64"): "float64",
    ("dense", "gpu", "float16"): "float16",
    ("dense", "gpu", "int8"): "int32",
    ("sparse", "gpu", "float32"): "float32",
    ("sparse", "gpu", "float64"): "float64",
    ("sparse", "gpu", "float16"): "float16",
    ("sparse", "gpu", "int8"): "int32",
}


def option_state(incremental: bool, freeze_wall_spins: bool) -> str:
    """Return the derived option state string for a pair of option flags."""

    inc = bool(incremental)
    frz = bool(freeze_wall_spins)
    if inc and frz:
        return OptionState.BOTH.value
    if inc:
        return OptionState.INCREMENTAL.value
    if frz:
        return OptionState.FREEZE.value
    return OptionState.OFF.value


def accumulator_dtype(storage: str, device: str, dtype: str) -> str:
    """Selected maintained-field accumulator dtype for an ``dsb`` path."""

    key = (str(storage), str(device), str(dtype))
    return ACCUMULATOR_DTYPE_BY_PATH.get(key, str(dtype))


def _combination_text(
    variant: str,
    storage: str,
    device: str,
    dtype: str,
    incremental: bool,
    freeze_wall_spins: bool,
) -> str:
    return (
        f"(variant={variant!r}, storage={storage!r}, device={device!r}, "
        f"dtype={dtype!r}, incremental={bool(incremental)}, "
        f"freeze_wall_spins={bool(freeze_wall_spins)})"
    )


def named_exclusion_error(
    variant: str,
    storage: str,
    device: str,
    dtype: str,
    incremental: bool,
    freeze_wall_spins: bool,
    option_name: str,
    reason: str,
) -> ConfigurationError:
    """Build the ``ConfigurationError`` for a named exclusion."""

    combo = _combination_text(
        variant, storage, device, dtype, incremental, freeze_wall_spins
    )
    return ConfigurationError(
        f"option combination {combo} is unsupported for {option_name!r}: {reason}",
        remedy=(
            f"set {option_name}=False or choose a supported "
            "(storage, device, dtype) combination"
        ),
    )


def validate_option_request(
    variant: str,
    storage: str,
    device: str,
    dtype: str,
    *,
    incremental: bool = False,
    freeze_wall_spins: bool = False,
    diagnostics: bool = False,
) -> None:
    """Validate option/diagnostic scope and named exclusions.

    Precedence matches the contract: non-``dsb`` requests are rejected first,
    then enabled options are checked against :data:`UNSUPPORTED_OPTION_COMBINATIONS`
    in deterministic order (``incremental`` then ``freeze_wall_spins``).
    """

    inc = bool(incremental)
    frz = bool(freeze_wall_spins)
    diag = bool(diagnostics)
    if variant != "dsb":
        if inc or frz:
            enabled = [
                name
                for name, flag in (
                    ("incremental", inc),
                    ("freeze_wall_spins", frz),
                )
                if flag
            ]
            names = "/".join(enabled)
            raise ConfigurationError(
                f"{names} is only supported for variant 'dsb' "
                f"(got variant={variant!r})",
                remedy="set incremental=False and freeze_wall_spins=False, "
                "or use variant='dsb'",
            )
        if diag:
            raise ConfigurationError(
                f"diagnostics is only supported for variant 'dsb' "
                f"(got variant={variant!r})",
                remedy="set diagnostics=False or use variant='dsb'",
            )
        return

    for option_name, enabled in (
        ("incremental", inc),
        ("freeze_wall_spins", frz),
    ):
        if not enabled:
            continue
        reason = _lookup_exclusion(storage, device, dtype, option_name)
        if reason is not None:
            raise named_exclusion_error(
                variant,
                storage,
                device,
                dtype,
                inc,
                frz,
                option_name,
                reason,
            )


def _lookup_exclusion(
    storage: str, device: str, dtype: str, option_name: str
) -> str | None:
    table: Mapping[tuple[str, str, str, str], str] = UNSUPPORTED_OPTION_COMBINATIONS
    return table.get((str(storage), str(device), str(dtype), str(option_name)))


def assert_pump_monotonic(n_steps: int) -> None:
    """Internal invariant: ``p_k = fl(k / n_steps)`` is non-decreasing.

    Raises :class:`AssertionError` if ``n_steps`` is invalid or the floating
    point pump sequence decreases.  This is an internal precondition for the
    cached freeze skip flags, never a user-facing configuration error.
    """

    n = int(n_steps)
    assert n >= 1, f"n_steps must be >= 1, got {n_steps!r}"
    prev = 0.0
    for k in range(1, n + 1):
        p_k = k / n
        assert p_k >= prev, (
            f"pump schedule p_k = fl(k/{n}) decreased at k={k}: "
            f"{p_k!r} < {prev!r}"
        )
        prev = p_k
