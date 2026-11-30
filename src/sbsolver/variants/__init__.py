"""Variant catalogue and strategy resolution.

The catalogue metadata is frozen in :mod:`sbsolver.variants.base`; this module
adds the public resolution helper that turns a variant name plus user
``variant_params`` into the backend-facing ``ResolvedVariant`` object.
"""

from __future__ import annotations

from .base import (
    VARIANT_NAMES,
    VARIANT_SPECS,
    VariantParamSpec,
    VariantSpec,
    activation_values,
    default_variant_params,
    final_spins,
    get_variant_spec,
    heating_injection,
    identity_activation,
    log_activation,
    pump_global,
    sgni,
    sign_activation,
    ternary_activation,
    ternary_tau,
    uniform_activation,
    wall_reset,
)

__all__ = [
    "VARIANT_NAMES",
    "VARIANT_SPECS",
    "VariantParamSpec",
    "VariantSpec",
    "activation_values",
    "default_variant_params",
    "final_spins",
    "get_variant_spec",
    "heating_injection",
    "identity_activation",
    "log_activation",
    "pump_global",
    "resolve_variant",
    "resolve_variant_params",
    "sgni",
    "sign_activation",
    "ternary_activation",
    "ternary_tau",
    "uniform_activation",
    "wall_reset",
]


def resolve_variant_params(name: str, variant_params=None) -> dict[str, float | int]:
    """Return the resolved variant parameter mapping (defaults + overrides).

    Assumes the overrides have already been validated by
    :class:`sbsolver.config.SolverConfig`; values are re-checked here so the
    helper is safe to call directly.
    """
    spec = VARIANT_SPECS[name]
    resolved = default_variant_params(name)
    if variant_params:
        for key, value in dict(variant_params).items():
            if key not in spec.params:
                from ..errors import ConfigurationError

                raise ConfigurationError(
                    f"variant {name!r} does not accept variant parameter {key!r}",
                    remedy=(
                        f"remove {key!r} or choose one of "
                        f"{sorted(spec.params)} for variant {name!r}"
                    ),
                )
            resolved[key] = spec.params[key].check(key, value)
    return resolved


def resolve_variant(name: str, variant_params=None, r0: float | None = None):
    """Build the backend-facing ``ResolvedVariant`` for ``name``.

    Imported lazily to avoid a hard import cycle with the backend package.
    """
    from ..backends.protocol import ResolvedVariant

    spec = VARIANT_SPECS[name]
    params = resolve_variant_params(name, variant_params)
    return ResolvedVariant(
        name=name,
        activation=spec.activation,
        pump=spec.pump,
        heating=spec.heating,
        delta=float(params.get("delta", 1.0)),
        A=float(params.get("A", 0.2)),
        gamma=float(params.get("gamma", 0.06)),
        threshold=int(params.get("threshold", 0)),
        K=float(params.get("K", 1.0)),
        M=int(params.get("M", 4)),
        tau0=float(spec.tau0),
        r0=float(spec.default_r0 if r0 is None else r0),
    )
