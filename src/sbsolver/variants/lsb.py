"""Logarithmic-quantized SB (``lsb``)."""

from __future__ import annotations

from .base import final_spins, log_activation, pump_global, sgni, wall_reset

ACTIVATION = "log"
PUMP = "global"
HEATING = False
DEFAULT_R0 = 0.01
DEFAULT_THRESHOLD = 8


def activation(x, threshold: int = DEFAULT_THRESHOLD, **kwargs):
    """Logarithmic quantization ``u_i = sgni(x_i) * 2**ceil(log2(|x_i|))``."""
    return log_activation(x, threshold=threshold)


__all__ = [
    "ACTIVATION",
    "PUMP",
    "HEATING",
    "DEFAULT_R0",
    "DEFAULT_THRESHOLD",
    "activation",
    "final_spins",
    "sgni",
    "pump_global",
    "wall_reset",
]
