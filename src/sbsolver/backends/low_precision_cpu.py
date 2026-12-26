"""Packed coupling engine shared by the dense and sparse CPU backends."""

from __future__ import annotations

import time

import numpy as np
from numba import get_num_threads
from scipy.sparse import issparse

from .kernels.low_precision_cpu import (
    encode_int8,
    full_block,
    init_dsb,
    option_block,
    pack_int8,
    product_kernel,
    sparse_sign_block,
    write_field,
)
from .protocol import (
    activation_code,
    canonical_energies,
    check_period,
    early_stop_due,
    early_stop_update,
    make_outcome,
    pump_code,
    raise_nonfinite,
    spins_from_positions,
)


def half_array(values, description):
    """Cast once and detect overflow before any wall reset can conceal it."""
    values = np.asarray(values)
    lo = float(values.min(initial=0))
    hi = float(values.max(initial=0))
    # 65520 is the midpoint between max finite half (65504) and the next
    # exponent. Unlike a half reduction, these checks run on staging dtype.
    if not (-65520.0 < lo and hi < 65520.0):
        raise_nonfinite(f"{description} is not representable in float16")
    with np.errstate(over="ignore", invalid="ignore"):
        return np.array(values, dtype=np.float16, order="C", copy=True)


class PackedCoupling:
    """Immutable low-precision coefficients with solve-local dot workspace."""

    def __init__(self, J, dtype, batch, *, sign_only=False):
        self.sparse = issparse(J)
        self.integer = dtype == "int8"
        self.batch = batch
        self.n = int(J.shape[0])
        if self.sparse:
            values = J.data
            self.indptr = J.indptr
            self.indices = J.indices
            self.max_degree = int(np.diff(self.indptr).max(initial=0))
        else:
            values = np.asarray(J).reshape(-1)
            self.indptr = np.empty(0, dtype=np.intp)
            self.indices = np.empty(0, dtype=np.intp)
            self.max_degree = self.n
        self.scale = 1.0
        if self.integer:
            max_abs = max(abs(float(values.min(initial=0))), abs(float(values.max(initial=0))))
            if not np.isfinite(max_abs):
                raise_nonfinite("INT8 coupling input contains NaN or Inf")
            if max_abs:
                self.scale = max_abs / 127.0
                if self.scale == 0.0:
                    raise_nonfinite("INT8 coupling scale underflowed")
            self.weights = np.empty(values.size, dtype=np.int8)
            pack_int8(values, self.weights, self.scale)
        else:
            self.weights = half_array(values, "couplings").view(np.uint16)
        # INT8 dot operands never exceed 127. Sign vectors need only ±1;
        # a maintained field stays within the same bound after each flip.
        max_term = 127 if sign_only else 127 * 127
        self.wide = self.integer and self.max_degree * max_term > np.iinfo(np.int32).max
        self.sum_dtype = (
            (np.int64 if self.wide else np.int32) if self.integer else np.float32
        )
        n_threads = get_num_threads()
        work_per_thread = 4_096 if self.sparse else 32_768
        self.parallel = n_threads > 1 and values.size * batch >= work_per_thread * n_threads
        self.kernel_args = (self.sparse, self.integer, batch == 1, self.parallel, self.wide)
        packed_shape = (batch, self.n) if not self.sparse and batch > 1 else (0, 0)
        self.packed_u = np.empty(packed_shape, dtype=np.int8 if self.integer else np.uint16)

    @property
    def operands(self):
        return self.weights, self.indptr, self.indices

    def dot(self, u, sums, *, serial=False):
        kernel = product_kernel(
            self.sparse, self.integer, self.batch == 1, self.parallel and not serial, self.wide,
        )
        kernel(*self.operands, u, sums, self.packed_u)


def packed_field(J, h, dtype, batch):
    """Prepare one packed product for the generic Tier-C interpreter."""
    coupling = PackedCoupling(J, dtype, batch)
    h_bits = half_array(h, "bias").reshape(-1).view(np.uint16)
    shape = (coupling.n, batch)
    sums = np.empty(shape, dtype=coupling.sum_dtype)
    field = np.empty(shape, dtype=np.uint16)
    scale_u = np.ones(batch, dtype=np.float64)
    quantized = np.empty(shape if coupling.integer else (0, 0), dtype=np.int8)

    def apply(u):
        active = half_array(u, "activation").view(np.uint16)
        if coupling.integer:
            encode_int8(active, quantized, scale_u)
            active = quantized
        coupling.dot(active, sums)
        if not write_field(sums, coupling.scale, scale_u, h_bits, field):
            raise_nonfinite("Tier-C coupling field is not representable in float16")
        return field.view(np.float16)

    return apply


def _initial_option_state(coupling, x, h, incremental, freeze):
    shape = x.shape
    signs = spins_from_positions(x)
    sums = np.empty(shape, dtype=coupling.sum_dtype)
    active = signs if coupling.integer else signs.astype(np.float16).view(np.uint16)
    coupling.dot(active, sums, serial=True)
    hold_dtype = np.int32 if (incremental and coupling.integer) else np.uint16
    hold = np.empty(shape, dtype=hold_dtype)
    if not init_dsb(sums, coupling.scale, h, hold, incremental, coupling.integer):
        raise_nonfinite("initial dSB local field is not representable in float16")
    skip = np.zeros(shape if freeze else (0, 0), dtype=np.uint8)
    n = shape[0]
    dirty = np.zeros(n, dtype=np.uint8)
    changed = np.empty(n, dtype=np.intp)
    dirty_rows = np.empty(n, dtype=np.intp)
    packed_signs = (
        np.ascontiguousarray(active.T)
        if not coupling.sparse and not incremental else np.empty((0, 0), dtype=active.dtype)
    )
    return signs, hold, skip, dirty, changed, dirty_rows, packed_signs


def _trace_field(coupling, h, hold, incremental):
    if not incremental:
        return hold.view(np.float16)
    if coupling.integer:
        local = (hold * coupling.scale).astype(np.float32)
        return (local + h.view(np.float16)[:, None]).astype(np.float16)
    return hold.view(np.float16) + h.view(np.float16)[:, None]


def _full_trace_field(coupling, h, x, sums, scale_u, out):
    signs = spins_from_positions(x.view(np.float16))
    active = signs if coupling.integer else signs.astype(np.float16).view(np.uint16)
    coupling.dot(active, sums)
    if not write_field(sums, coupling.scale, scale_u, h, out):
        raise_nonfinite("traced dSB local field is not representable in float16")
    return out.view(np.float16)


def run_low_precision(ctx, dtype, n, batch):
    """Run the low-precision specialization inside the selected CPU backend."""

    variant = ctx.variant
    n_steps = int(ctx.n_steps)
    incremental = ctx.incremental
    freeze = ctx.freeze_wall_spins
    options = incremental or freeze
    h = half_array(ctx.h, "bias").view(np.uint16)
    x = half_array(ctx.x0, "initial position").view(np.uint16)
    y = half_array(ctx.y0, "initial momentum").view(np.uint16)
    # All activations in these slots are exactly representable as -1, 0, +1.
    act = activation_code(variant.activation)
    pump = pump_code(variant.pump)
    discrete = variant.activation in ("sign", "ternary_lin", "ternary_exp", "ternary_log")
    coupling = PackedCoupling(ctx.J, dtype, batch, sign_only=discrete)
    heat = float(variant.gamma * ctx.dt) if variant.heating else 0.0

    if options:
        if coupling.wide:
            raise_nonfinite("dSB INT8 sign field exceeds the supported INT32 range")
        work = _initial_option_state(
            coupling, x.view(np.float16), h, incremental, freeze,
        )
        _, hold, skip, *_ = work
        advance = option_block(coupling.sparse, coupling.integer, incremental, freeze)
        more = ()
    elif coupling.sparse and batch == 1 and variant.activation == "sign":
        advance = sparse_sign_block(coupling.integer, coupling.parallel, coupling.wide)
        work = (np.empty_like(x),)
        more = (heat,)
    else:
        p = np.full((n, batch) if pump else (0, 0), 0x3C00, dtype=np.uint16)
        no_half_activation = variant.activation == "identity" or (coupling.integer and discrete)
        u = np.empty((0, 0) if no_half_activation else (n, batch), dtype=np.uint16)
        quantized = np.empty((n, batch) if coupling.integer else (0, 0), dtype=np.int8)
        scales = np.empty(batch, dtype=np.float64)
        sums = np.empty((n, batch), dtype=coupling.sum_dtype)
        advance = full_block(*coupling.kernel_args)
        work = (p, u, quantized, scales, sums, coupling.packed_u)
        more = (float(variant.A), heat, int(variant.threshold), act, pump)

    trace = ctx.trace_capture
    wants_trace = getattr(trace, "wants", None)
    trace_full_dsb = trace is not None and variant.name == "dsb" and not options
    if trace_full_dsb:
        trace_work = (
            np.empty((n, batch), dtype=coupling.sum_dtype),
            np.ones(batch, dtype=np.float64),
            np.empty_like(x),
        )
    early = ctx.early_stop
    timeout = ctx.timeout_s
    period = check_period(early)
    block_size = 1 if trace is not None else period if early or timeout is not None else 64
    progress = np.zeros(2, dtype=np.intp)  # committed step and nonfinite flag
    flips = np.empty(n_steps if ctx.diagnostics else 0, dtype=np.int64)
    totals = np.zeros(3, dtype=np.int64)  # touched edges, rows, skipped spins
    observer = (progress, flips, totals) if options else (progress, flips)
    last_energies = None
    streak = np.zeros(batch, dtype=np.int64)
    status = "max_steps"

    try:
        for first in range(1, n_steps + 1, block_size):
            last = min(first + block_size - 1, n_steps)
            advance(
                *coupling.operands, coupling.scale, h, x, y, *work,
                first, last, n_steps, float(ctx.dt), float(ctx.c0), float(variant.delta),
                *more, *observer,
            )
            if progress[1]:
                break
            if trace is not None and (wants_trace is None or wants_trace(last - 1)):
                if options:
                    trace_field = _trace_field(coupling, h, hold, incremental)
                elif trace_full_dsb:
                    trace_field = _full_trace_field(coupling, h, x, *trace_work)
                else:
                    trace_field = None
                trace.record(
                    last - 1, x.view(np.float16), y.view(np.float16), h=trace_field,
                    skip=skip if freeze else None,
                )
            if (
                timeout is not None and last < n_steps and last % period == 0
                and time.monotonic() - ctx.start_time >= timeout
            ):
                status = "timeout"
                break
            if early_stop_due(early, last):
                energies = canonical_energies(
                    ctx.J, ctx.h, spins_from_positions(x.view(np.float16)), bounded_cast=True,
                )
                last_energies, streak, stop = early_stop_update(
                    energies, last_energies, streak, early,
                )
                if stop and last < n_steps:
                    status = "converged"
                    break
    except KeyboardInterrupt:
        if progress[0] == 0 and not progress[1]:
            raise
        status = "interrupted"

    steps = int(progress[0])
    if progress[1]:
        raise_nonfinite(f"coupling field or state is not finite in float16 at step {steps + 1}")
    diagnostics = None
    if ctx.diagnostics:
        diagnostics = {
            "per_step_flips": tuple(int(value) for value in flips[:steps]),
            "touched_nnz": int(totals[0]),
            "computed_field_rows": int(totals[1]) if options else n * steps,
            "skipped_spins": int(totals[2]),
            "initial_full_field_computed": options,
            "elapsed_s": float(time.monotonic() - ctx.start_time),
        }
    return make_outcome(ctx, x.view(np.float16), steps, status, (), diagnostics)
