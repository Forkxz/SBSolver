"""Lazy fused Triton CSR update used by the sparse GPU backend.

Nothing CUDA-specific is imported until :func:`fused_available` or the kernel
builder is called.  This keeps ``import sbsolver`` light and CPU-only installs
fully importable.
"""

from __future__ import annotations

from importlib.util import find_spec
import threading

FUSED_KERNEL_AVAILABLE = False
_PROBE_LOCK = threading.Lock()
_KERNEL = None
_ENERGY_KERNEL = None
_OPTIONS_KERNELS = None
_EVENT_KERNEL = None


def fused_available() -> bool:
    """Return whether Triton and a usable CUDA device are available."""
    global FUSED_KERNEL_AVAILABLE
    if FUSED_KERNEL_AVAILABLE:
        return True
    if find_spec("triton") is None:
        return False
    with _PROBE_LOCK:
        if FUSED_KERNEL_AVAILABLE:
            return True
        try:
            import torch

            if torch.cuda.is_available():
                import triton  # noqa: F401

                FUSED_KERNEL_AVAILABLE = True
        except Exception:
            FUSED_KERNEL_AVAILABLE = False
    return FUSED_KERNEL_AVAILABLE


def build_kernel():
    """Build a CSR step with one lane per (row, trajectory) lazily."""
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    import torch
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit(do_not_specialize=["offset"])
    def csr_step(
        IND_PTR, INDICES, DATA, H, X_A, X_B, Y, P, Y_PREV, BAD, STEP, TAU,
        N, N_STEPS, ACT: tl.constexpr, THRESHOLD: tl.constexpr,
        BLOCK: tl.constexpr, DT, C0, DELTA, A, GAMMA,
        PER_SPIN: tl.constexpr, HEATED: tl.constexpr,
        BATCH: tl.constexpr = 0, offset=0,
    ):
        lanes = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        if BATCH:
            rows = lanes // BATCH
            trajectory = lanes % BATCH
        else:
            rows = lanes
        valid = rows < N
        start = tl.load(IND_PTR + rows, mask=valid, other=0)
        end = tl.load(IND_PTR + rows + 1, mask=valid, other=0)
        lengths = end - start
        max_len = tl.max(lengths, axis=0)
        if BATCH:
            field = tl.full((BLOCK,), 0.0, tl.float32)
        else:
            field = tl.load(H + rows, mask=valid, other=0.0) * 0.0
        step = tl.load(STEP)
        if BATCH:
            step += offset
        if ACT >= 2 and ACT <= 4:
            tau = tl.load(TAU + step)
        pos = 0
        while pos < max_len:
            active = valid & (pos < lengths)
            entry = start + pos
            col = tl.load(INDICES + entry, mask=active, other=0)
            coeff = tl.load(DATA + entry, mask=active, other=0.0)
            if BATCH:
                xcol = tl.load(X_A + col * BATCH + trajectory, mask=active, other=0.0)
            else:
                xa = tl.load(X_A + col, mask=active, other=0.0)
                xb = tl.load(X_B + col, mask=active, other=0.0)
                xcol = tl.where((step & 1) == 0, xa, xb)
            if ACT == 0:
                activation = xcol
            elif ACT == 1:
                activation = tl.where(xcol >= 0.0, 1.0, -1.0).to(xcol.dtype)
            elif ACT >= 2 and ACT <= 4:
                sign = tl.where(xcol >= 0.0, 1.0, -1.0).to(xcol.dtype)
                activation = tl.where(tl.abs(xcol) > tau, sign, sign * 0.0)
            elif ACT == 5:
                # USB uniform quantization.
                sign = tl.where(xcol >= 0.0, 1.0, -1.0).to(xcol.dtype)
                ax = tl.abs(xcol)
                p = libdevice.rint((2.0 * THRESHOLD + 1.0) * ax * 0.5)
                quantized = sign * (2.0 * p) / (2.0 * THRESHOLD + 1.0)
                activation = tl.where(p <= THRESHOLD - 1.0, quantized, sign)
            else:
                sign = tl.where(xcol >= 0.0, 1.0, -1.0).to(xcol.dtype)
                ax = tl.abs(xcol)
                level = tl.ceil(tl.log2(tl.where(ax > 0.0, ax, ax + 1.0)))
                active_log = (ax > 0.0) & (level > -THRESHOLD)
                activation = tl.where(active_log, sign * tl.exp2(level), sign * 0.0)
            field += coeff * activation
            pos += 1
        field += tl.load(H + rows, mask=valid, other=0.0)
        if BATCH:
            xi = tl.load(X_A + lanes, mask=valid, other=0.0)
        else:
            xa_row = tl.load(X_A + rows, mask=valid, other=0.0)
            xb_row = tl.load(X_B + rows, mask=valid, other=0.0)
            xi = tl.where((step & 1) == 0, xa_row, xb_row)
        yi0 = tl.load(Y + lanes, mask=valid, other=0.0)
        if HEATED and not BATCH:
            tl.store(Y_PREV + lanes, yi0, mask=valid)
        k = step + 1
        if PER_SPIN:
            pi0 = tl.load(P + lanes, mask=valid, other=0.0)
            denom = (N_STEPS - k + 1).to(xi.dtype)
            pi = pi0 - (1.0 - A * xi * xi) * pi0 / denom
            tl.store(P + lanes, pi, mask=valid)
            pump = -pi * xi
        else:
            p_k = k.to(xi.dtype) / N_STEPS
            pump = -(DELTA - p_k) * xi
        finite_field = (field == field) & ((field * 0.0) == 0.0)
        finite_x = (xi == xi) & ((xi * 0.0) == 0.0)
        finite_y = (yi0 == yi0) & ((yi0 * 0.0) == 0.0)
        bad = ~(finite_field & finite_x & finite_y)
        yi = yi0 + (pump + C0 * field) * DT
        x_new = xi + DELTA * yi * DT
        if HEATED:
            yi += GAMMA * DT * yi0
        finite_yi = (yi == yi) & ((yi * 0.0) == 0.0)
        finite_x_new = (x_new == x_new) & ((x_new * 0.0) == 0.0)
        bad |= ~(finite_yi & finite_x_new)
        if BATCH:
            # No block-wide reduction on the normal finite path.
            bad_ptrs = BAD + tl.full((BLOCK,), 0, tl.int32)
            tl.atomic_or(bad_ptrs, 1, mask=bad & valid, sem="relaxed")
        else:
            if tl.sum(bad & valid, axis=0) > 0:
                tl.atomic_or(BAD, 1)
        outside = (x_new > 1.0) | (x_new < -1.0)
        wall_value = tl.where(x_new >= 0.0, 1.0, -1.0).to(x_new.dtype)
        x_new = tl.where(outside, wall_value, x_new)
        yi = tl.where(outside, yi0 * 0.0, yi)
        if BATCH:
            tl.store(X_B + lanes, x_new, mask=valid)
        else:
            tl.store(X_B + lanes, x_new, mask=valid & ((step & 1) == 0))
            tl.store(X_A + lanes, x_new, mask=valid & ((step & 1) != 0))
        tl.store(Y + lanes, yi, mask=valid)


    _KERNEL = csr_step
    return csr_step


def fused_csr_step(
    torch, kernel, tensors, step_index, n_steps, scalars, per_spin, heated,
    *, warm=False, prepared=None,
):
    """Launch one capture-safe CSR field/epilogue update."""
    import triton

    n = int(tensors["n"])
    blocks = triton.cdiv(n, 128)
    args = (
        tensors["indptr"], tensors["indices"], tensors["data"], tensors["h"],
        tensors["x_a"], tensors["x_b"], tensors["y"], tensors["p"], tensors["y_prev"],
        tensors["bad_flag"], step_index, tensors["tau"],
    )
    kwargs = dict(
        N=int(n), N_STEPS=int(n_steps), ACT=int(scalars["act"]),
        THRESHOLD=int(scalars["threshold"]), BLOCK=128, num_warps=4,
        DT=float(scalars["dt"]), C0=float(scalars["c0"]),
        DELTA=float(scalars["delta"]), A=float(scalars["A"]),
        GAMMA=float(scalars["gamma"]),
        PER_SPIN=bool(per_spin), HEATED=bool(heated),
    )
    if warm:
        from triton import knobs
        from triton.runtime import driver

        compiled = kernel.warmup(*args, grid=(blocks,), **kwargs)
        compiled._init_handles()
        bind_kwargs = dict(kwargs)
        bind_kwargs["debug"] = kernel.debug or knobs.runtime.debug
        bind_kwargs["instrumentation_mode"] = knobs.compilation.instrumentation_mode
        device = driver.active.get_current_device()
        stream = driver.active.get_current_stream(device)
        binder = kernel.device_caches[device][4]
        bound_args, _specialization, _options = binder(*args, **bind_kwargs)
        values = tuple(bound_args.values())
        metadata = compiled.launch_metadata((blocks,), stream, *values)
        step_position = tuple(bound_args).index("STEP")

        def launch_prepared(step_override=None):
            current_stream = torch.cuda.current_stream().cuda_stream
            launch_values = values
            if step_override is not None:
                mutable = list(values)
                mutable[step_position] = step_override
                launch_values = tuple(mutable)
            compiled.run(
                blocks, 1, 1, current_stream, compiled.function,
                compiled.packed_metadata, metadata, None, None, *launch_values,
            )

        return launch_prepared
    if prepared is not None:
        prepared(step_index)
    else:
        kernel[(blocks,)](*args, **kwargs)


def build_energy_kernel():
    """Reduce signed CSR fields using FP64 registers, not a widened CSR."""
    global _ENERGY_KERNEL
    if _ENERGY_KERNEL is not None:
        return _ENERGY_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def signed_weight(INDICES, DATA, X, entries, present):
        col = tl.load(INDICES + entries, mask=present, other=0)
        weight = tl.load(DATA + entries, mask=present, other=0).to(tl.float64)
        neighbor = tl.load(X + col, mask=present, other=0.0)
        return tl.where(neighbor >= 0.0, weight, -weight)

    @triton.jit
    def csr_energy(IND_PTR, INDICES, DATA, H, X, PARTIAL, N,
                   BLOCK: tl.constexpr, EDGE_TILE: tl.constexpr):
        block_id = tl.program_id(0)
        rows = block_id * BLOCK + tl.arange(0, BLOCK)
        valid = rows < N
        start = tl.load(IND_PTR + rows, mask=valid, other=0)
        stop = tl.load(IND_PTR + rows + 1, mask=valid, other=0)
        lengths = stop - start
        longest = tl.max(lengths, axis=0)
        if EDGE_TILE == 1:
            coupling = tl.full((BLOCK,), 0.0, tl.float64)
            for pos in range(longest):
                coupling += signed_weight(INDICES, DATA, X, start + pos, pos < lengths)
        else:
            lanes = tl.arange(0, EDGE_TILE)
            fields = tl.full((BLOCK, EDGE_TILE), 0.0, tl.float64)
            for pos in range(0, longest, EDGE_TILE):
                edge = pos + lanes
                fields += signed_weight(
                    INDICES, DATA, X, start[:, None] + edge[None, :],
                    edge[None, :] < lengths[:, None],
                )
            coupling = tl.sum(fields, axis=1)
        positive = tl.load(X + rows, mask=valid, other=0.0) >= 0.0
        bias = tl.load(H + rows, mask=valid, other=0.0).to(tl.float64)
        tl.store(PARTIAL + 2 * block_id, tl.sum(tl.where(positive, coupling, -coupling), 0))
        tl.store(PARTIAL + 2 * block_id + 1, tl.sum(tl.where(positive, bias, -bias), 0))

    _ENERGY_KERNEL = csr_energy
    return csr_energy


def build_options_kernels():
    """Build fixed-grid dSB state and ordered sparse neighbor updates lazily."""
    global _OPTIONS_KERNELS
    if _OPTIONS_KERNELS is not None:
        return _OPTIONS_KERNELS
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["step"])
    def advance(
        X, X_NEXT, Y, HOLD, H, PUMPS, PUMP_BASE, FACTORS, SKIP, FLIPS, BAD, COUNTS, step,
        N: tl.constexpr, B: tl.constexpr, BLOCK: tl.constexpr,
        INCREMENTAL: tl.constexpr, FREEZE: tl.constexpr, DIAG: tl.constexpr,
    ):
        lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        row = lane // B
        valid = row < N
        active = valid
        if FREEZE:
            active &= tl.load(SKIP + lane, mask=valid, other=0) == 0
        x = tl.load(X + lane, mask=valid, other=0)
        y = tl.load(Y + lane, mask=active, other=0)
        field = tl.load(HOLD + lane, mask=active, other=0)
        if INCREMENTAL:
            field += tl.load(H + row, mask=active, other=0)
        pump = x * tl.load(PUMPS + tl.load(PUMP_BASE) + step)
        force = pump + field * tl.load(FACTORS)
        y_ext = y + force * tl.load(FACTORS + 1)
        x_ext = x + y_ext * tl.load(FACTORS + 2)
        positive = x_ext > 1.0
        negative = x_ext < -1.0
        outside = positive | negative
        x_new = tl.where(outside, tl.where(positive, 1.0, -1.0), x_ext).to(x.dtype)
        y_new = tl.where(outside, 0.0, y_ext).to(y.dtype)
        # Record overflow before a wall reset can make it look finite.
        finite = (tl.abs(field) < float("inf")) & (tl.abs(x_ext) < float("inf"))
        finite &= (tl.abs(y_ext) < float("inf")) & (tl.abs(y_new) < float("inf"))
        if tl.sum(active & ~finite, 0) != 0:
            tl.atomic_or(BAD, 1, sem="relaxed")

        tl.store(X_NEXT + lane, tl.where(active, x_new, x), mask=valid)
        tl.store(Y + lane, y_new, mask=active)
        if FREEZE:
            same_wall = ((positive & (x == 1.0)) | (negative & (x == -1.0))) & (y == 0.0)
            tl.store(SKIP + lane, same_wall, mask=active)
        flipped = active & ((x >= 0.0) != (x_new >= 0.0))
        tl.store(FLIPS + lane, tl.where(flipped, tl.where(x_new >= 0.0, 2, -2), 0), mask=valid)
        if DIAG:
            tl.atomic_add(COUNTS + step * 4, tl.sum(flipped, 0), sem="relaxed")
            if FREEZE:
                tl.atomic_add(COUNTS + step * 4 + 2, tl.sum(valid & ~active, 0), sem="relaxed")

    @triton.jit(do_not_specialize=["step"])
    def propagate(
        ROWS, COLS, WEIGHTS, IN_ROWS, IN_SOURCES, IN_EDGES, X, HOLD, H,
        SKIP, FLIPS, BAD, COUNTS, step, N: tl.constexpr, B: tl.constexpr,
        BLOCK: tl.constexpr, DIRECT: tl.constexpr, INCREMENTAL: tl.constexpr,
        FREEZE: tl.constexpr, DIAG: tl.constexpr,
    ):
        lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        row = lane // B
        trajectory = lane % B
        valid = row < N
        start = tl.load(IN_ROWS + row, mask=valid, other=0)
        length = tl.load(IN_ROWS + row + 1, mask=valid, other=0) - start
        touched = tl.full((BLOCK,), False, tl.int1)
        events = tl.full((BLOCK,), 0, tl.int32)
        if INCREMENTAL:
            field = tl.load(HOLD + lane, mask=valid, other=0)
        pos = 0
        max_length = tl.max(length, 0)
        while pos < max_length:
            entry = start + pos
            present = pos < length
            source = tl.load(IN_SOURCES + entry, mask=present, other=0)
            change = tl.load(FLIPS + source * B + trajectory, mask=present, other=0)
            changed = present & (change != 0)
            edge = entry
            if not DIRECT:
                edge = tl.load(IN_EDGES + entry, mask=changed, other=0)
            coeff = tl.load(WEIGHTS + edge, mask=changed, other=0)
            incident = changed & (coeff != 0.0)
            touched |= incident
            if DIAG:
                events += incident.to(tl.int32)
            if INCREMENTAL:
                field = tl.where(incident, field + coeff * change.to(field.dtype), field)
            pos += 1

        if FREEZE:
            tl.store(SKIP + lane, 0, mask=touched)
        if not INCREMENTAL:
            # Only dirty rows load any coefficients or signs for the new dot.
            begin = tl.load(ROWS + row, mask=touched, other=0)
            degree = tl.load(ROWS + row + 1, mask=touched, other=0) - begin
            bias = tl.load(H + row, mask=touched, other=0)
            field = tl.full((BLOCK,), 0.0, HOLD.dtype.element_ty)
            pos = 0
            max_degree = tl.max(degree, 0)
            while pos < max_degree:
                entry = begin + pos
                present = pos < degree
                column = tl.load(COLS + entry, mask=present, other=0)
                coeff = tl.load(WEIGHTS + entry, mask=present, other=0)
                x = tl.load(X + column * B + trajectory, mask=present, other=0)
                field += tl.where(x >= 0.0, coeff, -coeff)
                pos += 1
            field += bias
        tl.store(HOLD + lane, field, mask=touched)

        if INCREMENTAL:
            field += tl.load(H + row, mask=touched, other=0)
        if tl.sum(touched & ~(tl.abs(field) < float("inf")), 0) != 0:
            tl.atomic_or(BAD, 1, sem="relaxed")
        if DIAG:
            tl.atomic_add(COUNTS + step * 4 + 1, tl.sum(events.to(tl.int64), 0), sem="relaxed")
            if not INCREMENTAL:
                tl.atomic_add(COUNTS + step * 4 + 3, tl.sum(touched, 0), sem="relaxed")

    _OPTIONS_KERNELS = advance, propagate
    return _OPTIONS_KERNELS


def build_event_kernel():
    """Build the one-launch dSB step for bounded half-integer couplings."""
    global _EVENT_KERNEL
    if _EVENT_KERNEL is not None:
        return _EVENT_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def edge_at(EDGES, COLS, entry, present, BITS: tl.constexpr):
        word = tl.load(EDGES + entry, mask=present, other=0).to(tl.int32)
        if BITS:
            return word & ((1 << BITS) - 1), word >> BITS
        return tl.load(COLS + entry, mask=present, other=0), word

    @triton.jit
    def signed_term(
        EDGES, COLS, X, entries, trajectory, present, B: tl.constexpr, BITS: tl.constexpr,
    ):
        neighbor, q = edge_at(EDGES, COLS, entries, present, BITS)
        neighbor_x = tl.load(X + neighbor * B + trajectory, mask=present, other=0)
        return tl.where(neighbor_x >= 0.0, q, -q)

    @triton.jit
    def signed_row_sum(
        ROWS, EDGES, COLS, X, row, trajectory, dirty,
        B: tl.constexpr, BLOCK: tl.constexpr, BITS: tl.constexpr, EDGE_TILE: tl.constexpr,
    ):
        start = tl.load(ROWS + row, mask=dirty, other=0)
        degree = tl.load(ROWS + row + 1, mask=dirty, other=0) - start
        longest = tl.max(degree, 0)
        pos = 0
        if EDGE_TILE == 1:
            field = tl.full((BLOCK,), 0, tl.int32)
            while pos < longest:
                for entry_offset in tl.static_range(4):
                    entry = pos + entry_offset
                    field += signed_term(
                        EDGES, COLS, X, start + entry, trajectory, entry < degree, B, BITS,
                    )
                pos += 4
        else:
            tile_field = tl.full((BLOCK, EDGE_TILE), 0, tl.int32)
            entry_lanes = tl.arange(0, EDGE_TILE)
            while pos < longest:
                offsets = pos + entry_lanes
                present = offsets[None, :] < degree[:, None]
                entries = start[:, None] + offsets[None, :]
                tile_field += signed_term(
                    EDGES, COLS, X, entries, trajectory[:, None], present, B, BITS,
                )
                pos += EDGE_TILE
            # Both partial sums and the final row sum are exact signed integers.
            field = tl.sum(tile_field, axis=1)
        return field

    @triton.jit
    def emit(
        EDGES, COLS, OUTBOX, entries, trajectory, positive, present,
        B: tl.constexpr, BITS: tl.constexpr, INC: tl.constexpr, FREEZE: tl.constexpr,
    ):
        target, q = edge_at(EDGES, COLS, entries, present, BITS)
        incident = present & (q != 0)
        out = OUTBOX + target * B + trajectory
        if INC:
            change = tl.where(positive, q, -q)
            if FREEZE:
                change = (change << 16) + 1
            tl.atomic_add(out, change, mask=incident, sem="relaxed")
        else:
            tl.atomic_or(out, 1, mask=incident, sem="relaxed")

    @triton.jit(do_not_specialize=["offset"])
    def event_step(
        ROWS, EDGES, COLS, X, X_NEXT, Y, HOLD, H, SKIP, INBOX, OUTBOX,
        PUMPS, FACTORS, BASE, BAD, offset, N: tl.constexpr, B: tl.constexpr,
        BLOCK: tl.constexpr, BITS: tl.constexpr, EDGE_TILE: tl.constexpr,
        INC: tl.constexpr, FREEZE: tl.constexpr,
    ):
        lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        row = lane // B
        trajectory = lane % B
        valid = row < N
        step = tl.load(BASE) + offset
        initial = step == 0
        message = tl.load(INBOX + lane, mask=valid, other=0)
        touched = message != 0
        tl.store(INBOX + lane, 0, mask=touched)
        active = valid
        if FREEZE:
            active &= touched | (tl.load(SKIP + lane, mask=valid, other=0) == 0)
        bias = tl.load(H + row, mask=active, other=0)

        if INC:
            if initial:
                q_sum = signed_row_sum(
                    ROWS, EDGES, COLS, X, row, trajectory, valid, B, BLOCK, BITS, EDGE_TILE,
                )
                coupling = q_sum.to(bias.dtype) * 0.5
            else:
                change = message >> 16 if FREEZE else message
                coupling = tl.load(HOLD + lane, mask=active, other=0) + change.to(bias.dtype)
            tl.store(HOLD + lane, coupling, mask=valid & (initial | touched))
            field = coupling + bias
        else:
            dirty = valid & (initial | touched)
            q_sum = signed_row_sum(
                ROWS, EDGES, COLS, X, row, trajectory, dirty, B, BLOCK, BITS, EDGE_TILE,
            )
            fresh = q_sum.to(bias.dtype) * 0.5 + bias
            resident = tl.load(HOLD + lane, mask=active & ~dirty, other=0)
            field = tl.where(dirty, fresh, resident)
            tl.store(HOLD + lane, fresh, mask=dirty)

        x = tl.load(X + lane, mask=active, other=0)
        y = tl.load(Y + lane, mask=active, other=0)
        pump = x * tl.load(PUMPS + step)
        force = pump + field * tl.load(FACTORS)
        y_ext = y + force * tl.load(FACTORS + 1)
        x_ext = x + y_ext * tl.load(FACTORS + 2)
        finite = (tl.abs(y_ext) < float("inf")) & (tl.abs(x_ext) < float("inf"))
        bad_ptrs = BAD + tl.full((BLOCK,), 0, tl.int32)
        tl.atomic_or(bad_ptrs, 1, mask=active & ~finite, sem="relaxed")
        positive = x_ext > 1.0
        negative = x_ext < -1.0
        outside = positive | negative
        x_next = tl.where(outside, tl.where(positive, 1.0, -1.0), x_ext)
        y_next = tl.where(outside, 0.0, y_ext)
        # Once a spin is skipped, both position buffers already own the same wall value.
        tl.store(X_NEXT + lane, x_next, mask=active)
        tl.store(Y + lane, y_next, mask=active)
        if FREEZE:
            same_wall = ((positive & (x == 1.0)) | (negative & (x == -1.0))) & (y == 0.0)
            tl.store(SKIP + lane, same_wall, mask=active)

        flipped = active & ((x_next >= 0.0) != (x >= 0.0))
        start = tl.load(ROWS + row, mask=flipped, other=0)
        degree = tl.load(ROWS + row + 1, mask=flipped, other=0) - start
        longest = tl.max(degree, 0)
        sign_positive = x_next >= 0.0
        pos = 0
        if EDGE_TILE == 1:
            while pos < longest:
                for entry_offset in tl.static_range(4):
                    entry = pos + entry_offset
                    emit(
                        EDGES, COLS, OUTBOX, start + entry, trajectory, sign_positive,
                        entry < degree, B, BITS, INC, FREEZE,
                    )
                pos += 4
        else:
            entry_lanes = tl.arange(0, EDGE_TILE)
            while pos < longest:
                offsets = pos + entry_lanes
                present = offsets[None, :] < degree[:, None]
                entries = start[:, None] + offsets[None, :]
                emit(
                    EDGES, COLS, OUTBOX, entries, trajectory[:, None], sign_positive[:, None],
                    present, B, BITS, INC, FREEZE,
                )
                pos += EDGE_TILE

    _EVENT_KERNEL = event_step
    return event_step
