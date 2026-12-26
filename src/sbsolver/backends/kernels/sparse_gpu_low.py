"""Packed low-precision CSR kernels. CUDA dependencies are loaded on demand."""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def build_low_kernels():
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def note_bad(BAD, invalid):
        if tl.sum(invalid.to(tl.int32), 0) != 0:
            tl.atomic_or(BAD, 1, sem="relaxed")

    @triton.jit
    def activation(x, THRESHOLD: tl.constexpr, ACT: tl.constexpr):
        x32 = x.to(tl.float32)
        magnitude = tl.abs(x32)
        if ACT == 5:  # USB
            levels = 2.0 * THRESHOLD + 1.0
            p = libdevice.rint((levels * 0.5) * magnitude)
            value = tl.where(p <= THRESHOLD - 1.0, (2.0 / levels) * p, 1.0)
        elif ACT == 6:  # LSB
            level = tl.ceil(tl.log2(tl.where(magnitude > 0, magnitude, 1.0)))
            value = tl.where((magnitude > 0) & (level > -THRESHOLD), tl.exp2(level), 0.0)
        else:
            value = magnitude
        return tl.where(x32 >= 0, value, -value).to(tl.float16)

    @triton.jit
    def pack_activation(
        X, U, UMAX, BAD, SIZE: tl.constexpr, B: tl.constexpr, BLOCK: tl.constexpr,
        ACT: tl.constexpr, THRESHOLD: tl.constexpr, INT8: tl.constexpr,
        DYNAMIC: tl.constexpr,
    ):
        lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = lane < SIZE
        x = tl.load(X + lane, mask=valid, other=0)
        u = activation(x, THRESHOLD, ACT)
        finite = tl.abs(u.to(tl.float32)) < float("inf")
        note_bad(BAD, valid & ~finite)
        if INT8:
            value = tl.where(finite, u.to(tl.float32), 0.0)
            if DYNAMIC:
                maximum = tl.load(UMAX + lane % B).to(tl.float32)
                value /= tl.where(maximum > 0.0, maximum, 1.0)
            value = libdevice.rint(127.0 * value)
            u = tl.minimum(tl.maximum(value, -127.0), 127.0).to(tl.int8)
        tl.store(U + lane, u, mask=valid)

    @triton.jit
    def row_sum(
        ROWS, COLS, WEIGHTS, U, row, trajectory, active, tau,
        B: tl.constexpr, BLOCK: tl.constexpr, EDGES: tl.constexpr,
        ACT: tl.constexpr, INT8: tl.constexpr, WIDE: tl.constexpr,
    ):
        begin = tl.load(ROWS + row, mask=active, other=0)
        length = tl.load(ROWS + row + 1, mask=active, other=0) - begin
        longest = tl.max(length, 0)
        if WIDE:
            accum_type = tl.int64
        elif INT8:
            accum_type = tl.int32
        else:
            accum_type = tl.float32
        partial = tl.full((EDGES, BLOCK), 0, accum_type)
        edge_lane = tl.arange(0, EDGES)
        # Cast degrees to an unsigned type: the last tile's rounded-up lanes
        # may exceed INT32_MAX even while all actual CSR offsets fit int32.
        for pos in range(0, longest, EDGES):
            offsets = pos.to(tl.uint32) + edge_lane.to(tl.uint32)
            present = offsets[:, None] < length[None, :].to(tl.uint32)
            edge_idx = begin[None, :].to(tl.uint32) + offsets[:, None]
            col = tl.load(COLS + edge_idx, mask=present, other=0)
            weight = tl.load(WEIGHTS + edge_idx, mask=present, other=0)
            u = tl.load(U + col * B + trajectory[None, :], mask=present, other=0)
            if ACT == 1:
                u = tl.where(u >= 0, 1, -1)
            elif ACT >= 2 and ACT <= 4:
                u = tl.where(tl.abs(u.to(tl.float32)) > tau, tl.where(u >= 0, 1, -1), 0)
            if INT8 or ACT == -2:
                # The half incremental delta has an exact power-of-two
                # factor; only its addition to the resident field is rounded.
                product = weight.to(accum_type) * u.to(accum_type)
            else:
                product = (weight * u.to(tl.float16)).to(tl.float16).to(accum_type)
            partial += product
        return tl.sum(partial, 0)

    @triton.jit
    def total_field(H, JSCALE, UMAX, coupling, row, active,
                    INT8: tl.constexpr, SCALED: tl.constexpr, WIDE: tl.constexpr,
                    trajectory=0, DYNAMIC: tl.constexpr = False):
        bias = tl.load(H + row, mask=active, other=0).to(tl.float32)
        if INT8:
            # The host keeps the scale in float64 even if jmax/127 would
            # underflow float32. Real fields are narrowed only after bias.
            if WIDE:
                coupling = coupling.to(tl.float64)
                scale = tl.load(JSCALE)
            else:
                coupling = coupling.to(tl.float32)
                scale = tl.load(JSCALE).to(tl.float32)
            value = coupling * scale
            if SCALED:
                if DYNAMIC:
                    maximum = tl.load(UMAX + trajectory).to(value.dtype)
                else:
                    maximum = tl.load(UMAX).to(value.dtype)
                value *= maximum * (1.0 / 127.0)
        else:
            value = coupling.to(tl.float32)
        return (value + bias).to(tl.float16)

    @triton.jit
    def wall_update(x, y, field, pump, PARAMS, BAD, active,
                    HEATED: tl.constexpr, EVENT: tl.constexpr = False):
        dt = tl.load(PARAMS)
        c0 = tl.load(PARAMS + 1)
        position_dt = tl.load(PARAMS + 2)
        x32 = x.to(tl.float32)
        y32 = y.to(tl.float32)
        y_step = (y32 + (pump + c0 * field.to(tl.float32)) * dt).to(tl.float16)
        x_ext = (x32 + y_step.to(tl.float32) * position_dt).to(tl.float16)
        y_ext = y_step.to(tl.float32)
        if HEATED:
            y_ext += tl.load(PARAMS + 3) * y32
        positive = x_ext > 1.0
        negative = x_ext < -1.0
        wall = positive | negative
        x_new = tl.where(wall, tl.where(positive, 1.0, -1.0), x_ext).to(tl.float16)
        y_half = y_ext.to(tl.float16)
        y_new = tl.where(wall, 0.0, y_half).to(tl.float16)
        # Neither heating nor the strict wall may hide half overflow.
        finite = (tl.abs(field.to(tl.float32)) < float("inf"))
        finite &= tl.abs(x_ext.to(tl.float32)) < float("inf")
        finite &= (tl.abs(y_step.to(tl.float32)) < float("inf")) & (tl.abs(y_half.to(tl.float32)) < float("inf"))
        if EVENT:
            pointers = BAD + tl.full(active.shape, 0, tl.int32)
            tl.atomic_or(pointers, 1, mask=active & ~finite, sem="relaxed")
        else:
            note_bad(BAD, active & ~finite)
        same_wall = ((positive & (x == 1.0)) | (negative & (x == -1.0))) & (y == 0.0)
        return x_new, y_new, same_wall

    @triton.jit(do_not_specialize=["offset"])
    def full_step(
        ROWS, COLS, WEIGHTS, H, JSCALE, UMAX, X, X_NEXT, Y, ADAPTIVE, U,
        BASE, SCHEDULE, PARAMS, BAD, offset,
        N: tl.constexpr, B: tl.constexpr, BLOCK: tl.constexpr, EDGES: tl.constexpr,
        ACT: tl.constexpr, INT8: tl.constexpr, SCALED: tl.constexpr, DYNAMIC: tl.constexpr,
        WIDE: tl.constexpr, SCALE_WIDE: tl.constexpr, PER_SPIN: tl.constexpr,
        HEATED: tl.constexpr, ASB: tl.constexpr,
    ):
        lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        row = lane // B
        trajectory = lane % B
        valid = row < N
        step = tl.load(BASE) + offset
        tau = tl.load(SCHEDULE + 3 * step)
        coupling = row_sum(
            ROWS, COLS, WEIGHTS, U, row, trajectory, valid, tau,
            B, BLOCK, EDGES, ACT, INT8, WIDE,
        )
        field = total_field(
            H, JSCALE, UMAX, coupling, row, valid, INT8, SCALED, SCALE_WIDE,
            trajectory, DYNAMIC,
        )
        x = tl.load(X + lane, mask=valid, other=0)
        y = tl.load(Y + lane, mask=valid, other=0)
        if ASB:
            dt = tl.load(PARAMS)
            c0 = tl.load(PARAMS + 1)
            x_new = x
            y_new = (y.to(tl.float32) + (c0 * dt) * field.to(tl.float32)).to(tl.float16)
            finite = (tl.abs(field.to(tl.float32)) < float("inf"))
            finite &= tl.abs(y_new.to(tl.float32)) < float("inf")
            note_bad(BAD, valid & ~finite)
        else:
            x32 = x.to(tl.float32)
            if PER_SPIN:
                p = tl.load(ADAPTIVE + lane, mask=valid, other=0).to(tl.float32)
                remaining = tl.load(SCHEDULE + 3 * step + 2)
                a = tl.load(PARAMS + 4)
                p_new = (p - ((1.0 - a * x32 * x32) * p) / remaining).to(tl.float16)
                note_bad(BAD, valid & ~(tl.abs(p_new.to(tl.float32)) < float("inf")))
                tl.store(ADAPTIVE + lane, p_new, mask=valid)
                pump = -p_new.to(tl.float32) * x32
            else:
                pump = tl.load(SCHEDULE + 3 * step + 1) * x32
            x_new, y_new, _ = wall_update(x, y, field, pump, PARAMS, BAD, valid, HEATED)
        tl.store(X_NEXT + lane, x_new, mask=valid)
        tl.store(Y + lane, y_new, mask=valid)

    @triton.jit(do_not_specialize=["offset"])
    def asb_substeps(
        X, Y, SUB_X, BASE, SCHEDULE, PARAMS, BAD, offset,
        SIZE: tl.constexpr, BLOCK: tl.constexpr, SUBSTEPS: tl.constexpr,
    ):
        lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = lane < SIZE
        x = tl.load(X + lane, mask=valid, other=0)
        y = tl.load(Y + lane, mask=valid, other=0)
        step = tl.load(BASE) + offset
        pump = tl.load(SCHEDULE + 3 * step + 1)
        K = tl.load(PARAMS + 5)
        dm = tl.load(PARAMS + 6)
        position_dm = tl.load(PARAMS + 7)
        finite = tl.full((BLOCK,), True, tl.int1)
        for _ in range(SUBSTEPS):
            x = (x.to(tl.float32) + position_dm * y.to(tl.float32)).to(tl.float16)
            x32 = x.to(tl.float32)
            force = K * (x32 * x32 * x32) - pump * x32
            y = (y.to(tl.float32) - force * dm).to(tl.float16)
            finite &= (tl.abs(x32) < float("inf")) & (tl.abs(y.to(tl.float32)) < float("inf"))
        note_bad(BAD, valid & ~finite)
        tl.store(SUB_X + lane, x, mask=valid)
        tl.store(Y + lane, y, mask=valid)

    @triton.jit
    def initial_hold(
        ROWS, COLS, WEIGHTS, X, HOLD, H, JSCALE, TOTAL, BAD,
        N: tl.constexpr, B: tl.constexpr, BLOCK: tl.constexpr, EDGES: tl.constexpr,
        INT8: tl.constexpr, WIDE: tl.constexpr, SCALE_WIDE: tl.constexpr,
        INCREMENTAL: tl.constexpr, TRACE: tl.constexpr, STORE_HOLD: tl.constexpr,
    ):
        lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        row = lane // B
        trajectory = lane % B
        valid = row < N
        coupling = row_sum(
            ROWS, COLS, WEIGHTS, X, row, trajectory, valid, 0.0,
            B, BLOCK, EDGES, 1, INT8, WIDE,
        )
        if INCREMENTAL and not INT8:
            coupling = coupling.to(tl.float16)
        field = total_field(H, JSCALE, JSCALE, coupling, row, valid, INT8, False, SCALE_WIDE)
        if TRACE:
            tl.store(TOTAL + lane, field, mask=valid)
        if STORE_HOLD:
            note_bad(BAD, valid & ~(tl.abs(field.to(tl.float32)) < float("inf")))
            if INCREMENTAL or INT8:
                tl.store(HOLD + lane, coupling, mask=valid)
            else:
                tl.store(HOLD + lane, field, mask=valid)

    @triton.jit(do_not_specialize=["offset"])
    def option_advance(
        X, X_NEXT, Y, HOLD, H, JSCALE, SKIP, FLIPS, BASE, SCHEDULE, PARAMS,
        BAD, COUNTS, offset,
        N: tl.constexpr, B: tl.constexpr, BLOCK: tl.constexpr, INT8: tl.constexpr,
        SCALE_WIDE: tl.constexpr, INCREMENTAL: tl.constexpr, FREEZE: tl.constexpr,
        DIAG: tl.constexpr,
    ):
        lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        row = lane // B
        valid = row < N
        active = valid
        if FREEZE:
            active &= tl.load(SKIP + lane, mask=valid, other=0) == 0
        x = tl.load(X + lane, mask=valid, other=0)
        y = tl.load(Y + lane, mask=active, other=0)
        hold = tl.load(HOLD + lane, mask=active, other=0)
        if INCREMENTAL or INT8:
            field = total_field(H, JSCALE, JSCALE, hold, row, active, INT8, False, SCALE_WIDE)
        else:
            field = hold
        step = tl.load(BASE) + offset
        pump = tl.load(SCHEDULE + 3 * step + 1) * x.to(tl.float32)
        x_next, y_next, same_wall = wall_update(x, y, field, pump, PARAMS, BAD, active, False)
        tl.store(X_NEXT + lane, tl.where(active, x_next, x), mask=valid)
        tl.store(Y + lane, y_next, mask=active)
        if FREEZE:
            tl.store(SKIP + lane, same_wall, mask=active)
        flipped = active & ((x >= 0) != (x_next >= 0))
        tl.store(FLIPS + lane, tl.where(flipped, tl.where(x_next >= 0, 2, -2), 0), mask=valid)
        if DIAG:
            tl.atomic_add(COUNTS + step * 4, tl.sum(flipped.to(tl.int32), 0), sem="relaxed")
            if FREEZE:
                skipped = tl.sum((valid & ~active).to(tl.int32), 0)
                tl.atomic_add(COUNTS + step * 4 + 2, skipped, sem="relaxed")

    @triton.jit(do_not_specialize=["offset"])
    def emit_events(
        OUT_ROWS, OUT_COLS, OUT_EDGES, WEIGHTS, FLIPS, HOLD, DIRTY, BASE, COUNTS, offset,
        N: tl.constexpr, B: tl.constexpr, BLOCK: tl.constexpr, EDGES: tl.constexpr,
        DIRECT: tl.constexpr, INTEGER_DELTA: tl.constexpr, DIAG: tl.constexpr,
    ):
        lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        row = lane // B
        trajectory = lane % B
        valid = row < N
        flip = tl.load(FLIPS + lane, mask=valid, other=0)
        flipped = valid & (flip != 0)
        begin = tl.load(OUT_ROWS + row, mask=flipped, other=0)
        length = tl.load(OUT_ROWS + row + 1, mask=flipped, other=0) - begin
        longest = tl.max(length, 0)
        edge_lane = tl.arange(0, EDGES)
        hits = tl.full((EDGES, BLOCK), 0, tl.int32)
        for pos in range(0, longest, EDGES):
            offsets = pos.to(tl.uint32) + edge_lane.to(tl.uint32)
            present = offsets[:, None] < length[None, :].to(tl.uint32)
            edge_idx = begin[None, :].to(tl.uint32) + offsets[:, None]
            destination = tl.load(OUT_COLS + edge_idx, mask=present, other=0)
            if not DIRECT:
                edge_idx = tl.load(OUT_EDGES + edge_idx, mask=present, other=0)
            weight = tl.load(WEIGHTS + edge_idx, mask=present, other=0)
            incident = present & (weight != 0)
            target = destination * B + trajectory[None, :]
            if INTEGER_DELTA:
                # Intermediate values correspond to a subset of applied sign
                # flips, so the sign row bound also covers every atomic add.
                signed_delta = weight.to(tl.int32) * flip[None, :].to(tl.int32)
                tl.atomic_add(HOLD + target, signed_delta.to(HOLD.dtype.element_ty),
                              mask=incident, sem="relaxed")
            tl.atomic_or(DIRTY + target, 1, mask=incident, sem="relaxed")
            if DIAG:
                hits += incident.to(tl.int32)
        if DIAG:
            step = tl.load(BASE) + offset
            total = tl.sum(tl.sum(hits.to(tl.int64), 0), 0)
            tl.atomic_add(COUNTS + step * 4 + 1, total, sem="relaxed")

    @triton.jit(do_not_specialize=["offset"])
    def settle_events(
        ROWS, COLS, WEIGHTS, X, FLIPS, DIRTY, SKIP, HOLD, H, JSCALE, TOTAL, BAD, COUNTS, BASE, offset,
        N: tl.constexpr, B: tl.constexpr, BLOCK: tl.constexpr, EDGES: tl.constexpr,
        INT8: tl.constexpr, WIDE: tl.constexpr, SCALE_WIDE: tl.constexpr,
        INCREMENTAL: tl.constexpr, FREEZE: tl.constexpr, DIAG: tl.constexpr,
        TRACE: tl.constexpr,
    ):
        lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        row = lane // B
        trajectory = lane % B
        valid = row < N
        dirty = tl.load(DIRTY + lane, mask=valid, other=0) != 0
        if FREEZE:
            tl.store(SKIP + lane, 0, mask=dirty)
        tl.store(DIRTY + lane, 0, mask=dirty)
        if INCREMENTAL and INT8:
            # Integer deltas were applied exactly by the event kernel.
            coupling = tl.load(HOLD + lane, mask=dirty, other=0)
        else:
            if INCREMENTAL:
                delta = row_sum(
                    ROWS, COLS, WEIGHTS, FLIPS, row, trajectory, dirty, 0.0,
                    B, BLOCK, EDGES, -2, False, False,
                )
                coupling = tl.load(HOLD + lane, mask=dirty, other=0).to(tl.float32) + delta
            else:
                coupling = row_sum(
                    ROWS, COLS, WEIGHTS, X, row, trajectory, dirty, 0.0,
                    B, BLOCK, EDGES, 1, INT8, WIDE,
                )
            if INCREMENTAL and not INT8:
                coupling = coupling.to(tl.float16)
        field = total_field(H, JSCALE, JSCALE, coupling, row, dirty, INT8, False, SCALE_WIDE)
        if not (INCREMENTAL and INT8):
            if INCREMENTAL or INT8:
                tl.store(HOLD + lane, coupling, mask=dirty)
            else:
                tl.store(HOLD + lane, field, mask=dirty)
        if TRACE:
            tl.store(TOTAL + lane, field, mask=dirty)
        note_bad(BAD, dirty & ~(tl.abs(field.to(tl.float32)) < float("inf")))
        if DIAG and not INCREMENTAL:
            step = tl.load(BASE) + offset
            tl.atomic_add(COUNTS + step * 4 + 3, tl.sum(dirty.to(tl.int32), 0), sem="relaxed")

    @triton.jit(do_not_specialize=["offset"])
    def fused_events(
        ROWS, COLS, WEIGHTS, X, X_NEXT, Y, HOLD, H, SKIP, INBOX, OUTBOX,
        JSCALE, BASE, SCHEDULE, PARAMS, BAD, offset,
        N: tl.constexpr, B: tl.constexpr, BLOCK: tl.constexpr, EDGES: tl.constexpr,
        INT8: tl.constexpr, INCREMENTAL: tl.constexpr, FREEZE: tl.constexpr,
    ):
        """Consume and emit events in one launch for exact bounded mailboxes."""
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
            active &= initial | touched | (tl.load(SKIP + lane, mask=valid, other=0) == 0)
        if INCREMENTAL:
            if initial:
                coupling = row_sum(
                    ROWS, COLS, WEIGHTS, X, row, trajectory, valid, 0.0,
                    B, BLOCK, EDGES, 1, INT8, False,
                ).to(HOLD.dtype.element_ty)
            else:
                change = message >> 16 if FREEZE else message
                resident = tl.load(HOLD + lane, mask=active, other=0)
                if INT8:
                    coupling = resident + 2 * change
                else:
                    coupling = (resident.to(tl.float32) + change.to(tl.float32)).to(tl.float16)
            tl.store(HOLD + lane, coupling, mask=valid & (initial | touched))
            field = total_field(H, JSCALE, JSCALE, coupling, row, active, INT8, False, False)
        else:
            dirty = valid & (initial | touched)
            coupling = row_sum(
                ROWS, COLS, WEIGHTS, X, row, trajectory, dirty, 0.0,
                B, BLOCK, EDGES, 1, INT8, False,
            )
            resident = tl.load(HOLD + lane, mask=active & ~dirty, other=0)
            if INT8:
                tl.store(HOLD + lane, coupling, mask=dirty)
                coupling = tl.where(dirty, coupling, resident)
                field = total_field(H, JSCALE, JSCALE, coupling, row, active, True, False, False)
            else:
                fresh = total_field(H, JSCALE, JSCALE, coupling, row, dirty, False, False, False)
                tl.store(HOLD + lane, fresh, mask=dirty)
                field = tl.where(dirty, fresh, resident)

        x = tl.load(X + lane, mask=active, other=0)
        y = tl.load(Y + lane, mask=active, other=0)
        pump = tl.load(SCHEDULE + 3 * step + 1) * x.to(tl.float32)
        x_next, y_next, same_wall = wall_update(x, y, field, pump, PARAMS, BAD, active, False, True)
        # At the moment of freezing, the input already was exactly the same
        # wall value written to the output. Both halves can retain that value.
        tl.store(X_NEXT + lane, x_next, mask=active)
        tl.store(Y + lane, y_next, mask=active)
        if FREEZE:
            tl.store(SKIP + lane, same_wall, mask=active)

        flipped = active & ((x >= 0) != (x_next >= 0))
        begin = tl.load(ROWS + row, mask=flipped, other=0)
        length = tl.load(ROWS + row + 1, mask=flipped, other=0) - begin
        longest = tl.max(length, 0)
        edge_lane = tl.arange(0, EDGES)
        for pos in range(0, longest, EDGES):
            offsets = pos + edge_lane
            present = offsets[:, None] < length[None, :]
            edge_idx = begin[None, :] + offsets[:, None]
            target = tl.load(COLS + edge_idx, mask=present, other=0) * B + trajectory[None, :]
            weight = tl.load(WEIGHTS + edge_idx, mask=present, other=0)
            incident = present & (weight != 0)
            if INCREMENTAL:
                if INT8:
                    change = weight.to(tl.int32)
                else:
                    change = (2.0 * weight.to(tl.float32)).to(tl.int32)
                change = tl.where(x_next[None, :] >= 0, change, -change)
                if FREEZE:
                    # Retain an independent count so cancellation still wakes
                    # neighbors. The host bounds both halves of the mailbox.
                    change = (change << 16) + 1
                tl.atomic_add(OUTBOX + target, change, mask=incident, sem="relaxed")
            else:
                tl.atomic_or(OUTBOX + target, 1, mask=incident, sem="relaxed")

    return (
        pack_activation, full_step, asb_substeps, initial_hold, option_advance,
        emit_events, settle_events, fused_events,
    )
