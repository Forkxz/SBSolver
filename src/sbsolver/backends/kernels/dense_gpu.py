"""Triton epilogue for the dense INT8 Tensor Core field."""

from functools import lru_cache


@lru_cache(maxsize=1)
def int8_step_kernel():
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def step(
        X, Y, FIELD_I32, BIAS, DEQUANT, U_NEXT, P, BAD, TAU, STEP,
        N: tl.constexpr, BATCH: tl.constexpr, N_PAD: tl.constexpr,
        B_PAD: tl.constexpr, N_STEPS: tl.constexpr,
        ACT: tl.constexpr, THRESHOLD: tl.constexpr,
        DT: tl.constexpr, C0: tl.constexpr, DELTA: tl.constexpr,
        A: tl.constexpr, GAMMA: tl.constexpr,
        PER_SPIN: tl.constexpr, HEATED: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_B: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        cols = tl.program_id(1) * BLOCK_B + tl.arange(0, BLOCK_B)
        cells = rows[:, None] * B_PAD + cols[None, :]
        valid = (rows[:, None] < N) & (cols[None, :] < BATCH)

        k = tl.load(STEP)
        field_f32 = tl.load(FIELD_I32 + cells, mask=valid, other=0).to(tl.float32)
        if k == 1:
            initial_scale = tl.load(DEQUANT + 1 + cols, mask=cols < B_PAD, other=0.0)
            field_f32 *= initial_scale[None, :]
        else:
            field_f32 *= tl.load(DEQUANT)
        bias = tl.load(BIAS + rows, mask=rows < N, other=0.0)
        field = (field_f32 + bias[:, None]).to(tl.float16)

        xi = tl.load(X + cells, mask=valid, other=0.0)
        yi_prev = tl.load(Y + cells, mask=valid, other=0.0)
        if PER_SPIN:
            pi_prev = tl.load(P + cells, mask=valid, other=0.0)
            remaining = (N_STEPS - k + 1).to(tl.float32)
            pi = (pi_prev - (1.0 - A * xi * xi) * pi_prev / remaining).to(tl.float16)
            tl.store(P + cells, pi, mask=valid)
            pump = -pi * xi
        else:
            pump = -(DELTA - k / N_STEPS) * xi
        yi = (yi_prev + (pump + C0 * field) * DT).to(tl.float16)
        x_next = (xi + DELTA * yi * DT).to(tl.float16)
        if HEATED:
            yi = (yi + GAMMA * DT * yi_prev).to(tl.float16)
        finite = (
            (tl.abs(field) < float("inf"))
            & (tl.abs(yi) < float("inf"))
            & (tl.abs(x_next) < float("inf"))
        )
        if tl.sum(tl.sum((~finite) & valid, axis=1), axis=0) > 0:
            tl.atomic_or(BAD, 1)

        outside = tl.abs(x_next) > 1.0
        sign = tl.where(x_next >= 0.0, 1.0, -1.0)
        x_next = tl.where(outside, sign, x_next)
        yi = tl.where(outside, 0.0, yi)
        tl.store(X + cells, x_next, mask=valid)
        tl.store(Y + cells, yi, mask=valid)

        if ACT == 0:
            activation = x_next
        elif ACT == 1:
            activation = sign
        elif ACT >= 2 and ACT <= 4:
            tau = tl.load(TAU + k)
            activation = tl.where(tl.abs(x_next) > tau, sign, 0.0)
        elif ACT == 5:
            ax = tl.abs(x_next).to(tl.float32)
            level = libdevice.rint((2.0 * THRESHOLD + 1.0) * ax * 0.5)
            quantized = sign * (2.0 * level) / (2.0 * THRESHOLD + 1.0)
            activation = tl.where(level <= THRESHOLD - 1.0, quantized, sign)
        else:
            ax = tl.abs(x_next).to(tl.float32)
            level = tl.ceil(tl.log2(tl.where(ax > 0.0, ax, 1.0)))
            active = (ax > 0.0) & (level > -THRESHOLD)
            activation = tl.where(active, sign * tl.exp2(level), 0.0)

        # The cuBLASLt Tensor Core path needs a column-major right operand.
        # A two-dimensional tile lets Triton coalesce both layouts.
        padded = (rows[:, None] < N_PAD) & (cols[None, :] < B_PAD)
        u_cells = cols[None, :] * N_PAD + rows[:, None]
        bounded = activation.to(tl.float16).to(tl.float32)
        encoded = libdevice.rint(tl.clamp(bounded * 127.0, -127.0, 127.0))
        tl.store(U_NEXT + u_cells, tl.where(valid, encoded, 0).to(tl.int8), mask=padded)

    return step
