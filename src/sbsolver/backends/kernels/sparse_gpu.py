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
    """Build and return the single-trajectory Triton CSR step kernel lazily."""
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    import torch
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def csr_step(
        IND_PTR, INDICES, DATA, H, X_A, X_B, Y, P, Y_PREV, BAD, STEP, TAU,
        N, N_STEPS, ACT: tl.constexpr, THRESHOLD: tl.constexpr,
        BLOCK: tl.constexpr, DT, C0, DELTA, A, GAMMA,
        PER_SPIN: tl.constexpr, HEATED: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = rows < N
        start = tl.load(IND_PTR + rows, mask=valid, other=0)
        end = tl.load(IND_PTR + rows + 1, mask=valid, other=0)
        lengths = end - start
        max_len = tl.max(lengths, axis=0)
        field = tl.load(H + rows, mask=valid, other=0.0) * 0.0
        step = tl.load(STEP)
        tau = tl.load(TAU + step)
        pos = 0
        while pos < max_len:
            active = valid & (pos < lengths)
            entry = start + pos
            col = tl.load(INDICES + entry, mask=active, other=0)
            coeff = tl.load(DATA + entry, mask=active, other=0.0)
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
        xa_row = tl.load(X_A + rows, mask=valid, other=0.0)
        xb_row = tl.load(X_B + rows, mask=valid, other=0.0)
        xi = tl.where((step & 1) == 0, xa_row, xb_row)
        yi0 = tl.load(Y + rows, mask=valid, other=0.0)
        if HEATED:
            tl.store(Y_PREV + rows, yi0, mask=valid)
        k = step + 1
        if PER_SPIN:
            pi0 = tl.load(P + rows, mask=valid, other=0.0)
            denom = (N_STEPS - k + 1).to(xi.dtype)
            pi = pi0 - (1.0 - A * xi * xi) * pi0 / denom
            tl.store(P + rows, pi, mask=valid)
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
        if tl.sum(bad & valid, axis=0) > 0:
            tl.atomic_or(BAD, 1)
        outside = (x_new > 1.0) | (x_new < -1.0)
        wall_value = tl.where(x_new >= 0.0, 1.0, -1.0).to(x_new.dtype)
        x_new = tl.where(outside, wall_value, x_new)
        yi = tl.where(outside, yi0 * 0.0, yi)
        tl.store(X_B + rows, x_new, mask=valid & ((step & 1) == 0))
        tl.store(X_A + rows, x_new, mask=valid & ((step & 1) != 0))
        tl.store(Y + rows, yi, mask=valid)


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
