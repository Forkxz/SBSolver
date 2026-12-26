"""Dense GPU backend built on PyTorch.

Float32 uses ``torch.mm`` into preallocated ``(N, B)`` device buffers and
adds the bias in the fused Triton epilogue. TF32 is allowed when
``ctx.tf32``. Other floating-point paths and the non-fused fallback use
``torch.addmm``. The M3 low-precision paths
(``float16`` and ``int8``) zero-pad ``N`` to the hardware vector width and slice
the result back to the original order:

* float16: state and couplings live in float16; cuBLAS accumulates the dot
  product in float32 internally (``CUBLAS_COMPUTE_32F`` default).
* int8: packed couplings and column-major activations feed ``torch._int_mm``.
  The int32 product is rescaled into a float16 field. After an inelastic wall,
  activations use a fixed scale; initial activations and wall-free ASB retain
  dynamic scaling. Positions and momenta are float16.

``torch`` is imported lazily; a CPU-only installation never loads it.  The
backend never falls back to CPU. Fixed-step blocks use cached CUDA graphs and
Triton-fused elementwise updates when Triton is available, with a PyTorch
fallback for CPU-only or non-Triton installations.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
import time
import weakref

import numpy as np

from .protocol import (
    ACT_IDENTITY,
    ACT_LOG,
    ACT_SIGN,
    ACT_TERNARY_EXP,
    ACT_TERNARY_LIN,
    ACT_TERNARY_LOG,
    ACT_UNIFORM,
    TF32_LOCK,
    BackendOutcome,
    activation_code,
    check_period,
    early_stop_due,
    early_stop_update,
    finalize_spins,
    gpu_availability,
    guard_update_scalars,
    int8_batch_size,
    padded_size,
    pump_code,
    raise_backend_unavailable,
    raise_configuration,
    raise_nonfinite,
    require_operator,
    select_operator_name,
    validate_context,
)


# ---------------------------------------------------------------------------
# Lazy torch helpers
# ---------------------------------------------------------------------------


def _import_torch():
    try:
        import torch

        return torch
    except Exception as exc:  # pragma: no cover - depends on the install
        _, remedy = gpu_availability()
        raise_backend_unavailable(
            remedy or f"PyTorch could not be imported ({exc})"
        )


@contextmanager
def _cuda_matmul_precision(torch, tf32):
    """Serialize CUDA math policy changes and restore the caller's modes."""

    with TF32_LOCK:
        matmul = torch.backends.cuda.matmul
        modern = getattr(matmul, "fp32_precision", None)
        if modern is not None:
            # The modern getter can return an inherited global setting.
            # Snapshot the CUDA override, not its inherited effective value.
            global_precision = torch.backends.fp32_precision
            if global_precision != "none":
                torch.backends.fp32_precision = "none"
                try:
                    modern = matmul.fp32_precision
                finally:
                    torch.backends.fp32_precision = global_precision
        try:
            legacy = torch.get_float32_matmul_precision()
        except RuntimeError:
            if modern is None:
                raise
            # A caller using a modern policy can make the legacy getter
            # reject access; do not overwrite that caller's legacy state.
            legacy = None
        try:
            if legacy is None:
                matmul.fp32_precision = "tf32" if tf32 else "ieee"
            else:
                torch.set_float32_matmul_precision("high" if tf32 else "highest")
            yield
        finally:
            if legacy is not None:
                torch.set_float32_matmul_precision(legacy)
            if modern is not None:
                matmul.fp32_precision = modern


def _numpy_dtype(name: str):
    return {
        "float32": np.float32,
        "float64": np.float64,
        "float16": np.float16,
        "int8": np.int8,
    }[name]


def _torch_dtype(torch, name: str):
    return {
        "float32": torch.float32,
        "float64": torch.float64,
        "float16": torch.float16,
        "int8": torch.int8,
    }[name]


def _as_device_tensor(torch, array: np.ndarray, np_dtype, torch_dtype, device):
    """Explicit cast + host-to-device copy of a caller-owned array."""

    with np.errstate(over="ignore", invalid="ignore"):
        host = array.astype(np_dtype, copy=False)
    if not host.flags.writeable:
        host = host.copy()
    if np_dtype == np.float16:
        if not np.isfinite(host).all():
            raise_nonfinite(
                "float16 cast overflowed; the problem is outside float16 range"
            )
    return torch.as_tensor(host, dtype=torch_dtype, device=device)


def _padded_matrix(torch, J_np, n, n_pad, np_dtype, torch_dtype, device):
    block = _as_device_tensor(torch, J_np, np_dtype, torch_dtype, device)
    if n_pad == n:
        return block.contiguous()
    out = torch.zeros((n_pad, n_pad), dtype=torch_dtype, device=device)
    out[:n, :n].copy_(block)
    return out


def _padded_vector(torch, vec, n, n_pad, np_dtype, torch_dtype, device):
    block = _as_device_tensor(torch, vec, np_dtype, torch_dtype, device)
    if n_pad == n:
        return block.contiguous()
    out = torch.zeros(n_pad, dtype=torch_dtype, device=device)
    out[:n].copy_(block)
    return out


def _padded_state(torch, state, n, n_pad, batch, b_pad, np_dtype, torch_dtype, device):
    block = _as_device_tensor(torch, state, np_dtype, torch_dtype, device)
    if n_pad == n and b_pad == batch:
        return block.contiguous()
    out = torch.zeros((n_pad, b_pad), dtype=torch_dtype, device=device)
    out[:n, :batch].copy_(block)
    return out


# ---------------------------------------------------------------------------
# Activation / epilogue (all in-place, out= buffers, no per-step allocation)
# ---------------------------------------------------------------------------


_DENSE_TRITON_KERNEL = None
_DSB_OPTION_TRITON_KERNEL = None
_DENSE_GRAPH_CACHE = {}


def _cached_graph(key, inputs):
    cached = _DENSE_GRAPH_CACHE.get(key)
    if cached is not None and all(
        ref() is array and not array.flags.writeable
        for ref, array in zip(cached["inputs"], inputs)
    ):
        return cached
    return None


def _store_graph(key, inputs, cached):
    # Only the immutable API buffers can safely be reused without copying
    # the operands again. Weak refs prevent both stale identity hits and
    # retention of the wider host staging arrays.
    if any(array.flags.writeable for array in inputs):
        return
    if len(_DENSE_GRAPH_CACHE) >= 4:
        _DENSE_GRAPH_CACHE.clear()
    cached["inputs"] = tuple(weakref.ref(array) for array in inputs)
    _DENSE_GRAPH_CACHE[key] = cached


def _dense_triton_available():
    try:
        from importlib.util import find_spec
        import torch

        return find_spec("triton") is not None and torch.cuda.is_available()
    except Exception:
        return False


def _build_dense_fused_kernel():
    global _DENSE_TRITON_KERNEL
    if _DENSE_TRITON_KERNEL is not None:
        return _DENSE_TRITON_KERNEL
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def dense_step(
        X, Y, FIELD, BIAS, U_NEXT, P, BAD, TAU, STEP,
        TOTAL, N_STEPS, BATCH: tl.constexpr, ACT: tl.constexpr,
        THRESHOLD: tl.constexpr, BLOCK: tl.constexpr,
        DT, C0, DELTA, A, GAMMA,
        PER_SPIN: tl.constexpr, HEATED: tl.constexpr, FP32_MM: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = idx < TOTAL
        k = tl.load(STEP)
        xi = tl.load(X + idx, mask=valid, other=0.0)
        yi0 = tl.load(Y + idx, mask=valid, other=0.0)
        field = tl.load(FIELD + idx, mask=valid, other=0.0)
        if FP32_MM:
            field += tl.load(BIAS + idx // BATCH, mask=valid, other=0.0)
        if PER_SPIN:
            pi0 = tl.load(P + idx, mask=valid, other=0.0)
            pi = (pi0 - (1.0 - A * xi * xi) * pi0 / (N_STEPS - k + 1)).to(pi0.dtype)
            tl.store(P + idx, pi, mask=valid)
            pump = -pi * xi
        else:
            pump = -(DELTA - k / N_STEPS) * xi
        finite = (
            (field == field) & ((field * 0.0) == 0.0)
            & (xi == xi) & ((xi * 0.0) == 0.0)
            & (yi0 == yi0) & ((yi0 * 0.0) == 0.0)
        )
        yi = (yi0 + (pump + C0 * field) * DT).to(yi0.dtype)
        x_new = (xi + DELTA * yi * DT).to(xi.dtype)
        if HEATED:
            yi = (yi + GAMMA * DT * yi0).to(yi0.dtype)
        finite &= (
            (yi == yi) & ((yi * 0.0) == 0.0)
            & (x_new == x_new) & ((x_new * 0.0) == 0.0)
        )
        if tl.sum((~finite) & valid, axis=0) > 0:
            tl.atomic_or(BAD, 1)
        outside = (x_new > 1.0) | (x_new < -1.0)
        wall = tl.where(x_new >= 0.0, 1.0, -1.0).to(x_new.dtype)
        x_new = tl.where(outside, wall, x_new)
        yi = tl.where(outside, yi0 * 0.0, yi)
        tl.store(X + idx, x_new, mask=valid)
        tl.store(Y + idx, yi, mask=valid)

        if ACT == 0:
            activation = x_new
        elif ACT == 1:
            activation = tl.where(x_new >= 0.0, 1.0, -1.0).to(x_new.dtype)
        elif ACT >= 2 and ACT <= 4:
            sign = tl.where(x_new >= 0.0, 1.0, -1.0).to(x_new.dtype)
            tau = tl.load(TAU + k)
            activation = tl.where(tl.abs(x_new) > tau, sign, sign * 0.0)
        elif ACT == 5:
            # USB uniform quantization:
            #   p = rint((2*tau+1) * |x| / 2)
            #   u = sign * 2p/(2*tau+1) if p <= tau-1 else sign
            sign = tl.where(x_new >= 0.0, 1.0, -1.0).to(x_new.dtype)
            ax = tl.abs(x_new)
            if ax.dtype == tl.float16:
                ax = ax.to(tl.float32)
            p = libdevice.rint((2.0 * THRESHOLD + 1.0) * ax * 0.5)
            quantized = sign * (2.0 * p) / (2.0 * THRESHOLD + 1.0)
            activation = tl.where(p <= THRESHOLD - 1.0, quantized, sign)
        else:
            sign = tl.where(x_new >= 0.0, 1.0, -1.0).to(x_new.dtype)
            ax = tl.abs(x_new)
            if ax.dtype == tl.float16:
                ax = ax.to(tl.float32)
            level = tl.ceil(tl.log2(tl.where(ax > 0.0, ax, ax + 1.0)))
            active = (ax > 0.0) & (level > -THRESHOLD)
            activation = tl.where(active, sign * tl.exp2(level), sign * 0.0)
        if ACT != 0 or not FP32_MM:
            tl.store(U_NEXT + idx, activation, mask=valid)

    _DENSE_TRITON_KERNEL = dense_step
    return dense_step


def _prepare_dense_fused_step(torch, kernel, x, y, field, h, u, p, bad, tau,
                              k, n_steps, batch, dt, c0, delta, A, gamma,
                              act, threshold, per_spin, heated, fp32_mm):
    from triton import knobs
    from triton.runtime import driver

    total = x.numel()
    args = (x, y, field, h, u, p, bad, tau, k)
    kwargs = dict(
        TOTAL=int(total), N_STEPS=int(n_steps), BATCH=int(batch),
        ACT=int(act), THRESHOLD=int(threshold), BLOCK=1024,
        DT=float(dt), C0=float(c0), DELTA=float(delta), A=float(A),
        GAMMA=float(gamma), PER_SPIN=bool(per_spin), HEATED=bool(heated),
        FP32_MM=fp32_mm,
    )
    compiled = kernel.warmup(*args, grid=((total + 1023) // 1024,), **kwargs)
    compiled._init_handles()
    bind_kwargs = dict(kwargs)
    bind_kwargs["debug"] = kernel.debug or knobs.runtime.debug
    bind_kwargs["instrumentation_mode"] = knobs.compilation.instrumentation_mode
    device = driver.active.get_current_device()
    stream = driver.active.get_current_stream(device)
    binder = kernel.device_caches[device][4]
    bound, _specialization, _options = binder(*args, **bind_kwargs)
    values = tuple(bound.values())
    metadata = compiled.launch_metadata(((total + 1023) // 1024,), stream, *values)
    step_position = tuple(bound).index("STEP")

    def launch(step_override):
        mutable = list(values)
        mutable[step_position] = step_override
        compiled.run(
            (total + 1023) // 1024, 1, 1,
            torch.cuda.current_stream().cuda_stream,
            compiled.function, compiled.packed_metadata, metadata,
            None, None, *mutable,
        )

    return launch


def _dense_fused_step(torch, kernel, x, y, field, h, u, p, bad, tau, k, n_steps,
                      batch, dt, c0, delta, A, gamma, act, threshold,
                      per_spin, heated, fp32_mm):
    import triton

    total = x.numel()
    step = torch.tensor(int(k), dtype=torch.int64, device=x.device)
    kernel[(triton.cdiv(total, 1024),)](
        x, y, field, h, u, p, bad, tau, step,
        TOTAL=int(total), N_STEPS=int(n_steps), BATCH=int(batch),
        ACT=int(act), THRESHOLD=int(threshold), BLOCK=1024,
        DT=float(dt), C0=float(c0), DELTA=float(delta), A=float(A),
        GAMMA=float(gamma), PER_SPIN=bool(per_spin), HEATED=bool(heated),
        FP32_MM=fp32_mm,
    )


def _sign_into(torch, x, u, mask):
    torch.ge(x, 0.0, out=mask)
    u.copy_(mask)
    u.mul_(2.0)
    u.sub_(1.0)


def _gpu_activation(torch, x, u, k, n_steps, act_code, threshold, bufs):
    if act_code == ACT_IDENTITY:
        u.copy_(x)
        return
    mask_a = bufs["mask_a"]
    mask_b = bufs["mask_b"]
    if act_code == ACT_SIGN:
        _sign_into(torch, x, u, mask_a)
        return
    if act_code in (ACT_TERNARY_LIN, ACT_TERNARY_EXP, ACT_TERNARY_LOG):
        frac = (k - 1) / n_steps
        if act_code == ACT_TERNARY_LIN:
            tau = 0.7 * frac
        elif act_code == ACT_TERNARY_EXP:
            tau = 0.7 * math.pow(2.0, frac - 1.0)
        else:
            tau = 0.7 * math.log2(frac + 1.0)
        tau_buf = bufs["tau"]
        tau_buf.fill_(tau)
        abs_buf = bufs["abs"]
        torch.abs(x, out=abs_buf)
        torch.le(abs_buf, tau_buf, out=mask_a)
        _sign_into(torch, x, u, mask_b)
        u.masked_fill_(mask_a, 0.0)
        return
    if act_code == ACT_LOG:
        abs_buf = bufs["abs"]
        log_buf = bufs["log"]
        scale_buf = bufs["scale"]
        torch.abs(x, out=abs_buf)
        torch.log2(abs_buf, out=log_buf)
        torch.ceil(log_buf, out=log_buf)
        torch.gt(abs_buf, 0.0, out=mask_a)
        torch.gt(log_buf, -float(threshold), out=mask_b)
        torch.logical_and(mask_a, mask_b, out=mask_a)
        torch.exp2(log_buf, out=scale_buf)
        torch.logical_not(mask_a, out=mask_b)
        scale_buf.masked_fill_(mask_b, 0.0)
        _sign_into(torch, x, u, mask_b)
        torch.mul(u, scale_buf, out=u)
        return
    if act_code == ACT_UNIFORM:
        # USB uniform quantization.  ``torch.round``
        # is the IEEE round-half-to-even used by the frozen NumPy ``rint``.
        abs_buf = bufs["abs"]
        scale_buf = bufs["scale"]
        quant_buf = bufs["quant"]
        torch.abs(x, out=abs_buf)
        abs_buf.mul_(float(2 * int(threshold) + 1) / 2.0)
        torch.round(abs_buf, out=abs_buf)                 # p (half-to-even)
        _sign_into(torch, x, u, mask_a)                   # sign
        torch.mul(abs_buf, 2.0 / float(2 * int(threshold) + 1), out=scale_buf)
        torch.mul(u, scale_buf, out=quant_buf)            # quantized level
        torch.le(abs_buf, float(int(threshold) - 1), out=mask_b)
        torch.where(mask_b, quant_buf, u, out=u)
        return
    raise_configuration(
        f"unsupported activation code {act_code!r} on the GPU backend",
        remedy="use a catalogued variant (see README.md)",
    )



def _gpu_activation_scheduled(torch, x, u, step_index, tau_schedule, act_code, threshold, bufs):
    """Graph-safe activation; the step schedule is entirely device-resident."""
    if act_code == ACT_IDENTITY:
        u.copy_(x)
        return
    mask_a = bufs["mask_a"]
    mask_b = bufs["mask_b"]
    if act_code == ACT_SIGN:
        _sign_into(torch, x, u, mask_a)
        return
    if act_code in (ACT_TERNARY_LIN, ACT_TERNARY_EXP, ACT_TERNARY_LOG):
        abs_buf = bufs["abs"]
        torch.abs(x, out=abs_buf)
        torch.le(abs_buf, tau_schedule[step_index], out=mask_a)
        _sign_into(torch, x, u, mask_b)
        u.masked_fill_(mask_a, 0.0)
        return
    if act_code == ACT_LOG:
        abs_buf = bufs["abs"]
        log_buf = bufs["log"]
        scale_buf = bufs["scale"]
        torch.abs(x, out=abs_buf)
        torch.log2(abs_buf, out=log_buf)
        torch.ceil(log_buf, out=log_buf)
        torch.gt(abs_buf, 0.0, out=mask_a)
        torch.gt(log_buf, -float(threshold), out=mask_b)
        torch.logical_and(mask_a, mask_b, out=mask_a)
        torch.exp2(log_buf, out=scale_buf)
        torch.logical_not(mask_a, out=mask_b)
        scale_buf.masked_fill_(mask_b, 0.0)
        _sign_into(torch, x, u, mask_b)
        torch.mul(u, scale_buf, out=u)
        return
    if act_code == ACT_UNIFORM:
        abs_buf = bufs["abs"]
        scale_buf = bufs["scale"]
        quant_buf = bufs["quant"]
        torch.abs(x, out=abs_buf)
        abs_buf.mul_(float(2 * int(threshold) + 1) / 2.0)
        torch.round(abs_buf, out=abs_buf)                 # p (half-to-even)
        _sign_into(torch, x, u, mask_a)
        torch.mul(abs_buf, 2.0 / float(2 * int(threshold) + 1), out=scale_buf)
        torch.mul(u, scale_buf, out=quant_buf)
        torch.le(abs_buf, float(int(threshold) - 1), out=mask_b)
        torch.where(mask_b, quant_buf, u, out=u)
        return
    raise_configuration(
        "unsupported activation in GPU graph",
        remedy="use a catalogued variant (see README.md)",
    )


def _step_schedules(torch, device, dtype, act_code, n_steps):
    ar = torch.arange(n_steps, dtype=torch.float64, device=device)
    frac = ar / float(n_steps)
    if act_code == ACT_TERNARY_LIN:
        tau = 0.7 * frac
    elif act_code == ACT_TERNARY_EXP:
        tau = 0.7 * torch.pow(2.0, frac - 1.0)
    elif act_code == ACT_TERNARY_LOG:
        tau = 0.7 * torch.log2(frac + 1.0)
    else:
        tau = torch.zeros(n_steps, dtype=torch.float64, device=device)
    pump = (ar + 1.0) / float(n_steps)
    remaining = torch.arange(n_steps, 0, -1, dtype=torch.float64, device=device)
    return tau.to(dtype), pump.to(dtype), remaining.to(dtype)


def _capture_block_graph(torch, block_steps, step_fn):
    # Create cuBLAS handles outside stream capture; the first capture-time
    # handle creation is forbidden by CUDA and invalidates the graph.
    warm_a = torch.empty((1, 1), dtype=torch.float32, device="cuda")
    warm_b = torch.empty((1, 1), dtype=torch.float32, device="cuda")
    torch.mm(warm_a, warm_b)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for offset in range(int(block_steps)):
            step_fn(offset)
    return graph

def _finite_check_into(torch, values, fin_buf, fin_tmp, finite_scalar, bad_flag):
    """OR non-finite flags for ``values`` into ``bad_flag`` without a sync."""

    for value in values:
        torch.eq(value, value, out=fin_buf)
        torch.ne(value, float("inf"), out=fin_tmp)
        torch.logical_and(fin_buf, fin_tmp, out=fin_buf)
        torch.ne(value, float("-inf"), out=fin_tmp)
        torch.logical_and(fin_buf, fin_tmp, out=fin_buf)
        torch.all(fin_buf, out=finite_scalar)
        finite_scalar.logical_not_()
        bad_flag.logical_or_(finite_scalar)


def _asb_substeps(torch, x, y, tmp, tmp2, p_k, K, delta, dm, M):
    """One frozen ASB ``M``-substep adiabatic block (no inelastic wall).

    ``p_k`` is either a Python float (eager path) or a 0-dim device tensor
    (CUDA-graph capture path); both follow the same operation order as the
    reference variants.
    """

    for _ in range(int(M)):
        x.add_(y, alpha=dm * delta)
        torch.mul(x, x, out=tmp)
        torch.mul(tmp, x, out=tmp)          # x^3
        tmp.mul_(K)
        if hasattr(p_k, "shape"):
            torch.mul(x, p_k, out=tmp2)     # p_k * x
            tmp2.add_(x, alpha=-delta)      # (p_k - delta) * x
            tmp2.neg_()                     # (delta - p_k) * x
        else:
            torch.mul(x, float(delta) - float(p_k), out=tmp2)
        tmp.add_(tmp2)                      # K x^3 + (delta - p_k) x
        y.add_(tmp, alpha=-dm)


def _gpu_epilogue(
    torch,
    x,
    y,
    field,
    p,
    k,
    n_steps,
    dt,
    c0,
    delta,
    A,
    gamma,
    per_spin,
    heated,
    y_prev,
    tmp,
    abs_buf,
    mask,
    one_buf,
    fin_buf,
    fin_tmp,
    finite_scalar,
    bad_flag,
    remaining=None,
):
    p_k = k / n_steps if isinstance(k, int) else k
    if per_spin:
        # GBSB per-spin pump update, strictly before the momentum update:
        #   p_i = p_i - (1 - A * x_i^2) * p_i / (n_steps - k + 1)
        torch.mul(x, x, out=tmp)
        torch.mul(tmp, A, out=tmp)
        torch.neg(tmp, out=tmp)
        torch.add(tmp, 1.0, out=tmp)          # 1 - A * x_i^2
        torch.mul(p, tmp, out=tmp)             # (1 - A x^2) * p_i
        denom = float(n_steps - k + 1) if remaining is None else remaining
        torch.div(tmp, denom, out=tmp)
        p.sub_(tmp)
        torch.mul(p, x, out=tmp)
        tmp.neg_()
    else:
        if hasattr(p_k, "shape"):
            torch.mul(x, p_k, out=tmp)
            tmp.add_(x, alpha=-delta)
        else:
            torch.mul(x, -(delta - p_k), out=tmp)
    # y += (pump + c0 * field) * dt, mirroring the reference operation order.
    tmp.add_(field, alpha=c0)
    tmp.mul_(dt)
    y.add_(tmp)
    x.add_(y, alpha=delta * dt)
    if heated:
        # Slot 3: after the position update and before the wall reset.
        y.add_(y_prev, alpha=gamma * dt)

    _finite_check_into(
        torch, (field, y, x), fin_buf, fin_tmp, finite_scalar, bad_flag
    )

    # Inelastic wall: zero momentum where |x| > 1, then clamp x to sgni(x).
    # The clamp is computed from the pre-clamp magnitude, so |x| > 1 becomes
    # exactly +/-1, matching the contract's wall reset.
    torch.abs(x, out=abs_buf)
    torch.gt(abs_buf, one_buf, out=mask)
    y.masked_fill_(mask, 0.0)
    x.clamp_(-1.0, 1.0)


# ---------------------------------------------------------------------------
# Finalisation helpers
# ---------------------------------------------------------------------------


def _gpu_spins_numpy(torch, x, n, batch, bool_buf, spin_i8, bad_flag=None):
    if bad_flag is not None and bool(bad_flag.item()):
        raise_nonfinite("non-finite device state at backend termination")
    if not bool(torch.isfinite(x).all().item()):
        raise_nonfinite("non-finite position at backend termination")
    torch.ge(x, 0.0, out=bool_buf)
    spin_i8.copy_(bool_buf)
    spin_i8.mul_(2)
    spin_i8.sub_(1)
    return spin_i8[:n, :batch].detach().cpu().numpy().copy()


def _gpu_energies_dense(
    torch, Jt, h_t, x, n, batch, spin_f, bool_buf, spin_i8=None, j_i8=None, scale_j=1.0
):
    """Canonical energy proxy through the dense device matvec."""

    if j_i8 is None:
        torch.ge(x, 0.0, out=bool_buf)
        spin_f.copy_(bool_buf)
        spin_f.mul_(2.0)
        spin_f.sub_(1.0)
        Js = torch.mm(Jt, spin_f)
    else:
        torch.ge(x, 0.0, out=bool_buf)
        spin_i8.copy_(bool_buf)
        spin_i8.mul_(2)
        spin_i8.sub_(1)
        spin_i8[n:, :].zero_()
        spin_i8[:, batch:].zero_()
        field_i32 = torch._int_mm(j_i8, spin_i8)
        spin_f.copy_(spin_i8)
        Js = field_i32.to(torch.float32) * float(scale_j)
    s = spin_f[:n, :batch]
    js = Js[:n, :batch]
    if s.dtype == torch.float16:
        s = s.float()
        js = js.float()
    energies = -0.5 * torch.sum(s * js, dim=0) - torch.matmul(
        h_t[:n].to(s.dtype), s
    )
    return energies.detach().to(torch.float64).cpu().numpy()


def _finish(
    ctx, torch, x, n, batch, bool_buf, spin_i8, steps_run, status,
    bad_flag=None, energies=None, diagnostics=None,
):
    spins = _gpu_spins_numpy(
        torch, x, n, batch, bool_buf, spin_i8, bad_flag=bad_flag
    )
    if energies is None:
        return finalize_spins(
            ctx, spins, steps_run, status, (), diagnostics=diagnostics
        )
    return BackendOutcome(
        spins=spins,
        energies=np.asarray(energies, dtype=np.float64, order="C"),
        steps_run=int(steps_run),
        status=str(status),
        warnings=(),
        diagnostics=dict(diagnostics) if diagnostics is not None else None,
    )


def _common_loop_state(ctx):
    early = ctx.early_stop
    timeout_s = None if ctx.timeout_s is None else float(ctx.timeout_s)
    period = (
        min(int(ctx.n_steps), 25 if ctx.storage == "sparse" else 1000)
        if early is None and timeout_s is None
        else check_period(early)
    )
    e_prev = None
    streak = np.zeros(int(ctx.batch_size), dtype=np.int64)
    return early, period, timeout_s, e_prev, streak


def _timed_out(ctx, k_end, n_steps):
    return (
        ctx.timeout_s is not None
        and k_end < n_steps
        and (time.monotonic() - float(ctx.start_time)) >= float(ctx.timeout_s)
    )


def _nonfinite_gpu(torch, x, y, field, step, bad_flag=None):
    if bad_flag is not None and bool(bad_flag.item()):
        raise_nonfinite(f"non-finite state or coupling field at step {step}")
    if not bool(torch.isfinite(x).all().item()):
        raise_nonfinite(f"non-finite position at step {step}")
    if not bool(torch.isfinite(y).all().item()):
        raise_nonfinite(f"non-finite momentum at step {step}")
    if field is not None and not bool(torch.isfinite(field).all().item()):
        raise_nonfinite(f"non-finite coupling field at step {step}")


# ---------------------------------------------------------------------------
# Float32 / float64 / float16 dense path
# ---------------------------------------------------------------------------


def _full_diag_payload(ctx, flip_counts, steps_run, n):
    if not bool(getattr(ctx, "diagnostics", False)):
        return None
    return {
        "per_step_flips": tuple(int(v) for v in flip_counts[: int(steps_run)]),
        "touched_nnz": 0,
        "computed_field_rows": int(n * int(steps_run)),
        "skipped_spins": 0,
        "initial_full_field_computed": False,
        "elapsed_s": float(time.monotonic() - float(ctx.start_time)),
    }


def _run_dense_float(ctx, torch, dtype_name, n, batch):
    np_dtype = _numpy_dtype(dtype_name)
    torch_dtype = _torch_dtype(torch, dtype_name)
    device = torch.device("cuda", torch.cuda.current_device())
    n_pad = padded_size(n, dtype_name) if dtype_name == "float16" else n
    b_pad = batch

    variant = ctx.variant
    act = activation_code(variant.activation)
    pump = pump_code(variant.pump)
    per_spin = pump > 0
    heated = bool(variant.heating)
    delta = float(variant.delta)
    A = float(variant.A)
    gamma = float(variant.gamma)
    threshold = int(variant.threshold)
    dt = float(ctx.dt)
    c0 = float(ctx.c0)
    n_steps = int(ctx.n_steps)
    # Tier-C ASB: dedicated M-substep adiabatic loop, no wall, no fused kernel.
    asb = variant.name == "asb"
    asb_K = float(variant.K)
    asb_M = int(variant.M)
    asb_dm = dt / float(asb_M)
    guard_update_scalars(dtype_name, dt, c0, delta, gamma)
    early, period, _timeout_s, e_prev, streak = _common_loop_state(ctx)
    trace = getattr(ctx, "trace_capture", None)
    diag_enabled = bool(getattr(ctx, "diagnostics", False))
    stepwise = trace is not None or diag_enabled
    flip_counts = np.zeros(
        n_steps if diag_enabled else 1, dtype=np.int64
    )
    dense_fused = (not asb) and _dense_triton_available()
    fp32_mm = dense_fused and dtype_name == "float32"
    identity_alias = fp32_mm and act == ACT_IDENTITY
    stream = torch.cuda.current_stream(device) if fp32_mm else None
    inputs = (ctx.J, ctx.h, ctx.x0, ctx.y0)
    graph_key = (
        "float", device.index, dtype_name, n, batch, n_steps, period, act, threshold,
        per_spin, heated, dt, c0, delta, A, gamma, bool(ctx.tf32),
        stream.cuda_stream if stream is not None else None,
        *(id(array) for array in inputs),
    )
    cacheable = early is None and ctx.timeout_s is None and dense_fused and not stepwise
    cached = (
        _cached_graph(graph_key, inputs) if cacheable else None
    )
    if cached is not None:
        cached["x"].copy_(cached["x_init"])
        cached["y"].copy_(cached["y_init"])
        if per_spin:
            cached["p"].fill_(1.0)
        cached["bad"].zero_()
        if not identity_alias:
            _gpu_activation(
                torch, cached["x"], cached["u"], 1, n_steps, act, threshold,
                cached["act"],
            )
        steps_run = 0
        status = "max_steps"
        try:
            for start in range(0, n_steps, period):
                stop = min(start + period, n_steps)
                count = stop - start
                cached["step"][:count].copy_(cached["steps"][start:stop])
                if count == period:
                    cached["graph"].replay()
                    steps_run = stop
                else:
                    for offset in range(count):
                        cached["advance"](offset)
                        steps_run += 1
        except KeyboardInterrupt:
            torch.cuda.synchronize()
            if steps_run < 1:
                raise
            status = "interrupted"
        energies = _gpu_energies_dense(
            torch, cached["J"], cached["h"], cached["x"], n, batch,
            cached["spin_f"], cached["bool"],
        )
        return _finish(
            ctx, torch, cached["x"], n, batch, cached["bool"], cached["spin"],
            steps_run, status, cached["bad"], energies=energies,
        )

    Jt = _padded_matrix(torch, ctx.J, n, n_pad, np_dtype, torch_dtype, device)
    h_t = _padded_vector(torch, ctx.h, n, n_pad, np_dtype, torch_dtype, device)
    h_col = h_t.view(n_pad, 1)
    x = _padded_state(
        torch, ctx.x0, n, n_pad, batch, b_pad, np_dtype, torch_dtype, device
    )
    y = _padded_state(
        torch, ctx.y0, n, n_pad, batch, b_pad, np_dtype, torch_dtype, device
    )
    if not bool(torch.isfinite(x).all().item()) or not bool(
        torch.isfinite(y).all().item()
    ):
        raise_nonfinite("initial state contains NaN or Inf")
    s_prev_diag = torch.ge(x, 0.0) if diag_enabled else None

    def _step_hook(kk):
        if diag_enabled:
            now = torch.ge(x, 0.0)
            flip_counts[kk - 1] = int(
                (now[:n, :batch] != s_prev_diag[:n, :batch]).sum().item()
            )
            s_prev_diag.copy_(now)
        if trace is not None:
            h_snap = None
            if dtype_name == "float16" and act == ACT_SIGN and trace.wants(kk - 1):
                _sign_into(torch, x, spin_f, bool_buf)
                h_snap = torch.addmm(h_col, Jt, spin_f)
            _opt_trace_record(ctx, torch, kk - 1, x, y, h_snap, None, n, batch)

    u = x if identity_alias else torch.empty_like(x)
    field = torch.empty_like(u)
    p = (
        torch.ones((n_pad, b_pad), dtype=torch_dtype, device=device)
        if per_spin
        else torch.zeros((1, 1), dtype=torch_dtype, device=device)
    )
    y_prev = torch.empty_like(u) if heated else None
    tmp = torch.empty_like(u)
    abs_buf = torch.empty_like(u)
    mask_a = torch.empty((n_pad, b_pad), dtype=torch.bool, device=device)
    mask_b = torch.empty_like(mask_a)
    one_buf = torch.ones((), dtype=torch_dtype, device=device)
    tau_buf = torch.zeros((), dtype=torch_dtype, device=device)
    act_bufs = {
        "abs": abs_buf,
        "mask_a": mask_a,
        "mask_b": mask_b,
        "tau": tau_buf,
    }
    if act == ACT_LOG:
        act_bufs["log"] = torch.empty_like(u)
        act_bufs["scale"] = torch.empty_like(u)
    if act == ACT_UNIFORM:
        act_bufs["scale"] = torch.empty_like(u)
        act_bufs["quant"] = torch.empty_like(u)
    asb_tmp2 = torch.empty_like(u) if asb else None
    spin_f = torch.empty_like(u)
    bool_buf = torch.empty((n_pad, b_pad), dtype=torch.bool, device=device)
    fin_buf = torch.empty_like(bool_buf)
    fin_tmp = torch.empty_like(bool_buf)
    finite_scalar = torch.empty((), dtype=torch.bool, device=device)
    dense_kernel = _build_dense_fused_kernel() if dense_fused else None
    bad_flag = torch.zeros(
        (), dtype=torch.int32 if dense_fused else torch.bool, device=device
    )
    spin_i8_buf = torch.empty((n_pad, b_pad), dtype=torch.int8, device=device)

    tau_sched, pump_sched, remaining_sched = _step_schedules(
        torch, device, torch_dtype, act, n_steps
    )
    block_tau = torch.empty(period, dtype=torch_dtype, device=device)
    block_pump = torch.empty(period, dtype=torch_dtype, device=device)
    block_remaining = torch.empty(period, dtype=torch_dtype, device=device)
    tau_next = torch.cat((tau_sched, tau_sched[-1:]))
    block_step = torch.empty(period, dtype=torch.int64, device=device)
    step_schedule = torch.arange(1, n_steps + 1, dtype=torch.int64, device=device)
    dense_launch = None
    if dense_fused:
        dense_launch = _prepare_dense_fused_step(
            torch, dense_kernel, x, y, field, h_t, u, p, bad_flag, tau_next,
            block_step[0], n_steps, batch, dt, c0, delta, A, gamma,
            act, threshold, per_spin, heated, fp32_mm,
        )

    def fused_field():
        if fp32_mm:
            torch.mm(Jt, u, out=field)
        else:
            torch.addmm(h_col, Jt, u, beta=1, alpha=1, out=field)

    def graph_step(offset):
        if asb:
            _asb_substeps(
                torch, x, y, tmp, asb_tmp2, block_pump[offset],
                asb_K, delta, asb_dm, asb_M,
            )
            torch.addmm(h_col, Jt, x, beta=1, alpha=1, out=field)
            y.add_(field, alpha=c0 * dt)
            _finite_check_into(
                torch, (field, y, x), fin_buf, fin_tmp, finite_scalar, bad_flag
            )
        elif dense_fused:
            fused_field()
            dense_launch(block_step[offset])
        else:
            if heated:
                y_prev.copy_(y)
            _gpu_activation_scheduled(
                torch, x, u, offset, block_tau, act, threshold, act_bufs
            )
            torch.addmm(h_col, Jt, u, beta=1, alpha=1, out=field)
            _gpu_epilogue(
                torch, x, y, field, p, block_pump[offset], n_steps,
                dt, c0, delta, A, gamma, per_spin, heated, y_prev, tmp,
                abs_buf, mask_a, one_buf, fin_buf, fin_tmp, finite_scalar,
                bad_flag, remaining=block_remaining[offset],
            )

    block_step.copy_(step_schedule[:period])
    block_tau.copy_(tau_sched[:period])
    block_pump.copy_(pump_sched[:period])
    block_remaining.copy_(remaining_sched[:period])
    if dense_fused and not identity_alias:
        _gpu_activation(torch, x, u, 1, n_steps, act, threshold, act_bufs)
    graph = None
    if n_steps >= period and not stepwise:
        graph = _capture_block_graph(torch, period, graph_step)
        if cacheable:
            _store_graph(graph_key, inputs, {
                "graph": graph, "J": Jt, "h": h_t, "x": x, "y": y,
                "u": u, "field": field, "p": p, "bad": bad_flag,
                "step": block_step, "steps": step_schedule,
                "x_init": x.clone(), "y_init": y.clone(),
                "advance": graph_step, "spin_f": spin_f, "act": act_bufs,
                "bool": bool_buf, "spin": spin_i8_buf,
                "keepalive": (
                    Jt, h_t, h_col, x, y, u, field, p, y_prev, tmp,
                    abs_buf, mask_a, mask_b, one_buf, tau_buf, spin_f,
                    bool_buf, fin_buf, fin_tmp, finite_scalar, bad_flag,
                    spin_i8_buf, tau_sched, pump_sched, remaining_sched,
                    block_tau, block_pump, block_remaining, block_step,
                    step_schedule, tau_next, stream,
                ),
            })

    status = "max_steps"
    steps_run = 0
    try:
        k = 1
        while k <= n_steps:
            k_end = min(k + period - 1, n_steps)
            if graph is not None and k_end - k + 1 == period:
                if not dense_fused:
                    block_pump.copy_(pump_sched[k - 1 : k_end])
                if not dense_fused and not asb:
                    block_tau.copy_(tau_sched[k - 1 : k_end])
                    block_remaining.copy_(remaining_sched[k - 1 : k_end])
                block_step.copy_(step_schedule[k - 1 : k_end])
                graph.replay()
                steps_run = k_end
            elif asb:
                for kk in range(k, k_end + 1):
                    steps_run = kk - 1
                    _asb_substeps(
                        torch, x, y, tmp, asb_tmp2, kk / float(n_steps),
                        asb_K, delta, asb_dm, asb_M,
                    )
                    torch.addmm(h_col, Jt, x, beta=1, alpha=1, out=field)
                    y.add_(field, alpha=c0 * dt)
                    _finite_check_into(
                        torch, (field, y, x), fin_buf, fin_tmp,
                        finite_scalar, bad_flag,
                    )
                    steps_run = kk
                    if stepwise:
                        _step_hook(kk)
            elif dense_fused:
                for kk in range(k, k_end + 1):
                    steps_run = kk - 1
                    fused_field()
                    _dense_fused_step(
                        torch, dense_kernel, x, y, field, h_t, u, p, bad_flag,
                        tau_next, kk, n_steps, batch, dt, c0, delta, A, gamma,
                        act, threshold, per_spin, heated, fp32_mm,
                    )
                    steps_run = kk
                    if stepwise:
                        _step_hook(kk)
            else:
                for kk in range(k, k_end + 1):
                    steps_run = kk - 1
                    if heated:
                        y_prev.copy_(y)
                    _gpu_activation(torch, x, u, kk, n_steps, act, threshold, act_bufs)
                    torch.addmm(h_col, Jt, u, beta=1, alpha=1, out=field)
                    _gpu_epilogue(
                        torch, x, y, field, p, kk, n_steps, dt, c0, delta, A, gamma,
                        per_spin, heated, y_prev, tmp, abs_buf, mask_a, one_buf,
                        fin_buf, fin_tmp, finite_scalar, bad_flag,
                    )
                    steps_run = kk
                    if stepwise:
                        _step_hook(kk)

            if early is not None or ctx.timeout_s is not None:
                _nonfinite_gpu(torch, x, y, field, steps_run, bad_flag)

            if _timed_out(ctx, k_end, n_steps):
                status = "timeout"
                break

            if early_stop_due(early, k_end):
                energies = _gpu_energies_dense(
                    torch, Jt, h_t, x, n, batch, spin_f, bool_buf
                )
                e_prev, streak, stop = early_stop_update(
                    energies, e_prev, streak, early
                )
                if stop and k_end < n_steps:
                    # `converged` means stopped *before* the full budget.
                    status = "converged"
                    break

            k = k_end + 1
    except KeyboardInterrupt:
        torch.cuda.synchronize()
        if steps_run >= 1:
            status = "interrupted"
        else:
            raise

    energies = _gpu_energies_dense(
        torch, Jt, h_t, x, n, batch, spin_f, bool_buf
    )
    diagnostics = _full_diag_payload(ctx, flip_counts, steps_run, n)
    return _finish(
        ctx, torch, x, n, batch, bool_buf, spin_i8_buf, steps_run, status,
        bad_flag, energies=energies, diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# int8 dense path
# ---------------------------------------------------------------------------


def _int8_operand(torch, n_pad, b_pad, device):
    """Allocate the column-major activation layout required by cuBLASLt."""

    return torch.empty((b_pad, n_pad), dtype=torch.int8, device=device).t()


def _check_int8_matmul(torch, n, activation_limit):
    if not hasattr(torch, "_int_mm") or torch.cuda.get_device_capability() < (7, 5):
        raise_configuration(
            "int8 matmul is unavailable on the installed PyTorch/CUDA device",
            remedy='use dtype="float16" or "float32", or a CUDA device and '
                   "PyTorch build with int8 matmul support",
        )
    if n * 127 * activation_limit > np.iinfo(np.int32).max:
        raise_configuration(
            "the dense int8 product may overflow its int32 accumulator",
            remedy='use dtype="float16" or "float32"',
        )


def _quantize_couplings(J_np):
    """Return the symmetric signed-byte matrix and its positive scale."""

    largest = max(abs(float(J_np.max())), abs(float(J_np.min())))
    if not math.isfinite(largest):
        raise_nonfinite("int8 quantisation found non-finite couplings")
    scale = (largest / 127.0) if largest > 0.0 else 1.0
    quant = J_np.astype(np.float64, copy=True)
    quant /= scale
    np.rint(quant, out=quant)
    np.clip(quant, -127.0, 127.0, out=quant)
    return quant.astype(np.int8), scale


def _encode_int8_dynamic(torch, state, wide, u_i8, max_buf, quant_scale):
    # FP32 scratch avoids losing scale precision on unbounded FP16 inputs.
    # Each column is an independent trajectory and has its own scale.
    wide.copy_(state)
    wide.abs_()
    torch.amax(wide, dim=0, out=max_buf)
    max_buf.clamp_(min=1e-12)
    torch.div(127.0, max_buf, out=quant_scale)
    wide.copy_(state)
    wide.mul_(quant_scale).round_().clamp_(-127.0, 127.0)
    u_i8.copy_(wide)


def _int8_matmul_field(torch, J_i8, u_i8, field_i32, wide, scale, h_col, field):
    torch._int_mm(J_i8, u_i8, out=field_i32)
    wide.copy_(field_i32)
    wide.mul_(scale).add_(h_col)
    field.copy_(wide)


def _prepare_int8_fused_step(
    x, y, field_i32, h, scales, u_i8, p, bad, tau, steps,
    n, batch, n_steps, dt, c0, delta, A, gamma, act, threshold, per_spin, heated,
):
    import triton

    from .kernels.dense_gpu import int8_step_kernel

    n_pad, b_pad = x.shape
    block_n = 16
    block_b = min(32, triton.next_power_of_2(b_pad))
    grid = (triton.cdiv(n_pad, block_n), triton.cdiv(b_pad, block_b))
    kernel = int8_step_kernel()
    args = (x, y, field_i32, h, scales, u_i8, p, bad, tau)
    kwargs = dict(
        N=n, BATCH=batch, N_PAD=n_pad, B_PAD=b_pad, N_STEPS=n_steps,
        ACT=act, THRESHOLD=threshold, DT=dt, C0=c0, DELTA=delta, A=A,
        GAMMA=gamma, PER_SPIN=per_spin, HEATED=heated,
        BLOCK_N=block_n, BLOCK_B=block_b,
    )
    kernel.warmup(*args, steps[0], grid=grid, **kwargs)._init_handles()
    if steps.numel() > 1:
        kernel.warmup(*args, steps[1], grid=grid, **kwargs)._init_handles()

    def launch(offset):
        kernel[grid](*args, steps[offset], **kwargs)

    return launch


def _run_dense_int8(ctx, torch, n, batch):
    device = torch.device("cuda", torch.cuda.current_device())
    n_pad = padded_size(n, "int8")
    b_pad = int8_batch_size(batch)
    torch_dtype = torch.float16
    shape = (n_pad, b_pad)

    variant = ctx.variant
    act = activation_code(variant.activation)
    per_spin = pump_code(variant.pump) > 0
    heated = bool(variant.heating)
    delta = float(variant.delta)
    A = float(variant.A)
    gamma = float(variant.gamma)
    threshold = int(variant.threshold)
    dt = float(ctx.dt)
    c0 = float(ctx.c0)
    n_steps = int(ctx.n_steps)
    asb = variant.name == "asb"
    asb_K = float(variant.K)
    asb_M = int(variant.M)
    asb_dm = dt / float(asb_M)
    guard_update_scalars("float16", dt, c0, delta, gamma)
    _check_int8_matmul(torch, n, 127)
    early, period, _timeout_s, e_prev, streak = _common_loop_state(ctx)
    trace = getattr(ctx, "trace_capture", None)
    diag_enabled = bool(getattr(ctx, "diagnostics", False))
    stepwise = trace is not None or diag_enabled
    flip_counts = np.zeros(n_steps if diag_enabled else 1, dtype=np.int64)

    fused = (not asb) and _dense_triton_available()
    inputs = (ctx.J, ctx.h, ctx.x0, ctx.y0)
    key = (
        "int8", device.index, n, batch, n_steps, period, act, threshold,
        per_spin, heated, dt, c0, delta, A, gamma, *(id(array) for array in inputs),
    )
    cacheable = fused and not stepwise and early is None and ctx.timeout_s is None
    cached = _cached_graph(key, inputs) if cacheable else None
    field = None
    if cached is not None:
        J_i8, scale_j, h = cached["J"], cached["scale_j"], cached["h"]
        x, y, u_i8 = cached["x"], cached["y"], cached["u"]
        x.copy_(cached["x_init"])
        y.copy_(cached["y_init"])
        u_i8.copy_(cached["u_init"])
        if per_spin:
            cached["p"].fill_(1.0)
        bad_flag = cached["bad"]
        bad_flag.zero_()
        spin_f, bool_buf, spin_i8 = cached["spin_f"], cached["bool"], cached["spin"]
        graph = cached["graph"]
        advance = cached["advance"]
        block_steps, steps = cached["block_steps"], cached["steps"]
    else:
        packed, scale_j = _quantize_couplings(ctx.J)
        J_i8 = _padded_matrix(torch, packed, n, n_pad, np.int8, torch.int8, device)
        h = _padded_vector(torch, ctx.h, n, n_pad, np.float16, torch_dtype, device)
        h_col = h.view(n_pad, 1)
        x = _padded_state(
            torch, ctx.x0, n, n_pad, batch, b_pad, np.float16, torch_dtype, device
        )
        y = _padded_state(
            torch, ctx.y0, n, n_pad, batch, b_pad, np.float16, torch_dtype, device
        )
        u = torch.empty_like(x)
        u_i8 = _int8_operand(torch, n_pad, b_pad, device)
        field_i32 = torch.empty(shape, dtype=torch.int32, device=device)
        p = torch.ones_like(x) if per_spin else torch.zeros((), dtype=torch_dtype, device=device)
        bad_flag = torch.zeros((), dtype=torch.int32 if fused else torch.bool, device=device)
        spin_f = torch.empty(shape, dtype=torch.float32, device=device)
        bool_buf = torch.empty(shape, dtype=torch.bool, device=device)
        spin_i8 = _int8_operand(torch, n_pad, b_pad, device)
        abs_buf = torch.empty_like(x)
        mask_a = torch.empty_like(bool_buf)
        act_bufs = {
            "abs": abs_buf,
            "mask_a": mask_a,
            "mask_b": torch.empty_like(bool_buf),
            "tau": torch.empty((), dtype=torch_dtype, device=device),
        }
        if act == ACT_LOG:
            act_bufs["log"] = torch.empty_like(x)
            act_bufs["scale"] = torch.empty_like(x)
        if act == ACT_UNIFORM:
            act_bufs["scale"] = torch.empty_like(x)
            act_bufs["quant"] = torch.empty_like(x)
        wide = torch.empty(shape, dtype=torch.float32, device=device)
        max_buf = torch.empty(b_pad, dtype=torch.float32, device=device)
        quant_scale = torch.empty_like(max_buf)
        j_scale_buf = torch.full((), scale_j, dtype=torch.float32, device=device)

        def zero_padding(state):
            if n_pad != n:
                state[n:, :].zero_()
            if b_pad != batch:
                state[:, batch:].zero_()

        # CUDA graphs reference a fixed buffer of step indices, refreshed
        # before each replay and any remainder steps.
        steps = torch.arange(1, n_steps + 1, device=device, dtype=torch.int64)
        block_steps = steps[:period].clone()
        tau_sched, _, _ = _step_schedules(torch, device, torch_dtype, act, n_steps)
        if fused:
            tau_next = torch.cat((tau_sched, tau_sched[-1:]))
            _gpu_activation(torch, x, u, 1, n_steps, act, threshold, act_bufs)
            zero_padding(u)
            if not bool(torch.isfinite(u).all().item()):
                raise_nonfinite("non-finite initial int8 activation")
            _encode_int8_dynamic(torch, u, wide, u_i8, max_buf, quant_scale)
            scales = torch.empty(1 + b_pad, dtype=torch.float32, device=device)
            scales[0].fill_(scale_j / 127.0)
            torch.div(j_scale_buf, quant_scale, out=scales[1:])
            launch = _prepare_int8_fused_step(
                x, y, field_i32, h, scales, u_i8, p, bad_flag, tau_next,
                block_steps, n, batch, n_steps, dt, c0, delta, A, gamma,
                act, threshold, per_spin, heated,
            )

            def advance(offset):
                torch._int_mm(J_i8, u_i8, out=field_i32)
                launch(offset)

        else:
            field = torch.empty_like(x)
            tmp = torch.empty_like(x)
            asb_tmp2 = torch.empty_like(x) if asb else None
            y_prev = torch.empty_like(x) if heated else None
            fin_a = torch.empty_like(bool_buf)
            fin_b = torch.empty_like(bool_buf)
            finite_scalar = torch.empty((), dtype=torch.bool, device=device)
            one = torch.ones((), dtype=torch_dtype, device=device)
            dequant_scale = torch.empty_like(max_buf)
            block_tau = tau_sched[:period].clone()

            def advance(offset):
                kk = block_steps[offset]
                pump_value = kk.to(torch.float64) / n_steps
                if asb:
                    _asb_substeps(
                        torch, x, y, tmp, asb_tmp2, pump_value,
                        asb_K, delta, asb_dm, asb_M,
                    )
                    state = x
                else:
                    if heated:
                        y_prev.copy_(y)
                    _gpu_activation_scheduled(
                        torch, x, u, offset, block_tau, act, threshold, act_bufs
                    )
                    zero_padding(u)
                    _finite_check_into(torch, (u,), fin_a, fin_b, finite_scalar, bad_flag)
                    state = u
                _encode_int8_dynamic(torch, state, wide, u_i8, max_buf, quant_scale)
                torch.div(j_scale_buf, quant_scale, out=dequant_scale)
                _int8_matmul_field(
                    torch, J_i8, u_i8, field_i32, wide, dequant_scale, h_col, field
                )
                if b_pad != batch:
                    field[:, batch:].zero_()
                if asb:
                    y.add_(field, alpha=c0 * dt)
                    _finite_check_into(
                        torch, (field, x, y), fin_a, fin_b, finite_scalar, bad_flag
                    )
                else:
                    _gpu_epilogue(
                        torch, x, y, field, p, pump_value, n_steps,
                        dt, c0, delta, A, gamma, per_spin, heated, y_prev, tmp,
                        abs_buf, mask_a, one, fin_a, fin_b, finite_scalar,
                        bad_flag, remaining=n_steps - kk + 1,
                    )

        graph = None
        if not stepwise:
            graph = _capture_block_graph(torch, period, advance)
            if cacheable:
                _store_graph(key, inputs, {
                    "graph": graph, "advance": advance,
                    "block_steps": block_steps, "steps": steps,
                    "J": J_i8, "scale_j": scale_j, "h": h,
                    "x": x, "y": y, "u": u_i8, "p": p, "bad": bad_flag,
                    "x_init": x.clone(), "y_init": y.clone(), "u_init": u_i8.clone(),
                    "spin_f": spin_f, "bool": bool_buf, "spin": spin_i8,
                })

    s_prev = torch.ge(x, 0.0) if diag_enabled else None
    status = "max_steps"
    steps_run = 0
    try:
        for start in range(0, n_steps, period):
            stop = min(start + period, n_steps)
            count = stop - start
            block_steps[:count].copy_(steps[start:stop])
            if not fused and not asb:
                block_tau[:count].copy_(tau_sched[start:stop])
            if graph is not None and count == period:
                graph.replay()
                steps_run = stop
            else:
                for offset in range(count):
                    advance(offset)
                    steps_run = start + offset + 1
                    if diag_enabled:
                        now = torch.ge(x, 0.0)
                        flip_counts[steps_run - 1] = int(
                            (now[:n, :batch] != s_prev[:n, :batch]).sum().item()
                        )
                        s_prev.copy_(now)
                    if trace is not None and trace.wants(steps_run - 1):
                        h_snap = None
                        if act == ACT_SIGN:
                            _sign_into(torch, x, spin_f, bool_buf)
                            spin_i8.copy_(spin_f)
                            h_snap = (
                                torch._int_mm(J_i8, spin_i8).float() * scale_j
                                + h.view(n_pad, 1)
                            ).to(torch_dtype)
                        _opt_trace_record(ctx, torch, steps_run - 1, x, y, h_snap, None, n, batch)

            if early is not None or ctx.timeout_s is not None:
                _nonfinite_gpu(torch, x, y, field, steps_run, bad_flag)
            if _timed_out(ctx, stop, n_steps):
                status = "timeout"
                break
            if early_stop_due(early, stop):
                energies = _gpu_energies_dense(
                    torch, J_i8, h, x, n, batch, spin_f, bool_buf,
                    spin_i8=spin_i8, j_i8=J_i8, scale_j=scale_j,
                )
                e_prev, streak, should_stop = early_stop_update(energies, e_prev, streak, early)
                if should_stop and stop < n_steps:
                    status = "converged"
                    break
    except KeyboardInterrupt:
        torch.cuda.synchronize()
        if steps_run < 1:
            raise
        status = "interrupted"

    energies = _gpu_energies_dense(
        torch, J_i8, h, x, n, batch, spin_f, bool_buf,
        spin_i8=spin_i8, j_i8=J_i8, scale_j=scale_j,
    )
    return _finish(
        ctx, torch, x, n, batch, bool_buf, spin_i8, steps_run, status, bad_flag,
        energies=energies, diagnostics=_full_diag_payload(ctx, flip_counts, steps_run, n),
    )


# ---------------------------------------------------------------------------
# dsb option states (incremental / freeze / both) on dense GPU
# ---------------------------------------------------------------------------


def _opt_trace_record(ctx, torch, step_index, x, y, h, skip, n, batch):
    trace = getattr(ctx, "trace_capture", None)
    if trace is None:
        return
    x_np = x[:n, :batch].detach().to(torch.float64).cpu().numpy().copy()
    y_np = y[:n, :batch].detach().to(torch.float64).cpu().numpy().copy()
    h_np = (
        h[:n, :batch].detach().to(torch.float64).cpu().numpy().copy()
        if h is not None
        else None
    )
    skip_np = (
        skip[:n, :batch].detach().to(torch.uint8).cpu().numpy().copy()
        if skip is not None
        else None
    )
    trace.record(step_index, x_np, y_np, h=h_np, skip=skip_np)


def _opt_diag_payload(
    ctx, flip_counts, steps_run, touched, skipped, rows, initial
):
    if not bool(getattr(ctx, "diagnostics", False)):
        return None
    return {
        "per_step_flips": tuple(int(v) for v in flip_counts[: int(steps_run)]),
        "touched_nnz": int(touched),
        "computed_field_rows": int(rows),
        "skipped_spins": int(skipped),
        "initial_full_field_computed": bool(initial),
        "elapsed_s": float(time.monotonic() - float(ctx.start_time)),
    }


def _opt_active_update(
    torch, x, y, active, field_a, p_k, dt, c0, delta, torch_dtype
):
    xa = x[active]
    ya = y[active]
    pump = xa * (-(delta - p_k))
    tmp = pump + field_a * c0
    y_cand = ya + tmp * dt
    x_ext = xa + y_cand * (delta * dt)
    positive = x_ext > 1.0
    negative = x_ext < -1.0
    outside = positive | negative
    observed = (
        (positive & (xa == 1.0) & (ya == 0.0))
        | (negative & (xa == -1.0) & (ya == 0.0))
    )
    x_cand = torch.where(
        outside,
        torch.where(positive, 1.0, -1.0).to(x_ext.dtype),
        x_ext,
    ).to(torch_dtype)
    y_cand = torch.where(
        outside, torch.zeros_like(y_cand), y_cand
    ).to(torch_dtype)
    finite = (
        torch.isfinite(x_ext) & torch.isfinite(y_cand) & torch.isfinite(field_a)
    )
    return x_ext, x_cand, y_cand, observed, finite


def _build_dsb_option_kernel():
    global _DSB_OPTION_TRITON_KERNEL
    if _DSB_OPTION_TRITON_KERNEL is not None:
        return _DSB_OPTION_TRITON_KERNEL
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["PUMP"])
    def advance(
        X, Y, HOLD, BIAS, SKIP, PREV, DELTA, FLIPPED, BAD,
        PUMP, C0, DT, DX,
        TOTAL: tl.constexpr, BATCH: tl.constexpr, BLOCK: tl.constexpr,
        INCREMENTAL: tl.constexpr, FREEZE: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = idx < TOTAL
        active = valid
        if FREEZE:
            active &= tl.load(SKIP + idx, mask=valid, other=0) == 0
        x = tl.load(X + idx, mask=active, other=0.0)
        y = tl.load(Y + idx, mask=active, other=0.0)
        field = tl.load(HOLD + idx, mask=active, other=0.0)
        if INCREMENTAL:
            field += tl.load(BIAS + idx // BATCH, mask=active, other=0.0)
        y_new = y + (x * PUMP + field * C0) * DT
        x_new = x + y_new * DX
        positive = x_new > 1.0
        negative = x_new < -1.0
        outside = positive | negative
        finite = (
            (tl.abs(field) < float("inf"))
            & (tl.abs(y_new) < float("inf"))
            & (tl.abs(x_new) < float("inf"))
        )
        if tl.sum((~finite) & active, axis=0) > 0:
            tl.atomic_or(BAD, 1)
        if FREEZE:
            same_wall = (
                (positive & (x == 1.0) & (y == 0.0))
                | (negative & (x == -1.0) & (y == 0.0))
            )
            tl.store(SKIP + idx, same_wall.to(tl.uint8), mask=active)
        x_new = tl.where(outside, tl.where(positive, 1.0, -1.0), x_new)
        y_new = tl.where(outside, 0.0, y_new)
        tl.store(X + idx, x_new, mask=active)
        tl.store(Y + idx, y_new, mask=active)

        prev = tl.load(PREV + idx, mask=active, other=0.0)
        sign = tl.where(x_new >= 0.0, 1.0, -1.0)
        tl.store(PREV + idx, sign, mask=active)
        tl.store(FLIPPED + idx, active & (sign != prev), mask=valid)
        if INCREMENTAL:
            tl.store(DELTA + idx, tl.where(active, sign - prev, 0.0), mask=valid)

    _DSB_OPTION_TRITON_KERNEL = advance
    return advance


def _run_dense_options_float(ctx, torch, dtype_name, n, batch):
    from ..options import accumulator_dtype, assert_pump_monotonic

    assert_pump_monotonic(int(ctx.n_steps))
    np_dtype = _numpy_dtype(dtype_name)
    torch_dtype = _torch_dtype(torch, dtype_name)
    acc_name = accumulator_dtype("dense", "gpu", dtype_name)
    if acc_name not in ("float32", "float64", "float16"):
        acc_name = dtype_name
    acc_torch = _torch_dtype(torch, acc_name)
    device = torch.device("cuda")
    n_pad = padded_size(n, dtype_name) if dtype_name == "float16" else n
    b_pad = batch
    inc = bool(getattr(ctx, "incremental", False))
    frz = bool(getattr(ctx, "freeze_wall_spins", False))
    do_incremental = inc
    do_freeze = frz
    do_dirty = frz and not inc
    delta = float(ctx.variant.delta)
    dt = float(ctx.dt)
    c0 = float(ctx.c0)
    n_steps = int(ctx.n_steps)
    if ctx.variant.activation != "sign" or bool(ctx.variant.heating):
        raise_configuration(
            "dense_gpu option operators require dsb sign activation",
            remedy="use variant='dsb'",
        )
    guard_update_scalars(dtype_name, dt, c0, delta, float(ctx.variant.gamma))
    early, period, _timeout_s, e_prev, streak = _common_loop_state(ctx)
    timeout_s = None if ctx.timeout_s is None else float(ctx.timeout_s)
    start_time = float(ctx.start_time)
    trace = getattr(ctx, "trace_capture", None)
    diag_enabled = bool(getattr(ctx, "diagnostics", False))
    flip_counts = np.zeros(
        n_steps if diag_enabled else 1, dtype=np.int64
    )
    touched_total = skipped_total = rows_total = 0

    Jt = _padded_matrix(torch, ctx.J, n, n_pad, np_dtype, torch_dtype, device)
    h_t = _padded_vector(torch, ctx.h, n, n_pad, np_dtype, torch_dtype, device)
    h_col = h_t.view(n_pad, 1)
    h_grid = h_col.expand(n_pad, b_pad)
    J_acc = Jt if acc_torch == torch_dtype else Jt.to(acc_torch)
    h_acc = h_t if acc_torch == torch_dtype else h_t.to(acc_torch)
    h_col_acc = h_acc.view(n_pad, 1)
    h_grid_acc = h_col_acc.expand(n_pad, b_pad)
    x = _padded_state(
        torch, ctx.x0, n, n_pad, batch, b_pad, np_dtype, torch_dtype, device
    )
    y = _padded_state(
        torch, ctx.y0, n, n_pad, batch, b_pad, np_dtype, torch_dtype, device
    )
    if not bool(torch.isfinite(x).all().item()) or not bool(
        torch.isfinite(y).all().item()
    ):
        raise_nonfinite("initial state contains NaN or Inf")

    valid = torch.zeros((n_pad, b_pad), dtype=torch.bool, device=device)
    valid[:n, :batch] = True
    # Use the stored coefficients, so FP16 weights rounded to zero are
    # neither accumulated nor counted as incident updates.
    J_nz = (Jt != 0)
    row_nnz = J_nz[:n, :n].sum(dim=1).to(torch.float64)

    s_prev = torch.where(x >= 0.0, 1.0, -1.0).to(torch_dtype)
    s_prev = torch.where(valid, s_prev, torch.zeros_like(s_prev))
    skip = torch.zeros((n_pad, b_pad), dtype=torch.uint8, device=device)
    dirty = torch.zeros((n_pad, b_pad), dtype=torch.bool, device=device)

    if do_incremental:
        hold = torch.empty((n_pad, b_pad), dtype=acc_torch, device=device)
        torch.mm(J_acc, s_prev.to(acc_torch), out=hold)
        if not bool(torch.isfinite(hold).all().item()):
            raise_nonfinite("non-finite initial local field")
    else:
        u0 = torch.where(x >= 0.0, 1.0, -1.0).to(torch_dtype)
        u0 = torch.where(valid, u0, torch.zeros_like(u0))
        hold = torch.empty((n_pad, b_pad), dtype=acc_torch, device=device)
        torch.addmm(
            h_col_acc, J_acc, u0.to(acc_torch), beta=1, alpha=1, out=hold
        )
        if not bool(torch.isfinite(hold).all().item()):
            raise_nonfinite("non-finite initial local field")

    fused_option = dtype_name == acc_name == "float32" and _dense_triton_available()
    if fused_option:
        option_kernel = _build_dsb_option_kernel()
        option_grid = ((x.numel() + 255) // 256,)
        flip_bool = torch.empty_like(valid)
        delta_s = torch.empty_like(x) if do_incremental else None
    bad_flag = torch.zeros(
        (), dtype=torch.int32 if fused_option else torch.bool, device=device
    )
    bool_buf = torch.empty((n_pad, b_pad), dtype=torch.bool, device=device)
    spin_i8_buf = torch.empty((n_pad, b_pad), dtype=torch.int8, device=device)
    spin_f = torch.empty_like(x)

    status = "max_steps"
    steps_run = 0
    try:
        for kk in range(1, n_steps + 1):
            steps_run = kk - 1
            p_k = kk / n_steps
            if do_freeze and diag_enabled:
                skipped_total += int(((skip != 0) & valid).sum().item())
            if fused_option:
                option_kernel[option_grid](
                    x, y, hold, h_acc, skip, s_prev, delta_s, flip_bool, bad_flag,
                    -(delta - p_k), c0, dt, delta * dt, TOTAL=x.numel(),
                    BATCH=batch, BLOCK=256, INCREMENTAL=do_incremental,
                    FREEZE=do_freeze, enable_fp_fusion=False,
                )
            else:
                active = (valid & (skip == 0)) if do_freeze else valid
                field_a = hold[active]
                if do_incremental:
                    field_a = field_a + h_grid_acc[active]
                _, x_cand, y_cand, observed, finite = _opt_active_update(
                    torch, x, y, active, field_a, p_k, dt, c0, delta, torch_dtype,
                )
                if bool(active.any().item()):
                    bad_flag.logical_or_(~torch.all(finite))
                if do_freeze:
                    skip[active] = observed.to(torch.uint8)
                x[active] = x_cand
                y[active] = y_cand

                sign_a = torch.where(x_cand >= 0.0, 1.0, -1.0).to(torch_dtype)
                delta_a = sign_a - s_prev[active]
                s_prev[active] = sign_a
                delta_s = torch.zeros_like(x)
                delta_s[active] = delta_a
                flip_bool = torch.zeros_like(valid)
                flip_bool[active] = delta_a != 0.0
            has_flips = bool(flip_bool.any().item())
            if diag_enabled:
                flip_counts[kk - 1] = (
                    int(flip_bool[:n, :batch].sum().item()) if has_flips else 0
                )

            if do_incremental:
                if has_flips:
                    delta_acc = (
                        delta_s if acc_torch == torch_dtype
                        else delta_s.to(acc_torch)
                    )
                    hold.addmm_(J_acc.t(), delta_acc)
                    bad_flag.logical_or_(~torch.all(torch.isfinite(hold)))
                    if do_freeze:
                        J_nz_f = J_nz.to(torch_dtype)
                        affected = torch.matmul(
                            J_nz_f.t(), flip_bool.to(torch_dtype)
                        ) > 0
                        skip[affected] = 0
                    if diag_enabled:
                        touched_total += int(
                            (
                                row_nnz.unsqueeze(1)
                                * flip_bool[:n, :batch].to(torch.float64)
                            ).sum().item()
                        )
            else:
                if has_flips:
                    if diag_enabled:
                        touched_total += int(
                            (
                                row_nnz.unsqueeze(1)
                                * flip_bool[:n, :batch].to(torch.float64)
                            ).sum().item()
                        )
                    J_nz_f = J_nz.to(torch_dtype)
                    affected = torch.matmul(
                        J_nz_f.t(), flip_bool.to(torch_dtype)
                    ) > 0
                    dirty |= affected
                    skip[affected] = 0
                    for b in range(batch):
                        rows = torch.nonzero(
                            dirty[:n, b], as_tuple=False
                        ).flatten()
                        k_rows = int(rows.numel())
                        if k_rows:
                            u_col = torch.where(
                                x[:n, b] >= 0.0, 1.0, -1.0
                            ).to(acc_torch)
                            u_pad = torch.zeros(
                                n_pad, dtype=acc_torch, device=device
                            )
                            u_pad[:n] = u_col
                            J_rows = J_acc[rows]
                            h_rows = h_acc[rows].unsqueeze(1)
                            vals = torch.empty(
                                (k_rows, 1), dtype=acc_torch, device=device
                            )
                            torch.addmm(
                                h_rows, J_rows, u_pad.unsqueeze(1),
                                beta=1, alpha=1, out=vals,
                            )
                            bad_flag.logical_or_(
                                ~torch.all(torch.isfinite(vals))
                            )
                            hold[rows, b] = vals[:, 0]
                            dirty[rows, b] = False
                            rows_total += k_rows

            steps_run = kk
            if trace is not None:
                h_snap = hold + h_grid_acc if do_incremental else hold
                _opt_trace_record(
                    ctx, torch, kk - 1, x, y, h_snap, skip, n, batch
                )

            if early is not None or ctx.timeout_s is not None:
                if bool(bad_flag.item()):
                    raise_nonfinite(
                        f"non-finite state or coupling field at step {steps_run}"
                    )
                if not bool(torch.isfinite(x).all().item()) or not bool(
                    torch.isfinite(y).all().item()
                ):
                    raise_nonfinite(
                        f"non-finite position/momentum at step {steps_run}"
                    )
            if (
                timeout_s is not None
                and kk < n_steps
                and (kk % period) == 0
                and (time.monotonic() - start_time) >= timeout_s
            ):
                status = "timeout"
                break
            if early_stop_due(early, kk):
                energies = _gpu_energies_dense(
                    torch, Jt, h_t, x, n, batch, spin_f, bool_buf
                )
                e_prev, streak, stop = early_stop_update(
                    energies, e_prev, streak, early
                )
                if stop and kk < n_steps:
                    status = "converged"
                    break
    except KeyboardInterrupt:
        torch.cuda.synchronize()
        if steps_run >= 1:
            status = "interrupted"
        else:
            raise

    diagnostics = _opt_diag_payload(
        ctx, flip_counts, steps_run, touched_total, skipped_total,
        rows_total, True,
    )
    return _finish(
        ctx, torch, x, n, batch, bool_buf, spin_i8_buf, steps_run, status,
        bad_flag, energies=None, diagnostics=diagnostics,
    )


def _run_dense_options_int8(ctx, torch, n, batch):
    from ..options import assert_pump_monotonic

    assert_pump_monotonic(int(ctx.n_steps))
    device = torch.device("cuda", torch.cuda.current_device())
    n_pad = padded_size(n, "int8")
    b_pad = int8_batch_size(batch)
    shape = (n_pad, b_pad)
    dtype = torch.float16
    do_incremental = bool(ctx.incremental)
    do_freeze = bool(ctx.freeze_wall_spins)
    delta = float(ctx.variant.delta)
    dt = float(ctx.dt)
    c0 = float(ctx.c0)
    n_steps = int(ctx.n_steps)
    if ctx.variant.activation != "sign" or ctx.variant.heating:
        raise_configuration(
            "dense_gpu option operators require dsb sign activation",
            remedy="use variant='dsb'",
        )
    guard_update_scalars("float16", dt, c0, delta, float(ctx.variant.gamma))
    # Signs use +/-1 and flipped signs contribute +/-2. The maintained
    # sum after each update is itself a sign product, so its bound is tighter.
    _check_int8_matmul(torch, n, 2 if do_incremental else 1)
    early, period, _timeout_s, e_prev, streak = _common_loop_state(ctx)
    trace = getattr(ctx, "trace_capture", None)
    diag_enabled = bool(getattr(ctx, "diagnostics", False))
    flip_counts = np.zeros(n_steps if diag_enabled else 1, dtype=np.int64)
    touched_total = skipped_total = rows_total = 0

    packed, scale_j = _quantize_couplings(ctx.J)
    J_i8 = _padded_matrix(torch, packed, n, n_pad, np.int8, torch.int8, device)
    h = _padded_vector(torch, ctx.h, n, n_pad, np.float16, dtype, device)
    h_col = h.view(n_pad, 1)
    x = _padded_state(torch, ctx.x0, n, n_pad, batch, b_pad, np.float16, dtype, device)
    y = _padded_state(torch, ctx.y0, n, n_pad, batch, b_pad, np.float16, dtype, device)

    valid = torch.zeros(shape, dtype=torch.bool, device=device)
    valid[:n, :batch] = True
    skip = torch.zeros(shape, dtype=torch.uint8, device=device)
    s_prev = _int8_operand(torch, n_pad, b_pad, device)
    s_prev.copy_(torch.where(x >= 0.0, 1, -1)).masked_fill_(~valid, 0)
    support = J_i8.ne(0).to(torch.int8) if do_freeze else None
    row_nnz = J_i8[:n, :n].count_nonzero(dim=1) if diag_enabled else None
    delta_s = _int8_operand(torch, n_pad, b_pad, device) if do_incremental else None
    flip_i8 = _int8_operand(torch, n_pad, b_pad, device) if do_freeze else None
    hits = torch.empty(shape, dtype=torch.int32, device=device) if do_freeze else None
    if do_freeze and not do_incremental:
        single_u = _int8_operand(torch, n_pad, int8_batch_size(1), device)
        single_u.zero_()

    hold_i32 = torch._int_mm(J_i8, s_prev)
    hold = (hold_i32.float() * scale_j + h_col).to(dtype)
    if not bool(torch.isfinite(hold).all().item()):
        raise_nonfinite("non-finite initial local field")
    delta_field = torch.empty_like(hold_i32) if do_incremental else None
    bad_flag = torch.zeros((), dtype=torch.bool, device=device)
    bool_buf = torch.empty_like(valid)
    spin_i8 = _int8_operand(torch, n_pad, b_pad, device)
    spin_f = torch.empty(shape, dtype=torch.float32, device=device)

    status = "max_steps"
    steps_run = 0
    try:
        for kk in range(1, n_steps + 1):
            steps_run = kk - 1
            active = (valid & (skip == 0)) if do_freeze else valid
            if diag_enabled and do_freeze:
                skipped_total += int(((skip != 0) & valid).sum().item())
            _, x_cand, y_cand, observed, finite = _opt_active_update(
                torch, x, y, active, hold[active], kk / n_steps, dt, c0, delta, dtype,
            )
            bad_flag.logical_or_(~torch.all(finite))
            if do_freeze:
                skip[active] = observed.to(torch.uint8)
            x[active] = x_cand
            y[active] = y_cand

            sign_a = torch.where(x_cand >= 0.0, 1, -1).to(torch.int8)
            delta_a = sign_a - s_prev[active]
            s_prev[active] = sign_a
            flip_bool = torch.zeros_like(valid)
            flip_bool[active] = delta_a != 0
            has_flips = bool(flip_bool.any().item())
            if diag_enabled:
                flip_counts[kk - 1] = int(flip_bool.sum().item()) if has_flips else 0

            if has_flips:
                if diag_enabled:
                    touched_total += int(
                        (row_nnz[:, None] * flip_bool[:n, :batch]).sum().item()
                    )
                if do_incremental:
                    delta_s.zero_()
                    delta_s[active] = delta_a
                    # J is symmetric; multiplying with the existing packed
                    # matrix applies each flipped spin's incident updates.
                    torch._int_mm(J_i8, delta_s, out=delta_field)
                    hold_i32.add_(delta_field)
                    hold.copy_(hold_i32.float().mul_(scale_j).add_(h_col))
                    bad_flag.logical_or_(~torch.all(torch.isfinite(hold)))
                if do_freeze:
                    # Unsigned support counts wake affected neighbors even
                    # when their signed field contributions cancel exactly.
                    flip_i8.copy_(flip_bool)
                    torch._int_mm(support, flip_i8, out=hits)
                    affected = hits > 0
                    skip[affected] = 0
                    if not do_incremental:
                        for b in range(batch):
                            rows = torch.nonzero(affected[:n, b], as_tuple=False).flatten()
                            k_rows = int(rows.numel())
                            if k_rows == 0:
                                continue
                            rows_pad = padded_size(k_rows, "int8")
                            J_sub = torch.zeros((rows_pad, n_pad), dtype=torch.int8, device=device)
                            J_sub[:k_rows].copy_(J_i8[rows])
                            single_u[:, 0].copy_(s_prev[:, b])
                            vals_i32 = torch._int_mm(J_sub, single_u)[:k_rows, 0]
                            vals = (vals_i32.float() * scale_j + h[rows]).to(dtype)
                            bad_flag.logical_or_(~torch.all(torch.isfinite(vals)))
                            hold[rows, b] = vals
                            rows_total += k_rows

            steps_run = kk
            if trace is not None:
                _opt_trace_record(ctx, torch, kk - 1, x, y, hold, skip, n, batch)
            if early is not None or ctx.timeout_s is not None:
                _nonfinite_gpu(torch, x, y, hold, steps_run, bad_flag)
            if kk % period == 0 and _timed_out(ctx, kk, n_steps):
                status = "timeout"
                break
            if early_stop_due(early, kk):
                energies = _gpu_energies_dense(
                    torch, J_i8, h, x, n, batch, spin_f, bool_buf,
                    spin_i8=spin_i8, j_i8=J_i8, scale_j=scale_j,
                )
                e_prev, streak, stop = early_stop_update(energies, e_prev, streak, early)
                if stop and kk < n_steps:
                    status = "converged"
                    break
    except KeyboardInterrupt:
        torch.cuda.synchronize()
        if steps_run < 1:
            raise
        status = "interrupted"

    diagnostics = _opt_diag_payload(
        ctx, flip_counts, steps_run, touched_total, skipped_total, rows_total, True,
    )
    return _finish(
        ctx, torch, x, n, batch, bool_buf, spin_i8, steps_run, status,
        bad_flag, diagnostics=diagnostics,
    )


def _run_dense_options(ctx, torch, dtype_name, n, batch):
    if dtype_name in ("float32", "float64", "float16"):
        return _run_dense_options_float(ctx, torch, dtype_name, n, batch)
    return _run_dense_options_int8(ctx, torch, n, batch)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(ctx):
    """Execute one solve on ``(dense, gpu)`` and return a ``BackendOutcome``."""

    dtype_name, n, batch = validate_context(ctx, "dense", "gpu")
    operator = require_operator(
        select_operator_name(
            "dense",
            "gpu",
            ctx.variant.name,
            dtype_name,
            batch,
            n,
            0,
            incremental=bool(getattr(ctx, "incremental", False)),
            freeze_wall_spins=bool(getattr(ctx, "freeze_wall_spins", False)),
        ),
        "dense",
        "gpu",
    )
    available, remedy = gpu_availability()
    if not available:
        raise_backend_unavailable(remedy)
    torch = _import_torch()
    if ctx.tf32 and dtype_name != "float32":
        raise_configuration(
            "tf32 is only valid for device='gpu' and dtype='float32'",
            remedy='set tf32=False or request dtype="float32"',
        )

    with _cuda_matmul_precision(torch, ctx.tf32):
        if operator in {
            "dense_gpu_dsb_inc",
            "dense_gpu_freeze_only",
            "dense_gpu_dsb_inc_freeze",
        }:
            return _run_dense_options(ctx, torch, dtype_name, n, batch)
        if dtype_name in ("float32", "float64", "float16"):
            return _run_dense_float(ctx, torch, dtype_name, n, batch)
        return _run_dense_int8(ctx, torch, n, batch)
