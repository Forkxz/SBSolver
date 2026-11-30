"""Dense GPU backend built on PyTorch.

Float32/float64 use ``torch.addmm`` into preallocated ``(N, B)`` device buffers
(optional TF32 only when ``ctx.tf32``).  The low-precision paths
(``float16`` and ``int8``) zero-pad ``N`` to the hardware vector width and slice
the result back to the original order:

* float16: state and couplings live in float16; cuBLAS accumulates the dot
  product in float32 internally (``CUBLAS_COMPUTE_32F`` default).
* int8: the coupling matrix is quantised once with a per-tensor scale, the
  activation is quantised per step with a per-tensor scale, ``torch._int_mm``
  produces an int32 field, which is de-quantised into a float32 epilogue.

``torch`` is imported lazily; a CPU-only installation never loads it.  The
backend never falls back to CPU. Fixed-step blocks use cached CUDA graphs and
Triton-fused elementwise updates when Triton is available, with a PyTorch
fallback for CPU-only or non-Triton installations.
"""

from __future__ import annotations

import math
import time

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
        return block.contiguous().clone()
    out = torch.zeros((n_pad, b_pad), dtype=torch_dtype, device=device)
    out[:n, :batch].copy_(block)
    return out


# ---------------------------------------------------------------------------
# Activation / epilogue (all in-place, out= buffers, no per-step allocation)
# ---------------------------------------------------------------------------


_DENSE_TRITON_KERNEL = None
_DENSE_GRAPH_CACHE = {}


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
        X, Y, FIELD, U_NEXT, P, BAD, TAU, STEP,
        TOTAL, N_STEPS, BATCH, ACT: tl.constexpr,
        THRESHOLD: tl.constexpr, BLOCK: tl.constexpr,
        DT, C0, DELTA, A, GAMMA,
        PER_SPIN: tl.constexpr, HEATED: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = idx < TOTAL
        k = tl.load(STEP)
        xi = tl.load(X + idx, mask=valid, other=0.0)
        yi0 = tl.load(Y + idx, mask=valid, other=0.0)
        field = tl.load(FIELD + idx, mask=valid, other=0.0)
        if PER_SPIN:
            pi0 = tl.load(P + idx, mask=valid, other=0.0)
            pi = pi0 - (1.0 - A * xi * xi) * pi0 / (N_STEPS - k + 1)
            tl.store(P + idx, pi, mask=valid)
            pump = -pi * xi
        else:
            pump = -(DELTA - k / N_STEPS) * xi
        finite = (
            (field == field) & ((field * 0.0) == 0.0)
            & (xi == xi) & ((xi * 0.0) == 0.0)
            & (yi0 == yi0) & ((yi0 * 0.0) == 0.0)
        )
        yi = yi0 + (pump + C0 * field) * DT
        x_new = xi + DELTA * yi * DT
        if HEATED:
            yi += GAMMA * DT * yi0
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
            p = libdevice.rint((2.0 * THRESHOLD + 1.0) * ax * 0.5)
            quantized = sign * (2.0 * p) / (2.0 * THRESHOLD + 1.0)
            activation = tl.where(p <= THRESHOLD - 1.0, quantized, sign)
        else:
            sign = tl.where(x_new >= 0.0, 1.0, -1.0).to(x_new.dtype)
            ax = tl.abs(x_new)
            level = tl.ceil(tl.log2(tl.where(ax > 0.0, ax, ax + 1.0)))
            active = (ax > 0.0) & (level > -THRESHOLD)
            activation = tl.where(active, sign * tl.exp2(level), sign * 0.0)
        tl.store(U_NEXT + idx, activation, mask=valid)

    _DENSE_TRITON_KERNEL = dense_step
    return dense_step


def _prepare_dense_fused_step(torch, kernel, x, y, field, u, p, bad, tau,
                              k, n_steps, batch, dt, c0, delta, A, gamma,
                              act, threshold, per_spin, heated):
    from triton import knobs
    from triton.runtime import driver

    total = x.numel()
    args = (x, y, field, u, p, bad, tau, k)
    kwargs = dict(
        TOTAL=int(total), N_STEPS=int(n_steps), BATCH=int(batch),
        ACT=int(act), THRESHOLD=int(threshold), BLOCK=1024,
        DT=float(dt), C0=float(c0), DELTA=float(delta), A=float(A),
        GAMMA=float(gamma), PER_SPIN=bool(per_spin), HEATED=bool(heated),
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


def _dense_fused_step(torch, kernel, x, y, field, u, p, bad, tau, k, n_steps,
                      batch, dt, c0, delta, A, gamma, act, threshold,
                      per_spin, heated):
    import triton

    total = x.numel()
    step = torch.tensor(int(k), dtype=torch.int64, device=x.device)
    kernel[(triton.cdiv(total, 1024),)](
        x, y, field, u, p, bad, tau, step,
        TOTAL=int(total), N_STEPS=int(n_steps), BATCH=int(batch),
        ACT=int(act), THRESHOLD=int(threshold), BLOCK=1024,
        DT=float(dt), C0=float(c0), DELTA=float(delta), A=float(A),
        GAMMA=float(gamma), PER_SPIN=bool(per_spin), HEATED=bool(heated),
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
        spin_i8.mul_(127)
        field_i32 = torch._int_mm(j_i8, spin_i8)
        spin_f.copy_(spin_i8)
        spin_f.div_(127.0)
        Js = field_i32.to(spin_f.dtype) * (float(scale_j) / 127.0)
    s = spin_f[:n, :batch]
    js = Js[:n, :batch]
    energies = -0.5 * torch.sum(s * js, dim=0) - torch.matmul(
        h_t[:n].to(s.dtype), s
    )
    return energies.detach().to(torch.float64).cpu().numpy()


def _finish(
    ctx, torch, x, n, batch, bool_buf, spin_i8, steps_run, status,
    bad_flag=None, energies=None,
):
    spins = _gpu_spins_numpy(
        torch, x, n, batch, bool_buf, spin_i8, bad_flag=bad_flag
    )
    if energies is None:
        return finalize_spins(ctx, spins, steps_run, status, ())
    return BackendOutcome(
        spins=spins,
        energies=np.asarray(energies, dtype=np.float64, order="C"),
        steps_run=int(steps_run),
        status=str(status),
        warnings=(),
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
    if not bool(torch.isfinite(field).all().item()):
        raise_nonfinite(f"non-finite coupling field at step {step}")


# ---------------------------------------------------------------------------
# Float32 / float64 / float16 dense path
# ---------------------------------------------------------------------------


def _run_dense_float(ctx, torch, dtype_name, n, batch):
    np_dtype = _numpy_dtype(dtype_name)
    torch_dtype = _torch_dtype(torch, dtype_name)
    device = torch.device("cuda")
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
    dense_fused = (not asb) and _dense_triton_available()
    graph_key = (
        "float", dtype_name, n_pad, b_pad, n_steps, period, act, threshold,
        per_spin, heated, dt, c0, delta, A, gamma, bool(ctx.tf32),
        id(ctx.J), id(ctx.h), id(ctx.x0), id(ctx.y0),
    )
    cached = (
        _DENSE_GRAPH_CACHE.get(graph_key)
        if early is None and ctx.timeout_s is None and dense_fused
        else None
    )
    if cached is not None:
        cached["x"].copy_(cached["x_init"])
        cached["y"].copy_(cached["y_init"])
        if per_spin:
            cached["p"].fill_(1.0)
        cached["bad"].zero_()
        _gpu_activation(
            torch, cached["x"], cached["u"], 1, n_steps, act, threshold,
            cached["act"],
        )
        for start in range(0, n_steps, period):
            stop = min(start + period, n_steps)
            if stop - start == period:
                cached["step"].copy_(cached["steps"][start:stop])
                cached["graph"].replay()
            else:
                for kk in range(start, stop):
                    cached["eager"].fill_(kk + 1)
                    _dense_fused_step(
                        torch, dense_kernel if "dense_kernel" in locals() else _build_dense_fused_kernel(),
                        cached["x"], cached["y"], cached["field"],
                        cached["u"], cached["p"], cached["bad"],
                        cached["tau"], kk + 1, n_steps, batch, dt, c0,
                        delta, A, gamma, act, threshold, per_spin, heated,
                    )
        energies = _gpu_energies_dense(
            torch, cached["J"], cached["h"], cached["x"], n, batch,
            cached["spin_f"], cached["bool"],
        )
        return _finish(
            ctx, torch, cached["x"], n, batch, cached["bool"], cached["spin"],
            n_steps, "max_steps", cached["bad"], energies=energies,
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

    u = torch.empty((n_pad, b_pad), dtype=torch_dtype, device=device)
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
            torch, dense_kernel, x, y, field, u, p, bad_flag, tau_next,
            block_step[0], n_steps, batch, dt, c0, delta, A, gamma,
            act, threshold, per_spin, heated,
        )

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
            torch.addmm(h_col, Jt, u, beta=1, alpha=1, out=field)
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
    if dense_fused:
        _gpu_activation(torch, x, u, 1, n_steps, act, threshold, act_bufs)
    graph_key = (
        "float", dtype_name, n_pad, b_pad, n_steps, period, act, threshold,
        per_spin, heated, dt, c0, delta, A, gamma, bool(ctx.tf32),
        id(ctx.J), id(ctx.h), id(ctx.x0), id(ctx.y0),
    )
    cached = (
        _DENSE_GRAPH_CACHE.get(graph_key)
        if early is None and ctx.timeout_s is None and dense_fused
        else None
    )
    graph = None
    if cached is not None:
        cached["J"].copy_(Jt)
        cached["h"].copy_(h_t)
        cached["x"].copy_(x)
        cached["y"].copy_(y)
        cached["p"].fill_(1.0) if per_spin else None
        cached["bad"].zero_()
        Jt, h_t = cached["J"], cached["h"]
        x, y, u, field, p = (
            cached["x"], cached["y"], cached["u"], cached["field"],
            cached["p"],
        )
        bad_flag, block_step = cached["bad"], cached["step"]
        bool_buf, spin_i8_buf = cached["bool"], cached["spin"]
        _gpu_activation(torch, x, u, 1, n_steps, act, threshold, cached["act"])
        graph = cached["graph"]
    elif n_steps >= period:
        graph = _capture_block_graph(torch, period, graph_step)
        if dense_fused and early is None and ctx.timeout_s is None:
            if len(_DENSE_GRAPH_CACHE) >= 4:
                _DENSE_GRAPH_CACHE.clear()
            _DENSE_GRAPH_CACHE[graph_key] = {
                "graph": graph, "J": Jt, "h": h_t, "x": x, "y": y,
                "u": u, "field": field, "p": p, "bad": bad_flag,
                "step": block_step, "steps": step_schedule,
                "x_init": x.clone(), "y_init": y.clone(),
                "eager": torch.empty((), dtype=torch.int64, device=device),
                "tau": tau_next, "spin_f": spin_f, "act": act_bufs,
                "bool": bool_buf, "spin": spin_i8_buf,
                "keepalive": (
                    Jt, h_t, h_col, x, y, u, field, p, y_prev, tmp,
                    abs_buf, mask_a, mask_b, one_buf, tau_buf, spin_f,
                    bool_buf, fin_buf, fin_tmp, finite_scalar, bad_flag,
                    spin_i8_buf, tau_sched, pump_sched, remaining_sched,
                    block_tau, block_pump, block_remaining, block_step,
                    step_schedule, tau_next,
                ),
            }

    status = "max_steps"
    steps_run = 0
    try:
        k = 1
        while k <= n_steps:
            k_end = min(k + period - 1, n_steps)
            if graph is not None and k_end - k + 1 == period:
                if asb:
                    block_pump.copy_(pump_sched[k - 1 : k_end])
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
            elif dense_fused:
                for kk in range(k, k_end + 1):
                    steps_run = kk - 1
                    torch.addmm(h_col, Jt, u, beta=1, alpha=1, out=field)
                    _dense_fused_step(
                        torch, dense_kernel, x, y, field, u, p, bad_flag,
                        tau_next, kk, n_steps, batch, dt, c0, delta, A, gamma,
                        act, threshold, per_spin, heated,
                    )
                    steps_run = kk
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
    return _finish(
        ctx, torch, x, n, batch, bool_buf, spin_i8_buf, steps_run, status,
        bad_flag, energies=energies,
    )


# ---------------------------------------------------------------------------
# int8 dense path
# ---------------------------------------------------------------------------


def _int8_field_from_state(
    torch, state, n, n_pad, batch, b_pad, u_abs, tmp, u_i8, max_buf,
    quant_scale, dequant_scale, j_scale_buf, J_i8, field_i32, field, h_col,
):
    """Quantise ``state`` per tensor and compute the int8 Tensor Core field.

    Used by the ASB adiabatic loop, whose field consumes positions directly
    instead of a wall-bounded activation.
    """

    if n_pad > n:
        state[n:, :].zero_()
    if b_pad > batch:
        state[:, batch:].zero_()
    torch.abs(state, out=u_abs)
    torch.amax(u_abs, out=max_buf)
    torch.clamp(max_buf, min=1e-12, out=max_buf)
    torch.div(127.0, max_buf, out=quant_scale)
    torch.mul(state, quant_scale, out=tmp)
    torch.round(tmp, out=tmp)
    torch.clamp(tmp, -127.0, 127.0, out=tmp)
    u_i8.copy_(tmp)
    torch.div(j_scale_buf, quant_scale, out=dequant_scale)
    field_i32.copy_(torch._int_mm(J_i8, u_i8))
    field.copy_(field_i32)
    field.mul_(dequant_scale)
    field.add_(h_col)


def _quantize_couplings(J_np):
    """Return ``(int8 matrix, per-tensor scale)`` for the coupling matrix."""

    if J_np.dtype == np.int8:
        # The caller already supplied raw int8 couplings; unit scale.
        return np.array(J_np, dtype=np.int8, copy=True), 1.0
    J64 = J_np.astype(np.float64, copy=False)
    jmax = float(np.max(np.abs(J64))) if J64.size else 0.0
    if not math.isfinite(jmax):
        raise_nonfinite("int8 quantisation found non-finite couplings")
    scale = (jmax / 127.0) if jmax > 0.0 else 1.0
    quant = np.rint(J64 / scale)
    np.clip(quant, -127.0, 127.0, out=quant)
    return quant.astype(np.int8), float(scale)


def _run_dense_int8(ctx, torch, n, batch):
    device = torch.device("cuda")
    n_pad = padded_size(n, "int8")
    b_pad = int8_batch_size(batch)
    torch_dtype = torch.float32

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
    guard_update_scalars("int8", dt, c0, delta, gamma)
    early, period, _timeout_s, e_prev, streak = _common_loop_state(ctx)

    if not hasattr(torch, "_int_mm"):
        raise_configuration(
            "the installed torch build does not expose torch._int_mm, so the "
            "int8 Tensor Core path is unavailable",
            remedy='request dtype="float16" or "float32" instead, or install a '
                   "torch build with int8 matmul support",
        )

    J_i8_np, scale_j = _quantize_couplings(ctx.J)
    J_i8 = torch.zeros((n_pad, n_pad), dtype=torch.int8, device=device)
    J_i8[:n, :n].copy_(torch.as_tensor(J_i8_np, device=device))

    h32 = torch.zeros(n_pad, dtype=torch.float32, device=device)
    h32[:n].copy_(
        torch.as_tensor(ctx.h.astype(np.float32, copy=False), device=device)
    )
    h_col = h32.view(n_pad, 1)

    x = torch.zeros((n_pad, b_pad), dtype=torch.float32, device=device)
    x[:n, :batch].copy_(
        torch.as_tensor(ctx.x0.astype(np.float32, copy=False), device=device)
    )
    y = torch.zeros((n_pad, b_pad), dtype=torch.float32, device=device)
    y[:n, :batch].copy_(
        torch.as_tensor(ctx.y0.astype(np.float32, copy=False), device=device)
    )
    if not bool(torch.isfinite(x).all().item()) or not bool(
        torch.isfinite(y).all().item()
    ):
        raise_nonfinite("initial state contains NaN or Inf")

    u = torch.empty((n_pad, b_pad), dtype=torch.float32, device=device)
    u_abs = torch.empty_like(u)
    tmp = torch.empty_like(u)
    u_i8 = torch.empty((n_pad, b_pad), dtype=torch.int8, device=device)
    field_i32 = torch.empty((n_pad, b_pad), dtype=torch.int32, device=device)
    field = torch.empty_like(u)
    max_buf = torch.zeros((), dtype=torch.float32, device=device)
    quant_scale = torch.zeros((), dtype=torch.float32, device=device)
    dequant_scale = torch.zeros((), dtype=torch.float32, device=device)
    j_scale_buf = torch.full((), float(scale_j), dtype=torch.float32, device=device)
    p = (
        torch.ones((n_pad, b_pad), dtype=torch.float32, device=device)
        if per_spin
        else torch.zeros((1, 1), dtype=torch.float32, device=device)
    )
    y_prev = torch.empty_like(u) if heated else None
    abs_buf = torch.empty_like(u)
    mask_a = torch.empty((n_pad, b_pad), dtype=torch.bool, device=device)
    mask_b = torch.empty_like(mask_a)
    one_buf = torch.ones((), dtype=torch.float32, device=device)
    tau_buf = torch.zeros((), dtype=torch.float32, device=device)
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
    spin_i8 = torch.empty((n_pad, b_pad), dtype=torch.int8, device=device)
    bool_buf = torch.empty((n_pad, b_pad), dtype=torch.bool, device=device)
    fin_buf = torch.empty_like(bool_buf)
    fin_tmp = torch.empty_like(bool_buf)
    finite_scalar = torch.empty((), dtype=torch.bool, device=device)
    dense_fused = (not asb) and _dense_triton_available()
    dense_kernel = _build_dense_fused_kernel() if dense_fused else None
    bad_flag = torch.zeros(
        (), dtype=torch.int32 if dense_fused else torch.bool, device=device
    )

    tau_sched, pump_sched, remaining_sched = _step_schedules(
        torch, device, torch.float32, act, n_steps
    )
    block_tau = torch.empty(period, dtype=torch.float32, device=device)
    block_pump = torch.empty(period, dtype=torch.float32, device=device)
    block_remaining = torch.empty(period, dtype=torch.float32, device=device)

    tau_next = torch.cat((tau_sched, tau_sched[-1:]))
    block_step = torch.empty(period, dtype=torch.int64, device=device)
    step_schedule = torch.arange(1, n_steps + 1, dtype=torch.int64, device=device)
    dense_launch = None
    if dense_fused:
        dense_launch = _prepare_dense_fused_step(
            torch, dense_kernel, x, y, field, u, p, bad_flag, tau_next,
            block_step[0], n_steps, batch, dt, c0, delta, A, gamma,
            act, threshold, per_spin, heated,
        )

    def graph_step(offset):
        if asb:
            _asb_substeps(
                torch, x, y, tmp, asb_tmp2, block_pump[offset],
                asb_K, delta, asb_dm, asb_M,
            )
            _int8_field_from_state(
                torch, x, n, n_pad, batch, b_pad, u_abs, tmp, u_i8,
                max_buf, quant_scale, dequant_scale, j_scale_buf, J_i8,
                field_i32, field, h_col,
            )
            y.add_(field, alpha=c0 * dt)
            _finite_check_into(
                torch, (field, y, x), fin_buf, fin_tmp, finite_scalar, bad_flag
            )
            return
        if not dense_fused:
            if heated:
                y_prev.copy_(y)
            _gpu_activation_scheduled(
                torch, x, u, offset, block_tau, act, threshold, act_bufs
            )
        if n_pad > n:
            u[n:, :].zero_()
        if b_pad > batch:
            u[:, batch:].zero_()
        torch.abs(u, out=u_abs)
        torch.amax(u_abs, out=max_buf)
        torch.clamp(max_buf, min=1e-12, out=max_buf)
        torch.div(127.0, max_buf, out=quant_scale)
        torch.mul(u, quant_scale, out=tmp)
        torch.round(tmp, out=tmp)
        torch.clamp(tmp, -127.0, 127.0, out=tmp)
        u_i8.copy_(tmp)
        torch.div(j_scale_buf, quant_scale, out=dequant_scale)
        field_i32.copy_(torch._int_mm(J_i8, u_i8))
        field.copy_(field_i32)
        field.mul_(dequant_scale)
        field.add_(h_col)
        if dense_fused:
            dense_launch(block_step[offset])
        else:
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
    if dense_fused:
        _gpu_activation(torch, x, u, 1, n_steps, act, threshold, act_bufs)
    graph_key = (
        "int8", n_pad, b_pad, n_steps, period, act, threshold,
        per_spin, heated, dt, c0, delta, A, gamma, bool(ctx.tf32), scale_j,
        id(ctx.J), id(ctx.h), id(ctx.x0), id(ctx.y0),
    )
    cached = (
        _DENSE_GRAPH_CACHE.get(graph_key)
        if early is None and ctx.timeout_s is None and dense_fused
        else None
    )
    graph = None
    if cached is not None:
        cached["J"].copy_(J_i8)
        cached["h"].copy_(h32)
        cached["x"].copy_(x)
        cached["y"].copy_(y)
        cached["p"].fill_(1.0) if per_spin else None
        cached["bad"].zero_()
        cached["j_scale"].fill_(float(scale_j))
        cached["u"].zero_()
        J_i8, h32 = cached["J"], cached["h"]
        h_col = h32.view(n_pad, 1)
        x, y, u, u_i8, field_i32, field, p = (
            cached["x"], cached["y"], cached["u"], cached["u_i8"],
            cached["field_i32"], cached["field"], cached["p"],
        )
        bad_flag, block_step = cached["bad"], cached["step"]
        bool_buf, spin_i8 = cached["bool"], cached["spin"]
        _gpu_activation(torch, x, u, 1, n_steps, act, threshold, cached["act"])
        graph = cached["graph"]
    elif n_steps >= period:
        graph = _capture_block_graph(torch, period, graph_step)
        if dense_fused and early is None and ctx.timeout_s is None:
            if len(_DENSE_GRAPH_CACHE) >= 4:
                _DENSE_GRAPH_CACHE.clear()
            _DENSE_GRAPH_CACHE[graph_key] = {
                "graph": graph, "J": J_i8, "h": h32, "x": x, "y": y,
                "u": u, "u_i8": u_i8, "field_i32": field_i32,
                "field": field, "p": p, "bad": bad_flag,
                "step": block_step, "steps": step_schedule,
                "act": act_bufs, "bool": bool_buf, "spin": spin_i8,
                "j_scale": j_scale_buf,
                "keepalive": (
                    J_i8, h32, h_col, x, y, u, u_abs, tmp, u_i8,
                    field_i32, field, max_buf, quant_scale, dequant_scale,
                    j_scale_buf, p, y_prev, abs_buf, mask_a, mask_b,
                    one_buf, tau_buf, spin_f, spin_i8, bool_buf,
                    fin_buf, fin_tmp, finite_scalar, bad_flag,
                    tau_sched, pump_sched, remaining_sched,
                    block_tau, block_pump, block_remaining, block_step,
                    step_schedule, tau_next,
                ),
            }

    status = "max_steps"
    steps_run = 0
    try:
        k = 1
        while k <= n_steps:
            k_end = min(k + period - 1, n_steps)
            if graph is not None and k_end - k + 1 == period:
                if asb:
                    block_pump.copy_(pump_sched[k - 1 : k_end])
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
                    _int8_field_from_state(
                        torch, x, n, n_pad, batch, b_pad, u_abs, tmp, u_i8,
                        max_buf, quant_scale, dequant_scale, j_scale_buf,
                        J_i8, field_i32, field, h_col,
                    )
                    y.add_(field, alpha=c0 * dt)
                    _finite_check_into(
                        torch, (field, y, x), fin_buf, fin_tmp,
                        finite_scalar, bad_flag,
                    )
                    steps_run = kk
            elif dense_fused:
                for kk in range(k, k_end + 1):
                    steps_run = kk - 1
                    if n_pad > n:
                        u[n:, :].zero_()
                    if b_pad > batch:
                        u[:, batch:].zero_()
                    torch.abs(u, out=u_abs)
                    torch.amax(u_abs, out=max_buf)
                    torch.clamp(max_buf, min=1e-12, out=max_buf)
                    torch.div(127.0, max_buf, out=quant_scale)
                    torch.mul(u, quant_scale, out=tmp)
                    torch.round(tmp, out=tmp)
                    torch.clamp(tmp, -127.0, 127.0, out=tmp)
                    u_i8.copy_(tmp)
                    torch.div(j_scale_buf, quant_scale, out=dequant_scale)
                    field_i32.copy_(torch._int_mm(J_i8, u_i8))
                    field.copy_(field_i32)
                    field.mul_(dequant_scale)
                    field.add_(h_col)
                    _dense_fused_step(
                        torch, dense_kernel, x, y, field, u, p, bad_flag,
                        tau_next, kk, n_steps, batch, dt, c0, delta, A, gamma,
                        act, threshold, per_spin, heated,
                    )
                    steps_run = kk
            else:
                for kk in range(k, k_end + 1):
                    steps_run = kk - 1
                    if heated:
                        y_prev.copy_(y)
                    _gpu_activation(torch, x, u, kk, n_steps, act, threshold, act_bufs)
                    if n_pad > n:
                        u[n:, :].zero_()
                    if b_pad > batch:
                        u[:, batch:].zero_()
                    torch.abs(u, out=u_abs)
                    torch.amax(u_abs, out=max_buf)
                    torch.clamp(max_buf, min=1e-12, out=max_buf)
                    torch.div(127.0, max_buf, out=quant_scale)
                    torch.mul(u, quant_scale, out=tmp)
                    torch.round(tmp, out=tmp)
                    torch.clamp(tmp, -127.0, 127.0, out=tmp)
                    u_i8.copy_(tmp)
                    torch.div(j_scale_buf, quant_scale, out=dequant_scale)
                    field_i32.copy_(torch._int_mm(J_i8, u_i8))
                    field.copy_(field_i32)
                    field.mul_(dequant_scale)
                    field.add_(h_col)
                    _gpu_epilogue(
                        torch, x, y, field, p, kk, n_steps, dt, c0, delta, A, gamma,
                        per_spin, heated, y_prev, tmp, abs_buf, mask_a, one_buf,
                        fin_buf, fin_tmp, finite_scalar, bad_flag,
                    )
                    steps_run = kk

            if early is not None or ctx.timeout_s is not None:
                _nonfinite_gpu(torch, x, y, field, steps_run, bad_flag)

            if _timed_out(ctx, k_end, n_steps):
                status = "timeout"
                break

            if early_stop_due(early, k_end):
                energies = _gpu_energies_dense(
                    torch, J_i8, h32, x, n, batch, spin_f, bool_buf,
                    spin_i8=spin_i8, j_i8=J_i8, scale_j=scale_j,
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
        torch, J_i8, h32, x, n, batch, spin_f, bool_buf,
        spin_i8=spin_i8, j_i8=J_i8, scale_j=scale_j,
    )
    return _finish(
        ctx, torch, x, n, batch, bool_buf, spin_i8, steps_run, status,
        bad_flag, energies=energies,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(ctx):
    """Execute one solve on ``(dense, gpu)`` and return a ``BackendOutcome``."""

    dtype_name, n, batch = validate_context(ctx, "dense", "gpu")
    operator = require_operator(
        select_operator_name(
            "dense", "gpu", ctx.variant.name, dtype_name, batch, n, 0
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

    with TF32_LOCK:
        old_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        try:
            torch.backends.cuda.matmul.allow_tf32 = bool(ctx.tf32)
            if dtype_name in ("float32", "float64", "float16"):
                return _run_dense_float(ctx, torch, dtype_name, n, batch)
            return _run_dense_int8(ctx, torch, n, batch)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
