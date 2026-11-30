"""Sparse GPU backend with zero-copy CSR, Triton fusion, and graph blocks."""

from __future__ import annotations

import warnings

import numpy as np

from .protocol import (
    ACT_LOG,
    ACT_UNIFORM,
    TF32_LOCK,
    activation_code,
    early_stop_due,
    early_stop_update,
    gpu_availability,
    guard_update_scalars,
    pump_code,
    raise_backend_unavailable,
    raise_nonfinite,
    require_operator,
    select_operator_name,
    validate_context,
)
from .dense_gpu import (
    _asb_substeps,
    _capture_block_graph,
    _common_loop_state,
    _finish,
    _finite_check_into,
    _gpu_activation,
    _gpu_activation_scheduled,
    _gpu_epilogue,
    _import_torch,
    _numpy_dtype,
    _step_schedules,
    _timed_out,
    _torch_dtype,
)
from .kernels.sparse_gpu import build_kernel, fused_csr_step

_SPARSE_GRAPH_CACHE = {}


def _csr_device_parts(torch, J, np_dtype, torch_dtype, device):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        crow = torch.as_tensor(J.indptr, dtype=torch.int32, device=device)
        col = torch.as_tensor(J.indices, dtype=torch.int32, device=device)
        values = torch.as_tensor(
            J.data.astype(np_dtype, copy=False), dtype=torch_dtype, device=device
        )
        with torch.sparse.check_sparse_tensor_invariants(False):
            matrix = torch.sparse_csr_tensor(
                crow, col, values, size=J.shape, device=device, dtype=torch_dtype
            )
    return matrix, crow, col, values


def _gpu_energies_sparse(torch, Jt, h_t, x, n, batch, spin_f, bool_buf):
    torch.ge(x, 0.0, out=bool_buf)
    spin_f.copy_(bool_buf)
    spin_f.mul_(2.0)
    spin_f.sub_(1.0)
    Js = torch.sparse.mm(Jt, spin_f)
    energies = -0.5 * torch.sum(spin_f * Js, dim=0) - torch.matmul(h_t, spin_f)
    return energies.detach().to(torch.float64).cpu().numpy()


def run(ctx):
    dtype_name, n, batch = validate_context(ctx, "sparse", "gpu")
    operator = require_operator(
        select_operator_name(
            "sparse", "gpu", ctx.variant.name, dtype_name, batch, n, int(ctx.J.nnz)
        ),
        "sparse",
        "gpu",
    )
    available, remedy = gpu_availability()
    if not available:
        raise_backend_unavailable(remedy)
    torch = _import_torch()
    np_dtype = _numpy_dtype(dtype_name)
    torch_dtype = _torch_dtype(torch, dtype_name)
    device = torch.device("cuda")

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
    # Tier-C ASB: dedicated M-substep adiabatic loop, no wall, never fused.
    asb = variant.name == "asb"
    asb_K = float(variant.K)
    asb_M = int(variant.M)
    asb_dm = dt / float(asb_M)
    guard_update_scalars(dtype_name, dt, c0, delta, gamma)
    early, period, _timeout_s, e_prev, streak = _common_loop_state(ctx)
    graph_key = (
        n, int(ctx.J.nnz), dtype_name, int(ctx.batch_size), int(n_steps),
        act, threshold, per_spin, heated, dt, c0, delta, A, gamma,
        bool(ctx.tf32), int(period),
    )
    cached = None
    if early is None and ctx.timeout_s is None:
        TF32_LOCK.acquire()
        cached = _SPARSE_GRAPH_CACHE.get(graph_key)
        if cached is None:
            TF32_LOCK.release()
    if cached is not None:
        old_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        try:
            torch.backends.cuda.matmul.allow_tf32 = bool(ctx.tf32)
            cached["indptr"].copy_(torch.from_numpy(np.asarray(ctx.J.indptr)))
            cached["indices"].copy_(torch.from_numpy(np.asarray(ctx.J.indices)))
            cached["data"].copy_(torch.from_numpy(
                ctx.J.data.astype(np_dtype, copy=False)
            ))
            cached["h"].copy_(torch.from_numpy(ctx.h.astype(np_dtype, copy=False)))
            cached["x_a"].copy_(torch.from_numpy(
                ctx.x0.astype(np_dtype, copy=False)
            ))
            cached["x_b"].zero_()
            cached["y"].copy_(torch.from_numpy(
                ctx.y0.astype(np_dtype, copy=False)
            ))
            if per_spin:
                cached["p"].fill_(1.0)
            cached["bad"].zero_()
            for start in range(0, n_steps, period):
                stop = min(start + period, n_steps)
                if stop - start == period:
                    cached["block_step"].copy_(
                        cached["step_schedule"][start:stop]
                    )
                    cached["graph"].replay()
                else:
                    for kk in range(start, stop):
                        cached["eager_step"].fill_(kk)
                        fused_csr_step(
                            torch, cached["kernel"], cached["tensors"],
                            cached["eager_step"], n_steps,
                            cached["scalars"], per_spin, heated,
                        )
            if bool(cached["bad"].item()):
                raise_nonfinite(f"non-finite state at step {n_steps}")
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
            TF32_LOCK.release()
        return _finish(
            ctx, torch,
            cached["x_a"] if n_steps % 2 == 0 else cached["x_b"], n, batch,
            cached["bool"], cached["spin"], n_steps, "max_steps",
            cached["bad"],
        )

    Jt, crow, col, values = _csr_device_parts(
        torch, ctx.J, np_dtype, torch_dtype, device
    )
    h_t = torch.as_tensor(
        ctx.h.astype(np_dtype, copy=False), dtype=torch_dtype, device=device
    ).contiguous()
    h_col = h_t.view(n, 1)
    x = torch.as_tensor(
        ctx.x0.astype(np_dtype, copy=False), dtype=torch_dtype, device=device
    ).contiguous().clone()
    y = torch.as_tensor(
        ctx.y0.astype(np_dtype, copy=False), dtype=torch_dtype, device=device
    ).contiguous().clone()
    if not bool(torch.isfinite(x).all().item()) or not bool(torch.isfinite(y).all().item()):
        raise_nonfinite("initial state contains NaN or Inf")

    fused = operator == "sparse_gpu_fused"
    use_triton = bool(fused and batch == 1 and not asb)
    x_b = torch.empty_like(x) if use_triton else None
    p = (
        torch.ones((n, batch), dtype=torch_dtype, device=device)
        if per_spin else torch.zeros((1, 1), dtype=torch_dtype, device=device)
    )
    y_prev = torch.empty((n, batch), dtype=torch_dtype, device=device) if heated else torch.empty((n, 1), dtype=torch_dtype, device=device)
    spin_f = torch.empty((n, batch), dtype=torch_dtype, device=device)
    bool_buf = torch.empty((n, batch), dtype=torch.bool, device=device)
    spin_i8_buf = torch.empty((n, batch), dtype=torch.int8, device=device)
    bad_flag = torch.zeros((), dtype=torch.int32 if use_triton else torch.bool, device=device)
    if use_triton:
        u = field = tmp = abs_buf = mask_a = mask_b = None
        one_buf = tau_buf = None
        act_bufs = None
        fin_buf = fin_tmp = finite_scalar = None
    else:
        u = torch.empty((n, batch), dtype=torch_dtype, device=device)
        field = torch.empty_like(u)
        tmp = torch.empty_like(u)
        asb_tmp2 = torch.empty_like(u) if asb else None
        abs_buf = torch.empty_like(u)
        mask_a = torch.empty((n, batch), dtype=torch.bool, device=device)
        mask_b = torch.empty_like(mask_a)
        one_buf = torch.ones((), dtype=torch_dtype, device=device)
        tau_buf = torch.zeros((), dtype=torch_dtype, device=device)
        act_bufs = {"abs": abs_buf, "mask_a": mask_a, "mask_b": mask_b, "tau": tau_buf}
        if act == ACT_LOG:
            act_bufs["log"] = torch.empty_like(u)
            act_bufs["scale"] = torch.empty_like(u)
        elif act == ACT_UNIFORM:
            act_bufs["scale"] = torch.empty_like(u)
            act_bufs["quant"] = torch.empty_like(u)
        fin_buf = torch.empty_like(bool_buf)
        fin_tmp = torch.empty_like(bool_buf)
        finite_scalar = torch.empty((), dtype=torch.bool, device=device)

    tau_sched, pump_sched, remaining_sched = _step_schedules(
        torch, device, torch_dtype, act, n_steps
    )
    block_tau = torch.empty(period, dtype=torch_dtype, device=device)
    block_pump = torch.empty(period, dtype=torch_dtype, device=device)
    block_remaining = torch.empty(period, dtype=torch_dtype, device=device)
    block_step = torch.empty(period, dtype=torch.int64, device=device)
    step_schedule = torch.arange(n_steps, dtype=torch.int64, device=device)
    eager_step = torch.empty((), dtype=torch.int64, device=device)
    kernel = build_kernel() if use_triton else None
    tensors = {
        "n": n, "indptr": crow, "indices": col, "data": values, "h": h_t,
        "x_a": x[:, 0], "x_b": x_b[:, 0], "y": y[:, 0], "p": p[:, 0],
        "y_prev": y_prev[:, 0], "bad_flag": bad_flag, "tau": tau_sched,
    } if use_triton else None
    scalars = {
        "dt": dt, "c0": c0, "delta": delta, "A": A, "gamma": gamma,
        "act": act, "threshold": threshold,
    }
    prepared = None

    def asb_step(p_k):
        _asb_substeps(
            torch, x, y, tmp, asb_tmp2, p_k, asb_K, delta, asb_dm, asb_M
        )
        field.copy_(torch.sparse.mm(Jt, x))
        field.add_(h_col)
        y.add_(field, alpha=c0 * dt)
        _finite_check_into(
            torch, (field, y, x), fin_buf, fin_tmp, finite_scalar, bad_flag
        )

    def graph_step(offset):
        if asb:
            asb_step(block_pump[offset])
            return
        if heated and not use_triton:
            y_prev.copy_(y)
        if not use_triton:
            _gpu_activation_scheduled(
                torch, x, u, offset, block_tau, act, threshold, act_bufs
            )
        if use_triton:
            fused_csr_step(
                torch, kernel, tensors, block_step[offset], n_steps, scalars,
                per_spin, heated, prepared=prepared,
            )
        else:
            field.copy_(torch.sparse.mm(Jt, u))
            field.add_(h_col)
            _gpu_epilogue(
                torch, x, y, field, p, block_pump[offset], n_steps,
                dt, c0, delta, A, gamma, per_spin, heated, y_prev, tmp,
                abs_buf, mask_a, one_buf, fin_buf, fin_tmp, finite_scalar, bad_flag,
                remaining=block_remaining[offset],
            )

    TF32_LOCK.acquire()
    old_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    try:
        torch.backends.cuda.matmul.allow_tf32 = bool(ctx.tf32)
        graph = None
        cache = (
            _SPARSE_GRAPH_CACHE.get(graph_key)
            if use_triton and early is None and ctx.timeout_s is None
            else None
        )
        if cache is not None:
            cache["indptr"].copy_(crow)
            cache["indices"].copy_(col)
            cache["data"].copy_(values)
            cache["h"].copy_(h_t)
            cache["x_a"].copy_(x)
            cache["x_b"].zero_()
            cache["y"].copy_(y)
            cache["p"].fill_(1.0) if per_spin else None
            cache["tau"].copy_(tau_sched)
            cache["block_step"].copy_(step_schedule[:period])
            cache["bad"].zero_()
            graph = cache["graph"]
            crow, col, values = cache["indptr"], cache["indices"], cache["data"]
            h_t, x, y, p = cache["h"], cache["x_a"], cache["y"], cache["p"]
            x_b = cache["x_b"]
            tau_sched = cache["tau"]
            block_step = cache["block_step"]
            bad_flag = cache["bad"]
            Jt = cache["Jt"]
        if graph is None and n_steps >= period:
            block_tau.copy_(tau_sched[:period])
            block_pump.copy_(pump_sched[:period])
            block_remaining.copy_(remaining_sched[:period])
            block_step.copy_(step_schedule[:period])
            if use_triton:
                prepared = fused_csr_step(
                    torch, kernel, tensors, block_step[0], n_steps, scalars,
                    per_spin, heated, warm=True,
                )
            else:
                saved_x, saved_y, saved_p = x.clone(), y.clone(), p.clone()
                graph_step(0)
                torch.cuda.synchronize()
                x.copy_(saved_x)
                y.copy_(saved_y)
                p.copy_(saved_p)
                bad_flag.zero_()
            graph = _capture_block_graph(torch, period, graph_step)
            if use_triton and early is None and ctx.timeout_s is None:
                _SPARSE_GRAPH_CACHE.clear()
                _SPARSE_GRAPH_CACHE[graph_key] = {
                    "graph": graph, "Jt": Jt,
                    "indptr": crow, "indices": col, "data": values,
                    "h": h_t, "x_a": x, "x_b": x_b, "y": y, "p": p,
                    "tau": tau_sched, "block_step": block_step,
                    "bad": bad_flag, "bool": bool_buf, "spin": spin_i8_buf,
                    "step_schedule": step_schedule, "eager_step": eager_step,
                    "kernel": kernel, "tensors": tensors, "scalars": scalars,
                    "keepalive": (
                        Jt, crow, col, values, h_t, h_col, x, x_b, y,
                        p, y_prev, spin_f, bool_buf, spin_i8_buf, bad_flag,
                        tau_sched, pump_sched, remaining_sched,
                        block_tau, block_pump, block_remaining, block_step,
                        step_schedule, eager_step,
                    ),
                }
    except BaseException:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        TF32_LOCK.release()
        raise
    status = "max_steps"
    steps_run = 0
    try:
        k = 1
        while k <= n_steps:
            k_end = min(k + period - 1, n_steps)
            if graph is not None and k_end - k + 1 == period:
                block_tau.copy_(tau_sched[k - 1 : k_end])
                block_pump.copy_(pump_sched[k - 1 : k_end])
                block_remaining.copy_(remaining_sched[k - 1 : k_end])
                block_step.copy_(step_schedule[k - 1 : k_end])
                graph.replay()
                steps_run = k_end
            else:
                for kk in range(k, k_end + 1):
                    steps_run = kk - 1
                    if heated and not use_triton:
                        y_prev.copy_(y)
                    if not use_triton:
                        _gpu_activation(torch, x, u, kk, n_steps, act, threshold, act_bufs)
                    if use_triton:
                        eager_step.fill_(kk - 1)
                        fused_csr_step(torch, kernel, tensors, eager_step, n_steps, scalars, per_spin, heated)
                    elif asb:
                        asb_step(kk / float(n_steps))
                    else:
                        field.copy_(torch.sparse.mm(Jt, u))
                        field.add_(h_col)
                        _gpu_epilogue(
                            torch, x, y, field, p, kk, n_steps, dt, c0, delta, A, gamma,
                            per_spin, heated, y_prev, tmp, abs_buf, mask_a, one_buf,
                            fin_buf, fin_tmp, finite_scalar, bad_flag,
                        )
                    steps_run = kk
            if early is not None or ctx.timeout_s is not None:
                if bool(bad_flag.item()):
                    raise_nonfinite(
                        f"non-finite state or coupling field at step {steps_run}"
                    )
                if (
                    not bool(torch.isfinite(x).all().item())
                    or not bool(torch.isfinite(y).all().item())
                ):
                    raise_nonfinite(f"non-finite state at step {steps_run}")
            if _timed_out(ctx, k_end, n_steps):
                status = "timeout"
                break
            if early_stop_due(early, k_end):
                energies = _gpu_energies_sparse(torch, Jt, h_t, x, n, batch, spin_f, bool_buf)
                e_prev, streak, stop = early_stop_update(energies, e_prev, streak, early)
                if stop and k_end < n_steps:
                    status = "converged"
                    break
            k = k_end + 1
    except KeyboardInterrupt:
        torch.cuda.synchronize()
        if steps_run >= 1:
            status = "interrupted"
        else:
            raise
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        TF32_LOCK.release()

    final_x = x if (not use_triton or steps_run % 2 == 0) else x_b
    return _finish(
        ctx, torch, final_x, n, batch, bool_buf, spin_i8_buf, steps_run, status,
        bad_flag,
    )
