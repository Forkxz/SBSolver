"""Sparse GPU backend with zero-copy CSR, Triton fusion, and graph blocks."""

from __future__ import annotations

import threading
import warnings
from weakref import ref

import numpy as np

from .protocol import (
    ACT_LOG,
    ACT_SIGN,
    ACT_UNIFORM,
    TF32_LOCK,
    activation_code,
    canonical_energies,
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
    _cuda_matmul_precision,
    _finish,
    _finite_check_into,
    _full_diag_payload,
    _gpu_activation,
    _gpu_activation_scheduled,
    _gpu_epilogue,
    _gpu_spins_numpy,
    _import_torch,
    _numpy_dtype,
    _opt_diag_payload,
    _opt_trace_record,
    _step_schedules,
    _timed_out,
    _torch_dtype,
)
from .protocol import raise_configuration
from .kernels.sparse_gpu import (
    build_energy_kernel,
    build_event_kernel,
    build_kernel,
    build_options_kernels,
    fused_available,
    fused_csr_step,
)

_SPARSE_GRAPH_CACHE = {}
_EVENT_WORKSPACE = threading.local()
_LOW_GRAPH_WORKSPACE = threading.local()
_LOW_CSR_WORKSPACE = threading.local()
_FP32_FULL_WORKSPACE = threading.local()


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


# ---------------------------------------------------------------------------
# dsb option states (incremental / freeze / both) on sparse GPU; no densify
# ---------------------------------------------------------------------------


def _encode_event_edges(J, h, dtype, batch):
    """Encode exactly, proving the mailbox bounds even for directed inputs."""
    n = int(J.shape[0])
    pack_limit = 32767
    index_limit = np.iinfo(np.int32).max - 32
    if n * batch > index_limit or J.nnz > index_limit:
        return None
    if not np.max(np.abs(h), initial=0.0) <= np.finfo(dtype).max * 0.5:
        return None
    cache_encoding = J.nnz >= 65536
    cached = getattr(_EVENT_WORKSPACE, "encoding", None) if cache_encoding else None
    if cached is not None:
        rows, cols, values, result = cached
        if (
            J.indptr.dtype == rows.dtype and J.indices.dtype == cols.dtype
            and J.data.dtype == values.dtype
            and np.array_equal(J.indptr, rows) and np.array_equal(J.indices, cols)
            and np.array_equal(J.data, values)
        ):
            return result
    if not np.max(np.abs(J.data), initial=0.0) <= pack_limit * 0.5:
        return None
    doubled = 2.0 * J.data
    q = doubled.astype(np.int16)
    if not np.array_equal(q, doubled):
        return None
    abs_q = np.abs(q)
    max_q = int(np.max(abs_q, initial=0))
    if int(np.max(np.diff(J.indptr), initial=0)) * max_q > pack_limit:
        return None
    if J.nnz * max_q > pack_limit:
        incoming_abs_q = np.bincount(J.indices, weights=abs_q, minlength=n)
        if np.max(incoming_abs_q) > pack_limit:
            return None

    # The row dot is bounded by |q|/2 and changes by incoming |q|, so
    # coupling-only field updates remain exact even in float32. The positive
    # half-integer quantum also bounds the nonzero event count by incoming |q|.
    bits = max(1, (n - 1).bit_length())
    if max_q < 1 << (31 - bits):
        packed = q.astype(np.int32)
        np.left_shift(packed, bits, out=packed)
        np.bitwise_or(packed, J.indices.astype(np.int32, copy=False), out=packed)
        result = packed, bits
    else:
        result = q, 0
    if cache_encoding:
        # A single bounded entry owns its inputs, and proves equality by
        # value before reusing the sorted-row structure and checked encoding.
        _EVENT_WORKSPACE.encoding = (J.indptr.copy(), J.indices.copy(), J.data.copy(), result)
    return result


class _EventWorkspace:
    """Single graph and private CUDA buffers reused by this calling thread."""

    def __init__(self, torch, device, key, n, batch, nnz, dtype, n_steps, bits):
        self.key = key
        self.graph = None
        self.encoding = None
        shape = (n, batch)
        self.rows = torch.empty(n + 1, dtype=torch.int32, device=device)
        self.edges = torch.empty(nnz, dtype=torch.int32 if bits else torch.int16, device=device)
        self.cols = self.edges if bits else torch.empty(nnz, dtype=torch.int32, device=device)
        self.x = tuple(torch.empty(shape, dtype=dtype, device=device) for _ in range(2))
        self.y = torch.empty_like(self.x[0])
        self.hold = torch.empty_like(self.y)
        self.h = torch.empty(n, dtype=dtype, device=device)
        self.inbox = tuple(torch.empty(shape, dtype=torch.int32, device=device) for _ in range(2))
        self.skip = torch.empty(shape, dtype=torch.bool, device=device)
        self.spins = torch.empty(shape, dtype=torch.int8, device=device)
        self.base = torch.empty((), dtype=torch.int64, device=device)
        self.bad = torch.empty((), dtype=torch.int32, device=device)
        self.pumps = torch.empty(n_steps, dtype=dtype, device=device)
        self.factors = torch.empty(3, dtype=dtype, device=device)

    def reset(self, torch, ctx, encoded, delta, dt, c0, n_steps):
        edges, bits = encoded
        factors = np.asarray((c0, dt, delta * dt), dtype=ctx.dtype)
        pumps = -(delta - np.arange(1, n_steps + 1, dtype=np.float64) / n_steps)
        uploads = (
            (self.x[0], ctx.x0),
            (self.y, ctx.y0), (self.h, ctx.h), (self.factors, factors), (self.pumps, pumps),
        )
        if self.encoding is not encoded:
            # Only the full host-content proof can return the same private
            # encoding. Invalidate before transfers in case they are interrupted.
            self.encoding = None
            uploads += ((self.rows, ctx.J.indptr), (self.edges, edges))
            if not bits:
                uploads += ((self.cols, ctx.J.indices),)
        with warnings.catch_warnings():
            # Read-only input arrays are used only as the source of a copy.
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            for device_tensor, host_array in uploads:
                device_tensor.copy_(torch.from_numpy(host_array))
        self.encoding = encoded
        self.bad.zero_()
        self.base.zero_()
        self.inbox[0].zero_()
        self.inbox[1].zero_()
        if ctx.freeze_wall_spins:
            self.skip.zero_()
        # Step zero computes every resident field from the uploaded x and
        # overwrites the other position buffer, independent of prior calls.


def _event_edge_tile(n, nnz):
    """Use more edge lanes when each source owns a long CSR row."""
    return 32 if nnz >= 24 * n else 1


def _run_event_options(ctx, torch, n, batch, dtype, encoded, delta, dt, c0):
    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.current_stream(device).cuda_stream
    n_steps = int(ctx.n_steps)
    incremental = bool(ctx.incremental)
    freeze = bool(ctx.freeze_wall_spins)
    _, bits = encoded
    edge_tile = _event_edge_tile(n, ctx.J.nnz)
    key = (device, stream, n, batch, ctx.J.nnz, dtype, n_steps, bits, incremental, freeze, edge_tile)
    work = getattr(_EVENT_WORKSPACE, "work", None)
    if work is None or work.key != key:
        work = _EventWorkspace(torch, device, key, n, batch, ctx.J.nnz, dtype, n_steps, bits)

    kernel = build_event_kernel()
    block = 32 // edge_tile
    grid = ((n * batch + block - 1) // block,)
    flags = dict(
        N=n, B=batch, BLOCK=block, BITS=bits, EDGE_TILE=edge_tile, INC=incremental, FREEZE=freeze,
        num_warps=1, enable_fp_fusion=False,
    )

    def launch(offset):
        a, b = offset % 2, 1 - offset % 2
        kernel[grid](
            work.rows, work.edges, work.cols, work.x[a], work.x[b], work.y,
            work.hold, work.h, work.skip, work.inbox[a], work.inbox[b],
            work.pumps, work.factors, work.base, work.bad, offset, **flags,
        )

    block_steps = 40
    steps_run = 0
    replay_started = False
    status = "max_steps"
    try:
        work.reset(torch, ctx, encoded, delta, dt, c0, n_steps)
        if work.graph is None:
            # Warm both buffer orders by advancing two real steps. Capture
            # itself doesn't advance state, and later solves start at zero.
            launch(0)
            steps_run = 1
            launch(1)
            steps_run = 2
            work.base.fill_(steps_run)

            def capture_step(offset):
                launch(offset)
                if offset == block_steps - 1:
                    work.base.add_(block_steps)

            work.graph = _capture_block_graph(torch, block_steps, capture_step)
            _EVENT_WORKSPACE.work = work

        while steps_run + block_steps <= n_steps:
            replay_started = True
            work.graph.replay()
            steps_run += block_steps
        graph_end = steps_run
        for offset in range(n_steps - graph_end):
            launch(offset)
            steps_run += 1
    except KeyboardInterrupt:
        torch.cuda.current_stream(device).synchronize()
        if replay_started:
            steps_run = max(steps_run, int(work.base.item()))
        if not steps_run:
            raise
        status = "interrupted"

    # Unobserved final pending events need not be applied: the integer and
    # bias bounds cover their final maintained field, and finalization uses x.
    return _finish(
        ctx, torch, work.x[steps_run % 2], n, batch, work.skip, work.spins,
        steps_run, status, work.bad,
    )


def _incoming_edges(torch, J, crow, col, np_dtype, *, packed=None):
    """Use symmetric CSR directly, or index the original directed entries."""
    degrees = np.diff(J.indptr)
    rows = np.repeat(np.arange(J.shape[0], dtype=np.int32), degrees)
    # Stable order gives each destination its sources in CSR row order.
    edges = np.argsort(J.indices, kind="stable")
    sources = rows[edges]
    incoming_degrees = np.bincount(J.indices, minlength=J.shape[0])
    same_layout = np.array_equal(incoming_degrees, degrees) and np.array_equal(
        sources, J.indices
    )
    data = J.data.astype(np_dtype, copy=False) if packed is None else packed
    if same_layout and np.array_equal(data, data[edges]):
        return (crow, col, col), True, rows
    device = crow.device
    edge_t = torch.as_tensor(edges, dtype=torch.int32, device=device)
    if same_layout:
        return (crow, col, edge_t), False, rows
    offsets = np.empty(J.shape[0] + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(incoming_degrees, out=offsets[1:])
    return (
        torch.as_tensor(offsets, device=device),
        torch.as_tensor(sources, device=device),
        edge_t,
    ), False, rows


def _torch_option_step(
    torch, x, y, hold, h, skip, bad, counts, step, scalars, sparse,
    incremental, freeze, diagnostics,
):
    """Fixed-size PyTorch GPU implementation for installations without Triton."""
    pump, c0, dt, position_dt = scalars
    crow, col, weights, incoming, incoming_weights, rows, edge_offsets = sparse
    in_rows, sources, _ = incoming
    field = hold + h if incremental else hold
    y_ext = y + (x * pump + field * c0) * dt
    x_ext = x + y_ext * position_dt
    positive = x_ext > 1.0
    negative = x_ext < -1.0
    outside = positive | negative
    x_next = torch.where(outside, torch.where(positive, 1.0, -1.0), x_ext).to(x.dtype)
    y_next = torch.where(outside, 0.0, y_ext).to(y.dtype)
    valid = torch.isfinite(field) & torch.isfinite(x_ext) & torch.isfinite(y_ext)
    valid &= torch.isfinite(y_next)
    if freeze:
        active = ~skip
        if diagnostics:
            counts[step, 2] = skip.sum()
        same_wall = ((positive & (x == 1.0)) | (negative & (x == -1.0))) & (y == 0.0)
        skip.logical_or_(active & same_wall)
        x_next = torch.where(active, x_next, x)
        y_next = torch.where(active, y_next, y)
        valid |= ~active
    bad.bitwise_or_((~valid.all()).to(bad.dtype))
    y.copy_(y_next)

    positive_next = x_next >= 0.0
    flipped = positive_next != (x >= 0.0)
    if diagnostics:
        counts[step, 0] = flipped.sum()
    # One trajectory at a time keeps temporary storage linear in the CSR size.
    for b in range(x.shape[1]):
        signed_delta = torch.where(
            flipped[:, b], torch.where(positive_next[:, b], 2.0, -2.0), 0.0
        ).to(hold.dtype)
        changes = signed_delta[sources]
        incident = (changes != 0.0) & (incoming_weights != 0.0)
        if diagnostics:
            counts[step, 1].add_(incident.sum())
        if freeze:
            affected = torch.segment_reduce(
                incident.to(weights.dtype), "sum", offsets=in_rows, unsafe=True
            ) > 0
            skip[:, b].logical_and_(~affected)
        if incremental:
            update = torch.segment_reduce(
                incoming_weights * changes, "sum", offsets=in_rows, unsafe=True
            )
            hold[:, b].add_(update)
        else:
            # Pack dirty-row entries into a fixed-size buffer. The per-row
            # segment lengths exclude clean rows, including the all-clean case.
            dirty_entry = affected[rows]
            prefix = dirty_entry.cumsum(0)
            positions = torch.where(dirty_entry, prefix - 1, edge_offsets)
            packed = weights.new_empty(2 * weights.numel())
            signed = torch.where(positive_next[col, b], weights, -weights)
            packed.scatter_(0, positions, signed)
            lengths = torch.where(affected, crow[1:] - crow[:-1], 0)
            new_field = torch.segment_reduce(
                packed, "sum", lengths=lengths, unsafe=True
            )
            hold[:, b].copy_(torch.where(affected, new_field + h[:, 0], hold[:, b]))
            if diagnostics:
                counts[step, 3].add_(affected.sum())
    total = hold + h if incremental else hold
    bad.bitwise_or_((~torch.isfinite(total).all()).to(bad.dtype))
    return x_next


def _run_sparse_options(ctx, torch, dtype_name, n, batch):
    from ..options import accumulator_dtype, assert_pump_monotonic

    n_steps = int(ctx.n_steps)
    assert_pump_monotonic(n_steps)
    incremental = bool(ctx.incremental)
    freeze = bool(ctx.freeze_wall_spins)
    diagnostics = bool(ctx.diagnostics)
    trace = ctx.trace_capture
    np_dtype = _numpy_dtype(dtype_name)
    torch_dtype = _torch_dtype(torch, dtype_name)
    acc_name = accumulator_dtype("sparse", "gpu", dtype_name)
    if acc_name not in ("float32", "float64"):
        acc_name = dtype_name
    acc_torch = _torch_dtype(torch, acc_name)
    device = torch.device("cuda")
    if ctx.variant.activation != "sign" or bool(ctx.variant.heating):
        raise_configuration(
            "sparse_gpu option operators require dsb sign activation",
            remedy="use variant='dsb'",
        )
    delta = float(ctx.variant.delta)
    dt = float(ctx.dt)
    c0 = float(ctx.c0)
    guard_update_scalars(dtype_name, dt, c0, delta, float(ctx.variant.gamma))
    early, period, timeout_s, e_prev, streak = _common_loop_state(ctx)

    J = ctx.J
    if (
        n_steps >= 128 and not diagnostics and trace is None and early is None
        and timeout_s is None and acc_torch == torch_dtype and fused_available()
    ):
        encoded = _encode_event_edges(J, ctx.h, np_dtype, batch)
        if encoded is not None:
            return _run_event_options(ctx, torch, n, batch, torch_dtype, encoded, delta, dt, c0)

    Jt, crow, col, values = _csr_device_parts(torch, J, np_dtype, torch_dtype, device)
    h_t = torch.as_tensor(
        ctx.h.astype(np_dtype, copy=False), dtype=torch_dtype, device=device
    ).contiguous()
    h = h_t.to(acc_torch).view(n, 1)
    weights = values.to(acc_torch)
    J_acc = Jt
    if acc_torch != torch_dtype:
        with torch.sparse.check_sparse_tensor_invariants(False):
            J_acc = torch.sparse_csr_tensor(crow, col, weights, size=J.shape)
    x = torch.as_tensor(
        ctx.x0.astype(np_dtype, copy=False), dtype=torch_dtype, device=device
    ).contiguous().clone()
    y = torch.as_tensor(
        ctx.y0.astype(np_dtype, copy=False), dtype=torch_dtype, device=device
    ).contiguous().clone()
    if not bool((torch.isfinite(x).all() & torch.isfinite(y).all()).item()):
        raise_nonfinite("initial state contains NaN or Inf")

    spin = torch.where(x >= 0.0, 1.0, -1.0).to(acc_torch)
    hold = torch.sparse.mm(J_acc, spin).contiguous()
    if not incremental:
        hold.add_(h)
    initial_field = hold + h if incremental else hold
    if not bool(torch.isfinite(initial_field).all().item()):
        raise_nonfinite("non-finite initial local field")
    del initial_field, spin
    incoming, direct, rows = _incoming_edges(torch, J, crow, col, np_dtype)
    skip = torch.zeros((n, batch), dtype=torch.bool, device=device)
    bad = torch.zeros((), dtype=torch.int32, device=device)
    counts = (
        torch.zeros((n_steps, 4), dtype=torch.int64, device=device)
        if diagnostics else bad
    )
    bool_buf = torch.empty_like(skip)
    spin_i8_buf = torch.empty((n, batch), dtype=torch.int8, device=device)
    spin_f = torch.empty_like(x)

    use_triton = fused_available()
    if use_triton:
        advance, propagate = build_options_kernels()
        block = 128
        grid = ((n * batch + block - 1) // block,)
        flags = dict(
            N=n, B=batch, BLOCK=block, INCREMENTAL=incremental,
            FREEZE=freeze, DIAG=diagnostics, num_warps=4, enable_fp_fusion=False,
        )
        # Device scalars retain float64 parameter rounding. A Python float
        # passed directly as a Triton launch argument would narrow to float32.
        pumps = torch.as_tensor(
            -(delta - np.arange(1, n_steps + 1, dtype=np.float64) / n_steps),
            dtype=torch_dtype, device=device,
        )
        pump_base = torch.zeros((), dtype=torch.int64, device=device)
        factors = torch.tensor((c0, dt, delta * dt), dtype=acc_torch, device=device)
        flips = torch.empty_like(spin_i8_buf)
        x_next = torch.empty_like(x)

        def triton_step(current, next_position, step):
            advance[grid](
                current, next_position, y, hold, h, pumps, pump_base, factors,
                skip, flips, bad, counts, step, **flags,
            )
            propagate[grid](
                crow, col, weights, *incoming, next_position, hold, h, skip,
                flips, bad, counts, step, DIRECT=direct, **flags,
            )
    else:
        incoming_weights = weights if direct else weights[incoming[2]]
        edge_offsets = None
        if not incremental:
            rows = torch.as_tensor(rows, device=device)
            edge_offsets = torch.arange(
                J.nnz, 2 * J.nnz, dtype=torch.int64, device=device,
            )
        sparse = crow, col, weights, incoming, incoming_weights, rows, edge_offsets

    steps_run = 0
    committed = (x, steps_run)
    replay_end = 0
    replay_position = None
    status = "max_steps"
    try:
        if (
            use_triton and n_steps >= 128 and not diagnostics and trace is None
            and early is None and timeout_s is None
        ):
            # The first two real steps warm both position-buffer directions.
            # An even replay length then leaves each block in the same buffer.
            block_steps = 20
            for step in range(2):
                triton_step(x, x_next, step)
                committed = (x_next, step + 1)
                x, x_next = x_next, x
            steps_run = 2
            pump_base.fill_(steps_run)
            replay_position = x

            def capture_step(offset):
                current, next_position = (x_next, x) if offset % 2 else (x, x_next)
                triton_step(current, next_position, offset)
                if offset == block_steps - 1:
                    # Advance the schedule only after this whole block executes.
                    pump_base.add_(block_steps)

            graph = _capture_block_graph(torch, block_steps, capture_step)
            while steps_run + block_steps <= n_steps:
                graph.replay()
                steps_run += block_steps
                committed = (x, steps_run)
            replay_end = steps_run

        for kk in range(steps_run + 1, n_steps + 1):
            step = kk - 1
            if use_triton:
                triton_step(x, x_next, step - replay_end)
                committed = (x_next, kk)
                x, x_next = x_next, x
            else:
                scalars = (-(delta - kk / n_steps), c0, dt, delta * dt)
                x = _torch_option_step(
                    torch, x, y, hold, h, skip, bad, counts, step, scalars,
                    sparse, incremental, freeze, diagnostics,
                )
                committed = (x, kk)
            steps_run = kk
            if trace is not None:
                total_field = hold + h if incremental else hold
                _opt_trace_record(ctx, torch, step, x, y, total_field, skip, n, batch)

            check_early = early_stop_due(early, kk)
            check_timeout = timeout_s is not None and kk % period == 0
            if check_early or check_timeout:
                if bool(bad.item()):
                    raise_nonfinite(f"non-finite state or coupling field at step {kk}")
            if check_timeout and _timed_out(ctx, kk, n_steps):
                status = "timeout"
                break
            if check_early:
                energies = _gpu_energies_sparse(
                    torch, Jt, h_t, x, n, batch, spin_f, bool_buf
                )
                e_prev, streak, stop = early_stop_update(energies, e_prev, streak, early)
                if stop and kk < n_steps:
                    status = "converged"
                    break
    except KeyboardInterrupt:
        torch.cuda.synchronize()
        x, steps_run = committed
        if replay_position is not None:
            # A signal can arrive after replay enqueues but before Python
            # records the block. The final graph node marks that commit.
            device_steps = int(pump_base.item())
            if device_steps > steps_run:
                x, steps_run = replay_position, device_steps
        if steps_run < 1:
            raise
        status = "interrupted"

    diag_payload = None
    if diagnostics:
        host_counts = counts[:steps_run].cpu().numpy()
        touched, skipped, recomputed = host_counts[:, 1:].sum(axis=0)
        diag_payload = _opt_diag_payload(
            ctx, host_counts[:, 0], steps_run, touched, skipped, recomputed, True,
        )
    return _finish(
        ctx, torch, x, n, batch, bool_buf, spin_i8_buf, steps_run, status, bad,
        diagnostics=diag_payload,
    )


def _packed_csr_values(J, int8):
    """Pack real CSR values once; do not construct a wider CUDA sparse matrix."""
    data = J.data
    if int8:
        magnitude = float(np.max(np.abs(data), initial=0.0))
        if not np.isfinite(magnitude):
            raise_nonfinite("non-finite INT8 coupling coefficient")
        scale = magnitude / 127.0 if magnitude else 1.0
        scaled = np.divide(data, scale, dtype=np.float64)
        np.rint(scaled, out=scaled)
        np.clip(scaled, -127.0, 127.0, out=scaled)
        return scaled.astype(np.int8), scale
    with np.errstate(over="ignore", invalid="ignore"):
        packed = data.astype(np.float16, copy=False)
    if not np.isfinite(packed).all():
        raise_nonfinite("coupling coefficients are not representable in float16")
    return packed, 1.0


def _low_csr_parts(torch, J, device, int8, options, cache_key):
    """Keep one checked packed input, never cache a mutable CSR by identity."""
    arrays = J.indptr, J.indices, J.data
    can_cache = cache_key is not None and not any(a.flags.writeable for a in arrays)
    if can_cache:
        stored = getattr(_LOW_CSR_WORKSPACE, "entry", None)
        if stored is not None:
            prior_key, references, copies, parts = stored
            if (
                prior_key == cache_key and references[0]() is J
                and all(r() is a for r, a in zip(references[1:], arrays))
                and all(np.array_equal(a, old) for a, old in zip(arrays, copies))
            ):
                return parts

    packed, scale = _packed_csr_values(J, int8)
    degree = int(np.max(np.diff(J.indptr), initial=0))
    q_max = 127 if int8 and np.any(packed) else 0
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
        rows = torch.as_tensor(J.indptr, dtype=torch.int32, device=device)
        cols = torch.as_tensor(J.indices, dtype=torch.int32, device=device)
        weights = torch.as_tensor(packed, device=device)
    scale_t = torch.tensor(scale, dtype=torch.float64, device=device)
    outgoing, direct = None, False
    exact_bound = None
    if options:
        outgoing, direct, _ = _incoming_edges(torch, J, rows, cols, None, packed=packed)
        if cache_key is not None and direct and int8:
            # Bound both the signed delta and the unsigned wake count.
            max_mail = degree * q_max
            if max_mail <= 32767:
                exact_bound = scale * max_mail
        elif cache_key is not None and direct:
            # Every partial sum and resident update must be exactly
            # representable in half for a half-integer mailbox.
            doubled = 2.0 * packed.astype(np.float32)
            max_mail = degree * float(np.max(np.abs(doubled), initial=0.0))
            if max_mail <= 2048 and np.array_equal(doubled, np.rint(doubled)):
                exact_bound = 0.5 * max_mail
    parts = (rows, cols, weights, scale_t, scale, degree, q_max, outgoing, direct, exact_bound)
    if can_cache:
        references = (ref(J), *(ref(a) for a in arrays))
        copies = tuple(a.copy() for a in arrays)
        _LOW_CSR_WORKSPACE.entry = cache_key, references, copies, parts
    return parts


def _low_graph_entry(key, resets, scratch):
    cached = getattr(_LOW_GRAPH_WORKSPACE, "entry", None)
    if cached is None or cached[0] != key:
        return None, resets, scratch
    _, graph, cached_resets, cached_scratch = cached
    for dst, src in zip(cached_resets, resets):
        if dst is not src:
            dst.copy_(src)
    return graph, cached_resets, cached_scratch


def _run_sparse_low(ctx, torch, dtype_name, n, batch):
    """Operate directly on packed CSR with half state and deterministic events."""
    from .kernels.sparse_gpu_low import build_low_kernels

    if not fused_available():
        raise_backend_unavailable(
            "packed sparse GPU precision requires CUDA Triton; install a compatible "
            'Triton build or use dtype="float32"'
        )
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device)[0] < 7:
        raise_backend_unavailable(
            "packed sparse GPU precision requires a CUDA GPU with compute capability "
            '7.0 or newer; use a newer GPU or dtype="float32"'
        )

    int8 = dtype_name == "int8"
    variant = ctx.variant
    asb = variant.name == "asb"
    act = activation_code(variant.activation)
    per_spin = pump_code(variant.pump) > 0
    discrete = ACT_SIGN <= act < ACT_UNIFORM
    incremental = bool(ctx.incremental)
    freeze = bool(ctx.freeze_wall_spins)
    options = incremental or freeze
    diagnostics = bool(ctx.diagnostics)
    trace = ctx.trace_capture
    n_steps = int(ctx.n_steps)
    early, period, timeout_s, e_prev, streak = _common_loop_state(ctx)
    dt, c0, delta, gamma = map(float, (ctx.dt, ctx.c0, variant.delta, variant.gamma))
    guard_update_scalars("float32", dt, c0, delta, gamma)
    if options:
        from ..options import assert_pump_monotonic

        assert_pump_monotonic(n_steps)

    # Row and state indices in the kernels are signed 32-bit. Leave room for
    # the tile's masked tail and row-end sentinel.
    index_limit = np.iinfo(np.int32).max - 256
    if n * batch > index_limit or ctx.J.nnz > index_limit:
        raise_configuration(
            "packed sparse GPU indexes exceed the supported int32 range",
            remedy="reduce the problem size or requested batch size",
        )
    graph_enabled = (
        n_steps >= 128 and early is None and timeout_s is None and trace is None
        and not diagnostics
    )
    stream = torch.cuda.current_stream(device).cuda_stream
    cache_key = (device, stream, dtype_name, options) if graph_enabled else None
    rows, cols, weights, scale_t, scale, degree, q_max, outgoing, direct, exact_bound = (
        _low_csr_parts(torch, ctx.J, device, int8, options, cache_key)
    )
    bound = degree * q_max * (1 if discrete else 127)
    wide = bool(bound > np.iinfo(np.int32).max)
    # Extreme scales and wide integer sums retain float64 until the single
    # half rounding; ordinary workloads avoid per-lane FP64 arithmetic.
    f32 = np.finfo(np.float32)
    scale_wide = bool(int8 and (wide or scale < f32.tiny or scale * bound > f32.max))
    with np.errstate(over="ignore", invalid="ignore"):
        host_state = [a.astype(np.float16, copy=False) for a in (ctx.h, ctx.x0, ctx.y0)]
    if not all(np.isfinite(array).all() for array in host_state):
        raise_nonfinite("bias or initial state is not representable in float16")

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
        h, x, y = (
            torch.as_tensor(a, device=device).contiguous() for a in host_state
        )
    x_next = torch.empty_like(x)
    one = torch.ones((), dtype=torch.float16, device=device)
    bad = torch.zeros((), dtype=torch.int32, device=device)
    base = torch.zeros((), dtype=torch.int64, device=device)
    bool_buf = torch.empty_like(x, dtype=torch.bool)
    spin_i8 = torch.empty_like(x, dtype=torch.int8)
    fused_event = False
    if options:
        if graph_enabled and exact_bound is not None and not scale_wide:
            max_bias = float(np.max(np.abs(host_state[0]), initial=0.0))
            # The final owed events need not be consumed: the packed field
            # bound also applies after the last sign flip.
            fused_event = exact_bound + max_bias <= float(np.finfo(np.float16).max)
        skip = torch.zeros_like(bool_buf)
        dirty = torch.zeros_like(x, dtype=torch.int32)
        flips = torch.empty_like(spin_i8)
        hold_dtype = (torch.int64 if wide else torch.int32) if int8 else torch.float16
        hold = torch.empty_like(x, dtype=hold_dtype)
    del host_state
    total = torch.empty_like(x) if trace is not None else bad

    # Keep the rational pump schedule independent of position precision and
    # precompute parameters once for the graph and eager tails.
    tau, _, remaining = _step_schedules(torch, device, torch.float32, act, n_steps)
    pump = (torch.arange(1, n_steps + 1, dtype=torch.float64, device=device) / n_steps - delta)
    schedule = torch.stack((tau, pump.to(torch.float32), remaining), dim=1).contiguous()
    dm = dt / int(variant.M) if asb else 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        host_params = np.array(
            (dt, c0, delta * dt, gamma * dt, variant.A, variant.K, dm, delta * dm),
            dtype=np.float32,
        )
    if not np.isfinite(host_params).all():
        raise_nonfinite("step parameters are not representable for half state")
    params = torch.as_tensor(host_params, device=device)
    (
        pack_activation, full_step, asb_substeps, initial_hold, option_advance,
        emit_events, settle_events, fused_events,
    ) = build_low_kernels()
    size = n * batch
    mean_degree = ctx.J.nnz / n
    edges = 2 if mean_degree < 6 else 8
    block = 16 if batch < 8 else 32
    row_grid = ((size + block - 1) // block,)
    state_grid = ((size + 127) // 128,)
    row_flags = dict(
        N=n, B=batch, BLOCK=block, EDGES=edges,
        num_warps=4 if block * edges >= 128 else 1, enable_fp_fusion=False,
    )
    state_flags = dict(
        N=n, B=batch, BLOCK=128, num_warps=4, enable_fp_fusion=False,
    )
    counts = (
        torch.zeros((n_steps, 4), dtype=torch.int64, device=device)
        if options and diagnostics else bad
    )
    graph = None
    graph_key = None
    # A captured graph cannot write into a cached immutable CSR generation.
    graph_prefix = (device, stream, dtype_name, n, batch, n_steps, id(rows))
    if fused_event:
        inbox = (torch.zeros_like(dirty), torch.zeros_like(dirty))
        edge_tile = _event_edge_tile(n, ctx.J.nnz)
        event_warps = 4 if edge_tile == 1 and batch == 1 and n >= 4096 else 1
        event_block = (32 * event_warps) // edge_tile
        event_grid = ((size + event_block - 1) // event_block,)
        graph_key = (*graph_prefix, "event", incremental, freeze, edge_tile)
        graph, resets, scratch = _low_graph_entry(
            graph_key, (rows, cols, weights, h, scale_t, x, y, schedule, params),
            (x_next, bad, base, skip, hold, inbox),
        )
        rows, cols, weights, h, scale_t, x, y, schedule, params = resets
        x_next, bad, base, skip, hold, inbox = scratch

        def reset_events():
            base.zero_()
            bad.zero_()
            skip.zero_()
            inbox[0].zero_()
            inbox[1].zero_()

        if graph is not None:
            reset_events()

        def launch(current, output, offset, step):
            a, b = offset % 2, 1 - offset % 2
            fused_events[event_grid](
                rows, cols, weights, current, output, y, hold, h, skip, inbox[a], inbox[b],
                scale_t, base, schedule, params, bad, offset, N=n, B=batch,
                BLOCK=event_block, EDGES=edge_tile, INT8=int8, INCREMENTAL=incremental,
                FREEZE=freeze, num_warps=event_warps, enable_fp_fusion=False,
            )
    elif options:
        initial_hold[row_grid](
            rows, cols, weights, x, hold, h, scale_t, total, bad, INT8=int8,
            WIDE=wide, SCALE_WIDE=scale_wide, INCREMENTAL=incremental,
            TRACE=trace is not None, STORE_HOLD=True, **row_flags,
        )

        def launch(current, output, offset, step):
            option_advance[state_grid](
                current, output, y, hold, h, scale_t, skip, flips, base, schedule, params,
                bad, counts, offset, INT8=int8, SCALE_WIDE=scale_wide, INCREMENTAL=incremental,
                FREEZE=freeze, DIAG=diagnostics, **state_flags,
            )
            emit_events[row_grid](
                *outgoing, weights, flips, hold, dirty, base, counts, offset,
                DIRECT=direct, INTEGER_DELTA=int8 and incremental, DIAG=diagnostics,
                **row_flags,
            )
            settle_events[row_grid](
                rows, cols, weights, output, flips, dirty, skip, hold, h, scale_t,
                total, bad, counts, base, offset, INT8=int8, WIDE=wide,
                SCALE_WIDE=scale_wide, INCREMENTAL=incremental, FREEZE=freeze,
                DIAG=diagnostics, TRACE=trace is not None, **row_flags,
            )
    else:
        adaptive = torch.ones_like(x) if per_spin else one
        sub_x = torch.empty_like(x) if asb else None
        need_pack = not discrete and (int8 or act != 0)
        u = torch.empty_like(x, dtype=torch.int8 if int8 else torch.float16) if need_pack else None
        outside = bool(np.max(np.abs(ctx.x0), initial=0.0) > 1.0)
        dynamic_initial = int8 and outside and not discrete and act != ACT_UNIFORM
        dynamic = int8 and (asb or dynamic_initial)
        u_abs = torch.empty_like(x) if dynamic else None
        u_max = torch.empty(batch, dtype=x.dtype, device=device) if dynamic else None
        u_real = torch.empty_like(x) if dynamic_initial and act == ACT_LOG else None
        graph_enabled &= not dynamic_initial or asb
        if graph_enabled:
            graph_key = (
                *graph_prefix, "full", act, variant.threshold, per_spin, variant.heating,
                asb, variant.M, wide, scale_wide, block, edges,
            )
            graph, resets, scratch = _low_graph_entry(
                graph_key, (rows, cols, weights, h, scale_t, x, y, schedule, params),
                (x_next, adaptive, one, bad, base, sub_x, u, u_abs, u_max, u_real),
            )
            rows, cols, weights, h, scale_t, x, y, schedule, params = resets
            x_next, adaptive, one, bad, base, sub_x, u, u_abs, u_max, u_real = scratch
            if graph is not None:
                base.zero_()
                bad.zero_()
                if per_spin:
                    adaptive.fill_(1.0)

        def launch(current, output, offset, step):
            if asb:
                asb_substeps[state_grid](
                    current, y, sub_x, base, schedule, params, bad, offset,
                    SIZE=size, BLOCK=128, SUBSTEPS=int(variant.M),
                    num_warps=4, enable_fp_fusion=False,
                )
                current = sub_x
            maximum = one
            dynamic_step = int8 and (asb or (step == 0 and dynamic_initial))
            if need_pack:
                source, pack_act = current, act
                if dynamic_step:
                    if act == ACT_LOG:
                        pack_activation[state_grid](
                            current, u_real, one, bad, SIZE=size, B=batch, BLOCK=128, ACT=act,
                            THRESHOLD=int(variant.threshold), INT8=False, DYNAMIC=False,
                            num_warps=4,
                        )
                        source, pack_act = u_real, 0
                    torch.abs(source, out=u_abs)
                    torch.amax(u_abs, dim=0, out=u_max)
                    if not asb:
                        # Use the ordinary bounded scale for columns already
                        # within the wall, regardless of other initial states.
                        u_max.clamp_min_(1.0)
                    maximum = u_max
                pack_activation[state_grid](
                    source, u, maximum, bad, SIZE=size, B=batch, BLOCK=128, ACT=pack_act,
                    THRESHOLD=int(variant.threshold), INT8=int8, DYNAMIC=dynamic_step,
                    num_warps=4,
                )
            full_step[row_grid](
                rows, cols, weights, h, scale_t, maximum, current, output, y,
                adaptive, u if need_pack else current, base, schedule, params, bad, offset,
                ACT=-1 if need_pack else act, INT8=int8, SCALED=int8 and not discrete,
                DYNAMIC=dynamic_step,
                WIDE=wide, SCALE_WIDE=scale_wide, PER_SPIN=per_spin,
                HEATED=bool(variant.heating), ASB=asb, **row_flags,
            )

    flip_counts = np.zeros(n_steps if diagnostics and not options else 1, dtype=np.int64)
    previous = torch.ge(x, 0.0) if diagnostics and not options else None
    replay_position = None
    replay_end = 0
    steps_run = 0
    committed = x
    status = "max_steps"
    try:
        if graph_enabled:
            # An even block leaves output in its input position buffer. Start
            # from step zero after compiling both directions, so a budget
            # divisible by the block size has no launch-heavy eager tail.
            block_steps = 40
            replay_position = x
            if graph is None:
                saved_x, saved_y = x.clone(), y.clone()
                launch(x, x_next, 0, 0)
                launch(x_next, x, 1, 1)
                x.copy_(saved_x)
                y.copy_(saved_y)
                bad.zero_()
                if fused_event:
                    reset_events()
                elif options:
                    skip.zero_()
                    dirty.zero_()
                    initial_hold[row_grid](
                        rows, cols, weights, x, hold, h, scale_t, total, bad, INT8=int8,
                        WIDE=wide, SCALE_WIDE=scale_wide, INCREMENTAL=incremental,
                        TRACE=False, STORE_HOLD=True, **row_flags,
                    )
                elif per_spin:
                    adaptive.fill_(1.0)

                def capture_step(offset):
                    current, output = (x_next, x) if offset % 2 else (x, x_next)
                    launch(current, output, offset, offset)
                    if offset == block_steps - 1:
                        base.add_(block_steps)

                graph = _capture_block_graph(torch, block_steps, capture_step)
                if graph_key is not None:
                    _LOW_GRAPH_WORKSPACE.entry = graph_key, graph, resets, scratch
            while steps_run + block_steps <= n_steps:
                graph.replay()
                steps_run += block_steps
            replay_end = steps_run

        for step in range(steps_run, n_steps):
            launch(x, x_next, step - replay_end, step)
            steps_run, committed = step + 1, x_next
            x, x_next = x_next, x
            if previous is not None:
                now = torch.ge(x, 0.0)
                flip_counts[step] = int((now != previous).sum().item())
                previous = now
            if trace is not None and trace.wants(step):
                if not options:
                    # Full mode has no resident field. Sample only the
                    # explicitly requested post-step sign snapshots.
                    initial_hold[row_grid](
                        rows, cols, weights, x, bad, h, scale_t, total, bad, INT8=int8,
                        WIDE=wide, SCALE_WIDE=scale_wide, INCREMENTAL=False,
                        TRACE=True, STORE_HOLD=False, **row_flags,
                    )
                _opt_trace_record(ctx, torch, step, x, y, total, skip if options else None, n, batch)
            check_early = early_stop_due(early, steps_run)
            check_timeout = timeout_s is not None and steps_run % period == 0
            if (check_early or check_timeout) and bool(bad.item()):
                raise_nonfinite(f"non-finite state or coupling field at step {steps_run}")
            if check_timeout and _timed_out(ctx, steps_run, n_steps):
                status = "timeout"
                break
            if check_early:
                # No duplicate full-precision CSR on the device. As at
                # finalization, scoring operates outside the packed solve.
                spins = _gpu_spins_numpy(torch, x, n, batch, bool_buf, spin_i8)
                energies = canonical_energies(ctx.J, ctx.h, spins)
                e_prev, streak, stop = early_stop_update(energies, e_prev, streak, early)
                if stop and steps_run < n_steps:
                    status = "converged"
                    break
    except KeyboardInterrupt:
        torch.cuda.synchronize()
        if replay_position is not None:
            graph_steps = int(base.item())
            if graph_steps > steps_run:
                steps_run, committed = graph_steps, replay_position
        if steps_run < 1:
            raise
        x = committed
        status = "interrupted"

    if diagnostics and options:
        host_counts = counts[:steps_run].cpu().numpy()
        touched, skipped, recomputed = host_counts[:, 1:].sum(axis=0)
        payload = _opt_diag_payload(
            ctx, host_counts[:, 0], steps_run, touched, skipped, recomputed, True,
        )
    else:
        payload = _full_diag_payload(ctx, flip_counts, steps_run, n)
    return _finish(
        ctx, torch, x, n, batch, bool_buf, spin_i8, steps_run, status, bad,
        diagnostics=payload,
    )


class _FP32CSRWorkspace:
    """Private CSR and state buffers for one CUDA stream and graph shape."""

    def __init__(self, torch, device, n, batch, nnz, variant, n_steps, per_spin):
        shape = (n, batch)
        self.rows = torch.empty(n + 1, dtype=torch.int32, device=device)
        self.cols = torch.empty(nnz, dtype=torch.int32, device=device)
        self.weights = torch.empty(nnz, dtype=torch.float32, device=device)
        self.h = torch.empty(n, dtype=torch.float32, device=device)
        self.x = tuple(torch.empty(shape, dtype=torch.float32, device=device) for _ in range(2))
        self.y = torch.empty_like(self.x[0])
        self.p = torch.empty_like(self.y) if per_spin else self.y
        self.bad = torch.empty((), dtype=torch.int32, device=device)
        self.base = torch.empty((), dtype=torch.int64, device=device)
        self.signs = torch.empty(shape, dtype=torch.bool, device=device)
        self.spins = torch.empty(shape, dtype=torch.int8, device=device)
        act = activation_code(variant.activation)
        if ACT_SIGN < act < ACT_UNIFORM:
            self.tau, _, _ = _step_schedules(torch, device, torch.float32, act, n_steps)
        else:
            self.tau = self.h  # the kernel eliminates the unused tau load
        self.graph = None
        self.matrix = None

    def reset(self, torch, ctx, x0, y0, per_spin, cache_matrix):
        source = ctx.J.indptr, ctx.J.indices, ctx.J.data
        uploads = ((self.h, ctx.h), (self.x[0], x0), (self.y, y0))
        same_csr = self.matrix is not None and all(
            current.dtype == old.dtype and np.array_equal(current, old)
            for current, old in zip(source, self.matrix)
        )
        if not same_csr:
            # Invalidate before enqueueing writes, including on interrupt.
            self.matrix = None
            uploads += tuple(zip((self.rows, self.cols, self.weights), source))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            for target, array in uploads:
                target.copy_(torch.from_numpy(np.ascontiguousarray(array)))
        if cache_matrix and not same_csr:
            self.matrix = tuple(array.copy() for array in source)
        if per_spin:
            self.p.fill_(1.0)
        self.bad.zero_()
        self.base.zero_()


def _fp32_csr_energy(torch, work, x, n, nnz):
    """Score a single trajectory on the resident FP32 CSR and bias."""
    # Wide rows benefit from assigning more lanes per row; short rows
    # instead use each lane for a distinct position and row pointer.
    edge_tile = 16 if nnz >= 24 * n else 1
    block = 128 // edge_tile
    blocks = (n + block - 1) // block
    partial = torch.empty((blocks, 2), dtype=torch.float64, device=x.device)
    build_energy_kernel()[(blocks,)](
        work.rows, work.cols, work.weights, work.h, x, partial, n,
        BLOCK=block, EDGE_TILE=edge_tile, num_warps=4, enable_fp_fusion=False,
    )
    coupling, bias = partial.sum(dim=0).cpu().numpy()
    energies = np.array([-0.5 * coupling - bias], dtype=np.float64)
    if not np.isfinite(energies[0]):
        raise_nonfinite("non-finite canonical energy at backend termination")
    return energies


def _run_sparse_fp32_fused(ctx, torch, n, batch):
    """Run the FP32 full operator without a separate CSR product or epilogue."""
    n_steps = int(ctx.n_steps)
    variant = ctx.variant
    act = activation_code(variant.activation)
    per_spin = pump_code(variant.pump) > 0
    heated = bool(variant.heating)
    dt, c0, delta, A, gamma = map(float, (ctx.dt, ctx.c0, variant.delta, variant.A, variant.gamma))
    guard_update_scalars("float32", dt, c0, delta, gamma)
    with np.errstate(over="ignore", invalid="ignore"):
        x0 = np.ascontiguousarray(ctx.x0, dtype=np.float32)
        y0 = np.ascontiguousarray(ctx.y0, dtype=np.float32)
        finite_scalars = np.isfinite(np.array((dt, c0, delta, A, gamma), dtype=np.float32)).all()
    if not finite_scalars:
        raise_nonfinite("step parameters are not representable in float32")
    if not (np.isfinite(x0).all() and np.isfinite(y0).all()):
        raise_nonfinite("initial state is not representable in float32")

    early, period, timeout_s, e_prev, streak = _common_loop_state(ctx)
    trace = ctx.trace_capture
    diagnostics = bool(ctx.diagnostics)
    device = torch.device("cuda", torch.cuda.current_device())
    block_steps = 40
    graph_enabled = (
        n_steps >= block_steps and early is None and timeout_s is None
        and trace is None and not diagnostics
    )
    key = (
        device, torch.cuda.current_stream(device).cuda_stream, bool(ctx.tf32),
        n, batch, ctx.J.nnz, n_steps, act, variant.threshold, per_spin, heated,
        dt, c0, delta, A, gamma,
    )
    prior = getattr(_FP32_FULL_WORKSPACE, "entry", None) if graph_enabled else None
    if prior is not None and prior[0] == key:
        work = prior[1]
    else:
        work = _FP32CSRWorkspace(
            torch, device, n, batch, ctx.J.nnz, variant, n_steps, per_spin,
        )
    work.reset(torch, ctx, x0, y0, per_spin, graph_enabled)
    kernel = build_kernel()
    block = 128
    grid = ((n * batch + block - 1) // block,)
    flags = dict(
        N=n, N_STEPS=n_steps, BATCH=batch, BLOCK=block, ACT=act,
        THRESHOLD=int(variant.threshold), DT=dt, C0=c0, DELTA=delta, A=A, GAMMA=gamma,
        PER_SPIN=per_spin, HEATED=heated, num_warps=4,
    )

    def launch(step, offset):
        a, b = step % 2, 1 - step % 2
        kernel[grid](
            work.rows, work.cols, work.weights, work.h, work.x[a], work.x[b],
            work.y, work.p, work.y, work.bad, work.base, work.tau, offset=offset,
            **flags,
        )

    if early is not None:
        with warnings.catch_warnings(), torch.sparse.check_sparse_tensor_invariants(False):
            warnings.simplefilter("ignore", UserWarning)
            Jt = torch.sparse_csr_tensor(
                work.rows, work.cols, work.weights, size=ctx.J.shape, device=device,
            )
        spin_f = torch.empty_like(work.y)
    previous = work.x[0] >= 0 if diagnostics else None
    flip_counts = np.zeros(n_steps if diagnostics else 1, dtype=np.int64)
    steps_run = 0
    replay_end = 0
    status = "max_steps"
    try:
        if graph_enabled:
            if work.graph is None:
                # Warm both pointer directions before capture, then restore
                # the original state. An even block preserves buffer parity.
                launch(0, 0)
                launch(1, 1)
                work.reset(torch, ctx, x0, y0, per_spin, True)

                def capture_step(offset):
                    launch(offset, offset)
                    if offset == block_steps - 1:
                        work.base.add_(block_steps)

                work.graph = _capture_block_graph(torch, block_steps, capture_step)
                _FP32_FULL_WORKSPACE.entry = key, work
            while steps_run + block_steps <= n_steps:
                work.graph.replay()
                steps_run += block_steps
            replay_end = steps_run

        for step in range(steps_run, n_steps):
            launch(step, step - replay_end)
            steps_run = step + 1
            current = work.x[steps_run % 2]
            if diagnostics:
                signs = current >= 0
                flip_counts[step] = int((signs != previous).sum().item())
                previous = signs
            if trace is not None and trace.wants(step):
                _opt_trace_record(ctx, torch, step, current, work.y, None, None, n, batch)
            check_early = early_stop_due(early, steps_run)
            check_timeout = timeout_s is not None and steps_run % period == 0
            if (check_early or check_timeout) and bool(work.bad.item()):
                raise_nonfinite(f"non-finite state or coupling field at step {steps_run}")
            if check_timeout and _timed_out(ctx, steps_run, n_steps):
                status = "timeout"
                break
            if check_early:
                energies = _gpu_energies_sparse(
                    torch, Jt, work.h, current, n, batch, spin_f, work.signs,
                )
                e_prev, streak, stop = early_stop_update(energies, e_prev, streak, early)
                if stop and steps_run < n_steps:
                    status = "converged"
                    break
    except KeyboardInterrupt:
        torch.cuda.synchronize()
        if graph_enabled:
            steps_run = max(steps_run, int(work.base.item()))
        if steps_run < 1:
            raise
        status = "interrupted"

    current = work.x[steps_run % 2]
    # Leave small solves on the existing CPU path; they do not amortize
    # the extra device reduction and host synchronization.
    energies = (
        _fp32_csr_energy(torch, work, current, n, ctx.J.nnz)
        if batch == 1 and n >= 65536 else None
    )
    return _finish(
        ctx, torch, current, n, batch, work.signs, work.spins,
        steps_run, status, work.bad,
        energies=energies,
        diagnostics=_full_diag_payload(ctx, flip_counts, steps_run, n),
    )


def run(ctx):
    dtype_name, n, batch = validate_context(ctx, "sparse", "gpu")
    operator = require_operator(
        select_operator_name(
            "sparse",
            "gpu",
            ctx.variant.name,
            dtype_name,
            batch,
            n,
            int(ctx.J.nnz),
            incremental=bool(getattr(ctx, "incremental", False)),
            freeze_wall_spins=bool(getattr(ctx, "freeze_wall_spins", False)),
        ),
        "sparse",
        "gpu",
    )
    available, remedy = gpu_availability()
    if not available:
        raise_backend_unavailable(remedy)
    torch = _import_torch()
    if dtype_name in ("float16", "int8"):
        # Serialize CUDA graph capture with the existing GPU backends. The
        # packed kernels do not change the process-global TF32 setting.
        with TF32_LOCK:
            return _run_sparse_low(ctx, torch, dtype_name, n, batch)
    if operator in {
        "sparse_gpu_dsb_inc",
        "sparse_gpu_freeze_only",
        "sparse_gpu_dsb_inc_freeze",
    }:
        with _cuda_matmul_precision(torch, ctx.tf32):
            return _run_sparse_options(ctx, torch, dtype_name, n, batch)

    with _cuda_matmul_precision(torch, ctx.tf32):
        if (
            dtype_name == "float32" and ctx.variant.name != "asb"
            and max(n * batch, ctx.J.nnz) <= np.iinfo(np.int32).max - 128
            and fused_available()
        ):
            return _run_sparse_fp32_fused(ctx, torch, n, batch)
        return _run_sparse_full_legacy(ctx, torch, dtype_name, n, batch, operator)


def _run_sparse_full_legacy(ctx, torch, dtype_name, n, batch, operator):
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
    trace = getattr(ctx, "trace_capture", None)
    diag_enabled = bool(getattr(ctx, "diagnostics", False))
    stepwise = trace is not None or diag_enabled
    flip_counts = np.zeros(
        n_steps if diag_enabled else 1, dtype=np.int64
    )
    graph_key = (
        n, int(ctx.J.nnz), dtype_name, int(ctx.batch_size), int(n_steps),
        act, threshold, per_spin, heated, dt, c0, delta, A, gamma,
        bool(ctx.tf32), int(period),
    )
    cached = (
        _SPARSE_GRAPH_CACHE.get(graph_key)
        if early is None and ctx.timeout_s is None and not stepwise else None
    )
    if cached is not None:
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
    s_prev_diag = torch.ge(x, 0.0) if diag_enabled else None

    def _step_hook(kk):
        cur = x_b if (use_triton and ((kk - 1) % 2 == 0)) else x
        if diag_enabled:
            now = torch.ge(cur, 0.0)
            flip_counts[kk - 1] = int((now != s_prev_diag).sum().item())
            s_prev_diag.copy_(now)
        if trace is not None:
            _opt_trace_record(ctx, torch, kk - 1, cur, y, None, None, n, batch)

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

    graph = None
    cache = (
        _SPARSE_GRAPH_CACHE.get(graph_key)
        if use_triton and early is None and ctx.timeout_s is None and not stepwise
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
    if graph is None and n_steps >= period and not stepwise:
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
        if use_triton and early is None and ctx.timeout_s is None and not stepwise:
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
                    if stepwise:
                        _step_hook(kk)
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

    final_x = x if (not use_triton or steps_run % 2 == 0) else x_b
    diagnostics = _full_diag_payload(ctx, flip_counts, steps_run, n)
    return _finish(
        ctx, torch, final_x, n, batch, bool_buf, spin_i8_buf, steps_run, status,
        bad_flag, diagnostics=diagnostics,
    )
