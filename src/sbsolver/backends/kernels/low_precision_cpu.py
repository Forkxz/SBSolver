"""Packed CPU coupling and integration primitives.

Numba cannot consume a NumPy half array directly. Array storage stays
binary16; uint16 views expose its bits to LLVM half loads and stores.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from llvmlite import ir
from numba import njit, prange, types
from numba.core import cgutils
from numba.extending import intrinsic

from ..protocol import (
    ACT_IDENTITY,
    ACT_SIGN,
    ACT_TERNARY_EXP,
    ACT_TERNARY_LIN,
    ACT_TERNARY_LOG,
    PUMP_GLOBAL,
)
from .dense_cpu import activation_scalar


@intrinsic
def half_load(typingctx, bits):
    sig = types.float32(types.uint16)

    def codegen(context, builder, signature, args):
        value = builder.bitcast(args[0], ir.HalfType())
        return builder.fpext(value, ir.FloatType())

    return sig, codegen


@intrinsic
def half_store(typingctx, value):
    sig = types.uint16(types.float32)

    def codegen(context, builder, signature, args):
        half = builder.fptrunc(args[0], ir.HalfType())
        return builder.bitcast(half, ir.IntType(16))

    return sig, codegen


@njit(inline="always")
def half_finite(bits):
    return bits & 0x7C00 != 0x7C00


@njit(nogil=True)
def pack_int8(src, dst, scale):
    for i in range(src.size):
        dst[i] = np.int8(min(127, max(-127, np.rint(np.float64(src[i]) / scale))))


@njit(nogil=True)
def activate(x, u, k, n_steps, threshold, act_code):
    valid = True
    for i in range(x.shape[0]):
        for b in range(x.shape[1]):
            ui = activation_scalar(half_load(x[i, b]), k, n_steps, act_code, threshold)
            bits = half_store(np.float32(ui))
            valid &= half_finite(bits)
            u[i, b] = bits
    return valid


@lru_cache(maxsize=None)
def discrete_activation(parallel, integer):
    @njit(nogil=True, parallel=parallel)
    def activate_discrete(x, u, k, n_steps, act_code):
        frac = (k - 1) / n_steps
        if act_code == ACT_TERNARY_LIN:
            tau = 0.7 * frac
        elif act_code == ACT_TERNARY_EXP:
            tau = 0.7 * math.pow(2.0, frac - 1.0)
        else:
            tau = 0.7 * math.log2(frac + 1.0)
        for row in prange(x.shape[0]):
            i = np.intp(row)
            for b in range(x.shape[1]):
                bits = x[i, b]
                if act_code != ACT_SIGN and half_load(np.uint16(bits & 0x7FFF)) <= tau:
                    u[i, b] = 0
                elif integer:
                    u[i, b] = -1 if bits > 0x8000 else 1
                else:
                    u[i, b] = 0xBC00 if bits > 0x8000 else 0x3C00

    return activate_discrete


@lru_cache(maxsize=None)
def wall_encoding(parallel):
    @njit(nogil=True, parallel=parallel)
    def encode_bounded(u, quantized):
        for row in prange(u.shape[0]):
            i = np.intp(row)
            for b in range(u.shape[1]):
                quantized[i, b] = np.int8(np.rint(np.float32(127) * half_load(u[i, b])))

    return encode_bounded


@njit(nogil=True)
def encode_int8(u, quantized, scales):
    n, batch = u.shape
    for b in range(batch):
        max_abs = np.float32(0)
        for i in range(n):
            max_abs = max(max_abs, abs(half_load(u[i, b])))
        scales[b] = np.float64(max_abs) / 127.0 if max_abs != 0.0 else 1.0
        for i in range(n):
            value = half_load(u[i, b])
            if max_abs != 0.0:
                value = np.rint(np.float32(127) * value / max_abs)
            quantized[i, b] = np.int8(min(127, max(-127, value)))


def _make_dense_dot(integer, wide=False):
    """Generate the contiguous vector dot and its scalar remainder."""
    width = 16
    result_type = (types.int64 if wide else types.int32) if integer else types.float32

    @intrinsic
    def dot(typingctx, weights, activation, start, n):
        sig = result_type(weights, activation, start, n)

        def codegen(context, builder, signature, args):
            w = context.make_array(weights)(context, builder, args[0]).data
            u = context.make_array(activation)(context, builder, args[1]).data
            begin, length = args[2:]
            lanes = ir.Constant(length.type, width)
            n_vec = builder.udiv(length, lanes)
            acc_t = context.get_value_type(result_type)
            vec_acc_t = ir.VectorType(acc_t, width)
            lane_t = ir.IntType(8) if integer else ir.HalfType()
            vec_pack_t = ir.VectorType(lane_t, width)
            accs = tuple(
                cgutils.alloca_once_value(builder, ir.Constant(vec_acc_t, None))
                for _ in range(4)
            )

            def vector_at(ptr, i):
                addr = builder.bitcast(builder.gep(ptr, [i]), vec_pack_t.as_pointer())
                packed = builder.load(addr, align=1 if integer else 2)
                return builder.sext(packed, vec_acc_t) if integer else builder.fpext(packed, vec_acc_t)

            def accumulate(index, acc):
                wv = vector_at(w, builder.add(begin, index))
                uv = vector_at(u, index)
                previous = builder.load(acc)
                if integer:
                    new_value = builder.add(previous, builder.mul(wv, uv))
                else:
                    new_value = builder.fadd(previous, builder.fmul(wv, uv))
                    new_value.flags = ["reassoc", "contract"]
                builder.store(new_value, acc)

            group = ir.Constant(length.type, len(accs))
            group_width = ir.Constant(length.type, len(accs) * width)
            n_groups = builder.udiv(n_vec, group)
            with cgutils.for_range(builder, n_groups) as loop:
                offset = builder.mul(loop.index, group_width)
                for i, acc in enumerate(accs):
                    accumulate(builder.add(offset, ir.Constant(length.type, i * width)), acc)
            vector_tail = builder.urem(n_vec, group)
            tail_start = builder.mul(n_groups, group_width)
            with cgutils.for_range(builder, vector_tail) as loop:
                accumulate(builder.add(tail_start, builder.mul(loop.index, lanes)), accs[0])
            combined = builder.load(accs[0])
            for acc in accs[1:]:
                if integer:
                    combined = builder.add(combined, builder.load(acc))
                else:
                    combined = builder.fadd(combined, builder.load(acc))
                    combined.flags = ["reassoc"]

            if integer:
                suffix = "i64" if wide else "i32"
                name = f"llvm.vector.reduce.add.v{width}{suffix}"
                arg_types = [vec_acc_t]
                values = [combined]
            else:
                name = f"llvm.vector.reduce.fadd.v{width}f32"
                arg_types = [acc_t, vec_acc_t]
                values = [ir.Constant(acc_t, 0.0), combined]
            reduce = builder.module.globals.get(name)
            if reduce is None:
                reduce = ir.Function(builder.module, ir.FunctionType(acc_t, arg_types), name=name)
            reduced = builder.call(reduce, values)
            if not integer:
                reduced.fastmath.add("reassoc")
            out = cgutils.alloca_once_value(builder, reduced)

            def scalar_at(ptr, index):
                value = builder.load(builder.gep(ptr, [index]))
                if integer:
                    return builder.sext(value, acc_t)
                return builder.fpext(builder.bitcast(value, lane_t), acc_t)

            vector_end = builder.mul(n_vec, lanes)
            with cgutils.for_range(builder, builder.sub(length, vector_end)) as loop:
                index = builder.add(vector_end, loop.index)
                a = scalar_at(w, builder.add(begin, index))
                b = scalar_at(u, index)
                if integer:
                    update = builder.add(builder.load(out), builder.mul(a, b))
                else:
                    update = builder.fadd(builder.load(out), builder.fmul(a, b))
                builder.store(update, out)
            return builder.load(out)

        return sig, codegen

    return dot


_dense_half_dot = _make_dense_dot(False)
_dense_int8_dot = _make_dense_dot(True)
_dense_wide_dot = _make_dense_dot(True, True)


@lru_cache(maxsize=None)
def product_kernel(sparse, integer, single, parallel, wide):
    """Specialize SpMV / SpMM without unpacking coefficient arrays.

    The single-column inner loop reduces contiguous dense weight and
    activation vectors. The batch loop broadcasts a packed weight across
    contiguous trajectory lanes, including for irregular CSR rows.
    """
    acc_type = np.int64 if wide else np.int32
    dense_dot = (_dense_wide_dot if wide else _dense_int8_dot) if integer else _dense_half_dot

    @njit(nogil=True, parallel=parallel, fastmath={"reassoc", "contract"})
    def product(weights, indptr, indices, u, sums, packed_u=None):
        n, batch = sums.shape
        if not sparse and not single:
            if packed_u is None:
                packed_u = np.empty((batch, n), dtype=u.dtype)
            for trajectory in prange(batch):
                for i in range(n):
                    packed_u[trajectory, i] = u[i, trajectory]
            for row in prange(n):
                i = np.intp(row)
                for b in range(batch):
                    sums[i, b] = dense_dot(weights, packed_u[b], i * n, n)
            return

        for row in prange(n):
            i = np.intp(row)
            start = indptr[i] if sparse else i * n
            end = indptr[i + 1] if sparse else start + n
            if single:
                if not sparse:
                    total = dense_dot(weights, u, start, n)
                else:
                    total = acc_type(0) if integer else np.float32(0)
                    for j in range(start, end):
                        source = indices[j]
                        if integer:
                            total = acc_type(total + np.int32(weights[j]) * np.int32(u[source, 0]))
                        else:
                            total += half_load(weights[j]) * half_load(u[source, 0])
                sums[i, 0] = total
            else:
                for b in range(batch):
                    sums[i, b] = 0
                for j in range(start, end):
                    source = indices[j] if sparse else j - start
                    value = np.int32(weights[j]) if integer else half_load(weights[j])
                    for b in range(batch):
                        ui = np.int32(u[source, b]) if integer else half_load(u[source, b])
                        sums[i, b] += value * ui

    return product


@njit(inline="always")
def scaled_field(coupling, scale, hi):
    return half_store(np.float32(np.float32(coupling * scale) + half_load(hi)))


@njit(nogil=True)
def write_field(sums, scale_j, scale_u, h, field):
    valid = True
    for i in range(field.shape[0]):
        for b in range(field.shape[1]):
            bits = scaled_field(sums[i, b], scale_j * scale_u[b], h[i])
            valid &= half_finite(bits)
            field[i, b] = bits
    return valid


@njit(inline="always")
def wall_update(xi, y0, field, pump, dt, c0, delta, heat):
    # The retained values round to half; transient scalar arithmetic can be
    # wider. Check those writes before wall clamping can conceal an overflow.
    y_momentum = half_store(np.float32(y0 + (pump + c0 * field) * dt))
    yi = half_load(y_momentum)
    x_new = half_store(np.float32(xi + delta * yi * dt))
    y_new = half_store(np.float32(yi + heat * y0))
    valid = half_finite(y_momentum) and half_finite(x_new) and half_finite(y_new)
    x_new_f = half_load(x_new)
    if x_new_f > 1.0:
        return np.uint16(0x3C00), np.uint16(0), valid, True
    if x_new_f < -1.0:
        return np.uint16(0xBC00), np.uint16(0), valid, True
    return x_new, y_new, valid, False


@lru_cache(maxsize=None)
def sparse_sign_block(integer, parallel, wide):
    """Fuse sign activation, CSR reduction and integration for one path."""
    acc_type = np.int64 if wide else np.int32

    @njit(nogil=True, parallel=parallel)
    def step(weights, indptr, indices, scale, h, x, next_x, y, pump_k, dt, c0, delta, heat):
        failures = 0
        flips = 0
        for row in prange(h.size):
            i = np.intp(row)
            total = acc_type(0) if integer else np.float32(0)
            for j in range(indptr[i], indptr[i + 1]):
                bits = x[indices[j], 0]
                # Both signed zeros activate to +1.
                negative = bits > 0x8000
                w = np.int32(weights[j]) if integer else half_load(weights[j])
                if integer:
                    total = acc_type(total + (-w if negative else w))
                else:
                    total += -w if negative else w
            field = scaled_field(total, scale, h[i])
            xi = half_load(x[i, 0])
            updated_x, updated_y, valid, _ = wall_update(
                xi, half_load(y[i, 0]), half_load(field), -pump_k * xi, dt, c0, delta, heat,
            )
            failures += not valid or not half_finite(field)
            flips += (x[i, 0] > 0x8000) != (updated_x > 0x8000)
            next_x[i, 0] = updated_x
            y[i, 0] = updated_y
        return failures, flips

    @njit(nogil=True)
    def run(weights, indptr, indices, scale, h, x, y, next_x, first, last,
            n_steps, dt, c0, delta, heat, progress, flip_counts):
        current = x
        other = next_x
        for k in range(first, last + 1):
            failures, flips = step(
                weights, indptr, indices, scale, h, current, other, y,
                delta - k / n_steps, dt, c0, delta, heat,
            )
            if failures:
                progress[1] = 1
                return
            current, other = other, current
            if flip_counts.size:
                flip_counts[k - 1] = flips
            progress[0] = k
        if (last - first + 1) % 2:
            x[:, 0] = current[:, 0]

    return run


@lru_cache(maxsize=None)
def full_block(sparse, integer, single, parallel, wide):
    product = product_kernel(sparse, integer, single, parallel, wide)
    activate_discrete = discrete_activation(parallel, integer)
    encode_bounded = wall_encoding(parallel)

    @njit(nogil=True, parallel=parallel)
    def epilogue(h, x, y, p, sums, scale_j, scale_u, n_steps, k, dt, c0,
                 delta, A, heat, pump_code, diagnostics):
        pump_k = delta - k / n_steps
        failures = 0
        flips = 0
        for row in prange(x.shape[0]):
            i = np.intp(row)
            for b in range(x.shape[1]):
                scale = scale_j * scale_u[b] if integer else 1.0
                field = scaled_field(sums[i, b], scale, h[i])
                xi = half_load(x[i, b])
                if pump_code == PUMP_GLOBAL:
                    pump = -pump_k * xi
                else:
                    p_prev = half_load(p[i, b])
                    pi = p_prev - (1.0 - A * xi * xi) * p_prev / (n_steps - k + 1)
                    p[i, b] = half_store(np.float32(pi))
                    failures += not half_finite(p[i, b])
                    pump = -half_load(p[i, b]) * xi
                next_x, next_y, valid, _ = wall_update(
                    xi, half_load(y[i, b]), half_load(field), pump, dt, c0, delta, heat,
                )
                failures += not valid or not half_finite(field)
                if diagnostics:
                    flips += (x[i, b] > 0x8000) != (next_x > 0x8000)
                x[i, b] = next_x
                y[i, b] = next_y
        return failures, flips

    @njit(nogil=True)
    def run(weights, indptr, indices, scale_j, h, x, y, p, u, quantized, scale_u,
            sums, packed_u, first, last, n_steps, dt, c0, delta, A, heat, threshold,
            act_code, pump_code, progress, flip_counts):
        discrete = (
            act_code == ACT_SIGN or act_code == ACT_TERNARY_LIN
            or act_code == ACT_TERNARY_EXP or act_code == ACT_TERNARY_LOG
        )
        for k in range(first, last + 1):
            active = x if act_code == ACT_IDENTITY else u
            if discrete:
                if integer:
                    activate_discrete(x, quantized, k, n_steps, act_code)
                    scale_u.fill(1.0)
                else:
                    activate_discrete(x, u, k, n_steps, act_code)
            elif act_code != ACT_IDENTITY:
                if not activate(x, u, k, n_steps, threshold, act_code):
                    progress[1] = 1
                    return
            if integer:
                if not discrete:
                    if k == 1:
                        encode_int8(active, quantized, scale_u)
                    else:
                        # After the first inelastic wall, identity and LSB
                        # activations lie within [-1, 1] on every trajectory.
                        encode_bounded(active, quantized)
                        scale_u.fill(1.0 / 127.0)
                product(weights, indptr, indices, quantized, sums, packed_u)
            else:
                product(weights, indptr, indices, active, sums, packed_u)

            failures, flips = epilogue(
                h, x, y, p, sums, scale_j, scale_u, n_steps, k, dt, c0,
                delta, A, heat, pump_code, flip_counts.size != 0,
            )
            if failures:
                progress[1] = 1
                return
            if flip_counts.size:
                flip_counts[k - 1] = flips
            progress[0] = k

    return run


@njit(nogil=True)
def init_dsb(sums, scale, h, hold, incremental, integer):
    valid = True
    for i in range(hold.shape[0]):
        for b in range(hold.shape[1]):
            total = sums[i, b]
            if incremental:
                if integer:
                    hold[i, b] = total
                else:
                    bits = half_store(np.float32(total))
                    valid &= half_finite(bits)
                    hold[i, b] = bits
                    total = half_load(bits)
            field = scaled_field(total, scale, h[i])
            valid &= half_finite(field)
            if not incremental:
                hold[i, b] = field
    return valid


@lru_cache(maxsize=None)
def option_block(sparse, integer, incremental, freeze):
    """Propagate sign flips in source order; every nonzero edge wakes its row."""
    dense_dot = _dense_int8_dot if integer else _dense_half_dot

    @njit(nogil=True)
    def run(weights, indptr, indices, scale, h, x, y, signs, hold, skip,
            dirty, changed, dirty_rows, packed_signs, first, last, n_steps, dt, c0, delta,
            progress, flip_counts, totals):
        n, batch = x.shape
        for k in range(first, last + 1):
            pump_k = delta - k / n_steps
            flips = 0
            touched = 0
            skipped = 0
            rows = 0
            for b in range(batch):
                n_changed = 0
                for i in range(n):
                    if freeze and skip[i, b]:
                        skipped += 1
                        continue
                    if incremental:
                        acc = hold[i, b] if integer else half_load(hold[i, b])
                        field = scaled_field(acc, scale, h[i])
                    else:
                        field = hold[i, b]
                    xi = half_load(x[i, b])
                    yi = half_load(y[i, b])
                    next_x, next_y, valid, wall_hit = wall_update(
                        xi, yi, half_load(field), -pump_k * xi, dt, c0, delta, 0.0,
                    )
                    if not valid or not half_finite(field):
                        progress[1] = 1
                        return
                    if freeze:
                        skip[i, b] = wall_hit and yi == 0.0 and next_x == x[i, b]
                    sign = -1 if half_load(next_x) < 0.0 else 1
                    if sign != signs[i, b]:
                        changed[n_changed] = i
                        n_changed += 1
                        signs[i, b] = sign
                        if not sparse and not incremental:
                            if integer:
                                packed_signs[b, i] = sign
                            else:
                                packed_signs[b, i] = 0xBC00 if sign < 0 else 0x3C00
                    x[i, b] = next_x
                    y[i, b] = next_y

                flips += n_changed
                n_dirty = 0
                for c in range(n_changed):
                    source = changed[c]
                    change = 2 * np.int32(signs[source, b])
                    start = indptr[source] if sparse else source * n
                    end = indptr[source + 1] if sparse else start + n
                    for j in range(start, end):
                        dest = indices[j] if sparse else j - start
                        if integer:
                            weight = np.int32(weights[j])
                        else:
                            weight = half_load(weights[j])
                        if weight == 0:
                            continue
                        touched += 1
                        if freeze:
                            skip[dest, b] = 0
                        if incremental:
                            if integer:
                                hold[dest, b] += weight * change
                            else:
                                acc = np.float32(half_load(hold[dest, b]) + weight * change)
                                bits = half_store(acc)
                                if not half_finite(bits):
                                    progress[1] = 1
                                    return
                                hold[dest, b] = bits
                        if not dirty[dest]:
                            dirty[dest] = 1
                            dirty_rows[n_dirty] = dest
                            n_dirty += 1

                for c in range(n_dirty):
                    i = dirty_rows[c]
                    dirty[i] = 0
                    start = indptr[i] if sparse else i * n
                    end = indptr[i + 1] if sparse else start + n
                    if incremental:
                        total = hold[i, b] if integer else half_load(hold[i, b])
                    elif not sparse:
                        total = dense_dot(weights, packed_signs[b], start, n)
                    elif integer:
                        total = np.int32(0)
                        for j in range(start, end):
                            source = indices[j] if sparse else j - start
                            total = np.int32(total + np.int32(weights[j]) * np.int32(signs[source, b]))
                    else:
                        total = np.float32(0)
                        for j in range(start, end):
                            source = indices[j] if sparse else j - start
                            total += half_load(weights[j]) * np.float32(signs[source, b])
                    field = scaled_field(total, scale, h[i])
                    if not half_finite(field):
                        progress[1] = 1
                        return
                    if not incremental:
                        hold[i, b] = field
                if not incremental:
                    rows += n_dirty

            if flip_counts.size:
                flip_counts[k - 1] = flips
                totals[0] += touched
                totals[1] += rows
                totals[2] += skipped
            progress[0] = k

    return run
