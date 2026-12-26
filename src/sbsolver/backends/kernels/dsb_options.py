"""Numba kernels for dense-CPU dSB option states (incremental/freeze/both).

All kernels use the exact dSB update expression of the full path:

    pump = -(delta - p_k) * xi
    yi = y_prev + (pump + c0 * field) * dt
    x_new = xi + delta * yi * dt
    if is32: yi = float32(yi); x_new = float32(x_new)
    wall: x_new > 1 -> (1, 0); x_new < -1 -> (-1, 0)

Freeze decisions are observed at step end from the actual floating-point
clamp-back of a spin that started the step at ``(x, y) = (±1, 0)``.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

MODE_INCREMENTAL = 0
MODE_FREEZE = 1
MODE_BOTH = 2


@njit(nogil=True, inline="always")
def _step_value(xi, y_prev, field, pump_scale, dt, c0, delta, is32):
    pump = pump_scale * xi
    yi = y_prev + (pump + c0 * field) * dt
    x_new = xi + delta * yi * dt
    if is32:
        yi = np.float32(yi)
        x_new = np.float32(x_new)
    return yi, x_new


@njit(nogil=True, inline="always")
def _apply_wall(x0, y0, x_new, yi):
    """Strict wall reset with end-of-step clamp-back observation."""

    positive = x_new > 1.0
    negative = x_new < -1.0
    outside = positive | negative
    wall = 1.0 if positive else -1.0
    observed = outside & (x0 == wall) & (y0 == 0.0)
    return (wall if outside else x_new), (0.0 if outside else yi), observed


@njit(nogil=True)
def dense_initial_field_1d(J, h, x, field):
    """Row-wise total field ``J @ sgni(x) + h`` matching the fused kernel."""

    n = x.shape[0]
    for i in range(n):
        acc = h[i] - h[i]
        for j in range(n):
            uj = 1.0 if x[j] >= 0.0 else -1.0
            acc += J[i, j] * uj
        field[i] = acc + h[i]


@njit(nogil=True)
def dense_initial_field_2d(J, h, x, field):
    """Total field for every trajectory in a batch (row-wise per column)."""

    n, b = x.shape
    for col in range(b):
        for i in range(n):
            acc = h[i] - h[i]
            for j in range(n):
                uj = 1.0 if x[j, col] >= 0.0 else -1.0
                acc += J[i, j] * uj
            field[i, col] = acc + h[i]


@njit(nogil=True)
def dense_half_weights_exact(J):
    """Prove that every partial signed half-integer row sum is exact in FP32."""

    limit = 1 << 24
    n = J.shape[0]
    for row in range(n):
        magnitude = 0
        for col in range(n):
            doubled = J[row, col] * np.float32(2.0)
            if not -limit <= doubled <= limit:
                return False
            q = np.int32(doubled)
            if q != doubled:
                return False
            magnitude += abs(q)
        if magnitude > limit:
            return False
    return True


@njit(nogil=True, inline="always")
def _refresh_dirty(
    J, h, hold, sign, skip, dirty, doubled_sign, bad, exact_half, do_diag,
):
    n = h.shape[0]
    rows = 0
    for i in range(n):
        if dirty[i] == 0:
            continue
        if exact_half:
            # Arithmetic is exact before conversion, so LLVM can reduce the
            # integer lanes in parallel without changing any float rounding.
            q_sum = np.int32(0)
            for j in range(n):
                q_sum = np.int32(q_sum + np.int32(J[i, j] * doubled_sign[j]))
            field = np.float32(q_sum) * np.float32(0.5) + h[i]
        else:
            acc = h[i] - h[i]
            for j in range(n):
                acc += J[i, j] * sign[j]
            field = acc + h[i]
        hold[i] = field
        bad[i] |= not math.isfinite(hold[i])
        skip[i] = 0
        dirty[i] = 0
        if do_diag:
            rows += 1
    return rows


@njit(nogil=True, inline="always")
def _advance_and_compact(
    h, x, y, hold, sign, skip, ds, changed_idx, bad,
    pump_scale, dt, c0, delta, is32, mode, do_diag,
):
    n = x.shape[0]
    freeze = mode != MODE_INCREMENTAL
    incremental = mode != MODE_FREEZE
    compact = mode == MODE_FREEZE
    active_count = n
    if compact:
        active_count = 0
        for i in range(n):
            changed_idx[active_count] = i
            active_count += skip[i] == 0
    skipped = n - active_count if do_diag else 0
    invalid = False

    # Keep irregular flip-list stores out of the regular, vectorizable advance.
    for a in range(active_count):
        i = changed_idx[a] if compact else a
        if freeze and not compact and skip[i] != 0:
            if do_diag:
                skipped += 1
            continue
        field = hold[i] + h[i] if incremental else hold[i]
        xi = x[i]
        yi = y[i]
        y_ext, x_ext = _step_value(xi, yi, field, pump_scale, dt, c0, delta, is32)
        finite = math.isfinite(field) & math.isfinite(x_ext) & math.isfinite(y_ext)
        invalid |= not finite
        x_new, y_new, observed = _apply_wall(xi, yi, x_ext, y_ext)
        x[i] = x_new
        y[i] = y_new
        if freeze:
            skip[i] = observed
    bad[0] |= invalid

    n_changed = 0
    for a in range(active_count):
        # Compact into the same scratch: n_changed can never exceed a.
        i = changed_idx[a] if compact else a
        s_new = 1.0 if x[i] >= 0.0 else -1.0
        change = s_new - sign[i]
        if change != 0.0:
            changed_idx[n_changed] = i
            ds[i] = change
            sign[i] = s_new
            n_changed += 1
    return n_changed, skipped


@njit(nogil=True, inline="always")
def _step_column(
    J, h, x, y, hold, sign, skip, dirty, u_scratch, ds, changed_idx, bad,
    pump_scale, dt, c0, delta, is32, mode, do_diag, exact_half, check_propagated,
):
    n = x.shape[0]
    freeze = mode != MODE_INCREMENTAL
    incremental = mode != MODE_FREEZE
    n_changed, skipped = _advance_and_compact(
        h, x, y, hold, sign, skip, ds, changed_idx, bad,
        pump_scale, dt, c0, delta, is32, mode, do_diag,
    )
    touched = rows = 0
    if n_changed != 0:
        if incremental:
            # Sources stay in ascending order. Each inner loop updates only
            # independent contiguous destinations and is safe to vectorize.
            for c in range(n_changed):
                j = changed_idx[c]
                dj = ds[j]
                if freeze:
                    for i in range(n):
                        coeff = J[j, i]
                        hold[i] += coeff * dj
                        incident = coeff != 0.0
                        skip[i] &= not incident
                        if do_diag:
                            touched += incident
                else:
                    for i in range(n):
                        coeff = J[j, i]
                        hold[i] += coeff * dj
                        if do_diag:
                            touched += coeff != 0.0
            if check_propagated:
                invalid = False
                for i in range(n):
                    invalid |= not math.isfinite(hold[i] + h[i])
                bad[0] |= invalid
        else:
            for c in range(n_changed):
                j = changed_idx[c]
                for i in range(n):
                    incident = J[j, i] != 0.0
                    dirty[i] |= incident
                    if do_diag:
                        touched += incident
            if exact_half:
                for j in range(n):
                    u_scratch[j] = sign[j] * np.float32(2.0)
            rows = _refresh_dirty(
                J, h, hold, sign, skip, dirty, u_scratch, bad, exact_half, do_diag,
            )
    return n_changed, touched, skipped, rows


@njit(nogil=True)
def dsb_option_step_1d(
    J, h, x, y, hold, s_prev, skip, dirty, u_scratch, ds, changed_idx, bad,
    totals, flip_counts, k, n_steps, dt, c0, delta, is32, mode, do_diag,
):
    """Execute one interruptible, observable single-trajectory step."""

    flips, touched, skipped, rows = _step_column(
        J, h, x, y, hold, s_prev, skip, dirty, u_scratch, ds, changed_idx, bad,
        -(delta - k / n_steps), dt, c0, delta, is32, mode, do_diag, False, True,
    )
    if do_diag:
        flip_counts[k - 1] = flips
        totals[0] += touched
        totals[1] += skipped
        totals[2] += rows


@njit(nogil=True)
def dsb_option_step_2d(
    J, h, x, y, hold, s_prev, skip, dirty, u_scratch, ds, changed_idx, bad,
    totals, flip_counts, k, n_steps, dt, c0, delta, is32, mode, do_diag,
):
    """Execute one observable step; state arrays are column-contiguous (N, B)."""

    pump = -(delta - k / n_steps)
    flips = touched = skipped = rows = 0
    for b in range(x.shape[1]):
        f, t, s, r = _step_column(
            J, h, x.T[b], y.T[b], hold.T[b], s_prev.T[b], skip.T[b], dirty.T[b],
            u_scratch, ds.T[b], changed_idx[b], bad.T[b],
            pump, dt, c0, delta, is32, mode, do_diag, False, True,
        )
        flips += f
        touched += t
        skipped += s
        rows += r
    if do_diag:
        flip_counts[k - 1] = flips
        totals[0] += touched
        totals[1] += skipped
        totals[2] += rows


def _make_dsb_option_block(mode):
    @njit(nogil=True)
    def block(
        J, h, x, y, hold, s_prev, skip, dirty, u_scratch, ds, changed_idx, bad,
        progress, first_step, last_step, n_steps, dt, c0, delta, exact_half,
    ):
        """Advance a bounded unobserved block using contiguous (B, N) state."""

        is32 = x.itemsize == 4
        for k in range(first_step, last_step + 1):
            pump = -(delta - k / n_steps)
            # Intermediate fields are checked when consumed by the next step.
            # Scatter wakes every affected destination, so skipped points
            # cannot hide an invalid field. Check the final field explicitly.
            check_propagated = k == last_step
            for b in range(x.shape[0]):
                _step_column(
                    J, h, x[b], y[b], hold[b], s_prev[b], skip[b], dirty[b], u_scratch,
                    ds[b], changed_idx[b], bad[b], pump, dt, c0, delta, is32,
                    mode, False, exact_half, check_propagated,
                )
            progress[0] = k

    return block


dsb_option_blocks = (
    _make_dsb_option_block(MODE_INCREMENTAL),
    _make_dsb_option_block(MODE_FREEZE),
    _make_dsb_option_block(MODE_BOTH),
)


@njit(nogil=True)
def pack_dense_uniform_weights(J, nonzero, positive, degree, max_weight):
    """Pack exact 0/±w rows; return zero if no safe uniform scale exists."""

    n = J.shape[0]
    scale = 0.0
    for i in range(n):
        count = 0
        for word in range(nonzero.shape[1]):
            mask = np.uint64(0)
            plus = np.uint64(0)
            start = word * 64
            for j in range(start, min(start + 64, n)):
                value = J[i, j]
                if value == 0.0:
                    continue
                magnitude = abs(value)
                if scale == 0.0:
                    if not magnitude <= max_weight or math.frexp(magnitude)[0] != 0.5:
                        return 0.0
                    scale = magnitude
                elif magnitude != scale:
                    return 0.0
                bit = np.uint64(1) << np.uint64(j - start)
                mask |= bit
                if value > 0.0:
                    plus |= bit
                count += 1
            nonzero[i, word] = mask
            positive[i, word] = plus
        degree[i] = count
    return scale


@njit(nogil=True, inline="always")
def _popcount64(word):
    # Sum adjacent 1-, 2-, and 4-bit fields, then sum the eight bytes.
    word -= (word >> np.uint64(1)) & np.uint64(0x5555555555555555)
    mask = np.uint64(0x3333333333333333)
    word = (word & mask) + ((word >> np.uint64(2)) & mask)
    word = (word + (word >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int64((word * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(nogil=True)
def dsb_packed_freeze_block(
    h, x, y, hold, sign, skip, ds, changed_idx, bad, progress,
    nonzero, positive, degree, spin_bits, dirty_words, scale,
    first_step, last_step, n_steps, dt, c0, delta,
):
    """Advance freeze-only trajectories with exact dense bit-plane row sums."""

    batch, n = x.shape
    words = nonzero.shape[1]
    is32 = x.itemsize == 4
    if first_step == 1:
        spin_bits.fill(0)
        for b in range(batch):
            for i in range(n):
                if sign[b, i] > 0.0:
                    spin_bits[b, i // 64] |= np.uint64(1) << np.uint64(i % 64)

    for k in range(first_step, last_step + 1):
        pump = -(delta - k / n_steps)
        for b in range(batch):
            n_changed, _ = _advance_and_compact(
                h, x[b], y[b], hold[b], sign[b], skip[b], ds[b], changed_idx[b], bad[b],
                pump, dt, c0, delta, is32, MODE_FREEZE, False,
            )
            if n_changed == 0:
                continue
            dirty_words.fill(0)
            spins = spin_bits[b]
            for c in range(n_changed):
                source = changed_idx[b, c]
                spins[source // 64] ^= np.uint64(1) << np.uint64(source % 64)
                for word in range(words):
                    dirty_words[word] |= nonzero[source, word]
            for word in range(words):
                pending = dirty_words[word]
                while pending:
                    previous = pending - np.uint64(1)
                    i = word * 64 + _popcount64(pending ^ previous) - 1
                    pending &= previous
                    mismatches = 0
                    for j in range(words):
                        mismatches += _popcount64((positive[i, j] ^ spins[j]) & nonzero[i, j])
                    agreement = degree[i] - 2 * mismatches
                    hold[b, i] = scale * np.float32(agreement) + h[i]
                    bad[b, i] |= not math.isfinite(hold[b, i])
                    skip[b, i] = 0
        progress[0] = k
