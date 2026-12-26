# Provenance and Component Reuse

**Version**: `0.1.0` | **Status**: Maintained with every ported component.

The library is released under Apache-2.0 (`LICENSE`). Reuse is limited to Apache-2.0 and
MIT-compatible sources. The unlicensed C++ reference contributes numerical ideas only; no
source code is copied.

## Component Reuse Matrix

| Layer | Destination | Source | Source location | License | Reuse action | Modification summary |
|---|---|---|---|---|---|---|
| Frontend | `sbsolver.problem`, `sbsolver.frontends` | `simulated-bifurcation-algorithm` | `core/quadratic_polynomial.py`, `core/optimization_domain.py` | MIT | Design and formulas | Sign convention normalized to `E_std = -0.5 s^T J s - h^T s`; `(N+1)` augmentation removed; immutable `Problem` replaces mutable polynomial state |
| Frontend | `sbsolver.problem.from_qubo`, `from_dimod`, `to_sampleset` | `pqblocks-sparse-bifurcation` | `solver.py` dimod adapter | Apache-2.0 | Design and conversion formulas | Sparse CSR stays sparse; QUBO/dimod offsets recorded explicitly; no dense `Q` allocation |
| Frontend | `sbsolver.problem`, `sbsolver.energy` | `mindquantum` | `algorithm/qaia/SB.py`, `algorithm/qaia/QSB.py` | Apache-2.0 | Variant equations and native `(J, h)` convention | `self.J.to_dense()**2` replaced with sparse `data` norms; all variants share one skeleton |
| Guardrail | `sbsolver.problem` validation | `mindquantum` `QAIA.py`, `pqblocks-sparse-bifurcation` `solver.py` | validation blocks | Apache-2.0 | Combined approach | Added spectral `dt_crit`, explicit remedies, and non-finite fail-fast |
| Guardrail | `sbsolver.guardrails` | `pqblocks-sparse-bifurcation` | `solver.py` degenerate shortcut | Apache-2.0 | Direct | Sign aligned with the canonical convention; analytic `sgni(h)` solution |
| Guardrail | `sbsolver.rng` | `pqblocks-sparse-bifurcation` `reference.py` / `kernel.py`; C++ reference implementation `SB.cpp` | SplitMix64 and `sgni` | Apache-2.0 / concepts only | Direct / re-derived | Batched `(N, B)` states; CPU-generated tensor shared by CPU and GPU; `sgni(0)=+1` |
| Guardrail | `sbsolver.layout` | `pqblocks-sparse-bifurcation` | `layout.py`, `solver.py` structural cache | Apache-2.0 | Adapt | Opt-in RCM/community; pure CSR index remapping; bounded structural-hash cache; no dense permutation |
| Algorithm | `sbsolver.variants.dsb`, `tsb`, `bsb` | `mindquantum`, `pqblocks-sparse-bifurcation` | `SB.py`, `QSB.py`, `kernel.py` | Apache-2.0 | Reuse equations and fused-loop structure | Unified activation/pump/heating slots; budget-aligned pump; dead-zone-safe init |
| Algorithm | `sbsolver.variants.thermal`, `gbsb`, `lsb` | `mindquantum`, the C++ reference implementation, `simulated-bifurcation-algorithm` | `SB.py`, `QSB.py`, `SB.cpp`, `symplectic_integrator.py` | Apache-2.0 / concepts / MIT | Adapt | Heating moved before the wall reset; per-spin `p_i` fused in the kernel; deterministic (no per-step noise) |
| Algorithm | `sbsolver.variants.reference_variants` (`usb`, `asb`) | `mindquantum` | `QSB.py`, `SB.py` | Apache-2.0 | Reuse equations | CPU reference and native GPU operators; native `(J, h)`; ASB `dt=0.25`, `M=4`, NaN fail-fast |
| Optimizer | `sbsolver.early_stop` | `simulated-bifurcation-algorithm` | `optimizer/stop_window.py` | MIT | Adapt | Dense `F.bilinear` replaced by backend `matvec(J, s) + h`; sparse-safe |
| Optimizer | `sbsolver.api` timeout/interrupt | `simulated-bifurcation-algorithm` | `simulated_bifurcation_optimizer.py` | MIT | Adapt | Best-so-far return with explicit status; `SolveInterruptedError` before the first step |
| Backend | `sbsolver.backends.dense_cpu` | `pqblocks-sparse-bifurcation` `kernel.py`, `simulated-bifurcation-algorithm` `symplectic_integrator.py` | fused kernel and `addmm` pattern | Apache-2.0 / MIT | Combine | Numba fused kernel for `N<=256, B==1`; BLAS matmul plus fused epilogue otherwise; native `+h` |
| Backend | `sbsolver.backends.sparse_cpu` | `pqblocks-sparse-bifurcation` | `kernel.py` `dsb_csr_kernel` | Apache-2.0 | Reuse and parallelize | `prange` row parallelism; batched SpMM; `J.toarray()` eliminated |
| Backend | `sbsolver.backends.dense_gpu` | `simulated-bifurcation-algorithm`, `mindquantum` | `symplectic_integrator.py`, `gpu_sb_update.cu`, `tools.cuh` | MIT / Apache-2.0 | Reuse and fix | PyTorch `addmm` with persistent buffers; FP16/INT8 path with padding; no handle leak; deterministic seeds |
| Backend | `sbsolver.backends.sparse_gpu` | `mindquantum` | `SB.py` GPU sparse path minus `QAIA.py:114` | Apache-2.0 | Fix and extend | Zero-copy `torch.sparse_csr_tensor`; `torch.sparse.mm`; optional fused kernel/CUDA Graph |
| Verification | `sbsolver.reference` | `pqblocks-sparse-bifurcation` | `reference.py` | Apache-2.0 | Reuse pattern | Pure NumPy Tier-1 oracle for all Tier-A/B variants; never used on hot paths |
| Verification | `sbsolver.results`, `tests/golden` | `pqblocks-sparse-bifurcation` | `RunReceipt`, golden tests | Apache-2.0 | Reuse pattern | Python-SB baseline quality floor replaces CP-SAT certification; canonical JSON and SHA-256 |
| Deprecated | n/a | `simulated-bifurcation-algorithm` | `core/ising.py:160-176` | MIT | Do NOT reuse | `(N+1)` dense field augmentation removed everywhere |
| Deprecated | n/a | C++ reference implementation | `SB.cpp` nested vectors | Unlicensed | Do NOT reuse | Only numerical ordering concepts retained |

## Known Defects Removed

- Implicit `.toarray()` / `.to_dense()` conversions on sparse paths.
- `(N+1)` field augmentation and dense star hubs.
- Time-based seeding and non-reproducible GPU initialization.
- Per-step CUDA handle allocation and handle leaks.
- `N % 4 == 0` restrictions on low-precision paths; replaced by transparent zero padding.
- Unconditional community detection on every solve.
- Global mutable environment singletons; replaced by frozen configuration objects.
- Heating applied after the wall reset; now applied before it.
- `dt=1.0/1.25` defaults; replaced by the spectral guardrail `dt = min(0.5, 0.5*dt_crit)`.

## License Compatibility

| Source | License | Compatible with Apache-2.0 | Obligation |
|---|---|---|---|
| `mindquantum` | Apache-2.0 | Yes | Preserve `NOTICE` and copyright; state modifications |
| `pqblocks-sparse-bifurcation` | Apache-2.0 | Yes | Preserve `NOTICE` and copyright; state modifications |
| `simulated-bifurcation-algorithm` | MIT | Yes | Preserve copyright and permission notice |
| C++ reference implementation | None | Concepts only | No source copied; only published numerical ordering re-derived |

## Incremental dSB and wall-spin freezing

The incremental field update and wall-spin freezing logic were independently
implemented from the documented behavior of the Golden engine. No Golden
source code was copied. The implementation extends the existing dSB kernels
to propagate spin flips, cache wall states and invalidate them when a
coupled neighbor flips.
