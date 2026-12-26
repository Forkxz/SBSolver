# sbsolver

**11 simulated bifurcation algorithms · 4 CPU and CUDA backends · 4 precision modes**

`sbsolver` minimizes Ising, QUBO and quadratic polynomial objectives, including
models imported from dimod. It returns assignments in the original variable
order and domain. Like other heuristics, it does not certify optimality or
guarantee that a solution satisfies constraints encoded as penalties.

[Algorithms and backends](#algorithms-and-backends) · [Performance](#performance) ·
[Install](#install) · [Quick start](#quick-start) · [中文示例](example/README.md) ·
[Options](#options) · [Troubleshooting](#troubleshooting)

## Algorithms and backends

- **Discrete and ballistic:** `dsb` uses the sign of each position, while `bsb`
  uses the continuous position. dSB also supports [incremental updates and wall freezing](#dsb-options).
- **Ternary:** `tsb-log`, `tsb-lin` and `tsb-exp` use logarithmic, linear and
  exponential threshold schedules, respectively.
- **Adaptive and heated:** `gbsb` gives each spin its own pump. `hbsb` and
  `hdsb` add heating to ballistic and discrete dynamics.
- **Quantized:** `lsb` and `usb` use logarithmic and uniform activation levels.
- **Adiabatic:** `asb` runs without inelastic walls.

Every variant runs on **dense CPU, sparse CPU, dense CUDA and sparse CUDA**.
For graphs with few neighbors per vertex, the sparse backends keep the coupling
matrix in CSR without allocating a dense copy. For highly connected problems,
compare against the dense backend. On CPU, `usb` and `asb` use a reference
interpreter; on CUDA they use native GPU operators.

All four backends accept `float32` (default), `float64`, `float16` and `int8`.
See [GPU and precision](#gpu-and-precision) for TF32 behavior and hardware requirements.

## Performance

### Max-Cut: solve time and solution quality

On Gset G55, incremental updates (dSB + inc.) made dSB **4.9× faster on CPU**
but did not speed it up on either GPU. On the A800, bSB and hDSB took nearly
the same time, yet hDSB reached the target much more often.

[![Mean solve times on G55 and hits per platform. Incremental dSB cut CPU time from 73.72 to 15.11 ms with 31 of 32 hits. On A800, bSB and hDSB took about 11.5 ms but hit the target 4 and 32 times, respectively.](docs/figures/g55-maxcut.png)](docs/figures/g55-maxcut.pdf)

Each dot represents one 1,000-step run with a different seed. A filled dot
means the final cut reached at least 99% of the reference cut. All three
platforms agreed on which runs met the target.

### Ising: scaling to one million spins

On the smaller 3D lattice, CSR was faster than dense storage on all three
platforms. The sparse runs reached a million spins without building a dense
coupling matrix. The curves show time for 256 dSB steps, not time to an optimum.

[![Median dSB time on a 3D lattice. At 4,096 spins, CPU time drops from 141.96 ms with dense storage to 11.56 ms with CSR. At one million spins, CSR takes 1,274.42 ms on CPU, 61.19 ms on A40 and 64.10 ms on A800.](docs/figures/lattice-scaling.png)](docs/figures/lattice-scaling.pdf)

Select either figure to open its vector PDF.

<details>
<summary>Hardware, workloads and timing methodology</summary>

**Hardware.** Intel Xeon Gold 6448Y (8 threads), NVIDIA A40 and NVIDIA A800
80 GB PCIe, each on a separate host. All runs used at most eight CPU threads.
The software stack was sbsolver 0.1.0, Python 3.12, NumPy 2.3.5, Numba 0.65.0
and PyTorch 2.14.0 with CUDA 12.6.

**Timing.** Each solve ran one trajectory. Timings exclude graph construction
and warm-up but include initialization, transfers and result processing.
Early stopping and diagnostics were off.

**Gset G55.** The graph has 5,000 vertices and 12,498 edges. Each configuration
used CSR, FP32 and 1,000 steps, with TF32 permitted on GPU. The bars show means
over seeds 2026–2057 after a warm-up with seed 0. Timing includes configuration
creation and GPU synchronization. The target cut of 10,197 is 99% of the
reference cut of 10,299, rounded up. It is not a certified optimum.

**3D Ising lattice.** Open boundaries and random ±1 nearest-neighbor couplings
give 2.97 million edges at one million spins. Each point is the median of three
warm solves with seed 2026, 256 steps, strict FP32 and both dSB options off.
The configuration was built before timing. Both backends received CSR input,
so dense times include conversion. The A40 point at 262,144 spins varied
substantially: the chart retains the original median of 51.81 ms; a separate
nine-run recheck gave 18.02 ms.

</details>

## Install

Use **Python 3.11 or 3.12** in a virtual environment. From the repository root,
install the package and check the imported version:

```bash
python -m pip install -e .
python -c "import sbsolver; print(sbsolver.__version__)"
```

The CPU core needs only NumPy, SciPy and Numba. The first solve may include JIT
compilation. Install extras only for the features you use:

```bash
python -m pip install -e ".[gpu]"       # CUDA via PyTorch
python -m pip install -e ".[dimod]"     # BQM input and SampleSet export
python -m pip install -e ".[community]" # Community reordering

# All CPU notebooks, including modeling tools
python -m pip install -e . -r example/requirements.txt
```

## Quick start

### Two Ising spins on CPU

With a symmetric coupling of −1 and no bias, opposite spins minimize the energy.
Either `[-1, 1]` or `[1, -1]` gives **−1**.

```python
import numpy as np
from sbsolver import Problem, SolverConfig, solve

J = np.array([[0.0, -1.0], [-1.0, 0.0]])
problem = Problem.from_ising(J, labels=["left", "right"])
config = SolverConfig(variant="dsb", storage="dense", device="cpu", seed=7)
result = solve(problem, config)

print(dict(zip(problem.labels, result.values.tolist())))
print(result.energy_original, result.status, result.steps_run)
np.testing.assert_allclose(result.energy_original, problem.energy(result.values))
```

You must choose `variant`, `storage` and `device`. There is no automatic backend
selection or silent GPU-to-CPU fallback. The default precision is `float32`.
For repeated solves with one configuration, import `SBSolver` from `sbsolver`,
create `solver = SBSolver(config)` once and call `solver.solve(problem)` for each input.

### Sparse QUBO with multiple starts

Choose one project with costs 3, 1 and 2. Penalize selecting anything other
than one project: `cost @ x + 5 * (sum(x) - 1)**2`. Expanding the square gives
`x.T @ Q @ x + 5`. Store each cross term **once** and keep the constant separately.

```python
import numpy as np
import scipy.sparse as sp
from sbsolver import Problem, SolverConfig, solve

Q = sp.csr_array([[-2.0, 10.0, 10.0],
                  [ 0.0, -4.0, 10.0],
                  [ 0.0,  0.0, -3.0]])
external_offset = 5.0
problem = Problem.from_qubo(Q, labels=["A", "B", "C"])
config = SolverConfig(
    variant="dsb", storage="sparse", device="cpu", sparse_layout="rcm",
    dtype="float64", n_steps=500, batch_size=16, return_all=True, seed=7,
)
result = solve(problem, config)
best = result.values[result.best_index]  # batch_size > 1, return_all=True
objective = result.energy_original + external_offset

print(dict(zip(problem.labels, best.tolist())))
print("feasible:", best.sum() == 1, "penalized objective:", objective)
np.testing.assert_allclose(objective, [3, 1, 2] @ best + 5 * (best.sum() - 1)**2)
```

The exact optimum here is `[0, 1, 0]` with cost **1**. The matrix alone scores
that assignment at **−4**. Check feasibility before interpreting the penalized
objective as cost. [Notebook 01](example/01_quickstart.ipynb) checks the expansion
on all eight assignments.

## Examples

The [Chinese notebook guide](example/README.md) includes setup, expected results
and a command to run the entire suite. Each notebook runs independently on CPU.

- [01 · Quick start](example/01_quickstart.ipynb) — solve Ising and QUBO, compare variants and save a receipt.
- [02 · PyQUBO](example/02_pyqubo_maxcut.ipynb) — model balanced Max-Cut and decode a QUBO dictionary.
- [03 · dimod](example/03_dimod_workflow.ipynb) — import a BQM and export one or all samples.
- [04 · JijModeling and OMMX](example/04_jijmodeling_assignment.ipynb) — check assignment constraints against the original model.
- [05 · dSB diagnostics](example/05_dsb_options.ipynb) — compare dSB options and interpret work counters.
- [06 · Integer polynomial](example/06_integer_polynomial.ipynb) — encode bounded integers and check a quadratic objective.

## Input formats

All frontends minimize an objective. The internal convention is
`E(s) = -0.5 * s.T @ J @ s - h.T @ s`, with spins in `{-1, +1}`.
A binary value `x` maps to `s = 2*x - 1`.

- **Ising** — `Problem.from_ising(J, h=None, labels=..., offset=...)` requires a
  symmetric matrix with an exactly zero diagonal. Omitted bias is zero.
  Positive couplings favor equal spins.
- **QUBO** — `Problem.from_qubo(Q, labels=...)` minimizes `x.T @ Q @ x`. Put
  linear terms on the diagonal. For symmetric matrices, split each cross
  coefficient equally between the two entries.
- **Polynomial** — `Problem.from_polynomial(coefficients, n_vars, ...)` uses tuple
  keys: `()` for a constant, `(i,)` for a linear term and `(i, j)` for a quadratic
  term. Quadratize higher degrees first. The default domain is binary. For
  `domain="integer"`, specify `bit_widths` by variable index; width `w` represents
  0 through `2**w - 1`.
- **dimod** — `Problem.from_dimod(bqm)` preserves BINARY or SPIN variables,
  label order and offset. It handles dimod's different SPIN sign convention.

Use NumPy arrays or SciPy CSR matrices/arrays with `float32` or `float64` data for
`J` and `Q`, even for a low-precision solve. For a QUBO dictionary, build a label
index and a CSR matrix as in [Notebook 02](example/02_pyqubo_maxcut.ipynb).
For large sparse inputs, construct CSR directly **and** choose `storage="sparse"`;
converting a dense input later cannot undo its initial allocation.

### Reading a solution

`batch_size=B` starts B trajectories for **one** problem. The scalar energies
always describe the best returned trajectory, not a batch average.

By default, `result.values` holds one assignment of shape `(n_vars,)` and
`result.batch_energies` is `None`. With `return_all=True`, `values` contains
one row per trajectory, shape `(B, n_vars)`, and `batch_energies` contains
the corresponding canonical energies, shape `(B,)`.

- For `B > 1`, `best_index` is the winning trajectory number. Only use it to index
  `values` when returning all rows. For `B = 1`, it is `None`; the single row with
  `return_all=True` is `values[0]`.
- `energy` is the internal Ising score. `energy_original` is the objective supplied
  to `Problem`, equal to `energy + problem.offset` up to rounding. Use
  `problem.energy(values)` to check one assignment.
- Add a frontend's external QUBO constant **only** if it was left outside
  `Problem`. Do not add the BQM offset again after `from_dimod`.
- `to_sampleset(problem, result)` exports only the best binary or spin assignment.
  [Notebook 03](example/03_dimod_workflow.ipynb) shows how to export the entire batch.

## Options

`SolverConfig` is immutable. Use `dataclasses.replace` to change one setting
at a time. For example, to add early stopping to the preceding CPU solve:

```python
from dataclasses import replace
from sbsolver import EarlyStopConfig

stop = EarlyStopConfig(sampling_period=10, convergence_threshold=1e-5,
                       min_steps=100, patience=5)
stopped = solve(problem, replace(config, early_stop=stop))
print(stopped.status, stopped.steps_run, stopped.warnings)
```

### Configuration defaults

**Backend.** Choose a [variant](#algorithms-and-backends), `storage` (`dense`
or `sparse`) and `device` (`cpu` or `gpu`). The default is `dtype="float32"`.
Sparse storage defaults to `sparse_layout="csr"` without reordering. Use
`"rcm"` for reverse Cuthill–McKee ordering or `"community"` for community
reordering. The dense memory budget (`max_dense_bytes`) defaults to 4 GiB
and is capped at half the available memory when known.

**Search budget.** Start with `n_steps=1000`, `batch_size=1` and `seed=0`.
Step and trajectory counts must be positive; seeds must be nonnegative.
Set `return_all=True` to retain every trajectory. Both `early_stop` and
`timeout_s` default to `None`. Specify a positive timeout in seconds.

**Initialization.** By default, the solver generates initial positions using
the variant's initialization half-width. Override the half-width with
`init_range` or supply `x0` with shape `(n_spins,)` or `(n_spins, B)`.
Both default to `None`. Leave `dt=None` and `c0="auto"` to let the solver
choose the step size and coupling scale, or supply positive values.
The receipt records the resolved settings.

### Variants

Every variant accepts `delta` (default `1.0`) in `variant_params`. For example,
`variant="hdsb", variant_params={"gamma": 0.03}` adjusts heating.
The additional parameters and their defaults depend on the variant:

- `gbsb` uses `A=0.2` for the per-spin pump.
- `hbsb` and `hdsb` use `gamma=0.06` for heating.
- `lsb` and `usb` use `threshold=8` and `threshold=10`, respectively.
- `asb` accepts `K=1.0` and `M=4`.

With `dt=None`, `asb` uses 0.25; other variants use `min(0.5, 0.5 * dt_crit)`.
For `tsb-exp`, keep `init_range` at or above 0.7 to avoid the initial dead zone.

### GPU and precision

Install a CUDA-enabled PyTorch build compatible with your driver. Check
`torch.cuda.is_available()` before running this example. For the dense GPU
backend, pass a dense matrix and set `storage="dense"`.

```python
import numpy as np
import scipy.sparse as sp
from sbsolver import Problem, SolverConfig, solve

edge = np.ones(4095, dtype=np.float32)
J = sp.diags([edge, edge], [-1, 1], format="csr")
gpu_config = SolverConfig(
    variant="bsb", storage="sparse", device="gpu", dtype="float32",
    tf32=False, batch_size=32, n_steps=500, seed=11,
)
gpu_result = solve(Problem.from_ising(J), gpu_config)
print(gpu_result.energy, gpu_result.receipt.operator)
```

- GPU `float32` permits TF32 by default. This affects eligible multiplications,
  not storage. The receipt records permission, not actual instruction use.
  Set `tf32=False` for strict FP32.
- Both `float16` and `int8` keep continuous state in FP16. INT8 quantizes coupling
  weights and activations, accumulates integer products and rescales them.
  Low-precision batches are ranked against the original problem. Rounding can
  still change trajectories; compare quality with a full-precision run.
- Sparse GPU FP16 and INT8 require CUDA Triton and compute capability 7.0 or newer.

### dSB options

These independent switches default to `False` and work on every backend and
precision for `variant="dsb"`. Other variants reject them when enabled.

- `incremental=True` maintains the coupling field `J @ s` by updating it when
  spins flip, rather than recomputing it in full. Bias is added separately.
- `freeze_wall_spins=True` skips updates for spins that start at rest on a wall
  and clamp back to it. A coupled neighbor's flip invalidates the skip.
- `diagnostics=True` exposes `result.diagnostics`: flips per step, touched
  entries, computed field rows, skipped spins, initial field computation and
  elapsed time. These counters are not part of the receipt.

[Notebook 05](example/05_dsb_options.ipynb) compares both switches on the same
input. Fewer updates do not guarantee a speedup. Warm up each configuration
and disable diagnostics when timing. For older dense CPU dSB runs with one
trajectory and more than 256 spins, request `incremental=True` explicitly to
use incremental updates; the default now uses full BLAS computation.

## Stopping and reproducibility

`status="max_steps"` means the requested budget ran to completion.
`converged` means all trajectories met the sampled energy-change threshold for
the requested patience. Neither status proves optimality. `degenerate` means
the solver handled an uncoupled problem analytically in zero steps.
`timeout` and `interrupted` indicate an early exit; inspect `steps_run` and
`warnings` before comparing runs.

Save `result.receipt.to_json()` with the input, labels, external constants,
configuration (including any `x0`) and environment versions. The receipt
records the resolved operator, precision, seed, input hashes and scores, not
the matrices or assignments. Restore it with `RunReceipt.from_json(text)`.
Schema v2 separates the recorded configuration and execution fields
(`config_execution_hash`) from the full record including results
(`receipt_hash`). It rejects v1 receipts. A fixed seed does not guarantee
bitwise agreement across hardware, precision modes or dependency versions.

## Troubleshooting

Public solver exceptions inherit from `SBSolverError` and expose `.message`
and `.remedy`. Unknown constructor keywords raise Python's `TypeError`.

- `ProblemValidationError`: check matrix shape, CSR format, label uniqueness
  and, for Ising, symmetry and the zero diagonal.
- `ConfigurationError`: check variant options, numeric ranges, layout and TF32 compatibility.
- `BackendUnavailableError`: check optional dependencies, CUDA visibility and hardware support.
- `MemoryGuardError`: reduce the dense workload or choose sparse storage.
  Sparse inputs with at least 20,000 spins cannot be converted to dense for iteration.
- `NonFiniteError`: check for NaN or infinity, rescale coefficients, increase precision or reduce `dt`.
- `SolveInterruptedError`: no valid step completed. Check the timeout and allow for compilation.

## Further reading and license

- [Development guide](docs/development.md) — installation and test commands
- [Component provenance](docs/provenance.md) — adapted code and attribution

Licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for third-party credits.
