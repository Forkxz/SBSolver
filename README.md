# sbsolver (v0.1.0)

Unified Simulated Bifurcation (SB) solver for Ising, QUBO, polynomial, and `dimod` models.
The caller explicitly chooses the algorithm variant, its parameters, dense or sparse
storage, CPU or GPU, and the numeric precision. The library never infers or silently
switches any of them.

- Canonical energy: `E_std(s) = -0.5 * s^T J s - h^T s`, `s in {-1, +1}^N`
- One symplectic-Euler skeleton; variants differ only in activation, pump, and heating
- Four static backends: dense CPU, sparse CPU, dense GPU, sparse GPU
- Zero densification on sparse paths
- Reproducible `RunReceipt` with structural hashes and a content hash

## Install

```bash
# CPU-only core (NumPy, SciPy, Numba)
pip install sbsolver

# Optional extras
pip install "sbsolver[gpu]"        # PyTorch CUDA backend
pip install "sbsolver[dimod]"      # dimod models and SampleSet export
pip install "sbsolver[community]"  # community reordering
```

For development, install the package in editable mode or use `PYTHONPATH=src`; see
[`docs/development.md`](docs/development.md).

## Quick start

```python
import numpy as np
from sbsolver import Problem, SolverConfig, solve

J = np.array([[0.0, -1.0], [-1.0, 0.0]])
problem = Problem.from_ising(J, h=np.zeros(2))

solution = solve(
    problem,
    SolverConfig(variant="dsb", storage="dense", device="cpu", seed=7),
)

print(solution.values)            # user-domain assignment
print(solution.energy)            # canonical E_std
print(solution.energy_original)   # user-domain objective
print(solution.status)            # converged | max_steps | timeout | interrupted | degenerate
print(solution.receipt.receipt_hash)
```

QUBO input and explicit sparse CPU storage:

```python
import scipy.sparse as sp
from sbsolver import Problem, SolverConfig, solve

Q = sp.csr_array([[0.0, 1.0], [1.0, 0.0]])
problem = Problem.from_qubo(Q)

solution = solve(
    problem,
    SolverConfig(
        variant="tsb-log",
        storage="sparse",
        device="cpu",
        dtype="float32",
        sparse_layout="rcm",
        n_steps=2000,
        batch_size=8,
        seed=1234,
    ),
)
```

Dense GPU batch solve (requires the `gpu` extra and a CUDA device):

```python
import numpy as np
from sbsolver import Problem, SolverConfig, solve

N = 256
rng = np.random.default_rng(0)
W = rng.normal(size=(N, N)).astype(np.float32)
J = (W + W.T) / 2.0
np.fill_diagonal(J, 0.0)
problem = Problem.from_ising(J)

solution = solve(
    problem,
    SolverConfig(
        variant="bsb",
        storage="dense",
        device="gpu",
        dtype="float32",
        batch_size=64,
        n_steps=500,
        seed=3,
        return_all=True,
    ),
)
print(solution.energy, solution.best_index, solution.receipt.operator)
```

Sparse GPU zero-copy CSR solve (requires the `gpu` extra and a CUDA device):

```python
import numpy as np
import scipy.sparse as sp
from sbsolver import Problem, SolverConfig, solve

N = 4096
ones = np.ones(N - 1, dtype=np.float32)
J = sp.csr_array(sp.diags([ones, ones], [1, -1], shape=(N, N), format="csr"))
problem = Problem.from_ising(J)

solution = solve(
    problem,
    SolverConfig(
        variant="dsb",
        storage="sparse",
        device="gpu",
        dtype="float32",
        n_steps=500,
        seed=11,
    ),
)
print(solution.energy, solution.receipt.operator)
```

Tier-C GPU solve (`usb` on dense GPU with FP16, `asb` on sparse GPU):

```python
import numpy as np
from sbsolver import Problem, SolverConfig, solve

N = 64
rng = np.random.default_rng(0)
W = rng.normal(size=(N, N)).astype(np.float32)
J = (W + W.T) / 2.0
np.fill_diagonal(J, 0.0)
problem = Problem.from_ising(J)

usb = solve(
    problem,
    SolverConfig(
        variant="usb",
        storage="dense",
        device="gpu",
        dtype="float16",
        n_steps=500,
        seed=11,
    ),
)
assert usb.receipt.operator == "dense_gpu_tensorcore"

asb = solve(
    problem,
    SolverConfig(
        variant="asb",
        storage="sparse",
        device="gpu",
        dtype="float32",
        n_steps=500,
        seed=11,
    ),
)
assert asb.receipt.operator == "sparse_gpu_csr"
```

## Examples

Runnable Jupyter notebooks live in [`example/`](example/). They cover the core API and
frontend integrations:

| Notebook | Topic |
|---|---|
| [`01_quickstart.ipynb`](example/01_quickstart.ipynb) | Ising/QUBO input, variants, batch runs, sparse CPU, early stopping, receipts |
| [`02_pyqubo_maxcut.ipynb`](example/02_pyqubo_maxcut.ipynb) | PyQUBO balanced Max-Cut model → `to_qubo()` → `Problem.from_qubo` |
| [`03_dimod_workflow.ipynb`](example/03_dimod_workflow.ipynb) | dimod BQM/QUBO input, `to_sampleset`, batch trajectories, exact cross-check |
| [`04_jijmodeling_assignment.ipynb`](example/04_jijmodeling_assignment.ipynb) | JijModeling 2.x constrained assignment → OMMX `to_qubo()` |

See [`example/README.md`](example/README.md) for dependencies and the isolated
environment setup. The notebook narratives are in Chinese.

## Options

| Field | Values | Default | Notes |
|---|---|---|---|
| `variant` | `dsb`, `tsb-log`, `tsb-lin`, `tsb-exp`, `bsb`, `gbsb`, `hbsb`, `hdsb`, `lsb`, `usb`, `asb` | required | every variant supports all four backends |
| `storage` | `dense`, `sparse` | required | no `auto` |
| `device` | `cpu`, `gpu` | required | no `auto` |
| `dtype` | `float32`, `float64`, `float16`, `int8` | `float32` | matrix below |
| `sparse_layout` | `csr`, `rcm`, `community` | `csr` | dense requires `csr` |
| `n_steps` | int `>= 1` | `1000` | budget-aligned pump |
| `dt` | float `> 0` or `None` | `None` | resolved to `min(0.5, 0.5*dt_crit)` |
| `x0` | array `(N,)` or `(N, B)` or `None` | `None` | SplitMix64 initialization |
| `init_range` | float `> 0` or `None` | variant default | enforces `r0 >= 2*tau0` |
| `batch_size` | int `>= 1` | `1` | independent trajectories |
| `seed` | int `>= 0` | `0` | per-trajectory SplitMix64 seeds |
| `early_stop` | `EarlyStopConfig` or `None` | `None` | disabled by default |
| `timeout_s` | float `> 0` or `None` | `None` | best-so-far on timeout |
| `max_dense_bytes` | int `> 0` | 4 GiB | also capped at 50% of available memory |
| `tf32` | bool | `False` | GPU float32 only |
| `return_all` | bool | `False` | populate `batch_energies` |
| `variant_params` | mapping | `{}` | `delta`, `A`, `gamma`, `threshold`, `K`, `M` per variant |

### Backend and dtype matrix

| storage / device | `float32` | `float64` | `float16` | `int8` |
|---|---|---|---|---|
| dense / cpu | yes | yes | no | no |
| sparse / cpu | yes | yes | no | no |
| dense / gpu | yes | yes | yes | yes |
| sparse / gpu | yes | yes | no | no |

Every catalogue variant, including the Tier-C variants `usb` and `asb`, supports every
listed combination; there are no variant-specific backend or precision restrictions.
Unsupported combinations raise `ConfigurationError` with a remedy. Requesting GPU
without an available CUDA device raises `BackendUnavailableError`; there is no CPU
fallback.

### Sparse layout

- `csr` (default): no reordering.
- `rcm`: opt-in reverse Cuthill-McKee bandwidth reduction, pure CSR permutation.
- `community`: opt-in community reordering; requires `igraph`/Leiden or the NetworkX
  fallback.

The returned assignment is always in the original variable order.

### Early stopping

```python
from sbsolver import EarlyStopConfig

config = SolverConfig(
    variant="dsb",
    storage="sparse",
    device="cpu",
    early_stop=EarlyStopConfig(
        sampling_period=10,
        convergence_threshold=1e-5,
        min_steps=0,
        patience=3,
    ),
)
```

`status == "converged"` means early stopping fired; `steps_run` is the actual number of
steps executed.

## Variants

| Tier | Variants | Backends |
|---|---|---|
| A | `dsb`, `tsb-log`, `tsb-lin`, `tsb-exp`, `bsb` | all four |
| B | `gbsb`, `hbsb`, `hdsb`, `lsb` | all four |
| C | `usb`, `asb` | all four (CPU reference interpreter; native GPU operators, including `float16`/`int8` on dense GPU) |

Tier-C GPU solves use the same operators as the other variants: `dense_gpu_addmm` on
dense GPU `float32`/`float64`, `dense_gpu_tensorcore` on dense GPU `float16`/`int8`,
`sparse_gpu_fused`/`sparse_gpu_csr` on sparse GPU. `asb` has no inelastic wall and is
never routed through the fused wall-bounded kernel; it always records `sparse_gpu_csr`
on sparse GPU.

The activation, pump, and heating slots for every variant are defined in
`src/sbsolver/variants/`.

## Errors

| Error | Built-in base | Raised when |
|---|---|---|
| `ConfigurationError` | `RuntimeError` | unknown option, invalid range, unsupported combination |
| `BackendUnavailableError` | `RuntimeError` | GPU requested but unavailable |
| `MemoryGuardError` | `MemoryError` | dense budget exceeded or sparse `N >= 20,000` requested dense |
| `ProblemValidationError` | `Exception` | shape, dtype, symmetry, diagonal, CSR, label, offset violation |
| `NonFiniteError` | `Exception` | non-finite input, state, or result |
| `SolveInterruptedError` | `Exception` | interruption before any valid step |

Every error exposes `.message` and `.remedy`.

## Documentation

- `example/` - runnable Jupyter notebooks covering the core API and integrations
- `docs/development.md` - development and test workflow
- `docs/provenance.md` - component reuse matrix and licenses

## License and attribution

Apache-2.0. See `LICENSE` and `NOTICE`. The implementation reuses design elements and
adapted code from MindQuantum (Apache-2.0), `pqblocks-sparse-bifurcation` (Apache-2.0),
and `simulated-bifurcation-algorithm` (MIT); see `docs/provenance.md`.
