# Development Guide

## Environment

Python 3.11 or 3.12 is required. Create an isolated environment and install the
package with the development extras:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

For a source-tree checkout without installation, prefix commands with `PYTHONPATH=src`.

## Fast test suites

```bash
pytest -q tests/contract tests/unit
pytest -q -m "not gpu and not slow" tests/integration
pytest -q -m memory tests/memory
```

For GPU tests, install the `gpu` extra with a CUDA-enabled PyTorch build.
Use a machine with a visible CUDA device:

```bash
pytest -q -m "gpu and not slow" tests/integration
```

## Golden data

The golden manifest and instance archives are checked in under `tests/golden/data/`.
Run the quality-floor checks with:

```bash
pytest -q tests/golden
```

## Examples

See the [notebook guide](../example/README.md) for the example environment,
optional modeling dependencies and instructions to run all notebooks.
