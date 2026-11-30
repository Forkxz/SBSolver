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
pytest -q tests/integration
pytest -q -m memory tests/memory
```

GPU and performance tests are marked `gpu` / `slow` and are skipped automatically when no
CUDA device is visible:

```bash
pytest -q -m "gpu and not slow" tests/integration
```

## Golden data

The golden manifest and instance archives are checked in under `tests/golden/data/`.
Run the quality-floor checks with:

```bash
pytest -q tests/golden
```

## CPU-only installation check

```bash
python -m venv /tmp/sbsolver-cpu-only
/tmp/sbsolver-cpu-only/bin/pip install "numpy>=2.0" "scipy>=1.11" "numba>=0.60"
/tmp/sbsolver-cpu-only/bin/pip install --no-deps .
/tmp/sbsolver-cpu-only/bin/python -c "import sbsolver; print(sbsolver.__version__)"
```

The import must succeed without PyTorch, CUDA, or GPU drivers. `torch` is only imported
lazily inside the GPU backend.

## Packaging note

With PEP 639 license expressions (`license = "Apache-2.0"`), do not add the legacy
`License :: OSI Approved :: ...` classifier; setuptools>=77 rejects the combination.

## Public release synchronization

`Forkxz/SBSolver-Private` is the development repository. Its `public-release`
branch supplies file snapshots to `main` in `Forkxz/SBSolver`; private Git history
is never copied. Make public code changes in the private release branch, not
directly in the public repository.

The private `Sync public release` GitHub Actions workflow runs on pushes to
`public-release` and can also be started manually from the Actions tab. Keep the
workflow and its script on both `main` and `public-release`. Manual runs always
publish the latest `public-release`, regardless of the selected workflow branch.

Before the first run:

1. Generate a dedicated Ed25519 SSH key pair for this workflow. Do not reuse an
   account-wide or server login key.
2. In the public repository, add the public key under Settings > Deploy keys
   and enable **Allow write access**.
3. In the private repository, add the complete private key as the Actions secret
   `PUBLIC_SYNC_SSH_KEY` under Settings > Secrets and variables > Actions.
4. Enable GitHub Actions and allow the workflow to push to public `main`. If
   branch rules block direct pushes, adjust them for the publishing mechanism.

Only tracked `.gitignore`, `LICENSE`, `NOTICE`, `README.md`, `pyproject.toml`,
`docs/`, `example/`, `src/`, and `tests/` are exported. The `.github/` directory and
all other root paths are excluded. Review the release files for confidential
content before publishing; a snapshot does not sanitize its contents. Update
the script's allowlist explicitly when adding another public root path.

The first run creates an independent public `main` commit if the repository is
empty. Later runs append commits, propagate deletions, and skip identical
snapshots. They never force-push or synchronize private branches or tags. A
nonempty destination without `main` is rejected rather than silently replaced.
Treat public `main` as generated content: direct edits are overwritten by the
next snapshot. Concurrent runs are serialized; a conflicting remote update
causes the push to fail explicitly.
