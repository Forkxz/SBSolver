"""Contract tests for ``SolverConfig`` and ``EarlyStopConfig``.

Validates ``the configuration contract`` (fields, defaults, validation, frozen/slots
semantics, backend/dtype matrix, ``variant_params`` schema, ``sparse_layout``
and ``tf32`` rules).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb


def make_problem():
    return sb.Problem.from_ising(H.make_path(6))


# ---------------------------------------------------------------------------
# Required fields, defaults, value-object semantics
# ---------------------------------------------------------------------------


def test_required_fields_and_positional_storage_device():
    cfg = sb.SolverConfig("dsb", "dense", "cpu")
    assert cfg.variant == "dsb"
    assert cfg.storage == "dense"
    assert cfg.device == "cpu"


def test_c0_override_and_validation():
    cfg = sb.SolverConfig(
        variant="dsb", storage="dense", device="cpu", c0=2.5
    )
    assert cfg.c0 == 2.5
    for bad in (0.0, -1.0, float("nan"), float("inf"), "bad", True):
        with pytest.raises(sb.ConfigurationError):
            sb.SolverConfig(
                variant="dsb", storage="dense", device="cpu", c0=bad
            )


def test_required_fields_missing_raise_type_error():
    with pytest.raises(TypeError):
        sb.SolverConfig(variant="dsb", storage="dense")
    with pytest.raises(TypeError):
        sb.SolverConfig(variant="dsb", device="cpu")
    with pytest.raises(TypeError):
        sb.SolverConfig(storage="dense", device="cpu")


def test_defaults_match_contract():
    cfg = sb.SolverConfig(variant="dsb", storage="dense", device="cpu")
    assert cfg.dtype == "float32"
    assert cfg.sparse_layout == "csr"
    assert cfg.n_steps == 1000
    assert cfg.dt is None
    assert cfg.x0 is None
    assert cfg.init_range is None
    assert cfg.batch_size == 1
    assert cfg.seed == 0
    assert cfg.early_stop is None
    assert cfg.timeout_s is None
    assert cfg.max_dense_bytes == 4294967296
    assert cfg.tf32 is False
    assert cfg.return_all is False
    assert dict(cfg.variant_params) == {}
    assert cfg.c0 == "auto"


def test_config_is_frozen_and_slotted():
    cfg = sb.SolverConfig(variant="dsb", storage="dense", device="cpu")
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.seed = 3
    assert not hasattr(cfg, "__dict__"), "SolverConfig must use slots=True"


def test_early_stop_config_defaults_and_frozen():
    es = sb.EarlyStopConfig()
    assert es.sampling_period == 10
    assert es.convergence_threshold == 1e-5
    assert es.min_steps == 0
    assert es.patience == 3
    with pytest.raises(dataclasses.FrozenInstanceError):
        es.patience = 9
    assert not hasattr(es, "__dict__"), "EarlyStopConfig must use slots=True"


def test_unknown_keyword_argument_raises_type_error():
    with pytest.raises(TypeError):
        sb.SolverConfig(
            variant="dsb", storage="dense", device="cpu", no_such_option=True
        )


# ---------------------------------------------------------------------------
# Invalid scalar values -> ConfigurationError
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"variant": "no-such-variant"},
        {"storage": "auto"},
        {"device": "auto"},
        {"device": "tpu"},
        {"dtype": "bfloat16"},
        {"n_steps": 0},
        {"n_steps": -5},
        {"dt": 0.0},
        {"dt": -0.1},
        {"dt": float("inf")},
        {"init_range": 0.0},
        {"init_range": -1.0},
        {"batch_size": 0},
        {"seed": -1},
        {"timeout_s": 0.0},
        {"timeout_s": -2.0},
        {"max_dense_bytes": 0},
        {"max_dense_bytes": -1},
        {"early_stop": {"sampling_period": 1}},
    ],
)
def test_invalid_values_raise_configuration_error(kwargs):
    base = {"variant": "dsb", "storage": "dense", "device": "cpu"}
    base.update(kwargs)
    with pytest.raises(sb.ConfigurationError):
        sb.SolverConfig(**base)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sampling_period": 0},
        {"sampling_period": -1},
        {"convergence_threshold": 0.0},
        {"convergence_threshold": -1e-5},
        {"min_steps": -1},
        {"patience": 0},
    ],
)
def test_invalid_early_stop_values_raise_configuration_error(kwargs):
    with pytest.raises(sb.ConfigurationError):
        sb.EarlyStopConfig(**kwargs)


def test_early_stop_min_steps_above_n_steps_is_rejected():
    problem = make_problem()
    with pytest.raises(sb.ConfigurationError):
        cfg = sb.SolverConfig(
            variant="dsb",
            storage="dense",
            device="cpu",
            n_steps=5,
            early_stop=sb.EarlyStopConfig(min_steps=6),
        )
        sb.solve(problem, cfg)


# ---------------------------------------------------------------------------
# Backend / dtype matrix (the configuration contract)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("dtype", ["float32", "float64", "float16", "int8"])
def test_supported_dtype_matrix_combinations_construct(storage, device, dtype):
    cfg = sb.SolverConfig(
        variant="dsb", storage=storage, device=device, dtype=dtype
    )
    assert cfg.dtype == dtype


# ---------------------------------------------------------------------------
# Every catalogue variant accepts every backend/dtype in the matrix.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["usb", "asb"])
@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_tier_c_gpu_matrix_combinations_construct(variant, storage, dtype):
    cfg = sb.SolverConfig(
        variant=variant, storage=storage, device="gpu", dtype=dtype
    )
    assert cfg.device == "gpu"
    assert cfg.dtype == dtype


@pytest.mark.parametrize("variant", ["usb", "asb"])
@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("dtype", ["float16", "int8"])
def test_tier_c_low_precision_matrix_constructs(variant, storage, device, dtype):
    cfg = sb.SolverConfig(
        variant=variant, storage=storage, device=device, dtype=dtype
    )
    assert cfg.storage == storage
    assert cfg.device == device
    assert cfg.dtype == dtype


# ---------------------------------------------------------------------------
# sparse_layout and tf32 rules
# ---------------------------------------------------------------------------


def test_sparse_layout_csr_rcm_community_accepted_for_sparse():
    for layout in ("csr", "rcm", "community"):
        cfg = sb.SolverConfig(
            variant="dsb", storage="sparse", device="cpu", sparse_layout=layout
        )
        assert cfg.sparse_layout == layout


def test_sparse_layout_reordering_with_dense_storage_is_rejected():
    for layout in ("rcm", "community"):
        with pytest.raises(sb.ConfigurationError):
            sb.SolverConfig(
                variant="dsb", storage="dense", device="cpu", sparse_layout=layout
            )


def test_invalid_sparse_layout_is_rejected():
    with pytest.raises(sb.ConfigurationError):
        sb.SolverConfig(
            variant="dsb", storage="sparse", device="cpu", sparse_layout="metis"
        )


def test_tf32_requires_gpu_float32():
    with pytest.raises(sb.ConfigurationError):
        sb.SolverConfig(
            variant="dsb", storage="dense", device="cpu", dtype="float32", tf32=True
        )
    with pytest.raises(sb.ConfigurationError):
        sb.SolverConfig(
            variant="dsb", storage="dense", device="gpu", dtype="float64", tf32=True
        )
    cfg = sb.SolverConfig(
        variant="dsb", storage="dense", device="gpu", dtype="float32", tf32=True
    )
    assert cfg.tf32 is True


@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("dtype", [None, "float32", "float64", "float16", "int8"])
def test_tf32_resolves_by_device_and_dtype_and_honors_strict_override(storage, device, dtype):
    dtype_args = {} if dtype is None else {"dtype": dtype}
    default = sb.SolverConfig("bsb", storage, device, **dtype_args)
    strict = sb.SolverConfig("bsb", storage, device, tf32=False, **dtype_args)
    assert default.tf32 is (device == "gpu" and (dtype is None or dtype == "float32"))
    assert strict.tf32 is False
    assert strict.dtype == default.dtype == (dtype or "float32")


@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("dtype", ["float16", "int8"])
def test_tf32_cannot_replace_requested_low_precision(storage, dtype):
    with pytest.raises(sb.ConfigurationError, match="tf32"):
        sb.SolverConfig("dsb", storage, "gpu", dtype=dtype, tf32=True)


# ---------------------------------------------------------------------------
# variant_params schema
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("variant", "params"),
    [
        ("dsb", {"delta": 0.5}),
        ("bsb", {"delta": 2.0}),
        ("tsb-log", {"delta": 0.75}),
        ("tsb-lin", {"delta": 1.5}),
        ("tsb-exp", {"delta": 0.25}),
        ("gbsb", {"delta": 1.0, "A": 0.0}),
        ("hbsb", {"delta": 1.0, "gamma": 0.0}),
        ("hdsb", {"delta": 1.0, "gamma": 0.12}),
        ("lsb", {"delta": 1.0, "threshold": 4}),
        ("usb", {"delta": 1.0, "threshold": 12}),
        ("asb", {"delta": 1.0, "K": 2.0, "M": 8}),
    ],
)
def test_valid_variant_params_are_accepted(variant, params):
    cfg = sb.SolverConfig(
        variant=variant,
        storage="dense",
        device="cpu",
        dt=0.1,
        init_range=0.8 if variant == "tsb-exp" else 0.5,
        variant_params=params,
    )
    assert dict(cfg.variant_params) == params


@pytest.mark.parametrize(
    ("variant", "params"),
    [
        ("dsb", {"unknown": 1.0}),
        ("dsb", {"A": 0.2}),            # belongs to gbsb
        ("bsb", {"gamma": 0.06}),       # belongs to hbsb/hdsb
        ("tsb-log", {"threshold": 8}),  # belongs to lsb/usb
        ("dsb", {"delta": 0.0}),
        ("dsb", {"delta": -1.0}),
        ("dsb", {"delta": float("nan")}),
        ("dsb", {"delta": float("inf")}),
        ("gbsb", {"A": -0.1}),
        ("hbsb", {"gamma": -0.1}),
        ("lsb", {"threshold": 0}),
        ("lsb", {"threshold": 2.5}),
        ("usb", {"threshold": -3}),
        ("asb", {"K": 0.0}),
        ("asb", {"M": 0}),
        ("asb", {"M": 2.5}),
    ],
)
def test_invalid_variant_params_raise_configuration_error(variant, params):
    with pytest.raises(sb.ConfigurationError):
        sb.SolverConfig(
            variant=variant,
            storage="dense",
            device="cpu",
            dt=0.1,
            init_range=0.8 if variant == "tsb-exp" else 0.5,
            variant_params=params,
        )


@pytest.mark.parametrize(
    "common_key",
    ["n_steps", "dt", "x0", "init_range", "batch_size", "seed", "early_stop",
     "heated", "schedule", "tau0"],
)
def test_common_fields_must_not_be_repeated_in_variant_params(common_key):
    value = 1.0 if common_key != "x0" else np.zeros(3)
    with pytest.raises(sb.ConfigurationError):
        sb.SolverConfig(
            variant="dsb",
            storage="dense",
            device="cpu",
            variant_params={common_key: value},
        )


def test_variant_params_are_copied_and_frozen():
    params = {"delta": 0.5}
    cfg = sb.SolverConfig(
        variant="dsb", storage="dense", device="cpu", variant_params=params
    )
    params["delta"] = 99.0
    assert dict(cfg.variant_params) == {"delta": 0.5}
    with pytest.raises(TypeError):
        cfg.variant_params["delta"] = 1.0


# ---------------------------------------------------------------------------
# x0 handling
# ---------------------------------------------------------------------------


def test_x0_is_copied_and_read_only():
    x0 = np.linspace(-0.5, 0.5, 6)
    cfg = sb.SolverConfig(
        variant="dsb", storage="dense", device="cpu", x0=x0
    )
    x0[0] = 123.0
    stored = np.asarray(cfg.x0)
    assert stored[0] == pytest.approx(-0.5)
    assert stored.flags.writeable is False


def test_x0_batch_shape_is_accepted():
    x0 = np.zeros((6, 2))
    cfg = sb.SolverConfig(
        variant="dsb",
        storage="dense",
        device="cpu",
        batch_size=2,
        x0=x0,
    )
    assert np.asarray(cfg.x0).shape == (6, 2)


def test_x0_bad_rank_and_non_finite_are_rejected():
    with pytest.raises(sb.ConfigurationError):
        sb.SolverConfig(
            variant="dsb", storage="dense", device="cpu", x0=np.zeros((2, 3, 4))
        )
    with pytest.raises(sb.ConfigurationError):
        sb.SolverConfig(
            variant="dsb", storage="dense", device="cpu", x0=[0.0, np.nan]
        )


# ---------------------------------------------------------------------------
# Dead-zone-aware initialization guardrail (the variant contract)
# ---------------------------------------------------------------------------


def test_tsb_exp_init_range_below_dead_zone_is_rejected():
    problem = make_problem()
    with pytest.raises(sb.ConfigurationError):
        cfg = sb.SolverConfig(
            variant="tsb-exp",
            storage="dense",
            device="cpu",
            dt=0.1,
            init_range=0.69,
        )
        sb.solve(problem, cfg)


def test_tsb_exp_init_range_at_dead_zone_boundary_is_accepted():
    problem = make_problem()
    cfg = sb.SolverConfig(
        variant="tsb-exp",
        storage="dense",
        device="cpu",
        dt=0.1,
        init_range=0.7,
        n_steps=2,
    )
    solution = sb.solve(problem, cfg)
    assert solution.receipt.init_range == pytest.approx(0.7)


def test_tsb_exp_default_init_range_clears_dead_zone():
    problem = make_problem()
    cfg = sb.SolverConfig(
        variant="tsb-exp", storage="dense", device="cpu", dt=0.1, n_steps=2
    )
    solution = sb.solve(problem, cfg)
    assert solution.receipt.init_range == pytest.approx(0.8)
    assert solution.receipt.init_range >= 2 * 0.35
