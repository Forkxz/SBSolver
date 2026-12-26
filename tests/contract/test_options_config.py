"""Contract tests for the dSB incremental/freeze/diagnostics configuration."""

from __future__ import annotations

import numpy as np
import pytest

import sbsolver as sb
from sbsolver import options as opt


def _cfg(**kwargs):
    params = dict(variant="dsb", storage="dense", device="cpu", dtype="float32")
    params.update(kwargs)
    return sb.SolverConfig(**params)


def test_option_defaults_are_disabled():
    cfg = _cfg()
    assert cfg.incremental is False
    assert cfg.freeze_wall_spins is False
    assert cfg.diagnostics is False


@pytest.mark.parametrize(
    "field", ["incremental", "freeze_wall_spins", "diagnostics"]
)
@pytest.mark.parametrize("bad", [0, 1, None, "true", [], np.bool_(True)])
def test_option_fields_reject_non_bool(field, bad):
    with pytest.raises(sb.ConfigurationError) as excinfo:
        _cfg(**{field: bad})
    message = excinfo.value.message
    assert field in message
    assert "bool" in message
    assert "True" in excinfo.value.remedy and "False" in excinfo.value.remedy


NON_DSB_VARIANTS = [
    "tsb-log",
    "tsb-lin",
    "tsb-exp",
    "bsb",
    "gbsb",
    "hbsb",
    "hdsb",
    "lsb",
    "usb",
    "asb",
]


@pytest.mark.parametrize("variant", NON_DSB_VARIANTS)
@pytest.mark.parametrize(
    "field", ["incremental", "freeze_wall_spins"]
)
@pytest.mark.parametrize("dtype", ["float32", "float16", "int8"])
def test_options_rejected_for_non_dsb(variant, field, dtype):
    with pytest.raises(sb.ConfigurationError) as excinfo:
        _cfg(variant=variant, dtype=dtype, **{field: True})
    text = (excinfo.value.message + " " + excinfo.value.remedy).lower()
    assert "dsb" in text
    assert "only supported" in text
    assert "disable" in text or "false" in text
    assert "use variant='dsb'" in excinfo.value.remedy


@pytest.mark.parametrize("variant", NON_DSB_VARIANTS)
@pytest.mark.parametrize("dtype", ["float32", "float16", "int8"])
def test_diagnostics_rejected_for_non_dsb(variant, dtype):
    with pytest.raises(sb.ConfigurationError) as excinfo:
        _cfg(variant=variant, dtype=dtype, diagnostics=True)
    assert "diagnostics" in excinfo.value.message
    assert "dsb" in excinfo.value.message.lower()
    assert "diagnostics=False" in excinfo.value.remedy
    assert "use variant='dsb'" in excinfo.value.remedy


@pytest.mark.parametrize(
    "field", ["incremental", "freeze_wall_spins", "diagnostics"]
)
def test_common_field_duplicate_guard(field):
    with pytest.raises(sb.ConfigurationError) as excinfo:
        _cfg(variant_params={field: True})
    assert field in excinfo.value.message
    assert "common" in excinfo.value.message.lower()
    assert "duplicate" in excinfo.value.message.lower()


def test_named_exclusion_error(monkeypatch):
    key = ("dense", "cpu", "float32", "incremental")
    monkeypatch.setitem(
        opt.UNSUPPORTED_OPTION_COMBINATIONS, key, "accumulator loss too large"
    )
    with pytest.raises(sb.ConfigurationError) as excinfo:
        _cfg(incremental=True)
    message = excinfo.value.message
    assert (
        "(variant='dsb', storage='dense', device='cpu', dtype='float32', "
        "incremental=True, freeze_wall_spins=False)"
    ) in message
    assert "accumulator loss too large" in message
    assert "incremental" in excinfo.value.remedy
    # diagnostics alone is still valid
    _cfg(incremental=False, diagnostics=True)


def test_named_exclusion_freeze_only(monkeypatch):
    key = ("dense", "cpu", "float32", "freeze_wall_spins")
    monkeypatch.setitem(
        opt.UNSUPPORTED_OPTION_COMBINATIONS, key, "prefield drift"
    )
    with pytest.raises(sb.ConfigurationError) as excinfo:
        _cfg(freeze_wall_spins=True)
    assert "prefield drift" in excinfo.value.message
    assert "freeze_wall_spins=True" in excinfo.value.message
    assert "freeze_wall_spins=False" in excinfo.value.remedy


def test_exclusion_checked_deterministically_incremental_first(monkeypatch):
    monkeypatch.setitem(
        opt.UNSUPPORTED_OPTION_COMBINATIONS,
        ("dense", "cpu", "float32", "incremental"),
        "incremental reason",
    )
    monkeypatch.setitem(
        opt.UNSUPPORTED_OPTION_COMBINATIONS,
        ("dense", "cpu", "float32", "freeze_wall_spins"),
        "freeze reason",
    )
    with pytest.raises(sb.ConfigurationError) as excinfo:
        _cfg(incremental=True, freeze_wall_spins=True)
    assert "incremental reason" in excinfo.value.message
    assert "freeze reason" not in excinfo.value.message


def test_named_exclusions_do_not_apply_when_option_disabled(monkeypatch):
    key = ("dense", "cpu", "float32", "incremental")
    monkeypatch.setitem(
        opt.UNSUPPORTED_OPTION_COMBINATIONS, key, "incremental reason"
    )
    _cfg(incremental=False, freeze_wall_spins=True)


def test_optimized_one_and_zero_are_rejected_for_option_fields():
    for field in ("incremental", "freeze_wall_spins", "diagnostics"):
        for bad in (0, 1):
            with pytest.raises(sb.ConfigurationError):
                _cfg(**{field: bad})
