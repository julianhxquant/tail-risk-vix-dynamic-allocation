"""Check the VaR/CVaR ordering and the closed-form Student-t expected shortfall."""

from __future__ import annotations

import numpy as np
import pytest

from tail_risk_metrics import (
    StudentTFit,
    excess_kurtosis,
    historical_cvar,
    historical_var,
    student_t_cvar_from_params,
    student_t_var_from_params,
    tail_ratio,
)


def test_historical_cvar_is_worse_than_var() -> None:
    rng = np.random.default_rng(3)
    sample = rng.standard_t(5.0, size=20_000) * 0.01
    for level in (0.95, 0.99):
        var = historical_var(sample, level)
        cvar = historical_cvar(sample, level)
        assert cvar <= var


def test_student_t_expected_shortfall_matches_simulation() -> None:
    fit = StudentTFit(df=6.0, loc=0.0003, scale=0.012)
    rng = np.random.default_rng(11)
    sample = fit.loc + fit.scale * rng.standard_t(fit.df, size=500_000)
    theoretical_var = student_t_var_from_params(fit, 0.95)
    tail = sample[sample <= theoretical_var]
    simulated = float(tail.mean())
    closed_form = student_t_cvar_from_params(fit, 0.95)
    assert closed_form < theoretical_var < 0.0
    assert closed_form == pytest.approx(simulated, rel=0.0, abs=8e-4)


def test_tail_ratio_of_a_symmetric_sample_is_near_one() -> None:
    rng = np.random.default_rng(5)
    sample = rng.normal(0.0, 0.01, size=100_000)
    assert tail_ratio(sample) == pytest.approx(1.0, abs=0.05)


def test_student_t_sample_has_heavier_excess_kurtosis_than_gaussian() -> None:
    rng = np.random.default_rng(9)
    fat = rng.standard_t(5.0, size=30_000)
    thin = rng.normal(size=30_000)
    assert excess_kurtosis(fat) > excess_kurtosis(thin)
