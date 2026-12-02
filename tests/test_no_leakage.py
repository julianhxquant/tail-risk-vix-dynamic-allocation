"""No look-ahead in the level, the valuation tilt, or the walk-forward choice.

The book held on day t has to be a function of information through the close of
t-1. Training thresholds and the chosen preset have to be a function of the
training window only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from allocator import AllocationConfig, build_allocation
from backtester import INTEGRATED_POLICY, POLICY_PRESETS, map_fall_point, walk_forward, walk_forward_optimized
from data_loader import ASSETS, DEFAULT_DATA_DIR, generate_synthetic_prices, market_data_from_prices
from regime_signals import SignalConfig, build_regime_signals
from valuation import _shiller_month, load_pe_ratio


def _panel(rows: int = 80, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2016-01-04", periods=rows)
    shock = rng.normal(0.0003, 0.008, size=(rows, 4))
    prices = np.empty_like(shock)
    prices[0] = 100.0
    for t in range(1, rows):
        prices[t] = prices[t - 1] * (1.0 + shock[t])
    frame = pd.DataFrame(prices, index=index, columns=list(ASSETS))
    frame["VIX"] = 16.0
    frame["VIX3M"] = 18.0
    frame.index.name = "date"
    return frame


def _pe(index: pd.Index, value: float = 18.0) -> pd.Series:
    return pd.Series(value, index=index, name="pe_ratio")


def test_shiller_month_codes_keep_october() -> None:
    assert _shiller_month(1871.01) == pd.Timestamp("1871-01-01")
    assert _shiller_month(1871.09) == pd.Timestamp("1871-09-01")
    assert _shiller_month(1871.10) == pd.Timestamp("1871-10-01")
    assert _shiller_month(1871.11) == pd.Timestamp("1871-11-01")
    assert _shiller_month(1871.12) == pd.Timestamp("1871-12-01")


def test_executed_level_is_the_previous_close() -> None:
    prices = _panel(90, seed=1)
    prices.iloc[40:55, prices.columns.get_loc("VIX")] = 36.0
    prices.iloc[40:55, prices.columns.get_loc("VIX3M")] = 30.0
    signals = build_regime_signals(prices, SignalConfig())
    expected = signals.raw_level.shift(1).fillna(0).astype(int)
    pd.testing.assert_series_equal(signals.level.astype(int), expected, check_names=False)
    assert int(signals.level.iloc[40]) == 0
    assert int(signals.raw_level.iloc[40]) >= 3
    assert int(signals.level.iloc[41]) == int(signals.raw_level.iloc[40])


def test_fast_but_not_violent_move_is_level_one() -> None:
    prices = _panel(40, seed=2)
    prices.iloc[30:, prices.columns.get_loc("VIX")] = 22.0
    prices.iloc[30:, prices.columns.get_loc("VIX3M")] = 21.5
    signals = build_regime_signals(prices, SignalConfig())
    assert int(signals.raw_level.iloc[30]) == 1


def test_falling_vix_does_not_set_a_buy() -> None:
    prices = _panel(40, seed=9)
    prices.iloc[30, prices.columns.get_loc("VIX")] = 50.0
    prices.iloc[31, prices.columns.get_loc("VIX")] = 42.0
    prices.iloc[30:32, prices.columns.get_loc("VIX3M")] = 30.0
    signals = build_regime_signals(prices, SignalConfig(momentum_min_probability=1.01))
    assert int(signals.raw_level.iloc[30]) == 4
    assert int(signals.raw_level.iloc[31]) == 0
    assert int(signals.level.iloc[31]) == 4
    assert int(signals.level.iloc[32]) == 0


def test_overweight_is_held_while_the_swing_probability_stays_up() -> None:
    prices = _panel(40, seed=9)
    prices.iloc[30, prices.columns.get_loc("VIX")] = 50.0
    prices.iloc[31:, prices.columns.get_loc("VIX")] = 42.0
    prices.iloc[30:, prices.columns.get_loc("VIX3M")] = 30.0
    signals = build_regime_signals(prices, SignalConfig(momentum_lookback=5, momentum_min_probability=0.0))
    assert int(signals.raw_level.iloc[30]) == 4
    assert int(signals.raw_level.iloc[31]) == 4
    assert int(signals.level.iloc[32]) == 4


def test_free_fall_blocks_the_top_band() -> None:
    prices = _panel(40, seed=3)
    vix = prices["VIX"].to_numpy(dtype=float).copy()
    for t in range(25, len(vix)):
        vix[t] = 40.0 + (t - 25)
    prices["VIX"] = vix
    prices.iloc[25:, prices.columns.get_loc("VIX3M")] = 30.0
    calm = build_regime_signals(prices, SignalConfig())
    assert int(calm.raw_level.iloc[30]) == 4
    crashed = prices.copy()
    spy = crashed["SPY"].to_numpy(dtype=float).copy()
    for t in range(26, 31):
        spy[t] = spy[t - 1] * 0.96
    crashed["SPY"] = spy
    blocked = build_regime_signals(crashed, SignalConfig())
    assert float(blocked.fall_speed.iloc[30]) < -0.10
    assert int(blocked.raw_level.iloc[30]) == 0
    # The crash session itself is still held at yesterday's decision.
    assert int(blocked.level.iloc[30]) == int(blocked.raw_level.iloc[29])


def test_same_day_shock_does_not_change_executed_weights() -> None:
    prices = _panel(100, seed=4)
    prices.iloc[50:70, prices.columns.get_loc("VIX")] = 34.0
    prices.iloc[50:70, prices.columns.get_loc("VIX3M")] = 28.0
    pe = _pe(prices.index, 22.0)
    config = AllocationConfig()
    baseline_signals = build_regime_signals(prices)
    baseline = build_allocation(prices[list(ASSETS)].pct_change(), baseline_signals.raw_level, pe, config)
    shocked = prices.copy()
    shocked.iloc[-1, shocked.columns.get_loc("VIX")] = 80.0
    shocked.iloc[-1, shocked.columns.get_loc("SPY")] *= 0.80
    pe_shocked = pe.copy()
    pe_shocked.iloc[-1] = 60.0
    shocked_signals = build_regime_signals(shocked)
    altered = build_allocation(shocked[list(ASSETS)].pct_change(), shocked_signals.raw_level, pe_shocked, config)
    pd.testing.assert_series_equal(baseline_signals.level, shocked_signals.level, check_names=False)
    pd.testing.assert_frame_equal(baseline, altered, check_freq=False)


def test_future_truncation_does_not_change_past_signals_or_weights() -> None:
    prices = generate_synthetic_prices(start="2011-01-03", end="2016-12-30", seed=5)
    pe = pd.Series(np.linspace(16.0, 28.0, len(prices)), index=prices.index, name="pe_ratio")
    cut = prices.index[int(len(prices) * 0.7)]
    full_signals = build_regime_signals(prices)
    cut_signals = build_regime_signals(prices.loc[:cut])
    pd.testing.assert_series_equal(full_signals.raw_level.loc[:cut], cut_signals.raw_level, check_names=False)
    pd.testing.assert_series_equal(full_signals.level.loc[:cut], cut_signals.level, check_names=False)
    config = AllocationConfig()
    full_weights = build_allocation(prices[list(ASSETS)].pct_change(), full_signals.raw_level, pe, config)
    cut_weights = build_allocation(
        prices.loc[:cut, list(ASSETS)].pct_change(),
        cut_signals.raw_level,
        pe.loc[:cut],
        config,
    )
    pd.testing.assert_frame_equal(full_weights.loc[:cut], cut_weights, check_freq=False)
    assert np.allclose(full_weights.sum(axis=1).to_numpy(), 1.0, atol=1e-8)
    assert (full_weights.to_numpy() >= -1e-12).all()


def test_rich_valuation_raises_the_bond_weight_only_the_next_day() -> None:
    prices = _panel(40, seed=6)
    pe = _pe(prices.index, 16.0)
    pe.iloc[15:] = 40.0
    level = pd.Series(0, index=prices.index)
    low = pd.Series(20.0, index=prices.index)
    high = pd.Series(30.0, index=prices.index)
    weights = build_allocation(
        prices[list(ASSETS)].pct_change(),
        level,
        pe,
        AllocationConfig(equity_floor=0.30, stress_equity=(0.0, 0.0, 0.0, 0.0)),
        low,
        high,
    )
    assert weights.iloc[15][["TLT", "IEF"]].sum() == pytest.approx(0.40, abs=1e-8)
    assert weights.iloc[16][["TLT", "IEF"]].sum() == pytest.approx(0.70, abs=1e-8)
    assert weights.iloc[16]["SPY"] == pytest.approx(0.30, abs=1e-8)


def test_published_earnings_are_not_filled_from_the_future() -> None:
    cache = DEFAULT_DATA_DIR / "prices.parquet"
    shiller = DEFAULT_DATA_DIR / "ie_data.xls"
    if not cache.exists() or not shiller.exists():
        pytest.skip("cached prices and the Shiller workbook are required")
    prices = pd.read_parquet(cache)
    full = load_pe_ratio(prices, allow_synthetic=False)
    assert int(full.notna().sum()) > 1000
    assert full.loc[: "2006-12-31"].isna().all()
    assert full.loc["2007-01-02":"2007-01-31"].notna().all()
    cut = prices.index[len(prices) // 2]
    truncated = load_pe_ratio(prices.loc[:cut], allow_synthetic=False)
    pd.testing.assert_series_equal(full.loc[:cut], truncated, check_names=False)
    shocked = prices.copy()
    shocked.iloc[-30:, shocked.columns.get_loc("SPY")] *= 1.5
    unchanged = load_pe_ratio(shocked, allow_synthetic=False)
    pd.testing.assert_series_equal(full.iloc[:-30], unchanged.iloc[:-30], check_names=False)
    assert float(unchanged.iloc[-1]) != pytest.approx(float(full.iloc[-1]))


def test_rich_valuation_stays_in_bonds_until_vix_crosses_the_equity_line() -> None:
    prices = _panel(40, seed=7)
    pe = _pe(prices.index, 16.0)
    pe.iloc[15:] = 40.0
    level = pd.Series(0, index=prices.index)
    level.iloc[20] = 4
    low = pd.Series(20.0, index=prices.index)
    high = pd.Series(30.0, index=prices.index)
    weights = build_allocation(
        prices[list(ASSETS)].pct_change(),
        level,
        pe,
        AllocationConfig(equity_floor=0.30, stress_equity=(0.60, 0.75, 0.85, 0.95)),
        low,
        high,
    )
    # Day 16 earns the rich, calm book decided on day 15. Equity is below 60%.
    assert weights.iloc[16]["SPY"] == pytest.approx(0.30, abs=1e-8)
    assert weights.iloc[16]["PKW"] == pytest.approx(0.0, abs=1e-8)
    assert weights.iloc[16][["TLT", "IEF"]].sum() == pytest.approx(0.70, abs=1e-8)
    # Day 20 still has yesterday's calm book. The level-4 close is not yet held.
    assert weights.iloc[20][["SPY", "PKW"]].sum() == pytest.approx(0.30, abs=1e-8)
    # Day 21 holds the SPY repurchase decided on day 20. SPY itself crosses 60%.
    assert weights.iloc[21]["SPY"] == pytest.approx(0.95, abs=1e-8)
    assert weights.iloc[21]["PKW"] == pytest.approx(0.0, abs=1e-8)
    assert weights.iloc[21][["TLT", "IEF"]].sum() == pytest.approx(0.05, abs=1e-8)


def test_fall_point_ignores_declines_after_the_training_end() -> None:
    prices = generate_synthetic_prices(start="2012-01-02", end="2014-12-31", seed=11)
    data = market_data_from_prices(prices, source="synthetic")
    pe = _pe(prices.index, 18.0)
    first, _ = walk_forward_optimized(
        data.prices,
        data.simple_returns,
        pe,
        template=INTEGRATED_POLICY,
        train_days=280,
        test_days=40,
    )
    train_end = pd.Timestamp(first.folds.iloc[0]["train_end"])
    shocked_prices = data.prices.copy()
    shocked_prices.loc[shocked_prices.index > train_end, "SPY"] *= 0.5
    shocked_prices.loc[shocked_prices.index > train_end, "VIX"] = 80.0
    shocked_pe = pe.copy()
    shocked_pe.loc[shocked_pe.index > train_end] = 80.0
    second, _ = walk_forward_optimized(
        shocked_prices,
        shocked_prices[list(ASSETS)].pct_change(),
        shocked_pe,
        template=INTEGRATED_POLICY,
        train_days=280,
        test_days=40,
    )
    assert first.folds.iloc[0]["high_threshold"] == pytest.approx(second.folds.iloc[0]["high_threshold"])
    assert first.folds.iloc[0]["low_threshold"] == pytest.approx(second.folds.iloc[0]["low_threshold"])
    assert first.folds.iloc[0]["equity_floor"] == pytest.approx(second.folds.iloc[0]["equity_floor"])
    assert first.folds.iloc[0]["momentum_lookback"] == second.folds.iloc[0]["momentum_lookback"]
    assert first.folds.iloc[0]["momentum_min_probability"] == pytest.approx(
        second.folds.iloc[0]["momentum_min_probability"]
    )
    index = pd.bdate_range("2010-01-04", periods=180)
    sample_pe = pd.Series(18.0, index=index)
    sample_spy = pd.Series(0.0, index=index)
    low, high, _ = map_fall_point(sample_pe, sample_spy, horizon=21)
    longer_spy = sample_spy.copy()
    longer_spy.iloc[-1] = -0.20
    low_again, high_again, _ = map_fall_point(sample_pe, longer_spy, horizon=21)
    assert high == pytest.approx(high_again)
    assert low == pytest.approx(low_again)


def test_walk_forward_preset_ignores_the_test_window() -> None:
    prices = generate_synthetic_prices(start="2012-01-02", end="2014-12-31", seed=8)
    data = market_data_from_prices(prices, source="synthetic")
    pe = _pe(prices.index, 21.0)
    first = walk_forward(
        data.prices,
        data.simple_returns,
        pe,
        presets=POLICY_PRESETS,
        train_days=260,
        test_days=40,
    )
    train_end = pd.Timestamp(first.folds.iloc[0]["train_end"])
    shocked_prices = data.prices.copy()
    shocked_pe = pe.copy()
    shocked_prices.loc[shocked_prices.index > train_end, "VIX"] = 75.0
    shocked_prices.loc[shocked_prices.index > train_end, "VIX3M"] = 40.0
    shocked_prices.loc[shocked_prices.index > train_end, "SPY"] *= 0.7
    shocked_pe.loc[shocked_pe.index > train_end] = 55.0
    second = walk_forward(
        shocked_prices,
        shocked_prices[list(ASSETS)].pct_change(),
        shocked_pe,
        presets=POLICY_PRESETS,
        train_days=260,
        test_days=40,
    )
    assert first.folds.iloc[0]["preset"] == second.folds.iloc[0]["preset"]
    assert first.folds.iloc[0]["low_threshold"] == pytest.approx(second.folds.iloc[0]["low_threshold"])
    assert first.folds.iloc[0]["high_threshold"] == pytest.approx(second.folds.iloc[0]["high_threshold"])
    assert np.allclose(first.weights.sum(axis=1).to_numpy(), 1.0, atol=1e-8)
