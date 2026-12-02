"""Four-level VIX state with a fall-speed brake. No look-ahead.

Information through the close of day t updates the raw level. The level that
earns the return on day t is the raw level from the previous close. A separate
one-month publication lag on earnings lives in the valuation loader. This
module only handles VIX, the term structure, and how fast price is falling.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SignalConfig:
    """Fixed VIX bands plus the fall-speed brake.

    The four bands are an investment-policy grid, not a fitted threshold.
    Walk-forward is allowed to change how fast a decline must be before the
    brake hits, and how much bond capital each band rotates. It is not allowed
    to refit these bands on the test window.
    """

    vix_levels: tuple[float, float, float, float] = (20.0, 25.0, 32.0, 40.0)
    term_ratios: tuple[float, float, float, float] = (0.98, 1.00, 1.05, 1.05)
    calm_vix: float = 18.0
    vix_ma_window: int = 60
    speed_lookback: int = 5
    speed_block: float = -0.06
    speed_hard_block: float = -0.10
    momentum_lookback: int = 21
    momentum_min_probability: float = 0.55

    def __post_init__(self) -> None:
        if list(self.vix_levels) != sorted(self.vix_levels) or len(set(self.vix_levels)) != 4:
            raise ValueError("vix_levels must be four strictly increasing thresholds.")
        if any(level <= 0 for level in self.vix_levels):
            raise ValueError("vix_levels must be positive.")
        if any(ratio <= 0 for ratio in self.term_ratios):
            raise ValueError("term_ratios must be positive.")
        if len(self.term_ratios) != 4:
            raise ValueError("term_ratios must contain four values.")
        if self.calm_vix <= 0 or self.calm_vix >= self.vix_levels[0]:
            raise ValueError("calm_vix must be positive and below the first VIX band.")
        if self.vix_ma_window < 5:
            raise ValueError("vix_ma_window must be at least 5.")
        if self.speed_lookback < 2:
            raise ValueError("speed_lookback must be at least 2.")
        if not self.speed_hard_block < self.speed_block < 0:
            raise ValueError("Require speed_hard_block < speed_block < 0.")
        if self.momentum_lookback < 5:
            raise ValueError("momentum_lookback must be at least 5.")
        if not 0.0 <= self.momentum_min_probability <= 1.5:
            raise ValueError("momentum_min_probability must be in [0, 1.5].")


@dataclass
class RegimeSignals:
    """Causal VIX state. `level` is the executed level; `raw_level` is the close-t state."""

    candidate: pd.Series
    exit: pd.Series
    raw_level: pd.Series
    level: pd.Series
    position: pd.Series
    fall_speed: pd.Series
    vix_ma: pd.Series
    term_ratio: pd.Series
    delta_vix: pd.Series
    momentum: pd.Series


def _candidate_level(vix: np.ndarray, ratio: np.ndarray, config: SignalConfig) -> np.ndarray:
    """Highest band whose level and term-structure floor are both met."""
    candidate = np.zeros(len(vix), dtype=int)
    for band, ratio_floor, level in zip(config.vix_levels, config.term_ratios, (1, 2, 3, 4), strict=True):
        confirmed = (vix >= band) & (ratio > ratio_floor) & np.isfinite(vix) & np.isfinite(ratio)
        candidate = np.where(confirmed, level, candidate)
    return candidate


def probabilistic_momentum(spy: pd.Series, lookback: int) -> pd.Series:
    """Probability that the trailing mean SPY return is positive.

    The t-statistic uses only the last `lookback` closes, through today.
    The normal cdf of that statistic is the probability. Days without a full
    window are missing, and a missing probability does not keep a position on.
    """
    from scipy.stats import norm

    returns = spy.astype(float).pct_change()
    mean = returns.rolling(lookback, min_periods=lookback).mean()
    std = returns.rolling(lookback, min_periods=lookback).std(ddof=1)
    tstat = mean / (std / np.sqrt(lookback))
    tstat = tstat.where(std.gt(0))
    probability = pd.Series(norm.cdf(tstat.to_numpy(dtype=float)), index=spy.index)
    return probability.rename("momentum_probability")


def _apply_brake_and_hysteresis(
    candidate: np.ndarray,
    vix_rose: np.ndarray,
    fall_speed: np.ndarray,
    momentum: np.ndarray,
    config: SignalConfig,
) -> np.ndarray:
    """Map today's information to a raw level in {0, 1, 2, 3, 4}.

    A new purchase is opened only on a close where VIX rose. Once open, the
    overweight is kept while the probabilistic momentum of SPY stays at or
    above the cutoff, including on days when VIX is unchanged or falling.
    That is the swing. A decline faster than `speed_hard_block` forces the
    level to zero anyway. A decline faster than `speed_block` caps it at 1.
    """
    level = np.zeros(len(candidate), dtype=int)
    held = 0
    cutoff = config.momentum_min_probability
    for i, (cand, rose, speed, prob) in enumerate(zip(candidate, vix_rose, fall_speed, momentum, strict=True)):
        fast = np.isfinite(speed) and speed <= config.speed_hard_block
        capped = np.isfinite(speed) and speed <= config.speed_block
        alive = np.isfinite(prob) and float(prob) >= cutoff
        if fast:
            held = 0
        elif bool(rose):
            held = min(int(cand), 1) if capped else int(cand)
        elif held > 0 and not alive:
            held = 0
        elif capped and held > 1:
            held = 1
        level[i] = held
    return level


def build_regime_signals(prices: pd.DataFrame, config: SignalConfig | None = None) -> RegimeSignals:
    """Build the executed VIX level from information through the previous close.

    Band 1 (VIX >= 20, term ratio > 0.98) is the fast-but-not-violent move.
    Bands 3 and 4 require inversion (ratio > 1.05). A new level is opened only
    when VIX rose on that close, and it is then held while SPY momentum stays
    above the cutoff. None of the inputs use a future price, and the returned
    `level` is lagged one session.
    """
    cfg = config or SignalConfig()
    required = ("SPY", "VIX", "VIX3M")
    missing = [column for column in required if column not in prices.columns]
    if missing:
        raise ValueError(f"prices is missing columns: {missing}")

    vix = prices["VIX"].astype(float)
    vix3m = prices["VIX3M"].astype(float)
    delta = vix.diff()
    ratio = vix / vix3m.replace(0.0, np.nan)
    moving_average = vix.rolling(cfg.vix_ma_window, min_periods=cfg.vix_ma_window).mean()
    fall_speed = prices["SPY"].astype(float).pct_change(cfg.speed_lookback)

    candidate = _candidate_level(vix.to_numpy(dtype=float), ratio.to_numpy(dtype=float), cfg)
    below_average = (vix < moving_average).fillna(False)
    exit_signal = (below_average | (vix < cfg.calm_vix)) & vix.notna()
    vix_rose = delta.gt(0).fillna(False).to_numpy(dtype=bool)
    momentum = probabilistic_momentum(prices["SPY"], cfg.momentum_lookback)
    raw_values = _apply_brake_and_hysteresis(
        candidate,
        vix_rose,
        fall_speed.to_numpy(dtype=float),
        momentum.to_numpy(dtype=float),
        cfg,
    )
    raw_level = pd.Series(raw_values, index=prices.index, name="raw_level")
    # Executed level during day t was decided at the close of t-1.
    level = raw_level.shift(1).fillna(0).astype(int)
    level.name = "level"
    position = level.gt(0)
    position.name = "stress_position"

    return RegimeSignals(
        candidate=pd.Series(candidate, index=prices.index, name="candidate_level"),
        exit=exit_signal.astype(bool).rename("exit_condition"),
        raw_level=raw_level,
        level=level,
        position=position,
        fall_speed=fall_speed.rename("fall_speed"),
        vix_ma=moving_average.rename("vix_ma"),
        term_ratio=ratio.rename("vix_term_ratio"),
        delta_vix=delta.rename("delta_vix"),
        momentum=momentum,
    )


def stress_spells(position: pd.Series) -> pd.DataFrame:
    """Contiguous spells where the executed level is above zero."""
    active = position.fillna(False).astype(bool)
    if not bool(active.any()):
        return pd.DataFrame(columns=["start", "end", "days"])
    groups = active.ne(active.shift(fill_value=False)).cumsum()
    rows: list[dict[str, object]] = []
    for _, block in active.groupby(groups):
        if not bool(block.iloc[0]):
            continue
        rows.append({"start": block.index[0], "end": block.index[-1], "days": int(block.sum())})
    return pd.DataFrame(rows)
