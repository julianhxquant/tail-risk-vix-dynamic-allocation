"""Investment-policy weights: rich valuation into bonds, then a VIX repurchase.

The calm book is 60 percent SPY and 40 percent Treasuries. As the lagged
price-to-earnings ratio rises from the low threshold to the high threshold,
SPY is cut toward a floor and the freed weight is split between TLT and IEF.
That is the overheating leg: liquidity sits in fixed income. The threshold is
an expanding quantile of past valuations, or a scalar frozen at the end of a
training window. It is never computed from future valuations.

When the raw VIX level is positive, SPY itself is lifted to a target that can
sit above 60 percent, funded by selling the bond sleeve. The level is positive
only on a close where VIX rose, so the next session buys SPY after a rise and
does not buy SPY after a decline. PKW is not the repurchase asset. The
fall-speed brake lives in the signal: a free-fall forces the level to zero, so
the book stays in the bond-heavy valuation weights while the decline is still
the event. Raw weights use the close of day t. The returned frame is shifted
by one day and is the book that earns day t's return.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from data_loader import ASSETS

BOND_ASSETS: tuple[str, ...] = ("TLT", "IEF")
BUYBACK_ASSET = "PKW"
POLICY_WEIGHTS: dict[str, float] = {
    "SPY": 0.60,
    "PKW": 0.00,
    "TLT": 0.20,
    "IEF": 0.20,
}


@dataclass(frozen=True)
class AllocationConfig:
    """Valuation floor and the total-equity target at each VIX level.

    ``stress_equity`` is the SPY target at levels 1 through 4. A zero disables
    the repurchase at that level, which is how the valuation-only book is
    built. A target above 0.60 is SPY itself crossing the policy line.
    """

    stress_equity: tuple[float, float, float, float] = (0.60, 0.75, 0.85, 0.95)
    equity_floor: float = 0.30
    low_quantile: float = 0.50
    high_quantile: float = 0.85
    min_history: int = 252

    def __post_init__(self) -> None:
        if len(self.stress_equity) != 4:
            raise ValueError("stress_equity must contain four targets.")
        for value in self.stress_equity:
            if value != 0.0 and not 0.60 <= value < 1.0:
                raise ValueError("Each stress target must be 0 or in [0.60, 1).")
        positive = [value for value in self.stress_equity if value > 0]
        if positive != sorted(positive):
            raise ValueError("Positive stress targets must be non-decreasing.")
        if not 0.0 < self.equity_floor <= 0.60:
            raise ValueError("equity_floor must be in (0, 0.60].")
        if not 0.0 < self.low_quantile < self.high_quantile < 1.0:
            raise ValueError("Require 0 < low_quantile < high_quantile < 1.")
        if self.min_history < 30:
            raise ValueError("min_history must be at least 30.")


def validate_weights(weights: pd.DataFrame, tol: float = 1e-8) -> pd.DataFrame:
    """Require a long-only, fully invested book."""
    frame = weights.loc[:, list(ASSETS)].astype(float)
    if frame.isna().any().any():
        raise ValueError("Weights contain NaN.")
    if (frame < -tol).any().any():
        raise ValueError("Weights must be non-negative.")
    row_sum = frame.sum(axis=1)
    if not np.allclose(row_sum.to_numpy(), 1.0, atol=tol):
        bad = row_sum[~np.isclose(row_sum, 1.0, atol=tol)]
        raise ValueError(f"Weights do not sum to 1 on {len(bad)} dates. Sample: {bad.head(3).to_dict()}")
    return frame


def policy_weights(index: pd.Index) -> pd.DataFrame:
    """Static 60/40 book: 60 percent SPY, 20 percent TLT, 20 percent IEF."""
    frame = pd.DataFrame(POLICY_WEIGHTS, index=index)
    return validate_weights(frame.loc[:, list(ASSETS)])


def threshold_path(
    pe_ratio: pd.Series,
    quantile: float,
    min_history: int,
    frozen_value: float | None = None,
    frozen_index: pd.Index | None = None,
) -> pd.Series:
    """Expanding quantile, optionally overwritten by a train-frozen scalar.

    The expanding value at t includes the valuation at t. Callers shift the
    finished weight by one day, so the book held on day t uses the quantile
    through t-1. `frozen_value` is applied only on `frozen_index` and must
    have been computed without those dates.
    """
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be in (0, 1).")
    expanding = pe_ratio.astype(float).expanding(min_periods=min_history).quantile(quantile)
    if frozen_value is None:
        return expanding
    if frozen_index is None:
        raise ValueError("frozen_index is required when frozen_value is set.")
    path = expanding.reindex(expanding.index.union(frozen_index)).sort_index()
    path.loc[frozen_index] = float(frozen_value)
    return path


def _tilt_weights(
    index: pd.Index,
    pe_ratio: pd.Series,
    low_threshold: pd.Series,
    high_threshold: pd.Series,
    equity_floor: float,
) -> pd.DataFrame:
    pe = pe_ratio.reindex(index).astype(float)
    low = low_threshold.reindex(index).astype(float)
    high = high_threshold.reindex(index).astype(float)
    span = (high - low).where(high > low)
    tilt = ((pe - low) / span).clip(lower=0.0, upper=1.0)
    tilt = tilt.fillna(0.0)
    equity = 0.60 - (0.60 - equity_floor) * tilt.to_numpy()
    bond = (1.0 - equity) / 2.0
    frame = pd.DataFrame(
        {
            "SPY": equity,
            "PKW": np.zeros(len(index)),
            "TLT": bond,
            "IEF": bond,
        },
        index=index,
    )
    return frame.loc[:, list(ASSETS)]


def _repurchase(base: pd.DataFrame, level: pd.Series, stress_equity: tuple[float, float, float, float]) -> pd.DataFrame:
    """Lift SPY to the VIX target, funding it from the bond sleeve.

    The whole target is SPY. PKW stays at zero. A zero target, or a level of
    zero, leaves the valuation book unchanged. A level of zero is what the
    signal emits when VIX did not rise.
    """
    equity_calm = base["SPY"].to_numpy(dtype=float)
    level_values = level.reindex(base.index).fillna(0).astype(int).clip(0, 4).to_numpy()
    targets = np.array([0.0, *stress_equity], dtype=float)
    stress = targets[level_values]
    active = (level_values > 0) & (stress > 0.0)
    spy = np.where(active, np.maximum(equity_calm, stress), equity_calm)
    bond = (1.0 - spy) / 2.0
    return pd.DataFrame(
        {"SPY": spy, "PKW": np.zeros(len(base)), "TLT": bond, "IEF": bond},
        index=base.index,
    ).loc[:, list(ASSETS)]


def _keep_swing(base: pd.DataFrame, momentum: pd.Series, cutoff: float) -> pd.DataFrame:
    """Do not cut SPY below 60 percent while the swing probability is still on."""
    alive = momentum.reindex(base.index).ge(cutoff).fillna(False).to_numpy()
    spy = base["SPY"].to_numpy(dtype=float)
    held = np.where(alive, np.maximum(spy, 0.60), spy)
    bond = (1.0 - held) / 2.0
    return pd.DataFrame(
        {"SPY": held, "PKW": np.zeros(len(base)), "TLT": bond, "IEF": bond},
        index=base.index,
    ).loc[:, list(ASSETS)]


def build_allocation(
    simple_returns: pd.DataFrame,
    raw_level: pd.Series,
    pe_ratio: pd.Series,
    config: AllocationConfig | None = None,
    low_threshold: pd.Series | None = None,
    high_threshold: pd.Series | None = None,
    momentum: pd.Series | None = None,
    momentum_cutoff: float = 0.55,
) -> pd.DataFrame:
    """Weights held on each date. Row t depends only on information through t-1."""
    cfg = config or AllocationConfig()
    index = simple_returns.index
    pe = pe_ratio.reindex(index).astype(float)
    if low_threshold is None or high_threshold is None:
        low_threshold = threshold_path(pe, cfg.low_quantile, cfg.min_history)
        high_threshold = threshold_path(pe, cfg.high_quantile, cfg.min_history)
    base = _tilt_weights(index, pe, low_threshold, high_threshold, cfg.equity_floor)
    if momentum is not None:
        base = _keep_swing(base, momentum, momentum_cutoff)
    raw = _repurchase(base, raw_level.reindex(index), cfg.stress_equity)
    executed = raw.shift(1)
    executed.iloc[0] = policy_weights(index[:1]).iloc[0].to_numpy()
    executed.index = pd.DatetimeIndex(index)
    return validate_weights(executed)
