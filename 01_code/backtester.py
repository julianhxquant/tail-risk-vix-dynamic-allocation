"""Backtest with T+1 weights, VIX-dependent costs, and walk-forward selection.

Weights passed to `run_backtest` are already the book held on day t. Gross
return is the dot product with simple returns. Cost is charged on the day the
weights change and uses the VIX from the previous close.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from allocator import POLICY_WEIGHTS, validate_weights
from data_loader import ASSETS
from tail_risk_metrics import historical_cvar

TRADING_DAYS = 252

BENCHMARK_60_40: dict[str, float] = dict(POLICY_WEIGHTS)
BENCHMARK_SPY: dict[str, float] = {"SPY": 1.0, "PKW": 0.0, "TLT": 0.0, "IEF": 0.0}

EPISODES: dict[str, tuple[str, str]] = {
    "GFC_2008": ("2008-09-01", "2009-03-31"),
    "COVID_2020": ("2020-02-15", "2020-04-30"),
    "Inflation_2022": ("2022-01-01", "2022-12-31"),
}


@dataclass(frozen=True)
class CostModel:
    """Spreads de ida en decimal, más anchos cuando el VIX supera la referencia.

    El multiplicador es 1 + phi * max(VIX_{t-1} - V_star, 0).
    Con phi = 0.05 y V_star = 15, un VIX de 35 duplica el spread
    (1 + 0.05 * 20 = 2) y un VIX de 55 lo triplica.
    """

    spy_spread: float = 0.0001
    pkw_spread: float = 0.0004
    tlt_spread: float = 0.0002
    ief_spread: float = 0.00015
    vix_reference: float = 15.0
    vix_slope: float = 0.05

    def base_spreads(self) -> dict[str, float]:
        return {
            "SPY": self.spy_spread,
            "PKW": self.pkw_spread,
            "TLT": self.tlt_spread,
            "IEF": self.ief_spread,
        }

    def __post_init__(self) -> None:
        for name, spread in self.base_spreads().items():
            if spread < 0:
                raise ValueError(f"El spread de {name} no puede ser negativo.")
        if self.vix_slope < 0:
            raise ValueError("vix_slope no puede ser negativo.")


@dataclass
class BacktestResult:
    """Trayectoria neta, costos y métricas de una senda de pesos."""

    name: str
    weights: pd.DataFrame
    gross_returns: pd.Series
    costs: pd.Series
    net_returns: pd.Series
    equity: pd.Series
    turnover: pd.Series
    metrics: dict[str, float]


def _aligned_weights(weights: pd.DataFrame, simple_returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    returns = simple_returns.loc[:, list(ASSETS)].astype(float)
    frame = validate_weights(weights.reindex(returns.index).dropna(how="any"))
    returns = returns.reindex(frame.index)
    valid = returns.notna().all(axis=1)
    frame = frame.loc[valid]
    returns = returns.loc[valid]
    if frame.empty:
        raise ValueError("No quedan fechas solapadas entre pesos y retornos.")
    return frame, returns


def transaction_costs(
    weights: pd.DataFrame,
    vix: pd.Series,
    cost_model: CostModel | None = None,
) -> pd.Series:
    """Costo proporcional al nocional negociado y al VIX conocido en t-1.

    El primer día se asume libro ya constituido: el turnover inicial es cero.
    """
    model = cost_model or CostModel()
    frame = weights.loc[:, list(ASSETS)].astype(float)
    delta = frame.diff().abs()
    delta.iloc[0] = 0.0
    decision_vix = vix.reindex(frame.index).astype(float).shift(1)
    fallback = float(decision_vix.median()) if decision_vix.notna().any() else model.vix_reference
    decision_vix = decision_vix.fillna(fallback)
    multiplier = 1.0 + model.vix_slope * (decision_vix - model.vix_reference).clip(lower=0.0)
    spreads = pd.DataFrame(
        {asset: model.base_spreads()[asset] * multiplier for asset in ASSETS},
        index=frame.index,
    )
    costs = (delta * spreads).sum(axis=1)
    costs.name = "transaction_cost"
    return costs


def performance_metrics(returns: pd.Series, periods: int = TRADING_DAYS) -> dict[str, float]:
    """CAGR, volatilidad, Sharpe, Sortino, máximo drawdown, CVaR 99% y Calmar.

    Sharpe y Sortino usan tasa libre de riesgo cero. La desviación a la baja
    del Sortino es sqrt(E[min(R, 0)^2]), con todos los días en el denominador,
    y luego se anualiza con sqrt(252). El CVaR 99% es diario, en espacio de
    retorno (negativo) y también como pérdida positiva.
    """
    series = returns.dropna().astype(float)
    if len(series) < 30:
        raise ValueError("Se necesitan al menos 30 retornos para las métricas de desempeño.")
    wealth = (1.0 + series).cumprod()
    if (wealth <= 0).any():
        raise ValueError("La curva de capital cruzó cero; no se puede anualizar.")
    years = len(series) / periods
    cagr = float(wealth.iloc[-1] ** (1.0 / years) - 1.0)
    vol = float(series.std(ddof=1) * np.sqrt(periods))
    mean = float(series.mean())
    sharpe = float(mean / series.std(ddof=1) * np.sqrt(periods)) if series.std(ddof=1) > 0 else np.nan
    downside = np.sqrt(np.mean(np.minimum(series.to_numpy(), 0.0) ** 2))
    sortino = float(mean / downside * np.sqrt(periods)) if downside > 0 else np.nan
    drawdown = wealth / wealth.cummax() - 1.0
    max_dd = float(drawdown.min())
    cvar_99 = historical_cvar(series, level=0.99)
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else np.nan
    total = float(wealth.iloc[-1] - 1.0)
    return {
        "cagr": cagr,
        "volatility": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "cvar_99": cvar_99,
        "cvar_99_loss": float(-cvar_99),
        "calmar": calmar,
        "total_return": total,
        "observations": float(len(series)),
        "years": float(years),
    }


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Drawdown de la curva de capital neta, desde el máximo acumulado."""
    wealth = (1.0 + returns.dropna()).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    drawdown.name = "drawdown"
    return drawdown


def run_backtest(
    weights: pd.DataFrame,
    simple_returns: pd.DataFrame,
    vix: pd.Series,
    name: str,
    cost_model: CostModel | None = None,
) -> BacktestResult:
    """Simula una senda de pesos ya alineada con la información disponible."""
    frame, returns = _aligned_weights(weights, simple_returns)
    costs = transaction_costs(frame, vix.reindex(frame.index), cost_model)
    gross = (frame * returns).sum(axis=1)
    gross.name = "gross_return"
    net = gross - costs
    net.name = "net_return"
    if (net <= -1.0).any():
        raise ValueError(f"{name}: un retorno neto es <= -100%, la curva de capital no está definida.")
    equity = (1.0 + net).cumprod()
    equity.name = "equity"
    turnover = frame.diff().abs().sum(axis=1)
    turnover.iloc[0] = 0.0
    turnover.name = "turnover"
    return BacktestResult(
        name=name,
        weights=frame,
        gross_returns=gross,
        costs=costs,
        net_returns=net,
        equity=equity,
        turnover=turnover,
        metrics=performance_metrics(net),
    )


def constant_weight_backtest(
    simple_returns: pd.DataFrame,
    vix: pd.Series,
    target: dict[str, float],
    name: str,
    cost_model: CostModel | None = None,
) -> BacktestResult:
    """Constant-weight benchmark. Daily turnover is zero by construction."""
    returns = simple_returns.loc[:, list(ASSETS)].dropna(how="any")
    weights = pd.DataFrame(target, index=returns.index).loc[:, list(ASSETS)]
    return run_backtest(weights, returns, vix, name=name, cost_model=cost_model)


def cumulative_return(returns: pd.Series, start: str, end: str) -> float:
    """Compound return over a calendar window. NaN when the window is empty."""
    window = returns.loc[start:end].dropna()
    if window.empty:
        return float("nan")
    return float((1.0 + window).prod() - 1.0)


def episode_table(
    strategy: BacktestResult,
    benchmark_balanced: BacktestResult,
    benchmark_spy: BacktestResult,
    stress_position: pd.Series,
    episodes: dict[str, tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """Compound returns of the strategy and the benchmarks on fixed episodes.

    ``tilt_days`` counts sessions on which the executed book had already left
    the static 60/40, either because the valuation tilt cut equity or because
    a rotation preset held PKW. It is not the raw VIX flag.
    """
    windows = episodes or EPISODES
    rows: list[dict[str, object]] = []
    position = stress_position.reindex(strategy.net_returns.index).fillna(False).astype(bool)
    for name, (start, end) in windows.items():
        mask = position.loc[start:end]
        rows.append(
            {
                "episode": name,
                "start": start,
                "end": end,
                "days": int(strategy.net_returns.loc[start:end].dropna().shape[0]),
                "tilt_days": int(mask.sum()) if len(mask) else 0,
                "tilt_fraction": float(mask.mean()) if len(mask) else float("nan"),
                "strategy_return": cumulative_return(strategy.net_returns, start, end),
                "balanced_60_40_return": cumulative_return(benchmark_balanced.net_returns, start, end),
                "spy_return": cumulative_return(benchmark_spy.net_returns, start, end),
            }
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class PolicyPreset:
    """One complete policy. The headline run forces the integrated book.

    ``stress_equity`` is the total equity target at VIX levels 1 through 4.
    Zeros leave the valuation tilt in place, which is the valuation-only book.
    """

    name: str
    stress_equity: tuple[float, float, float, float]
    low_quantile: float
    high_quantile: float
    equity_floor: float
    speed_block: float
    speed_hard_block: float
    speed_lookback: int = 5
    momentum_lookback: int = 21
    momentum_min_probability: float = 0.55

    @property
    def activity(self) -> float:
        """Higher means more equity added above the 60 percent line."""
        lift = sum(max(0.0, value - 0.60) for value in self.stress_equity)
        return float(lift + (0.60 - self.equity_floor))

    def signal_config(self):
        from regime_signals import SignalConfig

        return SignalConfig(
            speed_lookback=self.speed_lookback,
            speed_block=self.speed_block,
            speed_hard_block=self.speed_hard_block,
            momentum_lookback=self.momentum_lookback,
            momentum_min_probability=self.momentum_min_probability,
        )

    def allocation_config(self):
        from allocator import AllocationConfig

        return AllocationConfig(
            stress_equity=self.stress_equity,
            equity_floor=self.equity_floor,
            low_quantile=self.low_quantile,
            high_quantile=self.high_quantile,
        )


# Same valuation thresholds on the two active books, so the only difference
# between them is whether a high VIX level is allowed to push equity through 60%.
INTEGRATED_POLICY = PolicyPreset(
    "integrated",
    stress_equity=(0.60, 0.75, 0.85, 0.95),
    low_quantile=0.50,
    high_quantile=0.85,
    equity_floor=0.30,
    speed_block=-0.06,
    speed_hard_block=-0.10,
)
VALUATION_ONLY = PolicyPreset(
    "valuation_only",
    stress_equity=(0.0, 0.0, 0.0, 0.0),
    low_quantile=0.50,
    high_quantile=0.85,
    equity_floor=0.30,
    speed_block=-0.06,
    speed_hard_block=-0.10,
)
# Kept for the leakage test. The headline pipeline does not choose among these:
# it always trades the integrated book, and reports the valuation-only book
# on the same dates so the VIX leg is visible.
POLICY_PRESETS: tuple[PolicyPreset, ...] = (
    PolicyPreset(
        "static_60_40",
        stress_equity=(0.0, 0.0, 0.0, 0.0),
        low_quantile=0.50,
        high_quantile=0.85,
        equity_floor=0.60,
        speed_block=-0.06,
        speed_hard_block=-0.10,
    ),
    VALUATION_ONLY,
    INTEGRATED_POLICY,
)


@dataclass
class WalkForwardResult:
    """Stitched out-of-sample path and the preset chosen in each fold."""

    returns: pd.Series
    weights: pd.DataFrame
    level: pd.Series
    folds: pd.DataFrame


def _preset_sharpe(
    prices: pd.DataFrame,
    simple_returns: pd.DataFrame,
    pe_ratio: pd.Series,
    preset: PolicyPreset,
    cost_model: CostModel,
) -> float:
    from allocator import threshold_path, build_allocation
    from regime_signals import build_regime_signals

    config = preset.allocation_config()
    signals = build_regime_signals(prices, preset.signal_config())
    pe = pe_ratio.reindex(prices.index)
    low = threshold_path(pe, preset.low_quantile, config.min_history)
    high = threshold_path(pe, preset.high_quantile, config.min_history)
    weights = build_allocation(
        simple_returns.reindex(prices.index),
        signals.raw_level,
        pe,
        config,
        low,
        high,
    )
    result = run_backtest(weights, simple_returns, prices["VIX"], name=preset.name, cost_model=cost_model)
    sharpe = result.metrics["sharpe"]
    return float(sharpe) if np.isfinite(sharpe) else -np.inf


def _choose_preset(
    prices: pd.DataFrame,
    simple_returns: pd.DataFrame,
    pe_ratio: pd.Series,
    presets: tuple[PolicyPreset, ...],
    cost_model: CostModel,
    sharpe_band: float,
) -> tuple[PolicyPreset, float]:
    scored = [
        (_preset_sharpe(prices, simple_returns, pe_ratio, preset, cost_model), preset) for preset in presets
    ]
    best = max(score for score, _ in scored)
    eligible = [item for item in scored if item[0] >= best - sharpe_band]
    eligible.sort(key=lambda item: (item[1].activity, item[1].name))
    return eligible[0][1], eligible[0][0]


def walk_forward(
    prices: pd.DataFrame,
    simple_returns: pd.DataFrame,
    pe_ratio: pd.Series,
    presets: tuple[PolicyPreset, ...] | None = None,
    train_days: int = 756,
    test_days: int = 252,
    sharpe_band: float = 0.02,
    cost_model: CostModel | None = None,
) -> WalkForwardResult:
    """Select a policy on each training block and trade only the following block.

    The preset and the valuation thresholds are computed from the training
    dates alone. Inside the test block the price-to-earnings ratio is allowed
    to move with price and with earnings that have already been lagged, but
    the number that defines "rich" stays at the training quantile. Signals on
    a test day use prices only through the previous close.
    """
    from allocator import threshold_path, build_allocation
    from regime_signals import build_regime_signals

    menu = presets or POLICY_PRESETS
    model = cost_model or CostModel()
    if train_days < 252 or test_days < 21:
        raise ValueError("train_days must be at least 252 and test_days at least 21.")
    index = prices.index
    if len(index) <= train_days + 21:
        raise ValueError("Sample is too short for the requested walk-forward windows.")

    oos_returns: list[pd.Series] = []
    oos_weights: list[pd.DataFrame] = []
    oos_levels: list[pd.Series] = []
    fold_rows: list[dict[str, object]] = []
    start = train_days
    fold_id = 0
    while start < len(index):
        stop = min(start + test_days, len(index))
        train_index = index[:start]
        test_index = index[start:stop]
        prefix_index = index[:stop]
        train_prices = prices.loc[train_index]
        train_returns = simple_returns.reindex(train_index)
        train_pe = pe_ratio.reindex(train_index)
        preset, train_sharpe = _choose_preset(
            train_prices, train_returns, train_pe, menu, model, sharpe_band
        )
        train_pe_observed = train_pe.dropna()
        frozen_low = float(train_pe_observed.quantile(preset.low_quantile))
        frozen_high = float(train_pe_observed.quantile(preset.high_quantile))
        config = preset.allocation_config()
        signals = build_regime_signals(prices.loc[prefix_index], preset.signal_config())
        low = threshold_path(train_pe, preset.low_quantile, config.min_history).reindex(prefix_index)
        high = threshold_path(train_pe, preset.high_quantile, config.min_history).reindex(prefix_index)
        low.loc[test_index] = frozen_low
        high.loc[test_index] = frozen_high
        weights = build_allocation(
            simple_returns.reindex(prefix_index),
            signals.raw_level,
            pe_ratio.reindex(prefix_index),
            config,
            low,
            high,
        )
        result = run_backtest(
            weights,
            simple_returns,
            prices["VIX"],
            name=preset.name,
            cost_model=model,
        )
        test_returns = result.net_returns.reindex(test_index).dropna()
        test_sharpe = (
            performance_metrics(test_returns)["sharpe"] if len(test_returns) >= 30 else float("nan")
        )
        oos_returns.append(test_returns)
        oos_weights.append(result.weights.reindex(test_returns.index))
        oos_levels.append(signals.level.reindex(test_returns.index))
        fold_rows.append(
            {
                "fold": fold_id,
                "preset": preset.name,
                "train_start": train_index[0],
                "train_end": train_index[-1],
                "test_start": test_returns.index[0],
                "test_end": test_returns.index[-1],
                "train_sharpe": train_sharpe,
                "test_sharpe": test_sharpe,
                "test_return": float((1.0 + test_returns).prod() - 1.0),
                "low_threshold": frozen_low,
                "high_threshold": frozen_high,
                "equity_floor": preset.equity_floor,
                "speed_block": preset.speed_block,
                "speed_hard_block": preset.speed_hard_block,
                "stress_equity": ",".join(f"{value:.2f}" for value in preset.stress_equity),
            }
        )
        fold_id += 1
        start = stop

    returns = pd.concat(oos_returns)
    returns = returns[~returns.index.duplicated(keep="first")]
    returns.name = "walk_forward"
    weights = pd.concat(oos_weights)
    weights = weights[~weights.index.duplicated(keep="first")]
    level = pd.concat(oos_levels)
    level = level[~level.index.duplicated(keep="first")]
    level.name = "level"
    return WalkForwardResult(
        returns=returns,
        weights=weights.loc[:, list(ASSETS)],
        level=level.astype(int),
        folds=pd.DataFrame(fold_rows),
    )


FALL_HORIZON = 21
FALL_RETURN = -0.05
PE_CANDIDATE_QUANTILES = (0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
FLOOR_GRID = (0.20, 0.30, 0.40, 0.50)
MOMENTUM_LOOKBACKS = (10, 21, 63)
MOMENTUM_CUTOFFS = (0.50, 0.60)
MIN_SIDE = 40


def map_fall_point(
    pe_ratio: pd.Series,
    spy_returns: pd.Series,
    horizon: int = FALL_HORIZON,
    fall_return: float = FALL_RETURN,
) -> tuple[float, float, dict[str, float]]:
    """PE level, fit on this sample only, above which the market usually fell.

    For each date the label is the SPY compound return over the next `horizon`
    sessions. The last `horizon` dates have no complete label and are dropped,
    so the caller must pass the training sample alone. A fall is a forward
    return of `fall_return` or worse. The chosen point is the candidate
    quantile with the largest gap in fall rates, above minus below, and at
    least `MIN_SIDE` dates on each side.
    """
    pe = pe_ratio.astype(float)
    spy = spy_returns.reindex(pe.index).astype(float)
    values = spy.to_numpy(dtype=float)
    forward = np.full(len(values), np.nan)
    for i in range(0, len(values) - horizon):
        window = values[i + 1 : i + 1 + horizon]
        if np.isfinite(window).all():
            forward[i] = float(np.prod(1.0 + window) - 1.0)
    usable = pd.DataFrame({"pe": pe.to_numpy(dtype=float), "forward": forward}, index=pe.index).dropna()
    details = {"fall_gap": float("nan"), "quantile": float("nan"), "usable": float(len(usable))}
    if len(usable) < MIN_SIDE * 2:
        observed = pe.dropna()
        high = float(observed.quantile(0.80)) if len(observed) else float("nan")
        low = float(observed.quantile(0.50)) if len(observed) else float("nan")
        return low, high, details
    fell = usable["forward"] <= fall_return
    best: tuple[float, float, float] | None = None
    for quantile in PE_CANDIDATE_QUANTILES:
        cutoff = float(usable["pe"].quantile(quantile))
        above = usable["pe"] > cutoff
        if int(above.sum()) < MIN_SIDE or int((~above).sum()) < MIN_SIDE:
            continue
        gap = float(fell[above].mean() - fell[~above].mean())
        if best is None or gap > best[0] + 1e-12 or (abs(gap - best[0]) <= 1e-12 and quantile < best[1]):
            best = (gap, quantile, cutoff)
    if best is None:
        cutoff = float(usable["pe"].quantile(0.80))
        details["quantile"] = 0.80
    else:
        details["fall_gap"] = best[0]
        details["quantile"] = best[1]
        cutoff = best[2]
    low = float(usable["pe"].quantile(0.50))
    if not low < cutoff:
        low = float(usable["pe"].quantile(0.30))
    if not low < cutoff:
        low = float(cutoff) * 0.9
    return low, float(cutoff), details


def _score_floor(
    prices: pd.DataFrame,
    simple_returns: pd.DataFrame,
    pe_ratio: pd.Series,
    template: PolicyPreset,
    equity_floor: float,
    frozen_low: float,
    frozen_high: float,
    cost_model: CostModel,
    momentum_lookback: int,
    momentum_min_probability: float,
) -> float:
    from allocator import build_allocation
    from regime_signals import build_regime_signals

    preset = PolicyPreset(
        template.name,
        template.stress_equity,
        template.low_quantile,
        template.high_quantile,
        equity_floor,
        template.speed_block,
        template.speed_hard_block,
        template.speed_lookback,
        momentum_lookback,
        momentum_min_probability,
    )
    signals = build_regime_signals(prices, preset.signal_config())
    low = pd.Series(frozen_low, index=prices.index)
    high = pd.Series(frozen_high, index=prices.index)
    weights = build_allocation(
        simple_returns.reindex(prices.index),
        signals.raw_level,
        pe_ratio.reindex(prices.index),
        preset.allocation_config(),
        low,
        high,
        signals.momentum,
        momentum_min_probability,
    )
    result = run_backtest(weights, simple_returns, prices["VIX"], name=preset.name, cost_model=cost_model)
    sharpe = result.metrics["sharpe"]
    return float(sharpe) if np.isfinite(sharpe) else -np.inf


def walk_forward_optimized(
    prices: pd.DataFrame,
    simple_returns: pd.DataFrame,
    pe_ratio: pd.Series,
    template: PolicyPreset | None = None,
    train_days: int = 756,
    test_days: int = 252,
    cost_model: CostModel | None = None,
) -> tuple[WalkForwardResult, WalkForwardResult]:
    """Re-fit the rich line, the floor, and the swing hold on each train window.

    The rich line is the training price-to-earnings level above which SPY
    most often fell over the following 21 sessions. Those labels stop 21
    sessions before the training end, so none of them uses a test return.
    The equity floor, the momentum lookback, and the probability cutoff are
    the training-Sharpe winner on a fixed grid. All of them are frozen on the
    test block. The second result is the same valuation rule with the VIX
    purchase and the swing hold switched off.
    """
    from allocator import build_allocation
    from regime_signals import build_regime_signals

    base = template or INTEGRATED_POLICY
    valuation = PolicyPreset(
        "valuation_only",
        (0.0, 0.0, 0.0, 0.0),
        base.low_quantile,
        base.high_quantile,
        base.equity_floor,
        base.speed_block,
        base.speed_hard_block,
        base.speed_lookback,
    )
    model = cost_model or CostModel()
    if train_days < 252 or test_days < 21:
        raise ValueError("train_days must be at least 252 and test_days at least 21.")
    index = prices.index
    if len(index) <= train_days + 21:
        raise ValueError("Sample is too short for the requested walk-forward windows.")

    books = {
        "integrated": {"preset": base, "returns": [], "weights": [], "levels": [], "rows": []},
        "valuation_only": {"preset": valuation, "returns": [], "weights": [], "levels": [], "rows": []},
    }
    start = train_days
    fold_id = 0
    while start < len(index):
        stop = min(start + test_days, len(index))
        train_index = index[:start]
        test_index = index[start:stop]
        prefix_index = index[:stop]
        train_pe = pe_ratio.reindex(train_index)
        frozen_low, frozen_high, details = map_fall_point(train_pe, simple_returns.reindex(train_index)["SPY"])
        if not (np.isfinite(frozen_low) and np.isfinite(frozen_high) and frozen_low < frozen_high):
            frozen_low, frozen_high = 1.0, 1.0
        scored = [
            (
                _score_floor(
                    prices.loc[train_index],
                    simple_returns,
                    pe_ratio,
                    base,
                    floor,
                    frozen_low,
                    frozen_high,
                    model,
                    lookback,
                    cutoff,
                ),
                floor,
                lookback,
                cutoff,
            )
            for floor in FLOOR_GRID
            for lookback in MOMENTUM_LOOKBACKS
            for cutoff in MOMENTUM_CUTOFFS
        ]
        train_sharpe, equity_floor, momentum_lookback, momentum_cutoff = max(
            scored, key=lambda item: (item[0], item[1], item[3], -item[2])
        )
        for key, preset in (("integrated", base), ("valuation_only", valuation)):
            use_swing = key == "integrated"
            fitted = PolicyPreset(
                preset.name,
                preset.stress_equity,
                preset.low_quantile,
                preset.high_quantile,
                equity_floor,
                preset.speed_block,
                preset.speed_hard_block,
                preset.speed_lookback,
                momentum_lookback if use_swing else 21,
                momentum_cutoff if use_swing else 1.01,
            )
            signals = build_regime_signals(prices.loc[prefix_index], fitted.signal_config())
            low = pd.Series(frozen_low, index=prefix_index)
            high = pd.Series(frozen_high, index=prefix_index)
            weights = build_allocation(
                simple_returns.reindex(prefix_index),
                signals.raw_level,
                pe_ratio.reindex(prefix_index),
                fitted.allocation_config(),
                low,
                high,
                signals.momentum if use_swing else None,
                fitted.momentum_min_probability,
            )
            result = run_backtest(weights, simple_returns, prices["VIX"], name=fitted.name, cost_model=model)
            test_returns = result.net_returns.reindex(test_index).dropna()
            test_sharpe = performance_metrics(test_returns)["sharpe"] if len(test_returns) >= 30 else float("nan")
            books[key]["returns"].append(test_returns)
            books[key]["weights"].append(result.weights.reindex(test_returns.index))
            books[key]["levels"].append(signals.level.reindex(test_returns.index))
            books[key]["rows"].append(
                {
                    "fold": fold_id,
                    "preset": fitted.name,
                    "train_start": train_index[0],
                    "train_end": train_index[-1],
                    "test_start": test_returns.index[0],
                    "test_end": test_returns.index[-1],
                    "train_sharpe": train_sharpe,
                    "test_sharpe": test_sharpe,
                    "test_return": float((1.0 + test_returns).prod() - 1.0),
                    "low_threshold": frozen_low,
                    "high_threshold": frozen_high,
                    "equity_floor": equity_floor,
                    "fall_gap": details["fall_gap"],
                    "fall_quantile": details["quantile"],
                    "momentum_lookback": momentum_lookback if key == "integrated" else 0,
                    "momentum_min_probability": momentum_cutoff if key == "integrated" else float("nan"),
                    "speed_block": fitted.speed_block,
                    "speed_hard_block": fitted.speed_hard_block,
                    "stress_equity": ",".join(f"{value:.2f}" for value in fitted.stress_equity),
                }
            )
        fold_id += 1
        start = stop

    def _pack(book: dict[str, object]) -> WalkForwardResult:
        returns = pd.concat(book["returns"])
        returns = returns[~returns.index.duplicated(keep="first")]
        returns.name = "walk_forward"
        weights = pd.concat(book["weights"])
        weights = weights[~weights.index.duplicated(keep="first")]
        level = pd.concat(book["levels"])
        level = level[~level.index.duplicated(keep="first")]
        level.name = "level"
        return WalkForwardResult(
            returns=returns,
            weights=weights.loc[:, list(ASSETS)],
            level=level.astype(int),
            folds=pd.DataFrame(book["rows"]),
        )

    return _pack(books["integrated"]), _pack(books["valuation_only"])
