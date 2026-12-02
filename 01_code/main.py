"""Pipeline: lagged valuation, four VIX levels, walk-forward, figures.

Run from any working directory:

    python 01_code/main.py
    python 01_code/main.py --synthetic
    python 01_code/main.py --refresh
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from allocator import build_allocation, threshold_path
from backtester import (
    BENCHMARK_60_40,
    BENCHMARK_SPY,
    INTEGRATED_POLICY,
    VALUATION_ONLY,
    CostModel,
    constant_weight_backtest,
    drawdown_series,
    episode_table,
    performance_metrics,
    run_backtest,
    walk_forward_optimized,
)
from data_loader import REPO_ROOT, MarketDataLoader
from regime_signals import build_regime_signals, stress_spells
from tail_risk_metrics import rolling_kurtosis, tail_report
from valuation import load_pe_ratio

OUTPUT_DIR = REPO_ROOT / "02_output"
TEMP_DIR = REPO_ROOT / "03_temp"

STRATEGY_COLOR = "#0B3D91"
VALUATION_COLOR = "#2E7D4F"
BALANCED_COLOR = "#A67C52"
SPY_COLOR = "#6E6E6E"
STRESS_COLOR = "#E7D3C4"
WEIGHT_COLORS = {
    "SPY": "#1F4E79",
    "PKW": "#C47B2B",
    "TLT": "#2E7D4F",
    "IEF": "#7BA38A",
}

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.color": "#B0B0B0",
        "font.size": 11,
        "axes.titlesize": 13,
        "legend.frameon": False,
    }
)


def _shade_stress(ax: plt.Axes, position: pd.Series) -> None:
    active = position.reindex(position.index).fillna(False).astype(bool)
    if not bool(active.any()):
        return
    groups = active.ne(active.shift(fill_value=False)).cumsum()
    labeled = False
    for _, block in active.groupby(groups):
        if not bool(block.iloc[0]):
            continue
        ax.axvspan(
            block.index[0],
            block.index[-1],
            color=STRESS_COLOR,
            alpha=0.55,
            lw=0,
            label="Equity above 60%" if not labeled else None,
            zorder=0,
        )
        labeled = True


def plot_equity(curves: pd.DataFrame, position: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    _shade_stress(ax, position.reindex(curves.index).fillna(False))
    ax.plot(curves.index, curves["strategy"], color=STRATEGY_COLOR, lw=1.8, label="Integrated policy")
    ax.plot(curves.index, curves["valuation_only"], color=VALUATION_COLOR, lw=1.3, label="Valuation only")
    ax.plot(curves.index, curves["balanced_60_40"], color=BALANCED_COLOR, lw=1.3, label="Static 60/40")
    ax.plot(curves.index, curves["spy"], color=SPY_COLOR, lw=1.1, label="SPY")
    ax.set_yscale("log")
    ax.set_title("Out-of-sample wealth, net of costs")
    ax.set_ylabel("Wealth (log scale, start = 1)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_drawdowns(drawdowns: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 6.0))
    ax.plot(drawdowns.index, drawdowns["strategy"], color=STRATEGY_COLOR, lw=1.6, label="Integrated policy")
    ax.plot(drawdowns.index, drawdowns["valuation_only"], color=VALUATION_COLOR, lw=1.2, label="Valuation only")
    ax.plot(drawdowns.index, drawdowns["balanced_60_40"], color=BALANCED_COLOR, lw=1.2, label="Static 60/40")
    ax.plot(drawdowns.index, drawdowns["spy"], color=SPY_COLOR, lw=1.0, label="SPY")
    ax.set_title("Drawdown from the running peak")
    ax.set_ylabel("Drawdown")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_weights(weights: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 6.0))
    ordered = weights.loc[:, ["SPY", "PKW", "TLT", "IEF"]]
    ax.stackplot(
        ordered.index,
        ordered.to_numpy().T,
        labels=list(ordered.columns),
        colors=[WEIGHT_COLORS[name] for name in ordered.columns],
        alpha=0.9,
    )
    ax.axhline(0.60, color="#111111", lw=1.0, ls="--", label="60% equity line")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Executed weights")
    ax.set_ylabel("Weight")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.18)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_levels(level: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.2))
    ax.step(level.index, level.to_numpy(), where="post", color=STRATEGY_COLOR, lw=1.2)
    ax.set_ylim(-0.1, 4.4)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_title("Lagged VIX intensity")
    ax.set_ylabel("Level")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_valuation(pe_ratio: pd.Series, weights: pd.DataFrame, path: Path) -> None:
    fig, ax_pe = plt.subplots(figsize=(11.5, 5.4))
    ax_bond = ax_pe.twinx()
    bond = weights["TLT"] + weights["IEF"]
    ax_pe.plot(pe_ratio.index, pe_ratio, color="#8C4A2F", lw=1.1, label="Lagged price/earnings")
    ax_bond.plot(bond.index, bond, color="#2E7D4F", lw=1.2, label="Bond weight")
    ax_pe.set_title("Valuation and the bond sleeve")
    ax_pe.set_ylabel("Price / lagged EPS")
    ax_bond.set_ylabel("Bond weight")
    ax_bond.set_ylim(0.0, 1.0)
    ax_bond.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax_pe.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_pe.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    handles_left, labels_left = ax_pe.get_legend_handles_labels()
    handles_right, labels_right = ax_bond.get_legend_handles_labels()
    ax_pe.legend(handles_left + handles_right, labels_left + labels_right, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_folds(folds: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    positions = np.arange(len(folds))
    ax.bar(positions, folds["test_return"], color=STRATEGY_COLOR, width=0.7)
    ax.axhline(0.0, color="#333333", lw=0.8)
    ax.set_xticks(positions)
    labels = pd.to_datetime(folds["test_start"]).dt.strftime("%Y")
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Out-of-sample return")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.set_title("Walk-forward test return by fold")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _metrics_frame(results: dict[str, dict[str, float]]) -> pd.DataFrame:
    frame = pd.DataFrame(results).T
    columns = [
        "cagr",
        "volatility",
        "sharpe",
        "sortino",
        "max_drawdown",
        "cvar_99",
        "cvar_99_loss",
        "calmar",
        "total_return",
        "observations",
        "years",
    ]
    return frame.loc[:, columns]


def _print_table(metrics: pd.DataFrame) -> None:
    display = metrics.loc[:, ["cagr", "volatility", "sharpe", "sortino", "max_drawdown", "cvar_99", "calmar"]].copy()
    display.columns = ["CAGR", "Volatility", "Sharpe", "Sortino", "Max DD", "CVaR 99%", "Calmar"]
    for column in ["CAGR", "Volatility", "Max DD", "CVaR 99%"]:
        display[column] = display[column].map(lambda value: f"{value:.2%}")
    for column in ["Sharpe", "Sortino", "Calmar"]:
        display[column] = display[column].map(lambda value: f"{value:.2f}")
    print("\nNet of costs. CVaR 99% is the daily historical shortfall. Sharpe uses rf = 0.\n")
    print(display.to_string())
    print()


def _slice_metrics(returns: pd.Series, mask: pd.DatetimeIndex) -> dict[str, float]:
    return performance_metrics(returns.reindex(mask).dropna())


def run_pipeline(
    start: str = "2006-01-01",
    end: str | None = None,
    refresh: bool = False,
    force_synthetic: bool = False,
    train_days: int = 756,
    test_days: int = 252,
) -> dict[str, object]:
    """Run the walk-forward policy and write figures and tables to ``02_output``."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    cost_model = CostModel()

    data = MarketDataLoader(start=start, end=end, force_synthetic=force_synthetic).load(refresh=refresh)
    pe_ratio = load_pe_ratio(data.prices, allow_synthetic=force_synthetic or data.source == "synthetic")
    study, valuation = walk_forward_optimized(
        data.prices,
        data.simple_returns,
        pe_ratio,
        template=INTEGRATED_POLICY,
        train_days=train_days,
        test_days=test_days,
        cost_model=cost_model,
    )

    balanced = constant_weight_backtest(
        data.simple_returns, data.prices["VIX"], BENCHMARK_60_40, name="balanced_60_40", cost_model=cost_model
    )
    spy = constant_weight_backtest(
        data.simple_returns, data.prices["VIX"], BENCHMARK_SPY, name="spy", cost_model=cost_model
    )
    oos_index = study.returns.index
    balanced_oos = balanced.net_returns.reindex(oos_index).dropna()
    spy_oos = spy.net_returns.reindex(oos_index).dropna()
    common = (
        study.returns.index.intersection(valuation.returns.index)
        .intersection(balanced_oos.index)
        .intersection(spy_oos.index)
    )
    strategy_returns = study.returns.reindex(common)
    valuation_returns = valuation.returns.reindex(common)
    balanced_oos = balanced_oos.reindex(common)
    spy_oos = spy_oos.reindex(common)

    equity = pd.concat(
        [
            (1.0 + strategy_returns).cumprod().rename("strategy"),
            (1.0 + valuation_returns).cumprod().rename("valuation_only"),
            (1.0 + balanced_oos).cumprod().rename("balanced_60_40"),
            (1.0 + spy_oos).cumprod().rename("spy"),
        ],
        axis=1,
    )
    drawdowns = pd.concat(
        [
            drawdown_series(strategy_returns).rename("strategy"),
            drawdown_series(valuation_returns).rename("valuation_only"),
            drawdown_series(balanced_oos).rename("balanced_60_40"),
            drawdown_series(spy_oos).rename("spy"),
        ],
        axis=1,
    )
    metrics = _metrics_frame(
        {
            "integrated": performance_metrics(strategy_returns),
            "valuation_only": performance_metrics(valuation_returns),
            "balanced_60_40": performance_metrics(balanced_oos),
            "spy": performance_metrics(spy_oos),
        }
    )

    # Causal full-sample path of the default policy. Thresholds expand through
    # t and weights are shifted one day. This is not the walk-forward result.
    default_policy = INTEGRATED_POLICY
    full_signals = build_regime_signals(data.prices, default_policy.signal_config())
    full_config = default_policy.allocation_config()
    full_weights = build_allocation(
        data.simple_returns,
        full_signals.raw_level,
        pe_ratio,
        full_config,
        threshold_path(pe_ratio, default_policy.low_quantile, full_config.min_history),
        threshold_path(pe_ratio, default_policy.high_quantile, full_config.min_history),
        full_signals.momentum,
        default_policy.momentum_min_probability,
    )
    expanding = run_backtest(
        full_weights, data.simple_returns, data.prices["VIX"], name="expanding_policy", cost_model=cost_model
    )
    expanding_metrics = _metrics_frame({"expanding_policy": expanding.metrics})

    class _ReturnHolder:
        def __init__(self, name: str, net_returns: pd.Series) -> None:
            self.name = name
            self.net_returns = net_returns

    off_benchmark = (study.weights["SPY"].lt(0.599) | study.weights["PKW"].gt(1e-8)).reindex(common).fillna(False)
    episodes = episode_table(
        _ReturnHolder("strategy", strategy_returns),
        _ReturnHolder("balanced", balanced_oos),
        _ReturnHolder("spy", spy_oos),
        off_benchmark,
    )
    spells = stress_spells(off_benchmark)
    tails = pd.DataFrame(
        [
            tail_report(strategy_returns, "integrated"),
            tail_report(valuation_returns, "valuation_only"),
            tail_report(balanced_oos, "balanced_60_40"),
            tail_report(spy_oos, "spy"),
        ]
    )
    kurtosis = pd.DataFrame(
        {
            "integrated": rolling_kurtosis(strategy_returns, window=63),
            "spy": rolling_kurtosis(spy_oos, window=63),
        }
    )
    signal_frame = pd.DataFrame(
        {
            "vix": data.prices["VIX"],
            "vix3m": data.prices["VIX3M"],
            "pe_ratio": pe_ratio.reindex(data.prices.index),
            "fall_speed": full_signals.fall_speed,
            "raw_level": full_signals.raw_level,
            "executed_level_expanding": full_signals.level,
            "executed_level_walk_forward": study.level.reindex(data.prices.index),
        }
    )

    equity.to_csv(OUTPUT_DIR / "equity_curves.csv", index_label="date")
    drawdowns.to_csv(OUTPUT_DIR / "drawdowns.csv", index_label="date")
    study.weights.to_csv(OUTPUT_DIR / "weights.csv", index_label="date")
    metrics.to_csv(OUTPUT_DIR / "metrics_summary.csv", index_label="portfolio")
    expanding_metrics.to_csv(OUTPUT_DIR / "expanding_policy_metrics.csv", index_label="portfolio")
    tails.to_csv(OUTPUT_DIR / "tail_metrics.csv", index=False)
    episodes.to_csv(OUTPUT_DIR / "episode_stats.csv", index=False)
    spells.to_csv(OUTPUT_DIR / "stress_spells.csv", index=False)
    study.folds.to_csv(OUTPUT_DIR / "walk_forward_folds.csv", index=False)
    signal_frame.to_csv(OUTPUT_DIR / "signals.csv", index_label="date")
    kurtosis.to_csv(TEMP_DIR / "rolling_kurtosis.csv", index_label="date")

    equity_weight = (study.weights["SPY"] + study.weights["PKW"]).reindex(common)
    above_line = equity_weight.gt(0.601).fillna(False)
    plot_equity(equity, above_line, OUTPUT_DIR / "equity_curves.png")
    plot_drawdowns(drawdowns, OUTPUT_DIR / "drawdowns.png")
    plot_weights(study.weights, OUTPUT_DIR / "weights.png")
    plot_levels(study.level, OUTPUT_DIR / "intensity_levels.png")
    plot_valuation(pe_ratio.reindex(study.weights.index), study.weights, OUTPUT_DIR / "valuation_policy.png")
    plot_folds(study.folds, OUTPUT_DIR / "walk_forward_folds.png")

    summary = {
        "source": data.source,
        "valuation_source": pe_ratio.attrs.get("source", "unknown"),
        "valuation_last_earnings_month": pe_ratio.attrs.get("last_earnings_month"),
        "metadata": data.metadata,
        "train_days": train_days,
        "test_days": test_days,
        "oos_start": str(common[0].date()),
        "oos_end": str(common[-1].date()),
        "preset_counts": study.folds["preset"].value_counts().to_dict(),
        "tilt_days": int(off_benchmark.sum()),
        "days_equity_above_60": int(above_line.sum()),
        "metrics": metrics.to_dict(orient="index"),
        "expanding_policy": expanding_metrics.to_dict(orient="index"),
        "episodes": episodes.to_dict(orient="records"),
        "folds": study.folds.to_dict(orient="records"),
    }
    (OUTPUT_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print(f"Source: {data.source}")
    print(f"Valuation: {summary['valuation_source']} (last earnings month {summary['valuation_last_earnings_month']})")
    print(f"Prices: {data.metadata.get('first_date')} to {data.metadata.get('last_date')}")
    print(f"Walk-forward out of sample: {summary['oos_start']} to {summary['oos_end']}")
    print(f"Preset: {summary['preset_counts']}")
    print(f"Sessions with equity above 60%: {summary['days_equity_above_60']} of {len(common)}")
    _print_table(metrics)
    print(
        study.folds[
            [
                "fold",
                "test_start",
                "test_end",
                "equity_floor",
                "high_threshold",
                "momentum_lookback",
                "momentum_min_probability",
                "test_return",
            ]
        ].to_string(index=False)
    )
    print()
    print(episodes.to_string(index=False))
    print(f"\nFiles written to {OUTPUT_DIR}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Walk-forward valuation and VIX reconfiguration policy.")
    parser.add_argument("--start", default="2006-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--refresh", action="store_true", help="Ignore the parquet cache and download again.")
    parser.add_argument("--synthetic", action="store_true", help="Force the synthetic panel, with no network.")
    parser.add_argument("--train-days", type=int, default=756)
    parser.add_argument("--test-days", type=int, default=252)
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args()
    run_pipeline(
        start=args.start,
        end=args.end,
        refresh=args.refresh,
        force_synthetic=args.synthetic,
        train_days=args.train_days,
        test_days=args.test_days,
    )


if __name__ == "__main__":
    main()
