"""Lagged price-to-earnings ratio used by the bond tilt.

The ratio is Shiller's monthly S&P price divided by Shiller's trailing
earnings, and it is not allowed to affect a session until the following month.
Inside that later month the ratio moves with the investable price, because the
earnings print is already old and the price is not. Days before the first
lagged print are left missing; the allocator treats a missing ratio as "no
tilt" rather than back-filling one.

After the last earnings print in the file, the same rule continues: earnings
stay at the last published number and only price moves the ratio. Nothing in
this module reads a price or an earnings number dated after the session being
valued.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import DEFAULT_DATA_DIR

logger = logging.getLogger(__name__)

SHILLER_URL = "http://www.econ.yale.edu/~shiller/data/ie_data.xls"
SHILLER_FILENAME = "ie_data.xls"


def _shiller_month(value: float) -> pd.Timestamp:
    """Parse Shiller's year.month code. October is the float 1871.10, which is fine."""
    year = int(np.floor(value))
    month = int(round((float(value) - year) * 100.0))
    if month < 1 or month > 12:
        raise ValueError(f"Cannot parse Shiller date {value}")
    return pd.Timestamp(year=year, month=month, day=1)


def _read_shiller_monthly(path: Path) -> pd.DataFrame:
    import xlrd

    sheet = xlrd.open_workbook(path).sheet_by_name("Data")
    rows: list[tuple[pd.Timestamp, float]] = []
    for row in range(8, sheet.nrows):
        raw_date = sheet.cell_value(row, 0)
        price = sheet.cell_value(row, 1)
        earnings = sheet.cell_value(row, 3)
        if raw_date in ("", None) or isinstance(raw_date, str):
            continue
        if earnings in ("", None, "NA") or price in ("", None, "NA"):
            continue
        earnings_value = float(earnings)
        price_value = float(price)
        if earnings_value <= 0 or price_value <= 0:
            continue
        rows.append((_shiller_month(float(raw_date)), price_value / earnings_value))
    if len(rows) < 24:
        raise ValueError("Shiller file did not yield a usable earnings history.")
    frame = pd.DataFrame(rows, columns=["month", "pe_ratio"]).drop_duplicates("month", keep="last")
    frame = frame.set_index("month").sort_index()
    gaps = frame.index.to_series().diff().dt.days.dropna()
    if (gaps > 40).any():
        logger.warning("Shiller earnings history has a gap longer than 40 days.")
    return frame


def _ensure_shiller_file(data_dir: Path) -> Path | None:
    path = data_dir / SHILLER_FILENAME
    if path.exists():
        return path
    try:
        import urllib.request

        data_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SHILLER_URL, path)
        return path
    except Exception as exc:
        logger.warning("Shiller download failed (%s).", exc)
        return None


def _synthetic_pe(index: pd.DatetimeIndex, seed: int = 42) -> pd.Series:
    """Slow valuation cycle, used only when the Shiller file is unavailable.

    The cycle is a function of the calendar and a fixed seed. It does not use
    asset returns, so it cannot smuggle future prices into the tilt.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(len(index), dtype=float)
    cycle = 20.0 + 6.0 * np.sin(2.0 * np.pi * t / (252.0 * 8.0))
    noise = rng.normal(0.0, 0.4, size=len(index))
    series = pd.Series(cycle + noise, index=index, name="pe_ratio")
    series.attrs["source"] = "synthetic"
    return series


def load_pe_ratio(
    prices: pd.DataFrame,
    data_dir: Path | None = None,
    allow_synthetic: bool = True,
) -> pd.Series:
    """Daily price/earnings aligned to `prices`, with a one-month earnings lag.

    For a session in month m the earnings anchor is month m-1. The ratio then
    scales with the price change since that anchor, and the allocator shifts
    the resulting weight by one more session.
    """
    directory = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    path = _ensure_shiller_file(directory)
    if path is None:
        if not allow_synthetic:
            raise FileNotFoundError("Shiller earnings file is not available.")
        logger.warning("Using a synthetic valuation cycle because Shiller data is unavailable.")
        return _synthetic_pe(pd.DatetimeIndex(prices.index))

    monthly = _read_shiller_monthly(path)
    # A January print is first usable in February. DateOffset does not stay
    # put on a month-start the way MonthBegin sometimes does.
    available = monthly.copy()
    available.index = available.index + pd.DateOffset(months=1)
    if not prices.index.is_monotonic_increasing:
        raise ValueError("Price index must be sorted before the earnings ratio is aligned.")
    spy = prices["SPY"].astype(float)
    spy.index = pd.to_datetime(spy.index).astype("datetime64[ns]")
    anchors: list[tuple[pd.Timestamp, float, pd.Timestamp, float]] = []
    for known_from, pe_value in available["pe_ratio"].items():
        prior = spy.loc[: known_from - pd.Timedelta(days=1)]
        if prior.empty:
            continue
        anchors.append((pd.Timestamp(known_from), float(pe_value), prior.index[-1], float(prior.iloc[-1])))
    if not anchors:
        if not allow_synthetic:
            raise ValueError("No lagged earnings print overlaps the price sample.")
        logger.warning("Earnings history does not overlap prices. Using the synthetic cycle.")
        return _synthetic_pe(pd.DatetimeIndex(prices.index))

    anchor_frame = pd.DataFrame(anchors, columns=["known_from", "pe", "anchor_date", "anchor_spy"])
    anchor_frame["known_from"] = pd.to_datetime(anchor_frame["known_from"]).astype("datetime64[ns]")
    anchor_frame = anchor_frame.sort_values("known_from")
    dates = pd.DataFrame({"date": pd.to_datetime(pd.DatetimeIndex(prices.index)).astype("datetime64[ns]")})
    merged = pd.merge_asof(
        dates,
        anchor_frame,
        left_on="date",
        right_on="known_from",
        direction="backward",
    )
    # The validity mask comes out of merge_asof with a RangeIndex. Aligning it
    # to the price dates by label would drop every row, so it stays positional.
    valid = merged["known_from"].notna().to_numpy()
    ratio = np.divide(
        merged["pe"].to_numpy(dtype=float) * spy.to_numpy(dtype=float),
        merged["anchor_spy"].to_numpy(dtype=float),
        out=np.full(len(merged), np.nan),
        where=valid,
    )
    series = pd.Series(ratio, index=prices.index, name="pe_ratio")
    series.attrs["source"] = "shiller_trailing_pe_lagged_one_month"
    series.attrs["last_earnings_month"] = str(monthly.index[-1].date())
    series.attrs["first_usable"] = str(pd.Timestamp(available.index[0]).date())
    return series
