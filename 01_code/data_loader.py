"""Descarga, caché y alineación de precios para el asignador táctico de colas.

Las series vivas se piden a Yahoo Finance a través de ``yfinance`` (precios
ajustados por dividendos y splits). Si la descarga falla, el módulo construye
un panel sintético reproducible con colas pesadas y tres ventanas estilizadas
(2008, 2020, 2022). Ese panel mantiene el pipeline operativo; no es una
reconstrucción histórica.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ASSETS: tuple[str, ...] = ("SPY", "TLT", "IEF", "PKW")
VOL_INDICES: tuple[str, ...] = ("VIX", "VIX3M")
ALL_SERIES: tuple[str, ...] = ASSETS + VOL_INDICES

YF_TICKER_MAP: dict[str, str] = {
    "SPY": "SPY",
    "TLT": "TLT",
    "IEF": "IEF",
    "PKW": "PKW",
    "VIX": "^VIX",
    "VIX3M": "^VIX3M",
}

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "00_data"
PRICES_FILENAME = "prices.parquet"
METADATA_FILENAME = "metadata.json"


@dataclass
class MarketData:
    """Panel alineado de niveles y retornos.

    ``prices`` contiene niveles (precios ajustados o índices de volatilidad).
    ``simple_returns`` cubre solo los activos invertibles. ``log_returns``
    cubre todas las columnas de ``prices``. La primera fila de retornos es
    NaN porque no existe un precio previo.
    """

    prices: pd.DataFrame
    simple_returns: pd.DataFrame
    log_returns: pd.DataFrame
    source: str
    metadata: dict = field(default_factory=dict)

    def asset_prices(self) -> pd.DataFrame:
        return self.prices.loc[:, list(ASSETS)].copy()


def compute_simple_returns(prices: pd.DataFrame, columns: Iterable[str] | None = None) -> pd.DataFrame:
    """Retornos simples P_t / P_{t-1} - 1.

    Parameters
    ----------
    prices:
        Niveles estrictamente positivos.
    columns:
        Subconjunto de columnas. Por defecto, todas.
    """
    frame = prices if columns is None else prices.loc[:, list(columns)]
    if (frame <= 0).any().any():
        raise ValueError("Los retornos simples de precio exigen niveles estrictamente positivos.")
    returns = frame.pct_change()
    returns.index = pd.DatetimeIndex(returns.index)
    return returns


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Retornos logarítmicos ln(P_t / P_{t-1})."""
    if (prices <= 0).any().any():
        raise ValueError("Los retornos logarítmicos exigen niveles estrictamente positivos.")
    returns = np.log(prices.astype(float) / prices.astype(float).shift(1))
    returns.index = pd.DatetimeIndex(returns.index)
    return returns


def _strip_timezone(index: pd.Index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(index))
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.normalize()


def prepare_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Ordena, elimina duplicados y exige el panel completo de columnas.

    La alineación es una intersección estricta: un día entra en la muestra
    solo si las seis series tienen observación. No se rellena hacia adelante
    ni hacia atrás.
    """
    frame = prices.copy()
    missing = [column for column in ALL_SERIES if column not in frame.columns]
    if missing:
        raise ValueError(f"Faltan series en el panel de precios: {missing}")
    frame = frame.loc[:, list(ALL_SERIES)].apply(pd.to_numeric, errors="coerce")
    frame.index = _strip_timezone(frame.index)
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame.dropna(how="any")
    if (frame <= 0).any().any():
        raise ValueError("El panel contiene niveles no positivos tras la alineación.")
    if len(frame) < 252:
        raise ValueError(f"Muestra insuficiente tras alinear fechas: {len(frame)} filas.")
    frame.index.name = "date"
    return frame


def market_data_from_prices(prices: pd.DataFrame, source: str, metadata: dict | None = None) -> MarketData:
    """Construye retornos simples y logarítmicos a partir de niveles alineados."""
    clean = prepare_prices(prices)
    meta = dict(metadata or {})
    meta.setdefault("rows", int(len(clean)))
    meta.setdefault("first_date", clean.index[0].strftime("%Y-%m-%d"))
    meta.setdefault("last_date", clean.index[-1].strftime("%Y-%m-%d"))
    meta.setdefault("source", source)
    return MarketData(
        prices=clean,
        simple_returns=compute_simple_returns(clean, ASSETS),
        log_returns=compute_log_returns(clean),
        source=source,
        metadata=meta,
    )


def _close_series(frame: pd.DataFrame, name: str) -> pd.Series:
    """Extrae el cierre ajustado de un frame de yfinance."""
    if frame is None or frame.empty:
        raise RuntimeError(f"Respuesta vacía para {name}.")
    data = frame
    if isinstance(data.columns, pd.MultiIndex):
        level0 = set(data.columns.get_level_values(0))
        level1 = set(data.columns.get_level_values(1))
        if "Close" in level0:
            data = data["Close"]
        elif "Close" in level1:
            data = data.xs("Close", axis=1, level=1)
        else:
            raise RuntimeError(f"No se encontró Close para {name}. Columnas: {frame.columns.tolist()}")
    if isinstance(data, pd.Series):
        series = data
    else:
        if "Close" in data.columns:
            series = data["Close"]
        elif data.shape[1] == 1:
            series = data.iloc[:, 0]
        else:
            raise RuntimeError(f"Estructura de columnas no reconocida para {name}: {data.columns.tolist()}")
    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]
    series = pd.to_numeric(series, errors="coerce").rename(name).dropna()
    series.index = _strip_timezone(series.index)
    if series.empty:
        raise RuntimeError(f"Cierre vacío para {name}.")
    return series


def download_live_prices(start: str, end: str | None = None) -> pd.DataFrame:
    """Descarga cierres ajustados de SPY, TLT, IEF, PKW, ^VIX y ^VIX3M.

    ``auto_adjust=True`` incorpora dividendos y splits en el nivel de cierre,
    de modo que el retorno simple es un retorno total aproximado.
    """
    import yfinance as yf

    columns: list[pd.Series] = []
    for name, ticker in YF_TICKER_MAP.items():
        logger.info("Descargando %s (%s)", name, ticker)
        raw = yf.download(
            ticker,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        columns.append(_close_series(raw, name))
    panel = pd.concat(columns, axis=1)
    return prepare_prices(panel)


def _student_shock(rng: np.random.Generator, size: int, degrees: float) -> np.ndarray:
    draw = rng.standard_t(degrees, size=size)
    draw = np.clip(draw, -10.0, 10.0)
    std = float(np.std(draw, ddof=1))
    if std == 0.0:
        return np.zeros(size)
    return (draw - float(np.mean(draw))) / std


def _asset_returns(
    rng: np.random.Generator,
    n: int,
    market: np.ndarray,
    mu_annual: float,
    vol_annual: float,
    beta: float,
) -> np.ndarray:
    idiosyncratic = _student_shock(rng, n, degrees=8.0)
    residual_var = max(1.0 - beta**2, 0.0)
    shock = beta * market + np.sqrt(residual_var) * idiosyncratic
    daily_mu = mu_annual / 252.0
    daily_vol = vol_annual / np.sqrt(252.0)
    return daily_mu + daily_vol * shock


def _mean_reverting_vix(equity_returns: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """VIX con saltos cuando la renta variable cae, y VIX3M que reacciona con retraso."""
    n = len(equity_returns)
    vix = np.empty(n)
    vix3m = np.empty(n)
    vix[0] = 18.0
    vix3m[0] = 20.5
    for t in range(1, n):
        loss = max(-float(equity_returns[t]), 0.0)
        jump = 280.0 * loss
        diffusion = float(rng.normal(0.0, 0.45))
        vix[t] = vix[t - 1] + 0.06 * (18.0 - vix[t - 1]) + jump + diffusion
        vix[t] = float(np.clip(vix[t], 9.0, 90.0))
        vix3m[t] = (
            vix3m[t - 1]
            + 0.03 * (20.5 - vix3m[t - 1])
            + 0.28 * (vix[t] - vix[t - 1])
            + float(rng.normal(0.0, 0.20))
        )
        vix3m[t] = float(np.clip(vix3m[t], 9.0, 80.0))
    return vix, vix3m


def _window_slice(dates: pd.DatetimeIndex, start: str, end: str) -> np.ndarray:
    mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    return np.asarray(mask, dtype=bool)


def _apply_stylized_episodes(
    dates: pd.DatetimeIndex,
    returns: dict[str, np.ndarray],
    vix: np.ndarray,
    vix3m: np.ndarray,
    rng: np.random.Generator,
) -> None:
    """Sustituye tres ventanas de calendario para que el fallback sea interpretable.

    2008: caída prolongada, bonos en fly-to-quality, VIX invertido.
    2020: desplome corto y rebote, VIX se invierte y luego cede.
    2022: acciones y bonos caen juntos y la curva de VIX permanece en contango,
    así que el filtro de estructura temporal no autoriza la rotación.
    """
    gfc = _window_slice(dates, "2008-09-01", "2009-03-31")
    n_gfc = int(gfc.sum())
    if n_gfc > 30:
        x = np.linspace(0.0, 1.0, n_gfc)
        peak = np.exp(-((x - 0.28) ** 2) / 0.018)
        path = 24.0 + 48.0 * peak + rng.normal(0.0, 1.2, n_gfc)
        vix[gfc] = np.clip(path, 16.0, 85.0)
        vix3m[gfc] = np.clip(0.74 * vix[gfc] + 6.5, 12.0, 70.0)
        spy = rng.normal(-0.0035, 0.022, n_gfc)
        crash_at = rng.choice(n_gfc, size=min(8, n_gfc), replace=False)
        spy[crash_at] -= rng.uniform(0.035, 0.08, size=len(crash_at))
        returns["SPY"][gfc] = spy
        returns["PKW"][gfc] = spy * 1.08 + rng.normal(0.0, 0.004, n_gfc)
        returns["TLT"][gfc] = rng.normal(0.0012, 0.010, n_gfc) - 0.35 * spy
        returns["IEF"][gfc] = rng.normal(0.0006, 0.005, n_gfc) - 0.16 * spy

    covid = _window_slice(dates, "2020-02-15", "2020-04-30")
    n_covid = int(covid.sum())
    if n_covid > 25:
        crash_len = min(16, n_covid // 2)
        spy = np.empty(n_covid)
        spy[:crash_len] = rng.normal(-0.018, 0.028, crash_len)
        spy[crash_len:] = rng.normal(0.022, 0.018, n_covid - crash_len)
        spy[min(8, n_covid - 1)] = -0.09
        returns["SPY"][covid] = spy
        returns["PKW"][covid] = spy * 1.1 + rng.normal(0.0, 0.004, n_covid)
        returns["TLT"][covid] = rng.normal(0.0010, 0.012, n_covid) - 0.45 * np.minimum(spy, 0.0)
        returns["IEF"][covid] = rng.normal(0.0005, 0.006, n_covid) - 0.20 * np.minimum(spy, 0.0)
        ramp_up = np.linspace(17.0, 72.0, crash_len)
        ramp_down = np.linspace(72.0, 27.0, n_covid - crash_len)
        path = np.concatenate([ramp_up, ramp_down]) + rng.normal(0.0, 0.8, n_covid)
        vix[covid] = np.clip(path, 14.0, 85.0)
        vix3m[covid] = np.clip(0.70 * vix[covid] + 8.0, 12.0, 65.0)

    y2022 = _window_slice(dates, "2022-01-03", "2022-12-30")
    n_2022 = int(y2022.sum())
    if n_2022 > 30:
        inflation = rng.normal(-0.0008, 0.011, n_2022)
        returns["SPY"][y2022] = inflation + rng.normal(0.0, 0.004, n_2022)
        returns["PKW"][y2022] = inflation * 1.05 + rng.normal(0.0, 0.005, n_2022)
        returns["TLT"][y2022] = inflation * 1.15 + rng.normal(-0.0004, 0.004, n_2022)
        returns["IEF"][y2022] = inflation * 0.70 + rng.normal(-0.0002, 0.002, n_2022)
        vix[y2022] = np.clip(rng.normal(25.0, 2.4, n_2022), 17.0, 32.0)
        vix3m[y2022] = vix[y2022] + rng.uniform(1.8, 4.2, n_2022)


def generate_synthetic_prices(
    start: str = "2006-01-03",
    end: str = "2026-11-30",
    seed: int = 42,
) -> pd.DataFrame:
    """Panel sintético reproducible con colas Student-t y episodios estilizados.

    La semilla fija hace que el fallback sea determinista. Los niveles de los
    ETF arrancan en 100; VIX y VIX3M son índices, no precios acumulados.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    if n < 252:
        raise ValueError("El rango sintético debe cubrir al menos 252 días hábiles.")

    market = _student_shock(rng, n, degrees=5.0)
    returns = {
        "SPY": _asset_returns(rng, n, market, mu_annual=0.09, vol_annual=0.16, beta=1.00),
        "PKW": _asset_returns(rng, n, market, mu_annual=0.10, vol_annual=0.18, beta=0.92),
        "TLT": _asset_returns(rng, n, market, mu_annual=0.04, vol_annual=0.14, beta=-0.40),
        "IEF": _asset_returns(rng, n, market, mu_annual=0.035, vol_annual=0.07, beta=-0.28),
    }
    vix, vix3m = _mean_reverting_vix(returns["SPY"], rng)
    _apply_stylized_episodes(dates, returns, vix, vix3m, rng)

    stacked = np.column_stack([returns[name] for name in ASSETS])
    stacked = np.clip(stacked, -0.22, 0.22)
    levels = np.empty_like(stacked)
    levels[0] = 100.0
    levels[1:] = 100.0 * np.cumprod(1.0 + stacked[1:], axis=0)

    frame = pd.DataFrame(levels, index=dates, columns=list(ASSETS))
    frame["VIX"] = np.clip(vix, 9.0, 90.0)
    frame["VIX3M"] = np.clip(vix3m, 9.0, 80.0)
    frame.index.name = "date"
    return prepare_prices(frame)


class MarketDataLoader:
    """Carga el panel desde caché local, Yahoo Finance o el generador sintético."""

    def __init__(
        self,
        data_dir: Path | None = None,
        start: str = "2006-01-01",
        end: str | None = None,
        force_synthetic: bool = False,
        synthetic_seed: int = 42,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
        self.start = start
        self.end = end
        self.force_synthetic = force_synthetic
        self.synthetic_seed = synthetic_seed
        self.data_dir.mkdir(parents=True, exist_ok=True)

    @property
    def prices_path(self) -> Path:
        return self.data_dir / PRICES_FILENAME

    @property
    def metadata_path(self) -> Path:
        return self.data_dir / METADATA_FILENAME

    def load(self, refresh: bool = False) -> MarketData:
        """Devuelve el panel alineado y persiste niveles en ``00_data``.

        Parameters
        ----------
        refresh:
            Si es True, ignora el parquet existente y vuelve a descargar.
        """
        if self.force_synthetic:
            prices = generate_synthetic_prices(start=self.start, end=self.end or "2026-11-30", seed=self.synthetic_seed)
            metadata = self._base_metadata("synthetic", fallback_reason="force_synthetic")
            data = market_data_from_prices(prices, source="synthetic", metadata=metadata)
            self._persist(data)
            logger.warning("Data source: forced synthetic panel.")
            return data

        if self.prices_path.exists() and not refresh:
            cached = self._read_cache()
            if cached is not None:
                logger.info("Prices loaded from %s", self.prices_path)
                return cached

        try:
            prices = download_live_prices(self.start, self.end)
            metadata = self._base_metadata("yfinance")
            data = market_data_from_prices(prices, source="yfinance", metadata=metadata)
            self._persist(data)
            logger.info(
                "yfinance download complete: %s to %s (%d sessions).",
                data.metadata["first_date"],
                data.metadata["last_date"],
                data.metadata["rows"],
            )
            return data
        except Exception as exc:
            logger.warning("Market download failed (%s). Using the synthetic panel.", exc)
            prices = generate_synthetic_prices(
                start=self.start,
                end=self.end or "2026-11-30",
                seed=self.synthetic_seed,
            )
            metadata = self._base_metadata("synthetic", fallback_reason=str(exc))
            data = market_data_from_prices(prices, source="synthetic", metadata=metadata)
            self._persist(data)
            return data

    def _base_metadata(self, source: str, fallback_reason: str | None = None) -> dict:
        payload = {
            "source": source,
            "requested_start": self.start,
            "requested_end": self.end,
            "downloaded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "synthetic_seed": self.synthetic_seed if source == "synthetic" else None,
            "adjustment": "dividend_and_split_adjusted_close" if source == "yfinance" else "synthetic_total_return",
            "alignment": "inner_join_drop_incomplete_dates",
        }
        if fallback_reason is not None:
            payload["fallback_reason"] = fallback_reason
        if source == "synthetic":
            payload["warning"] = (
                "Stylized Student-t panel. It is not a historical record "
                "and it is not empirical evidence."
            )
        return payload

    def _persist(self, data: MarketData) -> None:
        data.prices.to_parquet(self.prices_path, index=True)
        self.metadata_path.write_text(json.dumps(data.metadata, indent=2), encoding="utf-8")

    def _read_cache(self) -> MarketData | None:
        try:
            prices = pd.read_parquet(self.prices_path)
            metadata: dict = {}
            if self.metadata_path.exists():
                metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            source = str(metadata.get("source", "cache"))
            return market_data_from_prices(prices, source=source, metadata=metadata)
        except Exception as exc:
            logger.warning("No se pudo leer la caché de precios (%s).", exc)
            return None
