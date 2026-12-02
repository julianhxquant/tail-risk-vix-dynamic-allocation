"""VaR, CVaR, curtosis dinámica y Tail Ratio.

Convención de signos: VaR y CVaR se reportan en el espacio del retorno.
Un VaR al 95% es el cuantil izquierdo alpha = 0.05 y normalmente es
negativo. El CVaR (Expected Shortfall) es la media de los retornos en esa
cola, por lo que es menor o igual que el VaR. La pérdida positiva se obtiene
cambiando el signo y se expone en las claves ``*_loss``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

MIN_OBSERVATIONS = 30


def as_float_array(returns: pd.Series | np.ndarray) -> np.ndarray:
    """Vector 1-D de retornos finitos."""
    if isinstance(returns, pd.Series):
        values = returns.to_numpy(dtype=float)
    else:
        values = np.asarray(returns, dtype=float).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size < MIN_OBSERVATIONS:
        raise ValueError(f"Se necesitan al menos {MIN_OBSERVATIONS} retornos finitos; hay {values.size}.")
    return values


def as_series(returns: pd.Series | np.ndarray, name: str = "return") -> pd.Series:
    if isinstance(returns, pd.Series):
        series = returns.astype(float).copy()
        series.name = name if series.name is None else series.name
        return series
    return pd.Series(np.asarray(returns, dtype=float), name=name)


def _alpha(level: float) -> float:
    if not 0.0 < level < 1.0:
        raise ValueError("El nivel de confianza debe estar en (0, 1).")
    return 1.0 - level


def historical_var(returns: pd.Series | np.ndarray, level: float = 0.95) -> float:
    """Cuantil histórico izquierdo al nivel de confianza indicado.

    ``level=0.95`` es el VaR al 95% (cuantil 5% de la distribución de retornos).
    """
    values = as_float_array(returns)
    return float(np.quantile(values, _alpha(level)))


def historical_cvar(returns: pd.Series | np.ndarray, level: float = 0.95) -> float:
    """Expected Shortfall histórico: media de los retornos en o por debajo del VaR."""
    values = as_float_array(returns)
    threshold = np.quantile(values, _alpha(level))
    tail = values[values <= threshold]
    if tail.size == 0:
        return float(threshold)
    return float(np.mean(tail))


@dataclass(frozen=True)
class StudentTFit:
    """Ajuste de una t de Student de localización y escala.

    ``df_mle`` es el grado de libertad que devuelve la verosimilitud.
    ``df`` es el valor usado en VaR y CVaR: si la estimación cae por debajo
    de 2.05 se sustituye por ese suelo para que la varianza de la t exista.
    """

    df: float
    loc: float
    scale: float
    df_mle: float = float("nan")


def fit_student_t(returns: pd.Series | np.ndarray) -> StudentTFit:
    """Ajusta nu, mu y sigma por máxima verosimilitud.

    Los grados de libertad se acotan por debajo en 2.05 para que la varianza
    exista y la fórmula de Expected Shortfall (nu > 1) esté definida.
    """
    values = as_float_array(returns)
    df, loc, scale = stats.t.fit(values)
    if not np.isfinite(df) or not np.isfinite(loc) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("El ajuste t-Student no produjo parámetros finitos.")
    return StudentTFit(df=float(max(df, 2.05)), loc=float(loc), scale=float(scale), df_mle=float(df))


def student_t_var_from_params(fit: StudentTFit, level: float = 0.95) -> float:
    """VaR paramétrico: mu + sigma * t_nu^{-1}(alpha)."""
    quantile = stats.t.ppf(_alpha(level), fit.df)
    return float(fit.loc + fit.scale * quantile)


def student_t_cvar_from_params(fit: StudentTFit, level: float = 0.95) -> float:
    """Expected Shortfall cerrado de una t de Student.

    Para Z ~ t_nu estándar y q = t_nu^{-1}(alpha),

        E[Z | Z <= q] = -f_nu(q) / alpha * (nu + q^2) / (nu - 1).

    El resultado se localiza y se escala: mu + sigma * E[Z | Z <= q].
    """
    alpha = _alpha(level)
    quantile = float(stats.t.ppf(alpha, fit.df))
    density = float(stats.t.pdf(quantile, fit.df))
    if fit.df <= 1.0:
        raise ValueError("Expected Shortfall de la t requiere grados de libertad mayores que 1.")
    tail_mean = -density * (fit.df + quantile**2) / (alpha * (fit.df - 1.0))
    return float(fit.loc + fit.scale * tail_mean)


def student_t_var(returns: pd.Series | np.ndarray, level: float = 0.95) -> float:
    """VaR paramétrico t-Student ajustado a la muestra."""
    return student_t_var_from_params(fit_student_t(returns), level)


def student_t_cvar(returns: pd.Series | np.ndarray, level: float = 0.95) -> float:
    """CVaR paramétrico t-Student ajustado a la muestra."""
    return student_t_cvar_from_params(fit_student_t(returns), level)


def excess_kurtosis(returns: pd.Series | np.ndarray) -> float:
    """Curtosis en exceso (definición de Fisher). Una normal vale 0."""
    values = as_float_array(returns)
    return float(pd.Series(values).kurt())


def rolling_kurtosis(returns: pd.Series | np.ndarray, window: int = 63) -> pd.Series:
    """Curtosis en exceso sobre una ventana móvil causal.

    El valor en t usa solo retornos dentro de la ventana que termina en t.
    """
    if window < 8:
        raise ValueError("La ventana de curtosis debe tener al menos 8 observaciones.")
    series = as_series(returns)
    return series.rolling(window, min_periods=window).kurt().rename("excess_kurtosis")


def tail_ratio(returns: pd.Series | np.ndarray, tail: float = 0.05) -> float:
    """Razón entre la cola derecha y la cola izquierda.

    TR = abs(q_{1-tau} / q_tau), con tau = 0.05 por defecto. Un valor mayor
    que 1 indica que el cuantil ganador supera en magnitud al cuantil perdedor.
    """
    if not 0.0 < tail < 0.5:
        raise ValueError("tail debe estar en (0, 0.5).")
    values = as_float_array(returns)
    right = float(np.quantile(values, 1.0 - tail))
    left = float(np.quantile(values, tail))
    if left == 0.0:
        raise ValueError("El cuantil izquierdo es 0; el Tail Ratio no está definido.")
    return float(abs(right / left))


def tail_report(returns: pd.Series | np.ndarray, name: str) -> dict[str, float | str]:
    """Resumen de cola al 95% y al 99%, histórico y t-Student."""
    values = as_float_array(returns)
    fit = fit_student_t(values)
    report: dict[str, float | str] = {
        "series": name,
        "observations": int(values.size),
        "student_t_df": fit.df,
        "student_t_df_mle": fit.df_mle,
        "student_t_loc": fit.loc,
        "student_t_scale": fit.scale,
        "excess_kurtosis": excess_kurtosis(values),
        "tail_ratio_95": tail_ratio(values, tail=0.05),
    }
    for level, label in ((0.95, "95"), (0.99, "99")):
        hist_var = historical_var(values, level)
        hist_cvar = historical_cvar(values, level)
        par_var = student_t_var_from_params(fit, level)
        par_cvar = student_t_cvar_from_params(fit, level)
        report[f"var_{label}_hist"] = hist_var
        report[f"cvar_{label}_hist"] = hist_cvar
        report[f"var_{label}_t"] = par_var
        report[f"cvar_{label}_t"] = par_cvar
        report[f"var_{label}_hist_loss"] = -hist_var
        report[f"cvar_{label}_hist_loss"] = -hist_cvar
        report[f"var_{label}_t_loss"] = -par_var
        report[f"cvar_{label}_t_loss"] = -par_cvar
    return report
