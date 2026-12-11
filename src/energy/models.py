"""Forecasting models. Each one maps history -> forecasts for horizons 1..H.

* `naive`: last value carried forward
* `drift`: random walk with the average change of the last 10 years
* `ets`: damped-trend exponential smoothing, one model per series (statsmodels)
* `ensemble`: median of drift, ETS and the global model
* `global_gbm`: one LightGBM model trained across *all* countries on scale-free lag
  features, predicting the change at each horizon directly. It learns shared dynamics
  (e.g. how fast electrification grows from a low base) that one short series can't show.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

LAGS = 6
EPS = 1e-3


def naive(y: np.ndarray, h: int) -> np.ndarray:
    return np.repeat(y[-1], h)


def drift(y: np.ndarray, h: int, window: int = 10) -> np.ndarray:
    w = y[-min(window + 1, len(y)):]
    slope = (w[-1] - w[0]) / max(len(w) - 1, 1)
    return y[-1] + slope * np.arange(1, h + 1)


def ets(y: np.ndarray, h: int, transform: str = "log") -> np.ndarray:
    z = np.log(y + EPS) if transform == "log" else y.astype(float)
    if len(z) < 8:
        return drift(y, h)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(z, trend="add", damped_trend=True,
                                   initialization_method="estimated").fit()
    f = fit.forecast(h)
    return np.exp(f) - EPS if transform == "log" else f


def _to_z(y, transform):
    return np.log(np.asarray(y, float) + EPS) if transform == "log" else np.asarray(y, float)


def _from_z(z, transform):
    return np.exp(z) - EPS if transform == "log" else z


def _row_features(z: np.ndarray, h: int) -> list[float]:
    last = z[-1]
    lags = z[-LAGS:] - last                       # scale-free shape of recent history
    diffs = np.diff(z[-LAGS:])
    return [*lags, diffs.mean(), diffs[-3:].mean(), diffs.std(), last, h]


class GlobalGBM:
    """Direct multi-horizon LightGBM shared across countries."""

    def __init__(self, transform: str, max_h: int = 5, seed: int = 0):
        self.transform, self.max_h = transform, max_h
        self.model = LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15,
                                   min_child_samples=20, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.8, verbose=-1, random_state=seed)

    def fit(self, series: dict[str, np.ndarray]) -> GlobalGBM:
        X, y = [], []
        for s in series.values():
            z = _to_z(s, self.transform)
            for t in range(LAGS, len(z)):
                for h in range(1, self.max_h + 1):
                    if t + h - 1 < len(z):
                        X.append(_row_features(z[:t], h))
                        y.append(z[t + h - 1] - z[t - 1])
        self.model.fit(np.array(X), np.array(y))
        return self

    def predict(self, history: np.ndarray, h: int) -> np.ndarray:
        z = _to_z(history, self.transform)
        if len(z) < LAGS:
            return drift(history, h)
        X = np.array([_row_features(z, k) for k in range(1, h + 1)])
        return _from_z(z[-1] + self.model.predict(X), self.transform)


def ensemble(*forecasts: np.ndarray) -> np.ndarray:
    """Median of several forecasts: a robust combination that rarely loses badly."""
    return np.median(np.vstack(forecasts), axis=0)


def clip(target: str, f: np.ndarray) -> np.ndarray:
    return np.clip(f, 0, 100) if target == "renewables_share_elec" else np.clip(f, 0, None)


def series_dict(panel: pd.DataFrame, target: str, until: int | None = None) -> dict:
    p = panel[panel.target == target]
    if until is not None:
        p = p[p.year <= until]
    return {iso: g.sort_values("year").value.to_numpy() for iso, g in p.groupby("iso_code")}
