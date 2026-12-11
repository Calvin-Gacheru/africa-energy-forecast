"""Fit the backtest-winning model per target on all history and forecast to 2030,
with 80% prediction intervals taken from the empirical backtest errors."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import TARGETS, load_panel
from .models import GlobalGBM, clip, drift, ensemble, ets, naive, series_dict
from .tracking import log_run

REPORT_DIR = Path("reports")
END_YEAR = 2030


def predict(model: str, y: np.ndarray, h: int, transform: str,
            gbm: GlobalGBM | None) -> np.ndarray:
    if model == "naive":
        return naive(y, h)
    if model == "drift":
        return drift(y, h)
    if model == "ets":
        return ets(y, h, transform)
    g = gbm.predict(y, min(h, 5))
    if h > 5:   # extend beyond the trained horizon with the model's own last slope
        g = np.concatenate([g, g[-1] + (g[-1] - g[-2]) * np.arange(1, h - 4)])
    if model == "global_gbm":
        return g
    return ensemble(drift(y, h), ets(y, h, transform), g)


def forecast_all(panel: pd.DataFrame, backtest: dict) -> pd.DataFrame:
    rows = []
    for target, (_, _, unit, transform) in TARGETS.items():
        model = backtest["best_model"][target]
        q = {int(k): v for k, v in backtest["relative_error_quantiles_p10_p90"][target].items()}
        hist = series_dict(panel, target)
        gbm = GlobalGBM(transform, max_h=5).fit(hist) if model in ("global_gbm",
                                                                     "ensemble") else None
        last_years = panel[panel.target == target].groupby("iso_code").year.max()
        for iso, y in hist.items():
            last = int(last_years[iso])
            h = END_YEAR - last
            if h < 1:
                continue
            f = clip(target, predict(model, y, h, transform, gbm))
            for k in range(1, h + 1):
                lo_q, hi_q = q[min(k, 5)]
                widen = np.sqrt(k / 5) if k > 5 else 1.0
                lo = clip(target, np.array([f[k - 1] * (1 + lo_q * widen)]))[0]
                hi = clip(target, np.array([f[k - 1] * (1 + hi_q * widen)]))[0]
                rows.append({"target": target, "iso_code": iso, "year": last + k,
                             "forecast": f[k - 1], "lower": min(lo, hi), "upper": max(lo, hi),
                             "model": model, "unit": unit})
    return pd.DataFrame(rows)


def main() -> None:
    panel = load_panel()
    backtest = json.loads((REPORT_DIR / "backtest.json").read_text())
    fc = forecast_all(panel, backtest)
    fc.to_csv(REPORT_DIR / "forecasts_2030.csv", index=False)

    names = panel.drop_duplicates("iso_code").set_index("iso_code").country
    headline = {}
    for target in ["electricity_generation", "co2"]:
        now = panel[panel.target == target]
        latest = now.loc[now.groupby("iso_code").year.idxmax()].set_index("iso_code").value
        f2030 = fc[(fc.target == target) & (fc.year == END_YEAR)].set_index("iso_code").forecast
        both = pd.concat([latest.rename("latest"), f2030.rename("y2030")], axis=1).dropna()
        growth = (both.y2030 / both.latest.clip(lower=1e-6) - 1)
        big = both[both.latest >= both.latest.quantile(0.5)]   # ignore tiny bases
        headline[target] = {
            "africa_latest": round(float(both.latest.sum()), 1),
            "africa_2030": round(float(both.y2030.sum()), 1),
            "fastest_growing_2030": {names[i]: round(float(growth[i]), 3)
                                     for i in growth[big.index].nlargest(5).index},
        }
    (REPORT_DIR / "forecast_summary.json").write_text(json.dumps(headline, indent=2,
                                                                 ensure_ascii=False))
    log_run(experiment="africa-energy-forecast", run_name=f"forecast-to-{END_YEAR}",
            params={"end_year": END_YEAR, "models": backtest["best_model"]},
            metrics={t: {"africa_latest": v["africa_latest"], "africa_2030": v["africa_2030"]}
                     for t, v in headline.items()},
            artifacts=[REPORT_DIR / "forecasts_2030.csv", REPORT_DIR / "forecast_summary.json"])
    print(json.dumps(headline, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
