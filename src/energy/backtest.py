"""Rolling-origin backtest: at each origin year, fit on history up to that year only,
forecast 1–5 years ahead, and score against what actually happened.

Metric: MASE (mean absolute scaled error). Errors are divided by each series' in-sample
one-step naive error (floored for near-constant series), so countries of very different
sizes can be compared. Multi-step errors are naturally above 1, so compare models
against the `naive` column, not against 1.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import TARGETS, load_panel
from .models import GlobalGBM, clip, drift, ensemble, ets, naive, series_dict
from .tracking import log_run

REPORT_DIR = Path("reports")
H = 5
MIN_HISTORY = 8
LABELS = {"electricity_generation": "Electricity generation (TWh)", "co2": "CO₂ emissions (Mt)",
          "renewables_share_elec": "Renewables share of electricity (%)"}
MODELS = ["naive", "drift", "ets", "global_gbm", "ensemble"]


def run_backtest(panel: pd.DataFrame, origins: list[int] | None = None) -> pd.DataFrame:
    rows = []
    last_year = int(panel.year.max())
    origins = origins or list(range(2012, last_year - 1))
    for target, (_, _, _, transform) in TARGETS.items():
        full = panel[panel.target == target]
        for origin in origins:
            hist = series_dict(panel, target, until=origin)
            hist = {k: v for k, v in hist.items() if len(v) >= MIN_HISTORY}
            gbm = GlobalGBM(transform, max_h=H).fit(hist)
            for iso, y in hist.items():
                actual = (full[(full.iso_code == iso) & (full.year > origin)]
                          .sort_values("year").set_index("year").value)
                # Floor the scale so near-constant series (e.g. 0.03% renewables) don't
                # turn a 0.1-point miss into an error of 300×.
                scale = max(np.mean(np.abs(np.diff(y))), 0.01 * np.mean(np.abs(y)), 0.1)
                fc = {"naive": naive(y, H), "drift": drift(y, H), "ets": ets(y, H, transform),
                      "global_gbm": gbm.predict(y, H)}
                fc["ensemble"] = ensemble(fc["drift"], fc["ets"], fc["global_gbm"])
                for model, f in fc.items():
                    f = clip(target, f)
                    for h in range(1, H + 1):
                        if origin + h in actual.index:
                            a = actual[origin + h]
                            rows.append({"target": target, "iso_code": iso, "origin": origin,
                                         "h": h, "model": model, "actual": a, "forecast": f[h - 1],
                                         "scaled_error": abs(a - f[h - 1]) / scale})
        print(f"backtested {target}")
    return pd.DataFrame(rows)


def summarise(bt: pd.DataFrame) -> pd.DataFrame:
    return (bt.groupby(["target", "model"]).scaled_error.mean().unstack("model")[MODELS]
            .round(3))


def main() -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    panel = load_panel()
    bt = run_backtest(panel)
    Path("data").mkdir(exist_ok=True)
    bt.to_csv("data/backtest.csv", index=False)
    table = summarise(bt)
    best = table.idxmin(axis=1).to_dict()
    by_h = bt.groupby(["target", "model", "h"]).scaled_error.mean().round(3)
    # Empirical forecast-error quantiles of the best model, used for prediction intervals.
    intervals = {}
    for target, model in best.items():
        b = bt[(bt.target == target) & (bt.model == model)]
        rel = (b.actual - b.forecast) / b.forecast.abs().clip(lower=1e-6)
        intervals[target] = {int(h): [float(rel[b.h == h].quantile(q)) for q in (0.1, 0.9)]
                             for h in range(1, H + 1)}
    out = {"mase": table.to_dict(), "best_model": best, "n_forecasts": len(bt),
           "relative_error_quantiles_p10_p90": intervals}
    (REPORT_DIR / "backtest.json").write_text(json.dumps(out, indent=2))

    fig, axes = plt.subplots(1, len(TARGETS), figsize=(15, 4), sharey=False)
    for ax, target in zip(axes, TARGETS):
        for model in MODELS:
            s = by_h.loc[target, model]
            ax.plot(s.index, s.values, marker="o", label=model,
                    lw=2.4 if model == best[target] else 1.2)
        ax.axhline(1, color="grey", lw=0.6, ls="--")
        ax.set_xticks(range(1, H + 1))
        ax.set(title=LABELS[target], xlabel="Horizon (years)", ylabel="MASE")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("Rolling-origin backtest across African countries (lower is better)")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "backtest_mase.png", dpi=150)
    log_run(experiment="africa-energy-backtest", run_name="rolling-origin",
            params={"horizon": H, "min_history": MIN_HISTORY, "models": MODELS,
                    "origins": sorted(int(o) for o in bt.origin.unique())},
            metrics={"mase": table.to_dict(), "n_forecasts": len(bt)},
            artifacts=[REPORT_DIR / "backtest.json", REPORT_DIR / "backtest_mase.png"],
            tags={"best_" + t: m for t, m in best.items()})
    print(table)
    print("best:", best)


if __name__ == "__main__":
    main()
