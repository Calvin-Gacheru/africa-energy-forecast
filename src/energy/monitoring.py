"""Data monitoring for the weekly refresh: freshness, coverage and historical revisions.

OWID revises past values when its sources update. Each run compares the new panel with the
snapshot from the previous run and reports how much history changed, so a forecast that moves
can be traced back to a data revision rather than a model change.

    make monitor     # → reports/data_monitor.json; saves reports/panel_snapshot.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .data import TARGETS, load_panel

REPORT_DIR = Path("reports")
SNAPSHOT = REPORT_DIR / "panel_snapshot.csv"
KEY = ["target", "iso_code", "year"]


def revisions(old: pd.DataFrame, new: pd.DataFrame, tol: float = 0.02) -> dict:
    m = old.merge(new, on=KEY, suffixes=("_old", "_new"))
    rel = (m.value_new - m.value_old).abs() / m.value_old.abs().clip(lower=1e-6)
    changed = m[rel > tol]
    return {"overlapping_points": int(len(m)), "revised_points_over_2pct": int(len(changed)),
            "new_points": int(len(new.merge(old[KEY], on=KEY, how="left", indicator=True)
                                  .query("_merge == 'left_only'"))),
            "largest_revisions": changed.assign(rel_change=rel[rel > tol].round(3))
            .nlargest(5, "rel_change")[KEY + ["value_old", "value_new", "rel_change"]]
            .to_dict(orient="records")}


def main() -> None:
    panel = load_panel()
    latest = panel.groupby(["target", "iso_code"]).year.max()
    report = {
        "coverage": {t: int(panel[panel.target == t].iso_code.nunique()) for t in TARGETS},
        "latest_year": int(panel.year.max()),
        "stale_series_over_2y": {t: int((latest[t] < panel.year.max() - 2).sum())
                                 for t in TARGETS},
    }
    if SNAPSHOT.exists():
        report["revisions_since_last_run"] = revisions(pd.read_csv(SNAPSHOT), panel)
    else:
        report["revisions_since_last_run"] = "first run: snapshot created"
    REPORT_DIR.mkdir(exist_ok=True)
    panel.to_csv(SNAPSHOT, index=False)
    (REPORT_DIR / "data_monitor.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
