"""Data validation for the Our World in Data inputs and the derived country panel.

Upstream OWID files change regularly (new years, revised history, renamed columns). These
checks stop the weekly pipeline if the data no longer looks right, instead of publishing a
broken dashboard.
"""
from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column

from .data import AFRICA, TARGETS

REQUIRED_RAW = {"energy": ["country", "iso_code", "year", "electricity_generation",
                           "renewables_share_elec"],
                "co2": ["country", "iso_code", "year", "co2"]}

PANEL_SCHEMA = pa.DataFrameSchema(
    {
        "country": Column(str),
        "iso_code": Column(str, Check.isin(AFRICA)),
        "year": Column(int, Check.in_range(2000, 2100)),
        "value": Column(float, Check.ge(0)),
        "target": Column(str, Check.isin(list(TARGETS))),
    },
    checks=[
        Check(lambda df: ~df.duplicated(["iso_code", "target", "year"]),
              error="duplicate country-target-year rows"),
        Check(lambda df: df.loc[df.target == "renewables_share_elec", "value"].le(100).all(),
              error="renewables share above 100%"),
        Check(lambda df: df.groupby("target").iso_code.nunique().ge(50).all(),
              error="fewer than 50 African countries for some target"),
        Check(lambda df: df.groupby(["target", "iso_code"]).year.max().ge(
            df.year.max() - 3).mean() > 0.9, error="most series are stale (>3 years old)"),
    ],
    strict=True,
)


def validate_raw(tables: dict[str, pd.DataFrame]) -> None:
    for name, cols in REQUIRED_RAW.items():
        missing = set(cols) - set(tables[name].columns)
        if missing:
            raise ValueError(f"OWID {name} table is missing columns: {sorted(missing)}")


def validate_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Raises `pandera.errors.SchemaErrors` listing every problem found."""
    return PANEL_SCHEMA.validate(panel, lazy=True)
