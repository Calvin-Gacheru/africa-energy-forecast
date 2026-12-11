"""Download Our World in Data energy + CO2 tables and build a tidy panel of African countries."""
from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

URLS = {
    "energy": "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv",
    "co2": "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv",
}
RAW = Path("data/raw")
PANEL = Path("data/panel.csv")
START_YEAR = 2000

# The 54 UN-recognised African states (ISO-3166 alpha-3).
AFRICA = [
    "DZA", "AGO", "BEN", "BWA", "BFA", "BDI", "CPV", "CMR", "CAF", "TCD", "COM", "COG", "COD",
    "CIV", "DJI", "EGY", "GNQ", "ERI", "SWZ", "ETH", "GAB", "GMB", "GHA", "GIN", "GNB", "KEN",
    "LSO", "LBR", "LBY", "MDG", "MWI", "MLI", "MRT", "MUS", "MAR", "MOZ", "NAM", "NER", "NGA",
    "RWA", "STP", "SEN", "SYC", "SLE", "SOM", "ZAF", "SSD", "SDN", "TZA", "TGO", "TUN", "UGA",
    "ZMB", "ZWE",
]
# target -> (source table, column, unit, transform used by the global model)
TARGETS = {
    "electricity_generation": ("energy", "electricity_generation", "TWh", "log"),
    "co2": ("co2", "co2", "Mt CO₂", "log"),
    "renewables_share_elec": ("energy", "renewables_share_elec", "% of electricity", "level"),
}


def download(force: bool = False) -> dict[str, Path]:
    RAW.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, url in URLS.items():
        path = RAW / f"owid_{name}.csv"
        if force or not path.exists():
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, path)
        paths[name] = path
    return paths


def build_panel(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Long format: country, iso_code, target, year, value (no gaps inside a series)."""
    frames = []
    for target, (src, col, _, _) in TARGETS.items():
        t = tables[src]
        t = t[t.iso_code.isin(AFRICA) & (t.year >= START_YEAR)][["country", "iso_code", "year",
                                                                    col]]
        t = t.dropna(subset=[col]).rename(columns={col: "value"})
        t["target"] = target
        frames.append(t)
    panel = pd.concat(frames, ignore_index=True)
    # Keep each series' run of consecutive years that ends at its last observation.
    panel = panel.sort_values(["target", "iso_code", "year"]).reset_index(drop=True)
    new_run = (panel.year.diff() != 1) | (panel.iso_code != panel.iso_code.shift()) | (
        panel.target != panel.target.shift())
    run_id = new_run.cumsum()
    last_run = run_id.groupby([panel.target, panel.iso_code]).transform("max")
    panel = panel[run_id == last_run]
    return panel.sort_values(["target", "iso_code", "year"]).reset_index(drop=True)


def load_panel(force: bool = False) -> pd.DataFrame:
    if PANEL.exists() and not force:
        return pd.read_csv(PANEL)
    from .validate import validate_panel, validate_raw
    paths = download()
    tables = {k: pd.read_csv(v) for k, v in paths.items()}
    validate_raw(tables)
    panel = validate_panel(build_panel(tables))
    PANEL.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PANEL, index=False)
    return panel


def main() -> None:
    panel = load_panel(force=True)
    summary = panel.groupby("target").agg(countries=("iso_code", "nunique"),
                                          first=("year", "min"), last=("year", "max"),
                                          rows=("value", "size"))
    print(summary)


if __name__ == "__main__":
    main()
