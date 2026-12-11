import numpy as np
import pandas as pd
import pytest

from energy.backtest import run_backtest, summarise
from energy.data import AFRICA, TARGETS, build_panel
from energy.models import GlobalGBM, clip, drift, ensemble, ets, naive


def test_africa_has_54_countries():
    assert len(AFRICA) == 54 == len(set(AFRICA))


def test_simple_models():
    y = np.arange(1.0, 13.0)
    assert naive(y, 3).tolist() == [12, 12, 12]
    assert drift(y, 2).tolist() == pytest.approx([13, 14])
    assert ets(y, 3, "level") == pytest.approx([13, 14, 15], rel=0.05)
    assert ensemble(np.array([1, 5]), np.array([2, 6]), np.array([9, 9])).tolist() == [2, 6]
    assert clip("renewables_share_elec", np.array([-3, 120])).tolist() == [0, 100]


def test_global_gbm_learns_shared_growth():
    rng = np.random.default_rng(0)
    series = {f"C{i}": 10 * rng.uniform(1, 5) * 1.05 ** np.arange(20) for i in range(30)}
    gbm = GlobalGBM("log", max_h=5).fit(series)
    f = gbm.predict(series["C0"], 5)
    assert f.shape == (5,)
    assert np.all(np.diff(f) > 0)          # keeps growing
    assert f[-1] / series["C0"][-1] == pytest.approx(1.05 ** 5, rel=0.1)


def _fake_owid(years=range(2000, 2021)):
    rows = []
    for iso in ["KEN", "UGA", "TZA", "RWA", "ETH", "GHA", "NGA", "ZAF", "EGY", "SEN"]:
        base = np.random.default_rng(hash(iso) % 2**32).uniform(5, 50)
        for i, yr in enumerate(years):
            rows.append({"country": iso, "iso_code": iso, "year": yr,
                         "electricity_generation": base * 1.04 ** i,
                         "renewables_share_elec": min(100, 20 + i),
                         "co2": base * 2 * 1.02 ** i})
    rows.append({"country": "France", "iso_code": "FRA", "year": 2010,
                 "electricity_generation": 500, "renewables_share_elec": 10, "co2": 300})
    df = pd.DataFrame(rows)
    return {"energy": df, "co2": df}


def test_build_panel_filters_africa_and_keeps_contiguous_tail():
    tables = _fake_owid()
    tables["energy"] = tables["energy"][~((tables["energy"].iso_code == "KEN") &
                                          (tables["energy"].year == 2005))]
    panel = build_panel(tables)
    assert "FRA" not in set(panel.iso_code)
    ken = panel[(panel.iso_code == "KEN") & (panel.target == "electricity_generation")]
    assert ken.year.min() == 2006            # the gap at 2005 starts a new run
    assert set(panel.target) == set(TARGETS)


def test_backtest_runs_and_beats_naive_on_trending_data():
    panel = build_panel(_fake_owid())
    bt = run_backtest(panel, origins=[2012, 2014])
    table = summarise(bt)
    assert {"naive", "drift", "ets", "global_gbm", "ensemble"} <= set(table.columns)
    # Smooth exponential growth: trend-aware models must beat carrying the last value.
    assert table.loc["electricity_generation", "drift"] < table.loc["electricity_generation",
                                                                    "naive"]
