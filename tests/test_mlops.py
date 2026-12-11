import numpy as np
import pandas as pd
import pandera.errors
import pytest

from energy.data import build_panel
from energy.monitoring import revisions
from energy.validate import validate_panel, validate_raw
from tests.test_energy import _fake_owid


def _full_fake():
    """Fake OWID-shaped tables covering all 54 countries (exercises schema checks only)."""
    from energy.data import AFRICA
    rows = [{"country": iso, "iso_code": iso, "year": y, "electricity_generation": 10.0 + i,
             "renewables_share_elec": 30.0, "co2": 5.0 + i}
            for iso in AFRICA for i, y in enumerate(range(2000, 2021))]
    df = pd.DataFrame(rows)
    return {"energy": df, "co2": df}


def test_valid_panel_passes():
    validate_panel(build_panel(_full_fake()))


def test_panel_rejects_bad_values():
    panel = build_panel(_full_fake())
    panel.loc[0, "value"] = -5.0
    i = panel.index[panel.target == "renewables_share_elec"][0]
    panel.loc[i, "value"] = 140.0
    with pytest.raises(pandera.errors.SchemaErrors) as e:
        validate_panel(panel)
    assert "greater_than_or_equal_to" in str(e.value) and "100%" in str(e.value)


def test_panel_requires_coverage():
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_panel(build_panel(_fake_owid()))         # only 10 countries


def test_raw_column_check():
    t = _full_fake()
    t["co2"] = t["co2"].drop(columns="co2")
    with pytest.raises(ValueError, match="missing columns"):
        validate_raw(t)


def test_revisions():
    old = pd.DataFrame({"target": "co2", "iso_code": ["KEN", "KEN"], "year": [2020, 2021],
                        "value": [10.0, 11.0]})
    new = pd.DataFrame({"target": "co2", "iso_code": ["KEN", "KEN", "KEN"],
                        "year": [2020, 2021, 2022], "value": [10.0, 12.0, 12.5]})
    r = revisions(old, new)
    assert r["revised_points_over_2pct"] == 1 and r["new_points"] == 1
    assert np.isclose(r["largest_revisions"][0]["rel_change"], 0.091, atol=1e-3)
