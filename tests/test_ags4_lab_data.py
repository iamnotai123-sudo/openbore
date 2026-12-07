"""AGS4 file that includes lab data groups (LLPL, GRAG, GRAT, LDEN)."""

from pathlib import Path

import pytest

from openbore.classify.api import classify_layers
from openbore.ingest import load_ags4
from openbore.spt_analysis import analyse_spt

DATA = Path(__file__).parent / "data" / "test_synthetic_lab.ags"


@pytest.fixture(scope="module")
def model():
    m, _ = load_ags4(str(DATA))
    return m


def _bh01(model):
    lay = model.layers[model.layers.borehole_id == "BH01"]
    return lay.sort_values("from_depth").reset_index(drop=True)


def test_structure(model):
    assert len(model.boreholes) == 3
    assert len(model.layers) == 12
    assert len(model.spt) == 18


def test_lab_values_loaded(model):
    lay = _bh01(model)
    assert list(lay["fines_pct"]) == pytest.approx([18, 22, 62, 8])
    assert lay.loc[2, "ll"] == pytest.approx(36)
    assert lay.loc[2, "pl"] == pytest.approx(19)
    assert lay.loc[3, "d10"] == pytest.approx(0.12)
    assert lay.loc[3, "d30"] == pytest.approx(0.25)
    assert lay.loc[3, "d60"] == pytest.approx(0.45)
    assert lay["unit_weight"].between(18.0, 19.5).all()


def test_classification(model):
    out = classify_layers(_bh01(model), "uscs")
    assert list(out["symbol"]) == ["SM", "SM", "CL", "SP-SM"]


def test_spt_groups_and_design_values(model):
    res = analyse_spt(model)
    assert (res["group"] != "unclassified").all()
    gran = res[res["group"] == "granular"]
    clay = res[res["group"] == "clay"]
    assert len(gran) and len(clay)
    assert gran["phi"].between(30.0, 45.0).all()
    assert clay["phi"].isna().all()
    assert clay["cu_hara"].notna().all()
