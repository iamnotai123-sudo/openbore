from pathlib import Path

import pytest

pytest.importorskip("python_ags4")

from openbore.ingest import load_ags4  # noqa: E402
from openbore.validate import has_errors, validate  # noqa: E402

DATA = Path(__file__).parent / "data" / "test_synthetic.ags"


@pytest.fixture(scope="module")
def model():
    m, _ = load_ags4(str(DATA))
    return m


def test_counts(model):
    assert len(model.boreholes) == 3
    assert len(model.layers) == 12
    assert len(model.spt) == 18


def test_water_levels_and_hammer(model):
    b = model.boreholes.set_index("borehole_id")
    assert b["water_table_depth"].tolist() == pytest.approx([3.8, 3.9, 3.7])
    assert b["water_strike_depth"].tolist() == pytest.approx([4.5, 4.6, 4.4])
    assert b["hammer_energy_ratio"].tolist() == pytest.approx([60.0, 60.0, 60.0])


def test_no_validation_issues(model):
    issues = validate(model)
    assert not has_errors(issues)
    assert len(issues) == 0
