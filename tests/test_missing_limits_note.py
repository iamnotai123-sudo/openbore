"""Unclassified layers with missing LL/PL should tell the engineer what to add."""
from pathlib import Path

import pandas as pd

from openbore.ingest import load_ags4
from openbore.spt_analysis import (
    MISSING_LIMITS_NOTE,
    UNCLASSIFIED_NOTE,
    _unclassified_note,
    analyse_spt,
)

DATA = Path(__file__).parent / "data" / "test_synthetic_lab.ags"


def _model():
    m, _ = load_ags4(str(DATA))
    return m


def test_missing_limits_gives_actionable_note():
    m = _model()
    m.layers["ll"] = float("nan")
    m.layers["pl"] = float("nan")
    res = analyse_spt(m)
    assert (res["group"] == "unclassified").all()
    assert res["phi"].isna().all()
    notes = res["notes"].astype(str)
    assert notes.str.contains("LL and PL").all()
    assert notes.str.contains("re-run").all()


def test_no_prompt_when_limits_present():
    res = analyse_spt(_model())
    assert not res["notes"].astype(str).str.contains("Atterberg").any()


def test_helper_wording_and_fallback():
    with_limits_needed = pd.Series(
        {"class_note": "LL and PL of the fines needed", "fines_pct": 18.0}
    )
    note = _unclassified_note(with_limits_needed)
    assert note == MISSING_LIMITS_NOTE.format(fines=" (fines 18%)")
    assert _unclassified_note(pd.Series({"class_note": "rock", "fines_pct": float("nan")})) \
        == UNCLASSIFIED_NOTE
    assert _unclassified_note(None) == UNCLASSIFIED_NOTE
