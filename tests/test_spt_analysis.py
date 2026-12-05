import numpy as np
import pandas as pd
import pytest

from openbore import spt
from openbore.models import GroundModel
from openbore.spt import Footing
from openbore.spt_analysis import SPTOptions, analyse_spt, estimate_unit_weight, total_stress
from openbore.synthetic import generate

NAN = np.nan


def make_model(wt=2.0, er=60.0, refusal_row=False):
    boreholes = pd.DataFrame([{
        "borehole_id": "BH1", "x": 0, "y": 0, "ground_rl": 100.0,
        "water_table_depth": wt, "water_strike_depth": NAN, "hammer_energy_ratio": er}])
    layers = pd.DataFrame([
        {"borehole_id": "BH1", "from_depth": 0.0, "to_depth": 6.0,
         "description": "Silty SAND", "ll": 24, "pl": 21, "gravel_pct": 5,
         "sand_pct": 70, "fines_pct": 25, "d10": 0.01, "d30": 0.08, "d60": 0.3,
         "unit_weight": 18.0},
        {"borehole_id": "BH1", "from_depth": 6.0, "to_depth": 12.0,
         "description": "Lean CLAY", "ll": 40, "pl": 20, "gravel_pct": 0,
         "sand_pct": 20, "fines_pct": 80, "d10": NAN, "d30": NAN, "d60": NAN,
         "unit_weight": NAN},
    ])
    tests = [
        {"borehole_id": "BH1", "depth": 3.0, "n_value": 30, "penetration_mm": 450,
         "refusal": 0, "borehole_dia_mm": 100, "sampler": "standard", "rod_length_m": NAN},
        {"borehole_id": "BH1", "depth": 9.0, "n_value": 12, "penetration_mm": 450,
         "refusal": 0, "borehole_dia_mm": 100, "sampler": "standard", "rod_length_m": 10.0},
    ]
    if refusal_row:
        tests.append({"borehole_id": "BH1", "depth": 11.0, "n_value": 50,
                      "penetration_mm": 80, "refusal": 1, "borehole_dia_mm": 100,
                      "sampler": "standard", "rod_length_m": 12.0})
    return GroundModel(boreholes, layers, pd.DataFrame(tests))


def test_total_stress_with_gap_and_default():
    total, used = total_stress(5.0, [(0.0, 2.0, 20.0), (3.0, 6.0, 18.0)], 17.0)
    assert total == pytest.approx(2 * 20 + 1 * 17 + 2 * 18)
    assert used
    total, used = total_stress(2.0, [(0.0, 2.0, 20.0)], 17.0)
    assert total == pytest.approx(40.0) and not used


def test_unit_weight_estimates():
    assert estimate_unit_weight(2, "granular") == 16.0
    assert estimate_unit_weight(15, "granular") == 18.0
    assert estimate_unit_weight(60, "granular") == 20.0
    assert estimate_unit_weight(12, "clay") == 17.5
    assert estimate_unit_weight(40, "clay") == 19.5


def test_sand_row_full_chain():
    out = analyse_spt(make_model())
    r = out[out.depth == 3.0].iloc[0]
    assert r.group == "granular" and r.layer_symbol == "SM"
    assert r.cr == 0.85
    assert r.n60 == pytest.approx(30 * 0.85)
    sigma = 3 * 18.0 - 9.81 * 1.0
    assert r.sigma_v_eff == pytest.approx(sigma)
    assert r.below_wt
    n1, cn = spt.n1_60(r.n60, sigma, "liao_whitman")
    assert r.n1_60 == pytest.approx(n1)
    assert bool(r.dilatancy)
    n1_d = spt.dilatancy_correction(n1, True)
    assert r.n_design == pytest.approx(n1_d)
    assert r.phi == pytest.approx(spt.phi_from_n1_60(n1_d))
    assert r.dr == pytest.approx(spt.dr_from_n1_60(n1_d))
    assert r.vs == pytest.approx(spt.vs_imai_tonouchi(30))
    assert not np.isnan(r.qa_allowable)
    assert r.gamma_source == "uploaded"
    assert "Rod length assumed" in r.notes


def test_no_dilatancy_above_water_table():
    out = analyse_spt(make_model(wt=20.0))
    r = out[out.depth == 3.0].iloc[0]
    assert not r.below_wt and not bool(r.dilatancy)
    assert r.n_design == pytest.approx(r.n1_60)


def test_clay_row():
    out = analyse_spt(make_model())
    r = out[out.depth == 9.0].iloc[0]
    assert r.group == "clay" and r.layer_symbol == "CL"
    assert r.n60 == pytest.approx(12.0)
    assert r.gamma == 17.5 and r.gamma_source == "estimated"
    assert not bool(r.dilatancy)
    assert r.cu == pytest.approx(min(spt.cu_hara(12.0), spt.cu_terzaghi_peck(12.0),
                                     spt.cu_stroud(12.0, 20.0)))
    assert r.cu_basis == "stroud"
    assert r.ucs == pytest.approx(2 * r.cu)
    assert spt.CLAY_NOTE in r.notes
    assert np.isnan(r.phi)
    assert np.isnan(r.qa_allowable)


def test_bearing_zone_limits():
    out = analyse_spt(make_model(), SPTOptions(footing=Footing(width=2.0, depth=1.5)))
    assert not np.isnan(out[out.depth == 3.0].iloc[0].qa_allowable)
    assert np.isnan(out[out.depth == 9.0].iloc[0].qa_allowable)
    wide = analyse_spt(make_model(), SPTOptions(footing=Footing(width=5.0, depth=6.0)))
    assert not np.isnan(wide[wide.depth == 9.0].iloc[0].qa_allowable)


def test_refusal_policies():
    out = analyse_spt(make_model(refusal_row=True))
    r = out[out.depth == 11.0].iloc[0]
    assert r.refusal == 1 and np.isnan(r.cu)
    assert "Refusal" in r.notes
    bound = analyse_spt(make_model(refusal_row=True), SPTOptions(refusal="lower_bound"))
    assert not np.isnan(bound[bound.depth == 11.0].iloc[0].cu)


def test_missing_hammer_energy_note():
    out = analyse_spt(make_model(er=NAN))
    assert spt.MISSING_ER_NOTE in out.iloc[0].notes
    assert out.iloc[0].ce == 1.0


def test_options_validation_and_methods():
    with pytest.raises(ValueError):
        analyse_spt(make_model(), SPTOptions(cn_method="nope"))
    with pytest.raises(ValueError):
        analyse_spt(make_model(), SPTOptions(refusal="x"))
    for method in spt.CN_INFO:
        out = analyse_spt(make_model(), SPTOptions(cn_method=method))
        assert out[out.depth == 3.0].iloc[0].n1_60 > 0


def test_synthetic_model_runs():
    m = generate()
    out = analyse_spt(m)
    assert len(out) == len(m.spt)
    assert set(out.group) <= {"granular", "silt", "clay", "unclassified"}
    assert out.n60.notna().all()
