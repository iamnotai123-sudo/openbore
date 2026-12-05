import numpy as np
import pandas as pd
import pytest

from openbore.ingest import _d_at, load_ags4, load_csv
from openbore.spt_analysis import analyse_spt
from openbore.synthetic import generate


def _tests(m, bid):
    return m.spt[m.spt.borehole_id == bid]


def test_synthetic_equipment_and_unit_weight():
    m = generate()
    assert _tests(m, "BH01").rod_length_m.notna().all()
    assert _tests(m, "BH03").rod_length_m.isna().all()
    assert (_tests(m, "BH05").sampler == "").all()
    assert _tests(m, "BH05").borehole_dia_mm.isna().all()
    assert (_tests(m, "BH03").sampler == "no_liner").all()
    lay = m.layers
    assert lay[lay.borehole_id == "BH01"].unit_weight.notna().all()
    assert lay[lay.borehole_id == "BH04"].unit_weight.isna().all()
    assert len(lay[lay.borehole_id == "BH01"]) == 4
    assert len(lay[lay.borehole_id == "BH03"]) == 3


def test_synthetic_exercises_all_branches():
    out = analyse_spt(generate())
    clay = out[out.group == "clay"]
    assert len(clay) and clay.cu.notna().all()
    assert out.dilatancy.astype(bool).any()
    assert {"uploaded", "estimated"} <= set(out.gamma_source)
    refusal = out[out.refusal == 1]
    assert len(refusal) and refusal.layer_symbol.isna().all()


def test_synthetic_errors_still_injected():
    m = generate(inject_errors=True)
    assert m.layers.loc[m.layers.borehole_id == "BH02"].iloc[0].ll == 18.0
    assert m.boreholes.loc[m.boreholes.borehole_id == "BH06", "water_table_depth"].isna().all()


def test_csv_roundtrip_keeps_new_columns(tmp_path):
    m = generate()
    m.to_csv_folder(tmp_path)
    m2 = load_csv(tmp_path / "boreholes.csv", tmp_path / "layers.csv",
                  tmp_path / "spt.csv")
    pd.testing.assert_frame_equal(m.spt, m2.spt, check_exact=False)
    pd.testing.assert_frame_equal(m.layers, m2.layers, check_exact=False)


def test_d_at_interpolation():
    sizes, perp = [0.01, 0.1, 1.0], [10, 50, 90]
    assert _d_at(sizes, perp, 10) == pytest.approx(0.01)
    assert _d_at(sizes, perp, 30) == pytest.approx(10 ** -1.5)
    assert _d_at(sizes, perp, 60) == pytest.approx(10 ** -0.75)
    assert np.isnan(_d_at(sizes, perp, 95))
    assert np.isnan(_d_at([0.5], [50], 30))


AGS = '''"GROUP","PROJ"
"HEADING","PROJ_ID","PROJ_NAME"
"UNIT","",""
"TYPE","ID","X"
"DATA","P1","Test"

"GROUP","LOCA"
"HEADING","LOCA_ID","LOCA_NATE","LOCA_NATN","LOCA_GL"
"UNIT","","m","m","m"
"TYPE","ID","2DP","2DP","2DP"
"DATA","BH1","578000.00","2976000.00","430.00"

"GROUP","GEOL"
"HEADING","LOCA_ID","GEOL_TOP","GEOL_BASE","GEOL_DESC"
"UNIT","","m","m",""
"TYPE","ID","2DP","2DP","X"
"DATA","BH1","0.00","4.00","Silty SAND"
"DATA","BH1","4.00","10.00","Lean CLAY"

"GROUP","ISPT"
"HEADING","LOCA_ID","ISPT_TOP","ISPT_NPEN","ISPT_NVAL","ISPT_ERAT"
"UNIT","","m","mm","","%"
"TYPE","ID","2DP","0DP","0DP","0DP"
"DATA","BH1","1.50","450","10","55"
"DATA","BH1","6.00","450","14","55"
"DATA","BH1","9.00","80","50","55"

"GROUP","HDIA"
"HEADING","LOCA_ID","HDIA_DPTH","HDIA_DIAM"
"UNIT","","m","mm"
"TYPE","ID","2DP","0DP"
"DATA","BH1","5.00","150"
"DATA","BH1","10.00","100"

"GROUP","GRAG"
"HEADING","LOCA_ID","SAMP_TOP","SAMP_REF","SAMP_TYPE","SPEC_REF","SPEC_DPTH","GRAG_GRAV","GRAG_SAND","GRAG_FINE"
"UNIT","","m","","","","m","%","%","%"
"TYPE","ID","2DP","X","PA","X","2DP","1DP","1DP","1DP"
"DATA","BH1","1.50","1","U","1","1.50","5.0","70.0","25.0"

"GROUP","GRAT"
"HEADING","LOCA_ID","SAMP_TOP","SAMP_REF","SAMP_TYPE","SPEC_REF","SPEC_DPTH","GRAT_SIZE","GRAT_PERP"
"UNIT","","m","","","","m","mm","%"
"TYPE","ID","2DP","X","PA","X","2DP","3SF","0DP"
"DATA","BH1","1.50","1","U","1","1.50","0.01","10"
"DATA","BH1","1.50","1","U","1","1.50","0.1","50"
"DATA","BH1","1.50","1","U","1","1.50","1.0","90"

"GROUP","LDEN"
"HEADING","LOCA_ID","SAMP_TOP","SAMP_REF","SAMP_TYPE","SPEC_REF","SPEC_DPTH","LDEN_BDEN"
"UNIT","","m","","","","m","Mg/m3"
"TYPE","ID","2DP","X","PA","X","2DP","2DP"
"DATA","BH1","6.00","2","U","1","6.00","1.90"
'''


def test_ags4_extra_fields(tmp_path):
    path = tmp_path / "t.ags"
    path.write_text(AGS)
    model, _errors = load_ags4(path)
    assert model.boreholes.hammer_energy_ratio.iloc[0] == pytest.approx(55.0)
    spt = model.spt.sort_values("depth").reset_index(drop=True)
    assert spt.borehole_dia_mm.tolist() == [150.0, 100.0, 100.0]
    assert spt.refusal.tolist() == [0, 0, 1]
    assert spt.penetration_mm.tolist() == [450, 450, 80]
    lay = model.layers.sort_values("from_depth").reset_index(drop=True)
    assert lay.sand_pct.iloc[0] == 70.0 and lay.fines_pct.iloc[0] == 25.0
    assert lay.d10.iloc[0] == pytest.approx(0.01)
    assert lay.d30.iloc[0] == pytest.approx(10 ** -1.5)
    assert lay.d60.iloc[0] == pytest.approx(10 ** -0.75)
    assert lay.unit_weight.iloc[1] == pytest.approx(1.90 * 9.81)
    assert np.isnan(lay.unit_weight.iloc[0])
