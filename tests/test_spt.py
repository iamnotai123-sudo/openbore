import math

import pytest

from openbore import spt
from openbore.spt import Footing


def test_n60_all_factors():
    res = spt.n60_detailed(18, 55, 150, 4.5, "no_liner")
    assert res.ce == pytest.approx(55 / 60)
    assert res.cb == 1.05
    assert res.cr == 0.85
    assert res.cs == 1.2
    assert res.value == pytest.approx(18 * (55 / 60) * 1.05 * 0.85 * 1.2)
    assert res.notes == ()


def test_n60_no_assumptions_when_standard():
    res = spt.n60_detailed(20, 60, 100, 12.0, "standard")
    assert res.value == pytest.approx(20.0)
    assert res.notes == ()


def test_n60_missing_inputs_default_to_one_with_notes():
    res = spt.n60_detailed(20)
    assert res.value == 20.0
    assert (res.ce, res.cb, res.cr, res.cs) == (1.0, 1.0, 1.0, 1.0)
    assert spt.MISSING_ER_NOTE in res.notes
    assert len(res.notes) == 4
    res = spt.n60_detailed(20, float("nan"), float("nan"), float("nan"), float("nan"))
    assert len(res.notes) == 4


def test_n60_wrapper_and_errors():
    value, note = spt.n60(20, 45, 100, 12.0, "standard")
    assert value == pytest.approx(15.0) and note == ""
    assert spt.n60(20, None)[1].startswith("Hammer energy missing")
    with pytest.raises(ValueError):
        spt.n60(20, 0)
    with pytest.raises(ValueError):
        spt.n60(20, 120)
    with pytest.raises(ValueError):
        spt.n60(float("nan"))


def test_cb_cr_cs_tables():
    assert spt.cb_factor(100)[0] == 1.0
    assert spt.cb_factor(150)[0] == 1.05
    assert spt.cb_factor(200)[0] == 1.15
    factor, note = spt.cb_factor(250)
    assert factor == 1.15 and note
    for length, expected in [(2.9, 0.75), (3.0, 0.80), (3.9, 0.80), (4.0, 0.85),
                             (5.9, 0.85), (6.0, 0.95), (9.9, 0.95), (10.0, 1.0),
                             (30.0, 1.0)]:
        assert spt.cr_factor(length) == (expected, "")
    factor, note = spt.cr_factor(35.0)
    assert factor == 1.0 and note
    assert spt.cs_factor("standard") == 1.0
    assert spt.cs_factor("liner") == 1.0
    assert spt.cs_factor("no_liner") == 1.2
    assert spt.cs_factor("no_liner", 1.1) == 1.1
    with pytest.raises(ValueError):
        spt.cs_factor("no_liner", 1.5)
    with pytest.raises(ValueError):
        spt.cs_factor("spoon")
    with pytest.raises(ValueError):
        spt.cb_factor(0)
    with pytest.raises(ValueError):
        spt.cr_factor(0)


def test_rod_length_from_depth():
    assert spt.rod_length_from_depth(5.0) == 6.0
    assert spt.rod_length_from_depth(5.0, 0.5) == 5.5


def test_cn_reference_points():
    assert spt.cn_liao_whitman(100) == pytest.approx(1.0)
    assert spt.cn_liao_whitman(25) == pytest.approx(2.0)
    assert spt.cn_liao_whitman(5) == 2.0
    assert spt.cn_liao_whitman(400) == pytest.approx(0.5)
    for state in ("nc_medium", "nc_dense", "oc"):
        assert spt.cn_skempton(100, state) == pytest.approx(1.0)
    assert spt.cn_skempton(0, "nc_medium") == pytest.approx(2.0)
    assert spt.cn_peck(spt.TSF) == pytest.approx(1.0018, abs=1e-3)
    assert spt.cn_is2131(50) == pytest.approx(1.234, abs=1e-3)
    assert spt.cn_is2131(200) == pytest.approx(0.77, abs=1e-3)
    assert spt.cn_is2131(0.5) == 2.0


def test_boulanger_idriss_is_self_consistent():
    n1, cn = spt.n1_60_boulanger_idriss(10.0, 25.0)
    m = 0.784 - 0.0768 * math.sqrt(n1)
    assert cn == pytest.approx(min(1.7, (100.0 / 25.0) ** m), rel=1e-6)
    assert n1 == pytest.approx(10.0 * cn, rel=1e-6)
    n1_low, cn_low = spt.n1_60_boulanger_idriss(10.0, 5.0)
    assert cn_low <= 1.7 + 1e-9
    n1_ref, cn_ref = spt.n1_60_boulanger_idriss(10.0, 100.0)
    assert n1_ref == pytest.approx(10.0, rel=1e-6)


def test_n1_60_dispatch_and_errors():
    n1, cn = spt.n1_60(20.0, 100.0, "liao_whitman")
    assert n1 == pytest.approx(20.0) and cn == pytest.approx(1.0)
    assert spt.n1_60(20.0, 50.0, "skempton", state="nc_dense")[1] == pytest.approx(1.2)
    with pytest.raises(ValueError):
        spt.n1_60(20.0, 50.0, "unknown")
    with pytest.raises(ValueError):
        spt.cn_skempton(50.0, "bad")


def test_dilatancy():
    assert spt.dilatancy_correction(20, True) == pytest.approx(17.5)
    assert spt.dilatancy_correction(15, True) == 15
    assert spt.dilatancy_correction(10, True) == 10
    assert spt.dilatancy_correction(20, False) == 20


def test_sand_correlations():
    assert spt.phi_from_n1_60(20) == pytest.approx(40.0)
    assert spt.phi_from_n1_60(10, "kulhawy_mayne") == pytest.approx(math.sqrt(154) + 20)
    assert spt.dr_from_n1_60(15) == pytest.approx(50.0)
    assert spt.dr_from_n1_60(46, "idriss_boulanger_46") == pytest.approx(100.0)
    assert spt.dr_from_n1_60(200) == 100.0
    with pytest.raises(ValueError):
        spt.phi_from_n1_60(20, "x")


def test_vs_and_cu():
    assert spt.vs_imai_tonouchi(25) == pytest.approx(97 * 25 ** 0.314)
    assert spt.vs_imai_tonouchi(25, "clay") == pytest.approx(107 * 25 ** 0.274)
    assert spt.cu_hara(10) == pytest.approx(29 * 10 ** 0.72)
    assert spt.cu_from_n60(8, "terzaghi_peck") == pytest.approx(50.0)
    assert spt.ucs_from_cu(40) == 80
    assert spt.stroud_f1(15) == 5.5 and spt.stroud_f1(5) == 5.5
    assert spt.stroud_f1(50) == 4.5 and spt.stroud_f1(70) == 4.5
    assert spt.stroud_f1(32.5) == pytest.approx(5.0)
    assert spt.cu_from_n60(10, "stroud", pi=32.5) == pytest.approx(50.0)
    with pytest.raises(ValueError):
        spt.cu_from_n60(10, "stroud")


def test_sand_bearing():
    wide = Footing(shape="square", width=2.0, depth=2.0)
    expected = 11.98 * 20 * (2.3 / 2.0) ** 2 * 1.33 * (25.0 / 25.4)
    assert spt.qa_sand_settlement(20, wide) == pytest.approx(expected)
    narrow = Footing(shape="strip", width=1.0, depth=0.5)
    expected = 19.16 * 20 * (1 + 0.33 * 0.5) * (25.0 / 25.4)
    assert spt.qa_sand_settlement(20, narrow) == pytest.approx(expected)
    assert spt.qa_sand_settlement(20, narrow, "meyerhof") == pytest.approx(
        expected * 11.98 / 19.16)


def test_sand_shear_matches_published_example():
    f = Footing(shape="square", width=2.0, depth=1.5, fos=2.5)
    assert spt.qa_sand_shear(30.0, 18.0, f) * 2.5 == pytest.approx(1002, rel=0.01)
    assert spt.qa_sand_shear(30.0, 18.0, f) == pytest.approx(401, rel=0.01)
    res = spt.qa_sand(20, 30.0, 18.0, f)
    assert res["allowable"] == min(res["settlement"], res["shear"])
    assert res["governing"] in ("settlement", "shear")


def test_clay_bearing():
    f = Footing(shape="square", width=2.0, depth=1.0, fos=2.5)
    assert spt.qa_clay(50, f) == pytest.approx(50 * 5.14 * 1.3 * 1.1 / 2.5)
    g = Footing(shape="square", width=2.0, depth=1.0, fos=3.0)
    assert spt.qa_clay(50, g, "skempton") == pytest.approx(50 * 6.6 / 3.0)
    deep = Footing(shape="square", width=1.0, depth=3.0, fos=3.0)
    assert spt.qa_clay(50, deep, "skempton") == pytest.approx(50 * 9.0 / 3.0)


def test_footing_validation():
    with pytest.raises(ValueError):
        Footing(shape="rectangle", width=2.0)
    with pytest.raises(ValueError):
        Footing(shape="triangle")
