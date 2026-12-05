import numpy as np
import pytest

from openbore import spt
from openbore.spt import Footing
from openbore.spt_analysis import SPTOptions, _cu_estimates, analyse_spt
from openbore.synthetic import generate

from .test_spt_analysis import make_model


def test_default_is_lowest_of_three():
    out = analyse_spt(make_model())
    r = out[out.depth == 9.0].iloc[0]
    assert r.cu_hara == pytest.approx(spt.cu_hara(12.0))
    assert r.cu_terzaghi_peck == pytest.approx(spt.cu_terzaghi_peck(12.0))
    assert r.cu_stroud == pytest.approx(spt.cu_stroud(12.0, 20.0))
    assert r.cu == pytest.approx(min(r.cu_hara, r.cu_terzaghi_peck, r.cu_stroud))
    assert r.cu_basis == "stroud"
    assert r.ucs == pytest.approx(2 * r.cu)


def test_bearing_uses_lowest_cu():
    footing = Footing(width=5.0, depth=6.0)
    out = analyse_spt(make_model(), SPTOptions(footing=footing))
    r = out[out.depth == 9.0].iloc[0]
    assert r.qa_allowable == pytest.approx(spt.qa_clay(r.cu, footing))


def test_single_method_still_available():
    out = analyse_spt(make_model(), SPTOptions(cu_method="hara"))
    r = out[out.depth == 9.0].iloc[0]
    assert r.cu == pytest.approx(spt.cu_hara(12.0))
    assert r.cu_basis == "hara"
    assert r.cu_stroud == pytest.approx(spt.cu_stroud(12.0, 20.0))


def test_stroud_unavailable_without_pi():
    est = _cu_estimates(12.0, np.nan)
    assert set(est) == {"hara", "terzaghi_peck"}
    assert min(est, key=est.get) == "terzaghi_peck"


def test_invalid_cu_method():
    with pytest.raises(ValueError):
        analyse_spt(make_model(), SPTOptions(cu_method="nope"))


def test_synthetic_design_cu_is_minimum():
    out = analyse_spt(generate())
    clay = out[out.group == "clay"]
    lowest = clay[["cu_hara", "cu_terzaghi_peck", "cu_stroud"]].min(axis=1)
    assert np.allclose(clay.cu, lowest)
    assert clay.cu_basis.notna().all()
