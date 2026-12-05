import numpy as np
import pandas as pd
import pytest

from openbore.classify import classify_layers
from openbore.classify.is1498 import classify_is1498
from openbore.classify.uscs import classify_uscs
from openbore.synthetic import generate

NAN = np.nan


def _args(**kw):
    base = {"gravel": NAN, "sand": NAN, "fines": NAN, "ll": NAN, "pl": NAN,
            "d10": NAN, "d30": NAN, "d60": NAN}
    base.update(kw)
    return base


def uscs(**kw):
    return classify_uscs(**_args(**kw))


def is1498(tol=0.0, **kw):
    return classify_is1498(**_args(**kw), boundary_tol=tol)


USCS_SYMBOLS = [
    ({"gravel": 70, "sand": 28, "fines": 2, "d10": 0.5, "d30": 3, "d60": 10}, "GW"),
    ({"sand": 95, "gravel": 2, "fines": 3, "d10": 0.2, "d30": 0.3, "d60": 0.6}, "SP"),
    ({"sand": 85, "gravel": 5, "fines": 10, "ll": 24, "pl": 21,
      "d10": 0.05, "d30": 0.25, "d60": 0.6}, "SW-SM"),
    ({"sand": 85, "gravel": 5, "fines": 10, "ll": 40, "pl": 20,
      "d10": 0.2, "d30": 0.3, "d60": 0.6}, "SP-SC"),
    ({"gravel": 50, "sand": 30, "fines": 20, "ll": 40, "pl": 20}, "GC"),
    ({"gravel": 5, "sand": 70, "fines": 25, "ll": 28, "pl": 22}, "SC-SM"),
    ({"gravel": 5, "sand": 70, "fines": 25, "ll": 24, "pl": 21}, "SM"),
    ({"gravel": 40, "sand": 40, "fines": 20, "ll": 40, "pl": 20}, "GC"),
    ({"sand": 50, "fines": 50, "ll": 38, "pl": 19}, "CL"),
    ({"sand": 20, "fines": 80, "ll": 60, "pl": 25}, "CH"),
    ({"sand": 20, "fines": 80, "ll": 60, "pl": 40}, "MH"),
    ({"sand": 20, "fines": 80, "ll": 30, "pl": 28}, "ML"),
    ({"sand": 20, "fines": 80, "ll": 28, "pl": 22}, "CL-ML"),
    ({"sand": 20, "fines": 80, "ll": 40, "pl": 25}, "CL"),
    ({"sand": 20, "fines": 80, "ll": 40, "pl": 26}, "ML"),
]


@pytest.mark.parametrize("kw,expected", USCS_SYMBOLS)
def test_uscs_symbols(kw, expected):
    assert uscs(**kw).symbol == expected


def test_uscs_tie_rule():
    kw = {"gravel": 40, "sand": 40, "fines": 20, "ll": 40, "pl": 20}
    default = uscs(**kw)
    assert default.symbol == "GC"
    assert any("Gravel equals sand" in n for n in default.notes)
    sand = classify_uscs(**_args(**kw), tie_rule="sand")
    assert sand.symbol == "SC"
    with pytest.raises(ValueError):
        classify_uscs(**_args(**kw), tie_rule="both")


USCS_NAMES = [
    ({"gravel": 70, "sand": 28, "fines": 2, "d10": 0.5, "d30": 3, "d60": 10},
     "Well-graded gravel with sand"),
    ({"gravel": 90, "sand": 8, "fines": 2, "d10": 0.5, "d30": 3, "d60": 10},
     "Well-graded gravel"),
    ({"gravel": 5, "sand": 70, "fines": 25, "ll": 24, "pl": 21}, "Silty sand"),
    ({"gravel": 15, "sand": 70, "fines": 15, "ll": 24, "pl": 21},
     "Silty sand with gravel"),
    ({"gravel": 60, "sand": 20, "fines": 20, "ll": 40, "pl": 20},
     "Clayey gravel with sand"),
    ({"gravel": 5, "sand": 70, "fines": 25, "ll": 28, "pl": 22},
     "Silty, clayey sand"),
    ({"gravel": 18, "sand": 70, "fines": 12, "ll": 24, "pl": 21,
      "d10": 0.05, "d30": 0.25, "d60": 0.6}, "Well-graded sand with silt and gravel"),
    ({"gravel": 10, "sand": 85, "fines": 5, "ll": 40, "pl": 20,
      "d10": 0.2, "d30": 0.3, "d60": 0.6}, "Poorly graded sand with clay"),
    ({"sand": 5, "gravel": 5, "fines": 90, "ll": 38, "pl": 19}, "Lean clay"),
    ({"sand": 20, "gravel": 0, "fines": 80, "ll": 38, "pl": 19}, "Lean clay with sand"),
    ({"sand": 0, "gravel": 20, "fines": 80, "ll": 60, "pl": 25}, "Fat clay with gravel"),
    ({"sand": 35, "gravel": 0, "fines": 65, "ll": 38, "pl": 19}, "Sandy lean clay"),
    ({"sand": 5, "gravel": 40, "fines": 55, "ll": 30, "pl": 28}, "Gravelly silt"),
    ({"sand": 20, "gravel": 0, "fines": 80, "ll": 28, "pl": 22}, "Silty clay with sand"),
    ({"sand": 20, "gravel": 0, "fines": 80, "ll": 60, "pl": 40},
     "Elastic silt with sand"),
]


@pytest.mark.parametrize("kw,expected", USCS_NAMES)
def test_uscs_names(kw, expected):
    assert uscs(**kw).name == expected


def test_uscs_cobbles_and_missing_split():
    res = classify_uscs(**_args(sand=5, gravel=5, fines=90, ll=38, pl=19), cobbles=True)
    assert res.name == "Lean clay with cobbles or boulders"
    res = uscs(fines=70, ll=38, pl=19)
    assert res.name == "Lean clay" and res.notes


def test_uscs_missing_data_not_classified():
    assert uscs(fines=NAN).symbol is None
    assert uscs(gravel=70, sand=28, fines=2).symbol is None


IS_SYMBOLS = [
    ({"sand": 20, "fines": 80, "ll": 42, "pl": 22}, "CI"),
    ({"sand": 20, "fines": 80, "ll": 60, "pl": 25}, "CH"),
    ({"sand": 20, "fines": 80, "ll": 42, "pl": 30}, "MI"),
    ({"sand": 20, "fines": 80, "ll": 30, "pl": 28}, "ML"),
    ({"sand": 20, "fines": 80, "ll": 28, "pl": 22}, "CL-ML"),
    ({"sand": 20, "fines": 80, "ll": 35, "pl": 15}, "CL-CI"),
    ({"gravel": 70, "sand": 20, "fines": 10, "ll": 30, "pl": 24,
      "d10": 1, "d30": 6.3, "d60": 20}, "GW-GM"),
    ({"gravel": 5, "sand": 75, "fines": 20, "ll": 28, "pl": 22}, "SM-SC"),
    ({"gravel": 60, "sand": 20, "fines": 20, "ll": 40, "pl": 20}, "GC"),
    ({"gravel": 5, "sand": 70, "fines": 25, "ll": 24, "pl": 21}, "SM"),
]


@pytest.mark.parametrize("kw,expected", IS_SYMBOLS)
def test_is1498_symbols(kw, expected):
    assert is1498(**kw).symbol == expected


IS_TIES = [
    ({"gravel": 48.5, "sand": 48.5, "fines": 3, "d10": 0.5, "d30": 3, "d60": 10},
     "GW-SW"),
    ({"gravel": 48.5, "sand": 48.5, "fines": 3, "d10": 0.2, "d30": 0.3, "d60": 0.6},
     "GP-SP"),
    ({"gravel": 48.5, "sand": 48.5, "fines": 3, "d10": 0.2, "d30": 0.5, "d60": 1.0},
     "GW-SP"),
    ({"gravel": 40, "sand": 40, "fines": 20, "ll": 30, "pl": 28}, "GM-SM"),
    ({"gravel": 40, "sand": 40, "fines": 20, "ll": 40, "pl": 20}, "GC-SC"),
    ({"gravel": 45, "sand": 45, "fines": 10, "ll": 30, "pl": 24,
      "d10": 1, "d30": 6.3, "d60": 20}, "GW-GM/SW-SM"),
]


@pytest.mark.parametrize("kw,expected", IS_TIES)
def test_is1498_gravel_sand_tie(kw, expected):
    res = is1498(**kw)
    assert res.symbol == expected
    assert res.borderline


def test_synthetic_layers_classify():
    layers = generate().layers
    bh01 = layers[layers.borehole_id == "BH01"]
    out = classify_layers(bh01, "uscs")
    assert out.symbol.tolist()[:3] == ["SM", "CL", "SM"]
    assert pd.isna(out.symbol.iloc[3])
    assert out.name.iloc[0] == "Silty sand"
    assert out.name.iloc[1] == "Lean clay with sand"
    out_is = classify_layers(bh01, "is1498")
    assert out_is.symbol.tolist()[:3] == ["SM", "CI", "SM"]


def test_unknown_system():
    with pytest.raises(ValueError):
        classify_layers(generate().layers, "bs5930")
