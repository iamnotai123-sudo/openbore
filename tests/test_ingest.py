from openbore.ingest import load_csv
from openbore.synthetic import generate


def test_synthetic_shapes():
    m = generate()
    assert len(m.boreholes) == 6
    assert m.layers.groupby("borehole_id").from_depth.min().eq(0).all()


def test_refusal_cases_exist():
    m = generate()
    refused = m.spt[m.spt.refusal == 1]
    assert len(refused) > 0
    assert (refused.penetration_mm < 150).all()


def test_water_table_not_below_strike():
    b = generate().boreholes
    assert (b.water_table_depth <= b.water_strike_depth).all()


def test_csv_roundtrip(tmp_path):
    m = generate()
    m.to_csv_folder(tmp_path)
    m2 = load_csv(tmp_path / "boreholes.csv", tmp_path / "layers.csv",
                  tmp_path / "spt.csv")
    assert m2.layers.shape == m.layers.shape
    assert m2.spt.shape == m.spt.shape
    assert m2.boreholes.borehole_id.tolist() == m.boreholes.borehole_id.tolist()


def test_geodataframe_crs():
    gdf = generate().to_geodataframe()
    assert gdf.crs.to_epsg() == 32643
