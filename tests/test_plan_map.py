import matplotlib

matplotlib.use("Agg")
import copy

import geopandas as gpd
import matplotlib.pyplot as plt
import pytest

from openbore.plan_map import boreholes_to_gdf, plot_plan_map
from openbore.synthetic import generate


@pytest.fixture(scope="module")
def model():
    return generate()


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _all_text(fig):
    out = [t.get_text() for t in fig.texts]
    for ax in fig.axes:
        out += [t.get_text() for t in ax.texts]
    return " ".join(out)


def test_gdf_has_crs_and_points(model):
    gdf = boreholes_to_gdf(model)
    assert isinstance(gdf, gpd.GeoDataFrame)
    assert gdf.crs.to_epsg() == 32643
    assert len(gdf) == len(model.boreholes)
    assert (gdf.geometry.x == gdf["x"]).all()


def test_plot_returns_figure_with_equal_aspect(model):
    fig = plot_plan_map(model)
    ax = fig.axes[0]
    assert ax.get_aspect() == 1.0
    assert "Easting" in ax.get_xlabel()


def test_synthetic_label_present(model):
    fig = plot_plan_map(model)
    assert "SYNTHETIC" in _all_text(fig)


def test_labels_off(model):
    on = _all_text(plot_plan_map(model, label=True))
    off = _all_text(plot_plan_map(model, label=False))
    assert len(off) < len(on)


def test_section_line_and_unknown_id(model):
    ids = list(boreholes_to_gdf(model)["bh_label"])
    fig = plot_plan_map(model, section=ids[:3])
    assert any(ln.get_linestyle() == "--" for ln in fig.axes[0].lines)
    with pytest.raises(ValueError, match="Unknown borehole"):
        plot_plan_map(model, section=["NOPE"])


def test_basemap_refused_for_synthetic(model):
    with pytest.raises(ValueError, match="synthetic"):
        plot_plan_map(model, basemap=True)


@pytest.mark.filterwarnings("ignore:Real basemap")
def test_basemap_needs_contextily_when_allowed(model):
    try:
        import contextily  # noqa: F401

        pytest.skip("contextily installed; network-free check not possible")
    except ImportError:
        with pytest.raises(ImportError, match="contextily"):
            plot_plan_map(model, basemap=True, allow_synthetic_basemap=True)


def test_missing_xy_raises(model):
    bad = copy.copy(model)
    bad.boreholes = model.boreholes.drop(columns=["x"])
    with pytest.raises(ValueError, match="'x'"):
        boreholes_to_gdf(bad)


def test_existing_axes_used(model):
    fig, ax = plt.subplots()
    out = plot_plan_map(model, ax=ax)
    assert out is fig


def test_no_colorbar_when_values_constant(model):
    fig = plot_plan_map(model)
    assert len(fig.axes) == 1
