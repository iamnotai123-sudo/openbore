import plotly.graph_objects as go
import pytest

from openbore.plots.scene_3d import _local_kind, plot_3d
from openbore.synthetic import generate


@pytest.fixture(scope="module")
def model():
    return generate()


@pytest.mark.parametrize(
    "text,kind",
    [
        ("Silty SAND, brown, medium dense", "sand"),
        ("Lean CLAY with sand, grey-brown, stiff", "clay"),
        ("Sandy GRAVEL", "gravel"),
        ("Weathered SANDSTONE, very dense", "other"),
        ("Weathered rock", "other"),
    ],
)
def test_local_kind(text, kind):
    assert _local_kind(text) == kind


def test_returns_figure_with_soil_traces(model):
    fig = plot_3d(model)
    assert isinstance(fig, go.Figure)
    names = {t.name for t in fig.data}
    assert {"Sand", "Clay"} <= names


def test_inferred_contacts_dashed_and_labelled(model):
    fig = plot_3d(model)
    inferred = [t for t in fig.data if t.name and "Inferred" in t.name]
    assert inferred and inferred[0].line.dash == "dash"


def test_contacts_and_water_toggle(model):
    fig = plot_3d(model, show_contacts=False, show_water_table=False)
    names = " ".join(t.name or "" for t in fig.data)
    assert "Inferred" not in names and "Water" not in names


def test_vertical_exaggeration_scales_z(model):
    z2 = plot_3d(model, vertical_exaggeration=2).layout.scene.aspectratio.z
    z4 = plot_3d(model, vertical_exaggeration=4).layout.scene.aspectratio.z
    assert z4 == pytest.approx(2 * z2)


def test_bad_exaggeration(model):
    with pytest.raises(ValueError):
        plot_3d(model, vertical_exaggeration=0)


def test_synthetic_in_title_and_note(model):
    fig = plot_3d(model)
    assert "SYNTHETIC" in fig.layout.title.text
    assert "inferred" in fig.layout.annotations[0].text
