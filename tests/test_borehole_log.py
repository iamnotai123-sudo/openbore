import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from openbore.plots.borehole_log import plot_borehole_log, soil_kind
from openbore.synthetic import generate


@pytest.mark.parametrize("text,kind", [
    ("Silty SAND, brown, medium dense", "sand"),
    ("Lean CLAY with sand, grey-brown, stiff", "clay"),
    ("Sandy GRAVEL", "gravel"),
    ("Weathered rock", "other"),
])
def test_soil_kind(text, kind):
    assert soil_kind(text) == kind


def test_plot_returns_three_panels_plus_twin():
    fig = plot_borehole_log(generate(), "BH01")
    assert len(fig.axes) == 4
    plt.close(fig)


def test_unknown_borehole():
    with pytest.raises(ValueError):
        plot_borehole_log(generate(), "NOPE")
