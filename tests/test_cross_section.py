import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from openbore.plots.cross_section import _union_order, plot_cross_section, section_chainage
from openbore.synthetic import generate


def test_chainage_collinear_points():
    xy = np.array([[0.0, 0.0], [30.0, 40.0], [60.0, 80.0]])
    s, off = section_chainage(xy)
    assert s == pytest.approx([0.0, 50.0, 100.0])
    assert off.max() < 1e-9


def test_section_runs_for_all_boreholes():
    fig = plot_cross_section(generate())
    assert len(fig.axes) == 1
    plt.close(fig)


def test_subset_and_errors():
    fig = plot_cross_section(generate(), ["BH01", "BH02"])
    plt.close(fig)
    with pytest.raises(ValueError):
        plot_cross_section(generate(), ["BH01"])
    with pytest.raises(ValueError):
        plot_cross_section(generate(), ["BH01", "NOPE"])


def test_union_order_inserts_missing_layer_in_sequence():
    ka = {("sand", 1): (0, 2), ("clay", 1): (2, 4), ("sand", 2): (4, 8)}
    kb = {("sand", 1): (0, 3), ("sand", 2): (3, 8)}
    assert _union_order(ka, kb) == [("sand", 1), ("clay", 1), ("sand", 2)]
    assert _union_order(kb, ka) == [("sand", 1), ("clay", 1), ("sand", 2)]
