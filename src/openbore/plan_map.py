"""Plan map of borehole locations (GeoPandas + Matplotlib).

Offline by default. A web basemap is opt-in, needs ``contextily``, is refused
for synthetic coordinates unless explicitly allowed, and always carries its
attribution on the figure.
"""

from __future__ import annotations

import warnings
from typing import Sequence

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

_ID_CANDIDATES = ("borehole_id", "bh_id", "id", "name")
_NICE = (5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000, 10000)


def _id_column(df) -> str | None:
    for c in _ID_CANDIDATES:
        if c in df.columns:
            return c
    return None


def boreholes_to_gdf(model) -> gpd.GeoDataFrame:
    """Borehole collars as a GeoDataFrame in ``model.crs``.

    Adds ``bh_label`` and, when layers are available, ``total_depth``.
    """
    df = model.boreholes.copy()
    for col in ("x", "y"):
        if col not in df.columns:
            raise ValueError(f"model.boreholes is missing required column {col!r}")
    idc = _id_column(df)
    df["bh_label"] = df[idc].astype(str) if idc else df.index.astype(str)

    layers = getattr(model, "layers", None)
    if layers is not None and idc and idc in layers.columns and "to_depth" in layers.columns:
        depth = layers.groupby(idc)["to_depth"].max().rename("total_depth")
        df = df.merge(depth, left_on=idc, right_index=True, how="left")

    return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["x"], df["y"]), crs=model.crs)


def _nice_length(extent: float) -> float:
    target = extent * 0.2
    best = _NICE[0]
    for n in _NICE:
        if n <= target:
            best = n
    return float(best)


def _scale_bar(ax: Axes) -> None:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    length = _nice_length(x1 - x0)
    bx = x1 - 0.05 * (x1 - x0) - length
    by = y0 + 0.05 * (y1 - y0)
    ax.plot([bx, bx + length], [by, by], color="k", lw=3, solid_capstyle="butt", zorder=5)
    label = f"{length / 1000:g} km" if length >= 1000 else f"{length:g} m"
    ax.text(bx + length / 2, by + 0.015 * (y1 - y0), label, ha="center", va="bottom", fontsize=8)


def _north_arrow(ax: Axes) -> None:
    ax.annotate(
        "N",
        xy=(0.95, 0.95),
        xytext=(0.95, 0.80),
        xycoords="axes fraction",
        textcoords="axes fraction",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color="k", lw=1.5),
    )


def _add_basemap(ax: Axes, crs, source) -> str:
    try:
        import contextily as cx
    except ImportError as exc:
        raise ImportError(
            "A basemap needs the optional dependency 'contextily' (pip install contextily)."
        ) from exc
    src = cx.providers.OpenStreetMap.Mapnik if source is True else source
    cx.add_basemap(ax, crs=crs, source=src)
    attribution = None
    if isinstance(src, dict):
        attribution = src.get("attribution")
    else:
        attribution = getattr(src, "attribution", None)
    return attribution or "Basemap: see provider terms"


def plot_plan_map(
    model,
    ax: Axes | None = None,
    *,
    label: bool = True,
    section: Sequence[str] | None = None,
    color_by: str | None = "total_depth",
    basemap=None,
    allow_synthetic_basemap: bool = False,
    title: str | None = None,
) -> Figure:
    """Draw borehole collar locations on a plan map.

    Parameters
    ----------
    model : GroundModel
    ax : optional Matplotlib axes.
    label : annotate each borehole with its id.
    section : ordered borehole ids; draws a dashed section line through them.
    color_by : column in the collar table used for colour (None = single colour).
    basemap : None (offline, default), True (OpenStreetMap) or a contextily provider.
    allow_synthetic_basemap : must be True to put a real basemap under synthetic data.
    """
    gdf = boreholes_to_gdf(model)
    is_synthetic = str(getattr(model, "source", "")).lower() == "synthetic"

    if basemap is not None and basemap is not False and is_synthetic:
        if not allow_synthetic_basemap:
            raise ValueError(
                "Refusing to draw a real basemap under synthetic coordinates. "
                "Pass allow_synthetic_basemap=True to override."
            )
        warnings.warn(
            "Real basemap under SYNTHETIC data: positions are illustrative only.",
            UserWarning,
            stacklevel=2,
        )

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 6))
    else:
        fig = ax.figure

    xs, ys = gdf["x"].to_numpy(), gdf["y"].to_numpy()
    pad_x = max(np.ptp(xs) * 0.15, 20.0)
    pad_y = max(np.ptp(ys) * 0.15, 20.0)
    ax.set_xlim(xs.min() - pad_x, xs.max() + pad_x)
    ax.set_ylim(ys.min() - pad_y, ys.max() + pad_y)
    ax.set_aspect("equal", adjustable="datalim")

    if section:
        by_label = gdf.set_index("bh_label")
        missing = [s for s in section if s not in by_label.index]
        if missing:
            raise ValueError(f"Unknown borehole id(s) in section: {missing}")
        pts = by_label.loc[list(section)]
        ax.plot(
            pts["x"],
            pts["y"],
            "--",
            color="tab:red",
            lw=1.5,
            zorder=2,
            label="Section line (boreholes joined; ground between is inferred)",
        )

    attribution = None
    if basemap is not None and basemap is not False:
        attribution = _add_basemap(ax, gdf.crs, basemap)

    use_color = color_by and color_by in gdf.columns and gdf[color_by].nunique(dropna=True) > 1
    if use_color:
        sc = ax.scatter(xs, ys, c=gdf[color_by], cmap="viridis_r", s=70, edgecolor="k", zorder=4)
        cb = fig.colorbar(sc, ax=ax, shrink=0.8)
        cb.set_label(color_by.replace("_", " ") + (" (m)" if "depth" in color_by else ""))
    else:
        ax.scatter(xs, ys, c="tab:blue", s=70, edgecolor="k", zorder=4)

    if label:
        for x, y, name in zip(xs, ys, gdf["bh_label"]):
            ax.annotate(
                name, (x, y), xytext=(6, 6), textcoords="offset points", fontsize=8, zorder=6
            )

    _scale_bar(ax)
    _north_arrow(ax)

    epsg = gdf.crs.to_epsg() if gdf.crs else None
    ax.set_xlabel(f"Easting (m){f', EPSG:{epsg}' if epsg else ''}")
    ax.set_ylabel("Northing (m)")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.grid(True, alpha=0.3)
    ax.set_title(title or "Borehole location plan")

    notes = []
    if is_synthetic:
        notes.append("SYNTHETIC DATA - illustrative locations")
    if attribution:
        notes.append(attribution)
    if notes:
        fig.text(
            0.01,
            0.01,
            " | ".join(notes),
            fontsize=7,
            ha="left",
            va="bottom",
            color="firebrick" if is_synthetic else "dimgray",
        )
    if section:
        ax.legend(loc="upper left", fontsize=7)

    return fig
