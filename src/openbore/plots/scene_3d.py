"""Interactive 3D borehole scene (Plotly). Ground between boreholes is inferred."""
from __future__ import annotations

import re

import numpy as np
import plotly.graph_objects as go

from openbore.plots import borehole_log as _bl

_DEFAULT_COLOURS = {
    "gravel": "#c9b37e",
    "sand": "#f2d16b",
    "silt": "#b9a58a",
    "clay": "#a0674b",
    "other": "#9aa0a6",
}
COLOURS = getattr(_bl, "SOIL_COLOURS", _DEFAULT_COLOURS)
_KIND_ORDER = ("gravel", "sand", "silt", "clay", "other")
_WORDS = ("gravel", "sand", "silt", "clay")


def _local_kind(desc: str) -> str:
    text = str(desc)
    low = text.lower()
    if "rock" in low or "stone" in low:
        return "other"
    for word in re.findall(r"[A-Za-z]+", text):
        if word.isupper() and word.lower() in _WORDS:
            return word.lower()
    for word in re.findall(r"[a-z]+", low):
        if word in _WORDS:
            return word
    return "other"


def _kind(desc: str) -> str:
    for name in ("soil_kind", "_soil_kind"):
        fn = getattr(_bl, name, None)
        if callable(fn):
            try:
                k = fn(desc)
                if k in COLOURS:
                    return k
            except Exception:  # noqa: BLE001
                pass
    k = _local_kind(desc)
    return k if k in COLOURS else "other"


def _prism(x, y, z_top, z_bot, r, n=12):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xs, ys = x + r * np.cos(th), y + r * np.sin(th)
    verts = [(xs[i], ys[i], z_top) for i in range(n)]
    verts += [(xs[i], ys[i], z_bot) for i in range(n)]
    verts += [(x, y, z_top), (x, y, z_bot)]
    faces = []
    for i in range(n):
        a, b = i, (i + 1) % n
        faces += [(a, b, b + n), (a, b + n, a + n), (2 * n, a, b), (2 * n + 1, b + n, a + n)]
    return verts, faces


def _order_along_line(xs, ys):
    pts = np.column_stack([xs, ys])
    if len(pts) < 2:
        return list(range(len(pts)))
    centred = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return list(np.argsort(centred @ vt[0]))


def plot_3d(
    model,
    *,
    vertical_exaggeration: float = 3.0,
    radius: float = 1.5,
    show_contacts: bool = True,
    show_water_table: bool = True,
    title: str | None = None,
) -> go.Figure:
    """Build the 3D scene. Returns a Plotly figure (call .show() or .write_html())."""
    if vertical_exaggeration <= 0:
        raise ValueError("vertical_exaggeration must be positive")
    bhs = model.boreholes.reset_index(drop=True)
    lay_all = model.layers
    is_synthetic = str(getattr(model, "source", "")).lower() == "synthetic"

    holes = {}
    for r in bhs.itertuples():
        lay = lay_all[lay_all["borehole_id"] == r.borehole_id].sort_values("from_depth")
        lay = lay.dropna(subset=["from_depth", "to_depth"])
        holes[r.borehole_id] = (r, lay)

    acc = {k: dict(v=[], f=[], t=[]) for k in _KIND_ORDER}
    zs_all = []
    for bid, (r, lay) in holes.items():
        for row in lay.itertuples():
            k = _kind(row.description)
            z_top, z_bot = r.ground_rl - row.from_depth, r.ground_rl - row.to_depth
            zs_all += [z_top, z_bot]
            v, f = _prism(r.x, r.y, z_top, z_bot, radius)
            a = acc[k]
            off = len(a["v"])
            a["v"] += v
            a["f"] += [(i + off, j + off, m + off) for i, j, m in f]
            tip = f"{bid} | {row.from_depth:g}-{row.to_depth:g} m<br>{row.description}"
            a["t"] += [tip] * len(v)

    fig = go.Figure()
    for k in _KIND_ORDER:
        a = acc[k]
        if not a["v"]:
            continue
        v = np.array(a["v"])
        f = np.array(a["f"])
        fig.add_trace(
            go.Mesh3d(
                x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                color=COLOURS[k], flatshading=True, name=k.capitalize(),
                showlegend=True, hovertext=a["t"], hoverinfo="text",
                lighting=dict(ambient=0.6, diffuse=0.7),
            )
        )

    order = _order_along_line(bhs["x"].to_numpy(), bhs["y"].to_numpy())
    ids = [bhs.loc[i, "borehole_id"] for i in order]

    if show_contacts and len(ids) > 1:
        contacts = {}
        for bid in ids:
            r, lay = holes[bid]
            kinds = [_kind(d) for d in lay["description"]]
            tos = list(lay["to_depth"])
            seen, d = {}, {}
            for i in range(len(kinds) - 1):
                key = (kinds[i], kinds[i + 1])
                seen[key] = seen.get(key, 0) + 1
                d[(key, seen[key])] = r.ground_rl - tos[i]
            contacts[bid] = d
        lx, ly, lz = [], [], []
        for a_id, b_id in zip(ids[:-1], ids[1:]):
            ra, rb = holes[a_id][0], holes[b_id][0]
            for key in set(contacts[a_id]) & set(contacts[b_id]):
                lx += [ra.x, rb.x, None]
                ly += [ra.y, rb.y, None]
                lz += [contacts[a_id][key], contacts[b_id][key], None]
        if lx:
            fig.add_trace(
                go.Scatter3d(
                    x=lx, y=ly, z=lz, mode="lines", name="Inferred contact (interpolated)",
                    line=dict(color="dimgray", dash="dash", width=3), hoverinfo="name",
                )
            )

    if show_water_table:
        wx, wy, wz = [], [], []
        for bid in ids:
            r = holes[bid][0]
            if np.isfinite(r.water_table_depth):
                wx.append(r.x)
                wy.append(r.y)
                wz.append(r.ground_rl - r.water_table_depth)
        if wx:
            fig.add_trace(
                go.Scatter3d(
                    x=wx, y=wy, z=wz, mode="lines+markers",
                    name="Water table (interpolated between boreholes)",
                    line=dict(color="royalblue", dash="dot", width=4),
                    marker=dict(size=4, symbol="diamond", color="royalblue"),
                    hoverinfo="name+z",
                )
            )

    tops = bhs["ground_rl"] + 0.8
    fig.add_trace(
        go.Scatter3d(
            x=bhs["x"], y=bhs["y"], z=tops, mode="text", text=bhs["borehole_id"],
            textposition="top center", showlegend=False, hoverinfo="skip",
        )
    )

    pad = radius * 4
    xr = float(np.ptp(bhs["x"])) + 2 * pad
    yr = float(np.ptp(bhs["y"])) + 2 * pad
    zr = (max(zs_all) - min(zs_all)) if zs_all else 1.0
    hx = max(xr, yr)
    ratio = dict(x=xr / hx, y=max(yr / hx, 0.15), z=max(zr * vertical_exaggeration / hx, 0.01))

    epsg = getattr(model, "crs", "")
    heading = title or "3D borehole model"
    if is_synthetic:
        heading += " - SYNTHETIC DATA"
    fig.update_layout(
        title=dict(text=heading, x=0.5),
        scene=dict(
            aspectmode="manual",
            aspectratio=ratio,
            xaxis=dict(title=f"Easting (m), {epsg}", tickformat="d"),
            yaxis=dict(title="Northing (m)", tickformat="d"),
            zaxis=dict(title="RL (m)"),
        ),
        legend=dict(orientation="h", y=-0.05),
        margin=dict(l=0, r=0, t=50, b=0),
        annotations=[
            dict(
                text=f"Vertical exaggeration {vertical_exaggeration:g}x | "
                "ground between boreholes is inferred",
                xref="paper", yref="paper", x=0, y=0, showarrow=False,
                font=dict(size=10, color="firebrick" if is_synthetic else "dimgray"),
            )
        ],
    )
    return fig
