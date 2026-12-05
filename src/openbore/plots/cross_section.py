"""2D geological cross-section through a set of boreholes (inferred between holes)."""
from __future__ import annotations

from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Polygon, Rectangle

from openbore.plots.borehole_log import SOIL_COLOURS, _is_synthetic, soil_kind
from openbore.spt_analysis import analyse_spt


def section_chainage(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project points on their best-fit line. Returns (chainage from 0, offset from line)."""
    xy = np.asarray(xy, dtype=float)
    centre = xy.mean(axis=0)
    _, _, vt = np.linalg.svd(xy - centre)
    d = vt[0]
    if d[0] < 0 or (d[0] == 0 and d[1] < 0):
        d = -d
    rel = xy - centre
    s = rel @ d
    offset = np.abs(rel @ np.array([-d[1], d[0]]))
    return s - s.min(), offset


def _layer_keys(layers) -> dict:
    """{(kind, nth occurrence of kind): (top_depth, bottom_depth)} for one borehole."""
    seen: dict[str, int] = defaultdict(int)
    out = {}
    for _, lay in layers.sort_values("from_depth").iterrows():
        kind = soil_kind(str(lay["description"]))
        seen[kind] += 1
        out[(kind, seen[kind])] = (float(lay["from_depth"]), float(lay["to_depth"]))
    return out


def _union_order(ka: dict, kb: dict) -> list:
    """Merge two top-to-bottom layer sequences into one ordering."""
    order = list(ka)
    prev = None
    for key in kb:
        if key not in order:
            order.insert(order.index(prev) + 1 if prev in order else 0, key)
        prev = key
    return order


def _contact_elevations(keys: dict, order: list, ground_rl: float) -> np.ndarray:
    """Elevation of each layer top in `order`, plus the base. Absent layers have zero thickness."""
    cur = 0.0
    out = []
    for key in order:
        top, bot = keys[key] if key in keys else (cur, cur)
        out.append(ground_rl - top)
        cur = bot
    out.append(ground_rl - cur)
    return np.array(out)


def plot_cross_section(model, borehole_ids=None, spt_results=None) -> Figure:
    """Cross-section through the chosen boreholes (default: all)."""
    bhs = model.boreholes.copy()
    if borehole_ids is not None:
        missing = set(borehole_ids) - set(bhs["borehole_id"])
        if missing:
            raise ValueError(f"Unknown borehole_id(s): {sorted(missing)}")
        bhs = bhs[bhs["borehole_id"].isin(borehole_ids)]
    if len(bhs) < 2:
        raise ValueError("A cross-section needs at least two boreholes.")
    if spt_results is None:
        spt_results = analyse_spt(model)

    chain, offset = section_chainage(bhs[["x", "y"]].to_numpy())
    bhs = bhs.assign(chainage=chain, offset=offset).sort_values("chainage").reset_index(drop=True)
    length = float(bhs["chainage"].max()) or 1.0
    col_w = 0.025 * length

    keyed = {
        r.borehole_id: _layer_keys(model.layers[model.layers["borehole_id"] == r.borehole_id])
        for r in bhs.itertuples()
    }

    fig, ax = plt.subplots(figsize=(11, 7))
    kinds_used: set[str] = set()

    # Inferred fill: shared contact lines, so neighbouring layers always meet
    for a, b in zip(bhs.itertuples(), bhs.iloc[1:].itertuples(), strict=False):
        ka, kb = keyed[a.borehole_id], keyed[b.borehole_id]
        order = _union_order(ka, kb)
        c_a = _contact_elevations(ka, order, a.ground_rl)
        c_b = _contact_elevations(kb, order, b.ground_rl)
        c_m = (c_a + c_b) / 2
        for j, key in enumerate(order):
            if (key in ka) != (key in kb):
                c_m[j + 1] = c_m[j]
        x_m = (a.chainage + b.chainage) / 2
        for j, key in enumerate(order):
            for x0, c0, x1, c1 in ((a.chainage, c_a, x_m, c_m), (x_m, c_m, b.chainage, c_b)):
                if max(c0[j] - c0[j + 1], c1[j] - c1[j + 1]) < 1e-6:
                    continue
                kinds_used.add(key[0])
                pts = [(x0, c0[j]), (x1, c1[j]), (x1, c1[j + 1]), (x0, c0[j + 1])]
                ax.add_patch(Polygon(pts, closed=True, facecolor=SOIL_COLOURS[key[0]],
                                     alpha=0.5, edgecolor="dimgray", linewidth=0,
                                     hatch="..", zorder=1))
        xs = [a.chainage, x_m, b.chainage]
        for j in range(1, len(order) + 1):
            ax.plot(xs, [c_a[j], c_m[j], c_b[j]], color="dimgray", linestyle="--",
                    linewidth=0.6, zorder=2)

    # Solid borehole columns (measured) with SPT N values
    label_box = {"facecolor": "white", "alpha": 0.75, "pad": 0.4, "edgecolor": "none"}
    for r in bhs.itertuples():
        for key, (t, bt) in keyed[r.borehole_id].items():
            kinds_used.add(key[0])
            ax.add_patch(Rectangle((r.chainage - col_w / 2, r.ground_rl - bt), col_w, bt - t,
                                   facecolor=SOIL_COLOURS[key[0]], edgecolor="black",
                                   linewidth=1.0, zorder=3))
        spt = spt_results[spt_results["borehole_id"] == r.borehole_id]
        for s in spt.itertuples():
            ax.text(r.chainage + col_w * 0.8, r.ground_rl - s.depth, f"{int(s.n_field)}",
                    fontsize=6.5, va="center", zorder=6, bbox=label_box)
        ax.text(r.chainage, r.ground_rl + 0.4, r.borehole_id, ha="center", va="bottom",
                fontsize=9, weight="bold")

    # Ground surface and water table (straight lines between holes = inferred)
    ax.plot(bhs["chainage"], bhs["ground_rl"], "k-", linewidth=1.5, zorder=5)
    wt = bhs["ground_rl"] - bhs["water_table_depth"]
    ax.plot(bhs["chainage"], wt, color="tab:blue", linestyle="--", linewidth=1.5, zorder=5)
    ax.plot(bhs["chainage"], wt, "v", color="tab:blue", zorder=5)

    bottom = min(r.ground_rl - max(v[1] for v in keyed[r.borehole_id].values())
                 for r in bhs.itertuples())
    ax.set_xlim(-0.06 * length, 1.06 * length)
    ax.set_ylim(bottom - 1, bhs["ground_rl"].max() + 2)
    ax.set_xlabel("Chainage along section line (m)")
    ax.set_ylabel("Elevation, RL (m)")
    ax.grid(alpha=0.3)

    handles = [Patch(facecolor=SOIL_COLOURS[k], edgecolor="black", label=k.capitalize())
               for k in ("gravel", "sand", "silt", "clay", "other") if k in kinds_used]
    handles.append(Patch(facecolor="white", edgecolor="dimgray", linestyle="--", hatch="..",
                         label="Inferred between boreholes"))
    handles.append(plt.Line2D([], [], color="tab:blue", linestyle="--", marker="v",
                              label="Water table (interpolated)"))
    ax.legend(handles=handles, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12),
              ncol=len(handles), frameon=False)

    ax.set_title("Geological cross-section  |  numbers beside boreholes = SPT N (field)",
                 fontsize=11)
    fig.subplots_adjust(bottom=0.22)

    pos = ax.get_position()
    xr = ax.get_xlim()[1] - ax.get_xlim()[0]
    yr = ax.get_ylim()[1] - ax.get_ylim()[0]
    ve = (xr * pos.height * fig.get_figheight()) / (yr * pos.width * fig.get_figwidth())
    note = (f"Vertical exaggeration ≈ {ve:.1f}×  |  "
            f"max borehole offset from section line: {float(bhs['offset'].max()):.1f} m")
    source = getattr(model, "source", "") or ""
    label = "SYNTHETIC DATA – not a real site" if _is_synthetic(source) else f"Source: {source}"
    fig.text(0.5, 0.02, label, ha="center", fontsize=9, color="firebrick", weight="bold")
    fig.text(0.99, 0.02, note, ha="right", fontsize=7, color="dimgray")
    return fig
