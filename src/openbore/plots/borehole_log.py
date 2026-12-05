"""Single-borehole log: lithology, SPT N / N60, and design strength."""
from __future__ import annotations

import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from openbore.spt_analysis import analyse_spt

SOIL_COLOURS = {
    "gravel": "#c9a66b",
    "sand": "#f2d16b",
    "silt": "#b8c4a0",
    "clay": "#a9745b",
    "other": "#cccccc",
}
TITLE_PAD = 34


def soil_kind(description: str) -> str:
    """Primary soil noun, taken from the capitalised word, e.g. 'Silty SAND' -> sand."""
    caps = re.findall(r"\b[A-Z]{3,}\b", description)
    word = caps[-1].lower() if caps else description.lower()
    for kind in ("gravel", "sand", "silt", "clay"):
        if kind in word:
            return kind
    return "other"


def _is_synthetic(source: str) -> bool:
    return "synth" in (source or "").lower()


def plot_borehole_log(model, borehole_id: str, spt_results=None) -> Figure:
    """Return a Matplotlib figure for one borehole. Pass spt_results to avoid recomputing."""
    bh = model.boreholes[model.boreholes["borehole_id"] == borehole_id]
    if bh.empty:
        raise ValueError(f"Unknown borehole_id: {borehole_id!r}")
    bh = bh.iloc[0]
    layers = model.layers[model.layers["borehole_id"] == borehole_id].sort_values("from_depth")
    if spt_results is None:
        spt_results = analyse_spt(model)
    res = spt_results[spt_results["borehole_id"] == borehole_id].sort_values("depth")

    max_depth = float(max(layers["to_depth"].max(), res["depth"].max() if len(res) else 0))
    y_bottom = max_depth + 0.3
    fig, (ax_l, ax_n, ax_s) = plt.subplots(
        1, 3, figsize=(10, 8), sharey=True,
        gridspec_kw={"width_ratios": [1.2, 1.5, 1.5], "wspace": 0.08},
    )

    # Panel 1: lithology column
    wt = bh["water_table_depth"]
    for _, lay in layers.iterrows():
        kind = soil_kind(str(lay["description"]))
        top, bot = float(lay["from_depth"]), float(lay["to_depth"])
        ax_l.add_patch(Rectangle((0, top), 1, bot - top, facecolor=SOIL_COLOURS[kind],
                                 edgecolor="black", linewidth=0.8))
        mid = (top + bot) / 2
        if np.isfinite(wt) and abs(mid - wt) < 0.5:
            mid = wt + 0.6 if wt + 0.6 < bot else wt - 0.6
        ax_l.text(0.5, mid, kind.upper(), ha="center", va="center", fontsize=8, weight="bold")
    ax_l.set_xlim(0, 1)
    ax_l.set_xticks([])
    ax_l.set_title("Lithology", fontsize=10, pad=TITLE_PAD)

    # Panel 2: SPT N and N60
    ax_n.plot(res["n_field"], res["depth"], "o-", color="tab:blue", label="N (field)")
    ax_n.plot(res["n60"], res["depth"], "s--", color="tab:red", label="N60")
    ref = res[res["refusal"].astype(bool)]
    if not ref.empty:
        ax_n.plot(ref["n_field"], ref["depth"], "kx", markersize=10, label="Refusal")
    n_max = float(np.nanmax(res[["n_field", "n60"]].to_numpy())) if len(res) else 50.0
    ax_n.set_xlim(0, max(60.0, n_max * 1.1))
    ax_n.set_xlabel("SPT blows / 300 mm")
    ax_n.set_title("SPT", fontsize=10, pad=TITLE_PAD)
    ax_n.legend(fontsize=7, loc="upper right")

    # Panel 3: design cu (bottom axis) and phi (top axis); NaNs break the lines
    cu_col, phi_col = "tab:brown", "tab:green"
    h1 = ax_s.plot(res["cu"], res["depth"], "s-", color=cu_col, label="cu (kPa)")
    cu_max = float(np.nanmax(res["cu"])) if res["cu"].notna().any() else 100.0
    ax_s.set_xlim(0, cu_max * 1.2)
    ax_s.set_xlabel("Design cu (kPa)", color=cu_col)
    ax_s.tick_params(axis="x", colors=cu_col)
    ax_phi = ax_s.twiny()
    h2 = ax_phi.plot(res["phi"], res["depth"], "o-", color=phi_col, label="φ' (°)")
    phi_max = float(np.nanmax(res["phi"])) if res["phi"].notna().any() else 40.0
    ax_phi.set_xlim(0, max(50.0, phi_max * 1.2))
    ax_phi.set_xlabel("Design φ' (°)", color=phi_col)
    ax_phi.tick_params(axis="x", colors=phi_col)
    ax_s.legend(h1 + h2, [h.get_label() for h in h1 + h2], fontsize=7, loc="lower left")
    ax_s.set_title("Strength", fontsize=10, pad=TITLE_PAD)

    # Water table on all panels
    if np.isfinite(wt):
        for ax in (ax_l, ax_n, ax_s):
            ax.axhline(wt, color="tab:blue", linestyle=":", linewidth=1.5)
        ax_l.text(0.98, wt - 0.1, f"WT {wt:.1f} m", color="tab:blue", fontsize=8,
                  ha="right", va="bottom")

    ax_l.set_ylim(y_bottom, 0)
    ax_l.set_ylabel("Depth (m)")
    for ax in (ax_n, ax_s):
        ax.grid(alpha=0.3)

    fig.suptitle(f"Borehole {borehole_id}  |  ground RL {bh['ground_rl']:.2f} m", fontsize=12)
    source = getattr(model, "source", "") or ""
    label = "SYNTHETIC DATA – not a real site" if _is_synthetic(source) else f"Source: {source}"
    fig.text(0.5, 0.02, label, ha="center", fontsize=9, color="firebrick", weight="bold")
    fig.subplots_adjust(top=0.84, bottom=0.12)
    return fig
