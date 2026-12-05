from __future__ import annotations

import pandas as pd

from .is1498 import classify_is1498
from .uscs import classify_uscs

SYSTEMS = ("uscs", "is1498")


def classify_layers(layers: pd.DataFrame, system: str = "uscs",
                    boundary_tol: float = 0.0, tie_rule: str = "gravel",
                    cobbles: bool = False) -> pd.DataFrame:
    if system not in SYSTEMS:
        raise ValueError(f"system must be one of {SYSTEMS}")
    rows = []
    for _, r in layers.iterrows():
        args = (r.gravel_pct, r.sand_pct, r.fines_pct, r.ll, r.pl,
                r.d10, r.d30, r.d60)
        if system == "uscs":
            res = classify_uscs(*args, tie_rule=tie_rule, cobbles=cobbles)
        else:
            res = classify_is1498(*args, boundary_tol=boundary_tol)
        rows.append({"symbol": res.symbol, "name": res.name,
                     "borderline": res.borderline, "notes": "; ".join(res.notes)})
    keep = layers[["borehole_id", "from_depth", "to_depth", "description"]]
    return pd.concat([keep.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
