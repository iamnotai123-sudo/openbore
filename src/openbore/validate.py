from __future__ import annotations

import pandas as pd

from .models import GroundModel

ERROR, WARNING = "error", "warning"
ISSUE_COLS = ["severity", "code", "borehole_id", "depth", "message"]


def validate(model: GroundModel, grain_tol: float = 1.0,
             depth_tol: float = 0.01) -> pd.DataFrame:
    issues: list[dict] = []

    def add(sev, code, bh, msg, depth=None):
        issues.append({"severity": sev, "code": code, "borehole_id": bh,
                       "depth": depth, "message": msg})

    boreholes, layers, spt = model.boreholes, model.layers, model.spt
    known = set(boreholes.borehole_id)

    for bid in boreholes.borehole_id[boreholes.borehole_id.duplicated()].unique():
        add(ERROR, "DUPLICATE_BOREHOLE", bid, "Borehole ID appears more than once")

    for _, r in boreholes.iterrows():
        bid = r.borehole_id
        if pd.isna(r.x) or pd.isna(r.y):
            add(ERROR, "MISSING_COORDS", bid, "X/Y coordinates missing")
        if pd.isna(r.ground_rl):
            add(WARNING, "MISSING_RL", bid, "Ground level (RL) missing")
        if pd.isna(r.water_table_depth):
            add(WARNING, "MISSING_WATER_TABLE", bid, "Water table depth not recorded")
        if pd.isna(r.hammer_energy_ratio):
            add(WARNING, "MISSING_HAMMER_ENERGY", bid,
                "SPT hammer energy ratio not recorded")
        elif not 0 < r.hammer_energy_ratio <= 100:
            add(ERROR, "HAMMER_ENERGY_RANGE", bid,
                f"Hammer energy ratio {r.hammer_energy_ratio} outside 0-100 %")
        both_water = pd.notna(r.water_table_depth) and pd.notna(r.water_strike_depth)
        if both_water and r.water_strike_depth + depth_tol < r.water_table_depth:
            add(WARNING, "WATER_ORDER", bid,
                "Standing water table is deeper than the water strike")

    for bid in set(layers.borehole_id) - known:
        add(ERROR, "UNKNOWN_BOREHOLE", bid,
            "Layers reference a borehole not in the borehole table")
    for bid in known - set(layers.borehole_id):
        add(WARNING, "NO_LAYERS", bid, "Borehole has no layers")

    for bid, g in layers.groupby("borehole_id"):
        g = g.sort_values("from_depth")
        first_top = g.from_depth.iloc[0]
        if depth_tol < abs(first_top):
            add(WARNING, "FIRST_LAYER_NOT_AT_SURFACE", bid,
                f"First layer starts at {first_top} m", first_top)
        prev_to = None
        for _, r in g.iterrows():
            if pd.isna(r.from_depth) or pd.isna(r.to_depth):
                add(ERROR, "MISSING_DEPTH", bid, "Layer has missing depth")
                continue
            if r.to_depth <= r.from_depth:
                add(ERROR, "NEGATIVE_THICKNESS", bid,
                    f"Layer {r.from_depth}-{r.to_depth} m has zero/negative thickness",
                    r.from_depth)
            if prev_to is not None:
                if r.from_depth < prev_to - depth_tol:
                    add(ERROR, "DEPTH_OVERLAP", bid,
                        f"Layer starting at {r.from_depth} m overlaps previous layer "
                        f"ending at {prev_to} m", r.from_depth)
                elif prev_to + depth_tol < r.from_depth:
                    add(WARNING, "DEPTH_GAP", bid,
                        f"Gap between {prev_to} and {r.from_depth} m", prev_to)
            prev_to = r.to_depth

            if pd.notna(r.ll) and pd.notna(r.pl) and r.ll < r.pl:
                add(ERROR, "LL_LT_PL", bid,
                    f"Liquid limit {r.ll} < plastic limit {r.pl}", r.from_depth)
            for col in ("ll", "pl"):
                if pd.notna(r[col]) and r[col] < 0:
                    add(ERROR, "NEGATIVE_LIMIT", bid, f"{col.upper()} is negative",
                        r.from_depth)
            parts = [r.gravel_pct, r.sand_pct, r.fines_pct]
            if all(pd.notna(parts)):
                if any(p < 0 or 100 < p for p in parts):
                    add(ERROR, "GRAIN_RANGE", bid,
                        "Grain-size percentage outside 0-100", r.from_depth)
                total = sum(parts)
                if grain_tol < abs(total - 100):
                    add(ERROR, "GRAIN_SUM", bid,
                        f"Gravel+sand+fines = {total:.1f} % (expected 100 +/- {grain_tol})",
                        r.from_depth)
            dvals = [r.d10, r.d30, r.d60]
            if all(pd.notna(dvals)) and not dvals[0] <= dvals[1] <= dvals[2]:
                add(ERROR, "D_ORDER", bid, "Expected D10 <= D30 <= D60", r.from_depth)

    base = layers.groupby("borehole_id").to_depth.max()
    for _, r in spt.iterrows():
        bid = r.borehole_id
        if bid not in known:
            add(ERROR, "UNKNOWN_BOREHOLE", bid, "SPT references an unknown borehole")
            continue
        if pd.isna(r.depth) or r.depth < 0:
            add(ERROR, "SPT_DEPTH", bid, "SPT depth missing or negative", r.depth)
        elif bid in base.index and base[bid] + depth_tol < r.depth:
            add(WARNING, "SPT_BELOW_LOG", bid,
                "SPT deeper than the last logged layer", r.depth)
        if pd.isna(r.n_value) or r.n_value < 0:
            add(ERROR, "SPT_N", bid, "SPT N-value missing or negative", r.depth)
        if pd.notna(r.penetration_mm) and r.penetration_mm <= 0:
            add(ERROR, "SPT_PENETRATION", bid, "Penetration must be positive", r.depth)
        if pd.notna(r.refusal) and r.refusal not in (0, 1):
            add(ERROR, "SPT_REFUSAL_FLAG", bid, "Refusal flag must be 0 or 1", r.depth)

    out = pd.DataFrame(issues, columns=ISSUE_COLS)
    out["_rank"] = out["severity"].map({ERROR: 0, WARNING: 1})
    out = out.sort_values(["_rank", "borehole_id"]).drop(columns="_rank")
    return out.reset_index(drop=True)


def has_errors(issues: pd.DataFrame) -> bool:
    return bool((issues.severity == ERROR).any())
