import numpy as np
import pandas as pd
from pyproj import Transformer

from .models import GroundModel

TOTAL_DEPTH = 12.0
FINE_SAND_BASE = 10.4

BH_DIA = [100, 100, 150, 100, np.nan, 150]
BH_SAMPLER = ["standard", "standard", "no_liner", "standard", np.nan, "standard"]
N_WITH_LAB_UNIT_WEIGHT = 3
N_WITH_ROD_LENGTH = 2

SILTY_SAND = dict(ll=24, pl=21, gravel_pct=5, sand_pct=70, fines_pct=25,
                  d10=0.01, d30=0.08, d60=0.30)
LEAN_CLAY = dict(ll=42, pl=20, gravel_pct=0, sand_pct=15, fines_pct=85)
FINE_SAND = dict(ll=22, pl=20, gravel_pct=2, sand_pct=80, fines_pct=18,
                 d10=0.008, d30=0.07, d60=0.18)


def generate(seed: int = 42, n_boreholes: int = 6, spacing: float = 60.0,
             inject_errors: bool = False) -> GroundModel:
    rng = np.random.default_rng(seed)
    e0, n0 = Transformer.from_crs("EPSG:4326", "EPSG:32643",
                                  always_xy=True).transform(75.79, 26.91)
    ang = np.deg2rad(20)
    bh_rows, lay_rows, spt_rows = [], [], []

    for i in range(n_boreholes):
        bid = f"BH{i + 1:02d}"
        d = i * spacing
        wt = round(float(rng.uniform(6.5, 8.0)), 1)
        bh_rows.append(dict(
            borehole_id=bid, x=round(e0 + d * np.cos(ang), 2),
            y=round(n0 + d * np.sin(ang), 2),
            ground_rl=round(432.0 - 0.4 * i + rng.normal(0, 0.15), 2),
            water_table_depth=wt,
            water_strike_depth=round(wt + float(rng.uniform(0.0, 0.3)), 1),
            hammer_energy_ratio=60.0))

        t1 = round(float(rng.uniform(1.8, 3.5)), 1)
        has_clay = i not in (2, 3)
        t2 = round(t1 + float(rng.uniform(2.0, 4.5)), 1) if has_clay else t1

        layers = [(0.0, t1, "Silty SAND, brown, medium dense", SILTY_SAND, "sand", 17.5)]
        if has_clay:
            layers.append((t1, t2, "Lean CLAY with sand, grey-brown, stiff",
                           LEAN_CLAY, "clay", 18.8))
        layers.append((t2, FINE_SAND_BASE,
                       "Silty fine SAND, grey, medium dense to dense, saturated",
                       FINE_SAND, "sand", 19.0))
        layers.append((FINE_SAND_BASE, TOTAL_DEPTH, "Weathered SANDSTONE, very dense",
                       {}, "rock", 22.0))

        lab = i < N_WITH_LAB_UNIT_WEIGHT
        for top, base, desc, props, _kind, uw in layers:
            row = dict(borehole_id=bid, from_depth=top, to_depth=base,
                       description=desc, **props)
            if lab:
                row["unit_weight"] = uw
            lay_rows.append(row)

        dia = BH_DIA[i % len(BH_DIA)]
        sampler = BH_SAMPLER[i % len(BH_SAMPLER)]
        for depth in np.arange(1.5, TOTAL_DEPTH + 0.01, 1.5):
            kind = next(k for t, b, _d, _p, k, _u in layers if t <= depth <= b)
            if kind == "rock":
                n, pen, ref = 50, int(rng.integers(40, 120)), 1
            else:
                base_n = 6 + 2.5 * depth if kind == "sand" else 4 + 1.5 * depth
                n = int(min(45, max(2, round(base_n + rng.normal(0, 1.5)))))
                pen, ref = 450, 0
            rod = round(float(depth) + 1.0, 1) if i < N_WITH_ROD_LENGTH else np.nan
            spt_rows.append(dict(borehole_id=bid, depth=round(float(depth), 1),
                                 n_value=n, penetration_mm=pen, refusal=ref,
                                 borehole_dia_mm=dia, sampler=sampler,
                                 rod_length_m=rod))

    model = GroundModel(pd.DataFrame(bh_rows), pd.DataFrame(lay_rows),
                        pd.DataFrame(spt_rows), source="synthetic")

    if inject_errors:
        lay, bh = model.layers, model.boreholes
        lay.loc[lay.index[lay.borehole_id == "BH02"][0], ["ll", "pl"]] = [18.0, 26.0]
        lay.loc[lay.index[lay.borehole_id == "BH04"][0], "fines_pct"] = 60.0
        lay.loc[lay.index[lay.borehole_id == "BH05"][1], "from_depth"] -= 0.8
        bh.loc[bh.borehole_id == "BH06", "water_table_depth"] = np.nan
        bh.loc[bh.borehole_id == "BH03", "hammer_energy_ratio"] = np.nan
    return model
