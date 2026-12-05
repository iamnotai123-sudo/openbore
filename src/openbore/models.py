from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

BOREHOLE_COLS = ["borehole_id", "x", "y", "ground_rl", "water_table_depth",
                 "water_strike_depth", "hammer_energy_ratio"]
LAYER_COLS = ["borehole_id", "from_depth", "to_depth", "description",
              "ll", "pl", "gravel_pct", "sand_pct", "fines_pct",
              "d10", "d30", "d60", "unit_weight"]
SPT_COLS = ["borehole_id", "depth", "n_value", "penetration_mm", "refusal",
            "borehole_dia_mm", "sampler", "rod_length_m"]
_TEXT = {"borehole_id", "description", "sampler"}


def _normalise(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan if c not in _TEXT else ""
    df = df[cols]
    for c in cols:
        if c in _TEXT:
            df[c] = df[c].fillna("").astype(str).str.strip()
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.reset_index(drop=True)


@dataclass
class GroundModel:
    boreholes: pd.DataFrame
    layers: pd.DataFrame
    spt: pd.DataFrame
    crs: str = "EPSG:32643"   # UTM 43N covers Jaipur
    source: str = ""

    def __post_init__(self):
        self.boreholes = _normalise(self.boreholes, BOREHOLE_COLS)
        self.layers = _normalise(self.layers, LAYER_COLS)
        self.spt = _normalise(self.spt, SPT_COLS)

    def to_geodataframe(self):
        import geopandas as gpd
        b = self.boreholes
        return gpd.GeoDataFrame(
            b, geometry=gpd.points_from_xy(b["x"], b["y"]), crs=self.crs)

    def to_csv_folder(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.boreholes.to_csv(folder / "boreholes.csv", index=False)
        self.layers.to_csv(folder / "layers.csv", index=False)
        self.spt.to_csv(folder / "spt.csv", index=False)
