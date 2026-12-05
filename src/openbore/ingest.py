from __future__ import annotations

import tempfile

import numpy as np
import pandas as pd

from .models import GroundModel


def load_csv(boreholes, layers, spt, crs="EPSG:32643") -> GroundModel:
    return GroundModel(pd.read_csv(boreholes), pd.read_csv(layers),
                       pd.read_csv(spt), crs=crs, source="csv")


def load_excel(file, crs="EPSG:32643") -> GroundModel:
    sheets = pd.read_excel(file, sheet_name=None)
    sheets = {k.strip().lower(): v for k, v in sheets.items()}
    missing = {"boreholes", "layers", "spt"} - sheets.keys()
    if missing:
        raise ValueError(f"Excel file is missing sheets: {sorted(missing)}")
    return GroundModel(sheets["boreholes"], sheets["layers"], sheets["spt"],
                       crs=crs, source="excel")


def _ags_clean(df: pd.DataFrame, numeric: list[str]) -> pd.DataFrame:
    df = df[~df.iloc[:, 0].astype(str).isin(["UNIT", "TYPE"])].copy()
    for c in numeric:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.reset_index(drop=True)


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    return df[name] if name in df.columns else pd.Series(np.nan, index=df.index)


def load_ags4(file, crs="EPSG:32643") -> tuple[GroundModel, list]:
    from python_ags4 import AGS4
    if hasattr(file, "read"):
        data = file.read()
        data = data.encode() if isinstance(data, str) else data
        tmp = tempfile.NamedTemporaryFile(suffix=".ags", delete=False)
        tmp.write(data)
        tmp.close()
        path = tmp.name
    else:
        path = str(file)

    ags_errors = AGS4.check_file(path)
    tables, _ = AGS4.AGS4_to_dataframe(path)
    if "LOCA" not in tables:
        raise ValueError("AGS4 file has no LOCA group")

    loca = _ags_clean(tables["LOCA"], ["LOCA_NATE", "LOCA_NATN", "LOCA_GL"])
    bh = pd.DataFrame({"borehole_id": loca["LOCA_ID"], "x": _col(loca, "LOCA_NATE"),
                       "y": _col(loca, "LOCA_NATN"), "ground_rl": _col(loca, "LOCA_GL")})
    bh["water_table_depth"] = np.nan
    bh["water_strike_depth"] = np.nan
    bh["hammer_energy_ratio"] = np.nan
    if "WSTG" in tables:
        w = _ags_clean(tables["WSTG"], ["WSTG_DPTH"])
        first = w.groupby("LOCA_ID")["WSTG_DPTH"].min()
        bh["water_strike_depth"] = bh["borehole_id"].map(first)

    if "GEOL" in tables:
        geol = _ags_clean(tables["GEOL"], ["GEOL_TOP", "GEOL_BASE"])
        lay = pd.DataFrame({"borehole_id": geol["LOCA_ID"],
                            "from_depth": _col(geol, "GEOL_TOP"),
                            "to_depth": _col(geol, "GEOL_BASE"),
                            "description": _col(geol, "GEOL_DESC")})
    else:
        lay = pd.DataFrame(columns=["borehole_id", "from_depth", "to_depth", "description"])

    if "LLPL" in tables and len(lay):
        ll = _ags_clean(tables["LLPL"], ["SPEC_DPTH", "SAMP_TOP", "LLPL_LL", "LLPL_PL"])
        depth = _col(ll, "SPEC_DPTH").fillna(_col(ll, "SAMP_TOP"))
        for (_, r), d in zip(ll.iterrows(), depth):
            m = ((lay.borehole_id == r["LOCA_ID"]) & (lay.from_depth <= d)
                 & (lay.to_depth >= d))
            lay.loc[m, "ll"] = r.get("LLPL_LL")
            lay.loc[m, "pl"] = r.get("LLPL_PL")

    spt = pd.DataFrame(columns=["borehole_id", "depth", "n_value"])
    if "ISPT" in tables:
        i = _ags_clean(tables["ISPT"], ["ISPT_TOP", "ISPT_NVAL"])
        spt = pd.DataFrame({"borehole_id": i["LOCA_ID"], "depth": _col(i, "ISPT_TOP"),
                            "n_value": _col(i, "ISPT_NVAL")})
    return GroundModel(bh, lay, spt, crs=crs, source="ags4"), ags_errors
