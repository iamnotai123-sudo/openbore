from __future__ import annotations

import tempfile

import numpy as np
import pandas as pd

from .models import GroundModel

KN_PER_MG = 9.81
GRAT_KEYS = ("LOCA_ID", "SAMP_TOP", "SAMP_REF", "SAMP_TYPE", "SAMP_ID",
             "SPEC_REF", "SPEC_DPTH")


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


def _spec_depth(df: pd.DataFrame) -> pd.Series:
    return _col(df, "SPEC_DPTH").fillna(_col(df, "SAMP_TOP"))


def _layer_mask(lay: pd.DataFrame, loca, depth) -> pd.Series:
    return ((lay.borehole_id == loca) & (lay.from_depth <= depth)
            & (depth <= lay.to_depth))


def _d_at(sizes, passing, target: float) -> float:
    """Particle size (mm) at a given % passing, log-linear interpolation."""
    s = np.asarray(sizes, dtype=float)
    p = np.asarray(passing, dtype=float)
    ok = np.isfinite(s) & np.isfinite(p) & (0 < s)
    s, p = s[ok], p[ok]
    if len(s) < 2:
        return float("nan")
    order = np.argsort(s)
    s, p = s[order], p[order]
    if target < p.min() or p.max() < target:
        return float("nan")
    return float(10 ** np.interp(target, p, np.log10(s)))


def _diameter_at(hdia: pd.DataFrame, loca, depth) -> float:
    rows = hdia[(hdia["LOCA_ID"] == loca) & (depth <= hdia["HDIA_DPTH"])]
    return float(rows["HDIA_DIAM"].iloc[0]) if len(rows) else float("nan")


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

    ispt = None
    if "ISPT" in tables:
        ispt = _ags_clean(tables["ISPT"],
                          ["ISPT_TOP", "ISPT_NVAL", "ISPT_NPEN", "ISPT_ERAT"])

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
    if "WSTD" in tables and {"WSTD_NMIN", "WSTD_POST"} <= set(tables["WSTD"].columns):
        d = _ags_clean(tables["WSTD"], ["WSTD_NMIN", "WSTD_POST"])
        d = d.dropna(subset=["WSTD_POST"]).sort_values("WSTD_NMIN")
        level = d.groupby("LOCA_ID")["WSTD_POST"].last()
        bh["water_table_depth"] = bh["borehole_id"].map(level)
    if ispt is not None and "ISPT_ERAT" in ispt.columns:
        energy = ispt.groupby("LOCA_ID")["ISPT_ERAT"].mean()
        bh["hammer_energy_ratio"] = bh["borehole_id"].map(energy)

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
        depth = _spec_depth(ll)
        for (_, r), d in zip(ll.iterrows(), depth):
            m = _layer_mask(lay, r["LOCA_ID"], d)
            lay.loc[m, "ll"] = r.get("LLPL_LL")
            lay.loc[m, "pl"] = r.get("LLPL_PL")

    if "GRAG" in tables and len(lay):
        g = _ags_clean(tables["GRAG"], ["SAMP_TOP", "SPEC_DPTH", "GRAG_GRAV",
                                        "GRAG_SAND", "GRAG_FINE"])
        depth = _spec_depth(g)
        for (_, r), d in zip(g.iterrows(), depth):
            m = _layer_mask(lay, r["LOCA_ID"], d)
            lay.loc[m, "gravel_pct"] = r.get("GRAG_GRAV")
            lay.loc[m, "sand_pct"] = r.get("GRAG_SAND")
            lay.loc[m, "fines_pct"] = r.get("GRAG_FINE")

    if "GRAT" in tables and len(lay):
        grat = _ags_clean(tables["GRAT"], ["SAMP_TOP", "SPEC_DPTH",
                                           "GRAT_SIZE", "GRAT_PERP"])
        keys = [c for c in GRAT_KEYS if c in grat.columns]
        for _, grp in grat.groupby(keys, dropna=False):
            z = _spec_depth(grp).iloc[0]
            m = _layer_mask(lay, grp["LOCA_ID"].iloc[0], z)
            for name, target in (("d10", 10.0), ("d30", 30.0), ("d60", 60.0)):
                lay.loc[m, name] = _d_at(grp["GRAT_SIZE"], grp["GRAT_PERP"], target)

    if "LDEN" in tables and len(lay):
        den = _ags_clean(tables["LDEN"], ["SAMP_TOP", "SPEC_DPTH", "LDEN_BDEN"])
        depth = _spec_depth(den)
        acc: dict = {}
        for (_, r), z in zip(den.iterrows(), depth):
            val = pd.to_numeric(r.get("LDEN_BDEN"), errors="coerce")
            if pd.isna(val):
                continue
            for idx in lay.index[_layer_mask(lay, r["LOCA_ID"], z)]:
                acc.setdefault(idx, []).append(float(val) * KN_PER_MG)
        for idx, vals in acc.items():
            lay.loc[idx, "unit_weight"] = float(np.mean(vals))

    spt = pd.DataFrame(columns=["borehole_id", "depth", "n_value"])
    if ispt is not None:
        pen = _col(ispt, "ISPT_NPEN")
        nval = _col(ispt, "ISPT_NVAL")
        spt = pd.DataFrame({"borehole_id": ispt["LOCA_ID"],
                            "depth": _col(ispt, "ISPT_TOP"),
                            "n_value": nval, "penetration_mm": pen,
                            "refusal": ((pen < 450) & (50 <= nval)).astype(int)})
        if "HDIA" in tables:
            hdia = _ags_clean(tables["HDIA"], ["HDIA_DPTH", "HDIA_DIAM"])
            hdia = hdia.sort_values("HDIA_DPTH")
            spt["borehole_dia_mm"] = [_diameter_at(hdia, b, z)
                                      for b, z in zip(spt["borehole_id"], spt["depth"])]
    return GroundModel(bh, lay, spt, crs=crs, source="ags4"), ags_errors
