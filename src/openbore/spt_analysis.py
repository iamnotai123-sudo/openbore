from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import spt
from .classify import classify_layers
from .models import GroundModel
from .spt import Footing

GRANULAR_GAMMA = [(4.0, 16.0), (10.0, 17.0), (30.0, 18.0), (50.0, 19.0)]
GRANULAR_GAMMA_MAX = 20.0
COHESIVE_GAMMA = [(3.0, 12.0), (6.0, 15.0), (10.0, 16.5), (17.0, 17.5), (31.0, 18.5)]
COHESIVE_GAMMA_MAX = 19.5
GAMMA_NOTE = "Unit weight estimated from N60 (Bowles-type table); upload lab value to replace"
DEFAULT_GAMMA_NOTE = "No tests in layer; default unit weight used"
REFUSAL_NOTE = "Refusal: N60 is a lower bound; correlations not computed"
REFUSAL_BOUND_NOTE = "Refusal: N taken as recorded (lower bound); results are minimum values"
UNCLASSIFIED_NOTE = "Layer not classified (e.g. rock): no correlations computed"
MISSING_LIMITS_NOTE = (
    "Not classified: LL and PL of the fines are needed{fines}. "
    "Add Atterberg limits for this layer (AGS4 LLPL group) and re-run"
)
GRAVEL_NOTE = "Sand correlations applied to gravelly soil; use with caution"
CU_METHODS = ("lowest", "hara", "terzaghi_peck", "stroud")

COLUMNS = [
    "borehole_id", "depth", "layer_symbol", "group", "refusal", "n_field",
    "ce", "cb", "cr", "cs", "n60", "gamma", "gamma_source", "sigma_v_eff",
    "below_wt", "cn", "n1_60", "dilatancy", "n_design", "phi", "dr", "vs",
    "cu_hara", "cu_terzaghi_peck", "cu_stroud", "cu_basis", "cu", "ucs",
    "qa_settlement", "qa_shear", "qa_allowable", "qa_governing", "notes",
]


@dataclass(frozen=True)
class SPTOptions:
    cn_method: str = "liao_whitman"
    cn_kwargs: dict = field(default_factory=dict)
    classification: str = "uscs"
    stress_depth_offset: float = 0.0
    rod_stickup: float = 1.0
    cs_no_liner: float = 1.2
    phi_method: str = "hatanaka_uchida"
    dr_method: str = "meyerhof_60"
    vs_soil: str = "all"
    cu_method: str = "lowest"
    qa_sand_method: str = "bowles"
    qa_clay_method: str = "is6403"
    refusal: str = "skip"
    footing: Footing = field(default_factory=Footing)
    gamma_default: float = 18.0
    gamma_water: float = 9.81


def _unclassified_note(layer) -> str:
    """Explain why a layer is unclassified; prompt for LL/PL when that is the cause."""
    if layer is not None:
        reason = layer.get("class_note")
        if isinstance(reason, str) and "LL and PL" in reason:
            fines = layer.get("fines_pct")
            detail = f" (fines {fines:.0f}%)" if pd.notna(fines) else ""
            return MISSING_LIMITS_NOTE.format(fines=detail)
    return UNCLASSIFIED_NOTE


def soil_group(symbol) -> str:
    if not isinstance(symbol, str) or not symbol:
        return "unclassified"
    first = symbol[0]
    if first in "GS":
        return "granular"
    if first == "M":
        return "silt"
    if first == "C":
        return "clay"
    return "unclassified"


def estimate_unit_weight(n60_value: float, group: str) -> float:
    if group in ("silt", "clay"):
        table, top = COHESIVE_GAMMA, COHESIVE_GAMMA_MAX
    else:
        table, top = GRANULAR_GAMMA, GRANULAR_GAMMA_MAX
    for limit, value in table:
        if n60_value < limit:
            return value
    return top


def _cu_estimates(n60_value: float, pi) -> dict:
    est = {"hara": spt.cu_hara(n60_value),
           "terzaghi_peck": spt.cu_terzaghi_peck(n60_value)}
    if pd.notna(pi):
        est["stroud"] = spt.cu_stroud(n60_value, float(pi))
    return est


def total_stress(z: float, segments, default_gamma: float):
    total, cursor, used_default = 0.0, 0.0, False
    for top, bottom, gamma in segments:
        if z <= cursor:
            break
        if cursor < top:
            stop = min(top, z)
            total += (stop - cursor) * default_gamma
            used_default = True
            cursor = stop
            if z <= cursor:
                break
        end = min(bottom, z)
        if cursor < end:
            total += (end - cursor) * gamma
            cursor = end
    if cursor < z:
        total += (z - cursor) * default_gamma
        used_default = True
    return total, used_default


def _layer_of(lay: pd.DataFrame, depth: float):
    for idx, r in lay.iterrows():
        if r["from_depth"] <= depth < r["to_depth"]:
            return idx
    if len(lay) and depth == lay["to_depth"].iloc[-1]:
        return lay.index[-1]
    return None


def _dilatancy(below: bool, n_prime: float, fines, d60):
    if not below or not (15.0 < n_prime):
        return False, ""
    if (pd.notna(fines) and 12.0 <= fines) or (pd.notna(d60) and d60 < 0.425):
        return True, ""
    if pd.isna(fines) and pd.isna(d60):
        return False, "Fines and D60 missing; dilatancy check not possible"
    return False, ""


def _water_depth(bh):
    if pd.notna(bh["water_table_depth"]):
        return float(bh["water_table_depth"]), ""
    if pd.notna(bh["water_strike_depth"]):
        return float(bh["water_strike_depth"]), "Water table missing; water strike depth used"
    return None, "Water table missing; assumed absent (dry)"


def analyse_spt(model: GroundModel, options: SPTOptions | None = None) -> pd.DataFrame:
    opt = options or SPTOptions()
    if opt.refusal not in ("skip", "lower_bound"):
        raise ValueError("refusal must be 'skip' or 'lower_bound'")
    if opt.cn_method not in spt.CN_INFO:
        raise ValueError(f"cn_method must be one of {tuple(spt.CN_INFO)}")
    if opt.vs_soil not in ("all", "sand", "clay", "auto"):
        raise ValueError("vs_soil must be 'all', 'sand', 'clay' or 'auto'")
    if opt.cu_method not in CU_METHODS:
        raise ValueError(f"cu_method must be one of {CU_METHODS}")

    layers = model.layers.reset_index(drop=True)
    cls = classify_layers(layers, opt.classification)
    layers = layers.assign(symbol=cls["symbol"].to_numpy(),
                           class_note=cls["notes"].to_numpy())
    layers["group"] = [soil_group(s) for s in layers["symbol"]]
    rows = []

    for bid, tests in model.spt.groupby("borehole_id", sort=False):
        bh_df = model.boreholes[model.boreholes["borehole_id"] == bid]
        if bh_df.empty:
            for _, t in tests.iterrows():
                rows.append({"borehole_id": bid, "depth": t["depth"],
                             "notes": "Borehole not found in boreholes table"})
            continue
        bh = bh_df.iloc[0]
        zw, wt_note = _water_depth(bh)
        lay = layers[layers["borehole_id"] == bid].sort_values("from_depth")

        prelim = []
        for _, t in tests.iterrows():
            if pd.isna(t["n_value"]) or pd.isna(t["depth"]):
                rows.append({"borehole_id": bid, "depth": t["depth"],
                             "notes": "N value or depth missing"})
                continue
            notes = []
            if pd.notna(t["rod_length_m"]):
                rod = float(t["rod_length_m"])
            else:
                rod = spt.rod_length_from_depth(float(t["depth"]), opt.rod_stickup)
                notes.append(f"Rod length assumed = depth + {opt.rod_stickup:g} m")
            res = spt.n60_detailed(t["n_value"], bh["hammer_energy_ratio"],
                                   t["borehole_dia_mm"], rod, t["sampler"],
                                   opt.cs_no_liner)
            notes.extend(res.notes)
            prelim.append({"t": t, "res": res, "notes": notes,
                           "layer": _layer_of(lay, float(t["depth"]))})

        gammas = {}
        for idx, r in lay.iterrows():
            if pd.notna(r["unit_weight"]) and 0 < r["unit_weight"]:
                gammas[idx] = (float(r["unit_weight"]), "uploaded", "")
                continue
            mine = [p for p in prelim if p["layer"] == idx]
            normal = [p for p in mine if int(p["t"]["refusal"] or 0) == 0]
            use = normal if normal else mine
            if use:
                mean_n = sum(p["res"].value for p in use) / len(use)
                gammas[idx] = (estimate_unit_weight(mean_n, r["group"]),
                               "estimated", GAMMA_NOTE)
            else:
                gammas[idx] = (opt.gamma_default, "default", DEFAULT_GAMMA_NOTE)

        segments = [(r["from_depth"], r["to_depth"], gammas[idx][0])
                    for idx, r in lay.iterrows()
                    if pd.notna(r["from_depth"]) and pd.notna(r["to_depth"])]

        for p in prelim:
            t, res, notes, li = p["t"], p["res"], p["notes"], p["layer"]
            depth = float(t["depth"])
            if wt_note:
                notes.append(wt_note)
            row = dict.fromkeys(COLUMNS)
            row.update(borehole_id=bid, depth=depth, refusal=int(t["refusal"] or 0),
                       n_field=float(t["n_value"]), ce=res.ce, cb=res.cb, cr=res.cr,
                       cs=res.cs, n60=res.value)

            if li is None:
                group, symbol = "unclassified", None
                gamma, gsrc, gnote = opt.gamma_default, "default", ""
                notes.append("Test depth outside any layer")
            else:
                group, symbol = lay.loc[li, "group"], lay.loc[li, "symbol"]
                gamma, gsrc, gnote = gammas[li]
            if gnote:
                notes.append(gnote)

            z = depth + opt.stress_depth_offset
            total, used_default = total_stress(z, segments, opt.gamma_default)
            if used_default:
                notes.append("Part of the profile not covered by layers; default unit weight used")
            below = zw is not None and zw <= z
            pore = opt.gamma_water * (z - zw) if below else 0.0
            sigma = max(total - pore, 0.0)
            row.update(layer_symbol=symbol, group=group, gamma=gamma,
                       gamma_source=gsrc, sigma_v_eff=sigma, below_wt=bool(below),
                       dilatancy=False)

            is_refusal = row["refusal"] == 1
            if is_refusal:
                notes.append(REFUSAL_NOTE if opt.refusal == "skip" else REFUSAL_BOUND_NOTE)
            if group == "unclassified":
                notes.append(_unclassified_note(None if li is None else lay.loc[li]))

            run = group != "unclassified" and not (is_refusal and opt.refusal == "skip")
            if run:
                fines = lay.loc[li, "fines_pct"]
                d60 = lay.loc[li, "d60"]
                f = opt.footing
                in_zone = f.depth <= depth <= f.depth + 2.0 * f.width
                if group == "granular":
                    n1, cn = spt.n1_60(res.value, sigma, opt.cn_method, **opt.cn_kwargs)
                    flag, dnote = _dilatancy(below, n1, fines, d60)
                    if dnote:
                        notes.append(dnote)
                    n1_d = spt.dilatancy_correction(n1, flag)
                    n60_d = spt.dilatancy_correction(res.value, flag)
                    phi = spt.phi_from_n1_60(n1_d, opt.phi_method)
                    if n1_d < 1.0 or 50.0 < n1_d:
                        notes.append("(N1)60 outside 1-50: phi correlation extrapolated")
                    if isinstance(symbol, str) and symbol[0] == "G":
                        notes.append(GRAVEL_NOTE)
                    vs_soil = "sand" if opt.vs_soil == "auto" else opt.vs_soil
                    row.update(cn=cn, n1_60=n1, dilatancy=flag, n_design=n1_d, phi=phi,
                               dr=spt.dr_from_n1_60(n1_d, opt.dr_method),
                               vs=spt.vs_imai_tonouchi(row["n_field"], vs_soil))
                    if in_zone:
                        q = spt.qa_sand(n60_d, phi, gamma, f, opt.qa_sand_method)
                        row.update(qa_settlement=q["settlement"], qa_shear=q["shear"],
                                   qa_allowable=q["allowable"], qa_governing=q["governing"])
                else:
                    flag = False
                    if group == "silt":
                        flag, dnote = _dilatancy(below, res.value, fines, d60)
                        if dnote:
                            notes.append(dnote)
                    n60_d = spt.dilatancy_correction(res.value, flag)
                    pi = lay.loc[li, "ll"] - lay.loc[li, "pl"]
                    vs_soil = "clay" if opt.vs_soil == "auto" else opt.vs_soil
                    est = _cu_estimates(n60_d, pi)
                    nan = float("nan")
                    row.update(cu_hara=est["hara"],
                               cu_terzaghi_peck=est["terzaghi_peck"],
                               cu_stroud=est.get("stroud", nan))
                    cu, basis = None, None
                    if opt.cu_method == "lowest":
                        basis = min(est, key=est.get)
                        cu = est[basis]
                        if "stroud" not in est:
                            notes.append("PI missing; Stroud not available, lowest of "
                                         "the other two methods used")
                    elif opt.cu_method in est:
                        basis, cu = opt.cu_method, est[opt.cu_method]
                    else:
                        notes.append("PI missing; Stroud cu not computed")
                    row.update(dilatancy=flag, n_design=n60_d,
                               vs=spt.vs_imai_tonouchi(row["n_field"], vs_soil))
                    if cu is not None:
                        row.update(cu=cu, cu_basis=basis, ucs=spt.ucs_from_cu(cu))
                        if in_zone:
                            row["qa_allowable"] = spt.qa_clay(cu, f, opt.qa_clay_method)
                            row["qa_governing"] = "bearing (undrained)"
                    notes.append(spt.CLAY_NOTE)

            row["notes"] = "; ".join(dict.fromkeys(notes))
            rows.append(row)

    return pd.DataFrame(rows, columns=COLUMNS)
