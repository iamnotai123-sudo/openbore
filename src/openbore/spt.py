from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

PA = 100.0
TSF = 95.76
MISSING_ER_NOTE = "Hammer energy missing; CE = 1.0 assumed (energy ratio taken as 60 %)"
CLAY_NOTE = ("Approximate SPT-based estimate for clay; confirm with laboratory "
             "tests (UU/UCS triaxial, consolidation)")

CORRECTION_INFO = {
    "CE": "ER / 60 (hammer energy ratio in percent)",
    "CB": "<=120 mm: 1.00; 150 mm: 1.05; 200 mm: 1.15",
    "CR": "<3 m: 0.75; 3-4 m: 0.80; 4-6 m: 0.85; 6-10 m: 0.95; 10-30 m: 1.00",
    "CS": "standard sampler or liner in place: 1.0; no liner: 1.1-1.3 (default 1.2)",
}

CN_INFO = {
    "liao_whitman": {
        "label": "Liao & Whitman (1986)",
        "formula": "CN = sqrt(100 / sigma'v), sigma'v in kPa, capped (default 2.0)",
        "conditions": "Normally consolidated sand; formula diverges at low stress, "
                      "hence the cap (1.7-2.0 used in practice)",
    },
    "skempton": {
        "label": "Skempton (1986)",
        "formula": "nc_medium: 200/(100+s); nc_dense: 300/(200+s); oc: 170/(70+s)",
        "conditions": "nc_medium: NC fine/medium sand, Dr 40-60 %; nc_dense: NC dense "
                      "coarse sand, Dr 60-80 %; oc: overconsolidated sand",
    },
    "peck": {
        "label": "Peck, Hanson & Thornburn (1974)",
        "formula": "CN = 0.77 log10(20 tsf / sigma'v), bounded 0.4-2.0",
        "conditions": "Sands; recommended in form by IS 2131",
    },
    "is2131": {
        "label": "IS 2131 form of Peck et al.",
        "formula": "CN = 0.77 log10(20 Pa / sigma'v), Pa = 100 kPa, bounded 0.4-2.0",
        "conditions": "Sands; single curve for all soil types",
    },
    "boulanger_idriss": {
        "label": "Boulanger & Idriss (2004)",
        "formula": "CN = (Pa/sigma'v)^m <= 1.7, m = 0.784 - 0.0768 sqrt((N1)60), "
                   "(N1)60 limited to 46; solved iteratively",
        "conditions": "Clean sand assumed (no fines adjustment); relative-density "
                      "dependent; not validated at very low stress",
    },
}


def _ok(x) -> bool:
    return x is not None and pd.notna(x)


# ---------------------------------------------------------------- N60 chain
SAMPLERS = ("standard", "liner", "no_liner")


@dataclass(frozen=True)
class N60Result:
    value: float
    ce: float
    cb: float
    cr: float
    cs: float
    notes: tuple = ()


def cb_factor(borehole_dia_mm: float):
    d = borehole_dia_mm
    if d <= 0:
        raise ValueError("borehole diameter must be positive")
    if d <= 120.0:
        return 1.0, ""
    if d <= 150.0:
        return 1.05, ""
    if d <= 200.0:
        return 1.15, ""
    return 1.15, "Borehole diameter above 200 mm is not tabulated; CB = 1.15 used"


def cr_factor(rod_length_m: float):
    length = rod_length_m
    if length <= 0:
        raise ValueError("rod length must be positive")
    if length < 3.0:
        return 0.75, ""
    if length < 4.0:
        return 0.80, ""
    if length < 6.0:
        return 0.85, ""
    if length < 10.0:
        return 0.95, ""
    if length <= 30.0:
        return 1.0, ""
    return 1.0, "Rod length above 30 m: CR may be below 1.0 (site specific); 1.0 used"


def cs_factor(sampler: str, cs_no_liner: float = 1.2) -> float:
    if not 1.1 <= cs_no_liner <= 1.3:
        raise ValueError("cs_no_liner must be between 1.1 and 1.3")
    if sampler in ("standard", "liner"):
        return 1.0
    if sampler == "no_liner":
        return cs_no_liner
    raise ValueError(f"sampler must be one of {SAMPLERS}")


def rod_length_from_depth(test_depth_m: float, stickup_m: float = 1.0) -> float:
    return test_depth_m + stickup_m


def n60_detailed(n_field, hammer_energy=None, borehole_dia_mm=None,
                 rod_length_m=None, sampler=None, cs_no_liner: float = 1.2) -> N60Result:
    """N60 = N * (ER/60) * CB * CR * CS, with a note for every assumed factor."""
    if not _ok(n_field):
        raise ValueError("n_field is missing")
    notes = []

    if _ok(hammer_energy):
        if hammer_energy <= 0 or 100.0 < hammer_energy:
            raise ValueError("hammer_energy must be a percentage in (0, 100]")
        ce = hammer_energy / 60.0
    else:
        ce = 1.0
        notes.append(MISSING_ER_NOTE)

    if _ok(borehole_dia_mm):
        cb, note = cb_factor(borehole_dia_mm)
        if note:
            notes.append(note)
    else:
        cb = 1.0
        notes.append("Borehole diameter missing; CB = 1.0 assumed")

    if _ok(rod_length_m):
        cr, note = cr_factor(rod_length_m)
        if note:
            notes.append(note)
    else:
        cr = 1.0
        notes.append("Rod length missing; CR = 1.0 assumed")

    if isinstance(sampler, str) and sampler:
        cs = cs_factor(sampler, cs_no_liner)
    else:
        cs = 1.0
        notes.append("Sampler type missing; CS = 1.0 assumed")

    value = float(n_field) * ce * cb * cr * cs
    return N60Result(value, ce, cb, cr, cs, tuple(notes))


def n60(n_field, hammer_energy=None, borehole_dia_mm=None, rod_length_m=None,
        sampler=None, cs_no_liner: float = 1.2):
    """Return (N60, notes string)."""
    res = n60_detailed(n_field, hammer_energy, borehole_dia_mm, rod_length_m,
                       sampler, cs_no_liner)
    return res.value, "; ".join(res.notes)


# ------------------------------------------------------ overburden (CN)
def cn_liao_whitman(sigma_v: float, cap: float = 2.0) -> float:
    if sigma_v <= 0:
        return cap
    return min(cap, math.sqrt(PA / sigma_v))


SKEMPTON_STATES = {
    "nc_medium": (200.0, 100.0),
    "nc_dense": (300.0, 200.0),
    "oc": (170.0, 70.0),
}


def cn_skempton(sigma_v: float, state: str = "nc_medium", cap=None) -> float:
    if state not in SKEMPTON_STATES:
        raise ValueError(f"state must be one of {tuple(SKEMPTON_STATES)}")
    a, b = SKEMPTON_STATES[state]
    cn = a / (b + max(sigma_v, 0.0))
    return cn if cap is None else min(cap, cn)


def _log_cn(ref_stress: float, sigma_v: float, cap: float, floor: float) -> float:
    if sigma_v <= 0:
        return cap
    cn = 0.77 * math.log10(ref_stress / sigma_v)
    return min(cap, max(floor, cn))


def cn_peck(sigma_v: float, cap: float = 2.0, floor: float = 0.4) -> float:
    return _log_cn(20.0 * TSF, sigma_v, cap, floor)


def cn_is2131(sigma_v: float, cap: float = 2.0, floor: float = 0.4) -> float:
    return _log_cn(20.0 * PA, sigma_v, cap, floor)


def n1_60_boulanger_idriss(n60_value: float, sigma_v: float, cap: float = 1.7):
    if n60_value <= 0:
        return 0.0, 1.0
    if sigma_v <= 0:
        return n60_value * cap, cap

    def cn_of(n1: float) -> float:
        m = 0.784 - 0.0768 * math.sqrt(min(max(n1, 0.0), 46.0))
        return min(cap, (PA / sigma_v) ** m)

    lo, hi = 0.0, cap * n60_value
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if mid - n60_value * cn_of(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    n1 = 0.5 * (lo + hi)
    return n1, n1 / n60_value


def n1_60(n60_value: float, sigma_v: float, method: str = "liao_whitman", **kw):
    """Return ((N1)60, CN) for the chosen CN formula."""
    if method == "boulanger_idriss":
        return n1_60_boulanger_idriss(n60_value, sigma_v, **kw)
    funcs = {
        "liao_whitman": cn_liao_whitman,
        "skempton": cn_skempton,
        "peck": cn_peck,
        "is2131": cn_is2131,
    }
    if method not in funcs:
        raise ValueError(f"method must be one of {tuple(CN_INFO)}")
    cn = funcs[method](sigma_v, **kw)
    return n60_value * cn, cn


def dilatancy_correction(n: float, applies: bool) -> float:
    if applies and 15.0 < n:
        return 15.0 + 0.5 * (n - 15.0)
    return n


# ------------------------------------------------------- sand correlations
def phi_hatanaka_uchida(n1_60_value: float) -> float:
    return math.sqrt(20.0 * n1_60_value) + 20.0


def phi_kulhawy_mayne(n1_60_value: float) -> float:
    return math.sqrt(15.4 * n1_60_value) + 20.0


PHI_METHODS = {
    "hatanaka_uchida": phi_hatanaka_uchida,
    "kulhawy_mayne": phi_kulhawy_mayne,
}


def phi_from_n1_60(n1_60_value: float, method: str = "hatanaka_uchida") -> float:
    if method not in PHI_METHODS:
        raise ValueError(f"method must be one of {tuple(PHI_METHODS)}")
    return PHI_METHODS[method](max(n1_60_value, 0.0))


DR_CONSTANTS = {"meyerhof_60": 60.0, "idriss_boulanger_46": 46.0}


def dr_from_n1_60(n1_60_value: float, method: str = "meyerhof_60") -> float:
    if method not in DR_CONSTANTS:
        raise ValueError(f"method must be one of {tuple(DR_CONSTANTS)}")
    dr = 100.0 * math.sqrt(max(n1_60_value, 0.0) / DR_CONSTANTS[method])
    return min(100.0, dr)


# ------------------------------------------------- shear wave velocity, clay
VS_COEFFS = {"all": (97.0, 0.314), "sand": (87.8, 0.314), "clay": (107.0, 0.274)}


def vs_imai_tonouchi(n_field: float, soil: str = "all") -> float:
    if soil not in VS_COEFFS:
        raise ValueError(f"soil must be one of {tuple(VS_COEFFS)}")
    a, b = VS_COEFFS[soil]
    return a * max(n_field, 0.0) ** b


def cu_hara(n60_value: float) -> float:
    return 29.0 * max(n60_value, 0.0) ** 0.72


def cu_terzaghi_peck(n60_value: float) -> float:
    return 6.25 * n60_value


def stroud_f1(pi: float) -> float:
    if pi <= 15.0:
        return 5.5
    if 50.0 <= pi:
        return 4.5
    return 5.5 - (pi - 15.0) * (1.0 / 35.0)


def cu_stroud(n60_value: float, pi: float) -> float:
    return stroud_f1(pi) * n60_value


def cu_from_n60(n60_value: float, method: str = "hara", pi=None) -> float:
    if method == "hara":
        return cu_hara(n60_value)
    if method == "terzaghi_peck":
        return cu_terzaghi_peck(n60_value)
    if method == "stroud":
        if not _ok(pi):
            raise ValueError("Stroud method needs the plasticity index")
        return cu_stroud(n60_value, pi)
    raise ValueError("method must be 'hara', 'terzaghi_peck' or 'stroud'")


def ucs_from_cu(cu: float) -> float:
    return 2.0 * cu


# ------------------------------------------------------- allowable pressure
@dataclass(frozen=True)
class Footing:
    shape: str = "square"
    width: float = 2.0
    length: float | None = None
    depth: float = 1.5
    settlement_mm: float = 25.0
    fos: float = 2.5

    def __post_init__(self):
        if self.shape not in ("strip", "square", "circle", "rectangle"):
            raise ValueError("shape must be strip, square, circle or rectangle")
        if self.width <= 0 or self.depth < 0 or self.settlement_mm <= 0 or self.fos <= 0:
            raise ValueError("footing dimensions and factors must be positive")
        if self.shape == "rectangle":
            if self.length is None or self.length < self.width:
                raise ValueError("rectangle needs length >= width")


def _shape_factors(f: Footing):
    if f.shape == "strip":
        return 1.0, 1.0, 1.0
    if f.shape == "square":
        return 1.3, 1.2, 0.8
    if f.shape == "circle":
        return 1.3, 1.2, 0.6
    r = f.width / f.length
    return 1.0 + 0.2 * r, 1.0 + 0.2 * r, 1.0 - 0.4 * r


def qa_sand_settlement(n_design: float, f: Footing, method: str = "bowles") -> float:
    if method == "bowles":
        narrow, wide = 19.16, 11.98
    elif method == "meyerhof":
        narrow, wide = 11.98, 7.99
    else:
        raise ValueError("method must be 'bowles' or 'meyerhof'")
    b = f.width
    kd = min(1.33, 1.0 + 0.33 * f.depth / b)
    if b <= 1.2:
        base = narrow * n_design * kd
    else:
        base = wide * n_design * ((b + 0.3) / b) ** 2 * kd
    return base * f.settlement_mm / 25.4


def qa_sand_shear(phi_deg: float, gamma: float, f: Footing, w_prime: float = 1.0) -> float:
    if phi_deg <= 0:
        raise ValueError("phi_deg must be positive")
    phi = math.radians(phi_deg)
    n_phi = math.tan(math.radians(45.0 + phi_deg / 2.0)) ** 2
    nq = math.exp(math.pi * math.tan(phi)) * n_phi
    ng = 2.0 * (nq + 1.0) * math.tan(phi)
    _, sq, sg = _shape_factors(f)
    dq = 1.0 if phi_deg < 10.0 else 1.0 + 0.1 * (f.depth / f.width) * math.sqrt(n_phi)
    q = gamma * f.depth
    qd = q * (nq - 1.0) * sq * dq + 0.5 * f.width * gamma * ng * sg * dq * w_prime
    return qd / f.fos


def qa_sand(n_design: float, phi_deg: float, gamma: float, f: Footing,
            method: str = "bowles", w_prime: float = 1.0) -> dict:
    settle = qa_sand_settlement(n_design, f, method)
    shear = qa_sand_shear(phi_deg, gamma, f, w_prime)
    return {
        "settlement": settle,
        "shear": shear,
        "allowable": min(settle, shear),
        "governing": "settlement" if settle <= shear else "shear",
    }


def qa_clay(cu: float, f: Footing, method: str = "is6403") -> float:
    sc = _shape_factors(f)[0]
    ratio = f.depth / f.width
    if method == "is6403":
        return cu * 5.14 * sc * (1.0 + 0.2 * ratio) / f.fos
    if method == "skempton":
        if f.shape in ("square", "circle"):
            nc = min(9.0, 6.0 * (1.0 + 0.2 * ratio))
        elif f.shape == "strip":
            nc = min(7.5, 5.0 * (1.0 + 0.2 * ratio))
        else:
            nc_sq = min(9.0, 6.0 * (1.0 + 0.2 * ratio))
            nc = nc_sq * (0.84 + 0.16 * f.width / f.length)
        return cu * nc / f.fos
    raise ValueError("method must be 'is6403' or 'skempton'")
