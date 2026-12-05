from __future__ import annotations

from .common import (
    Classification,
    a_line,
    coarse_name,
    coarse_prefix,
    cu_cc,
    is_tie,
    present,
    unclassified,
)

SYSTEM = "IS 1498"
FINE_NAMES = {
    "CL": "Clay of low plasticity", "CI": "Clay of medium plasticity",
    "CH": "Clay of high plasticity", "ML": "Silt of low plasticity",
    "MI": "Silt of medium plasticity", "MH": "Silt of high plasticity",
    "CL-ML": "Silty clay (boundary)",
}
ORGANIC_NOTE = "Assumed inorganic; organic soils (OL/OI/OH) need an oven-dried LL test"
TIE_NOTE = "Gravel equals sand: boundary classification between gravel and sand"


def _bands(ll: float, tol: float) -> list[str]:
    if abs(ll - 35.0) <= tol:
        return ["L", "I"]
    if abs(ll - 50.0) <= tol:
        return ["I", "H"]
    if ll < 35.0:
        return ["L"]
    if ll <= 50.0:
        return ["I"]
    return ["H"]


def fine_symbol_is(ll: float, pl: float, tol: float = 0.0):
    pi = ll - pl
    a = a_line(ll)
    if 4.0 <= pi <= 7.0 and a - tol <= pi:
        return "CL-ML", True, ()
    if abs(pi - a) <= tol and 7.0 < pi:
        kinds = ["C", "M"]
    elif a < pi and 7.0 < pi:
        kinds = ["C"]
    else:
        kinds = ["M"]
    parts = [k + b for k in kinds for b in _bands(ll, tol)]
    notes = ("Several boundary conditions apply",) if 2 < len(parts) else ()
    return "-".join(parts[:2]), 1 < len(parts), notes


def _fine_name(symbol: str) -> str:
    if symbol in FINE_NAMES:
        return FINE_NAMES[symbol]
    return " / ".join(FINE_NAMES[s] for s in symbol.split("-"))


def _fines_kind(ll: float, pl: float) -> str:
    pi = ll - pl
    if pi < 4.0 or pi < a_line(ll):
        return "M"
    if 7.0 < pi:
        return "C"
    return "MC"


def _coarse(p, fines, ll, pl, cu, cc):
    """Return (symbol or None, borderline, notes) for one gravel/sand branch."""
    cu_min = 4.0 if p == "G" else 6.0
    if fines < 5.0:
        if cu is None:
            return None, False, ("D10/D30/D60 needed for grading",)
        well = cu_min < cu and 1.0 <= cc <= 3.0
        return p + ("W" if well else "P"), False, ()
    if not present(ll, pl):
        return None, False, ("LL and PL of the fines needed",)
    kind = _fines_kind(ll, pl)
    if fines <= 12.0:
        if cu is None:
            return None, False, ("D10/D30/D60 needed for grading",)
        well = cu_min < cu and 1.0 <= cc <= 3.0
        notes = ()
        if kind == "MC":
            kind = "M"
            notes = ("PI 4-7 in the 5-12 % band treated as M, following the "
                     "example in IS 1498",)
        return f"{p}{'W' if well else 'P'}-{p}{kind}", True, notes
    if kind == "MC":
        return f"{p}M-{p}C", True, ()
    return p + kind, False, ()


def classify_is1498(gravel, sand, fines, ll, pl, d10, d30, d60,
                    boundary_tol: float = 0.0) -> Classification:
    if not present(fines):
        return unclassified(SYSTEM, "Fines percentage missing")

    if 50.0 <= fines:
        if not present(ll, pl):
            return unclassified(SYSTEM, "LL and PL needed for fine-grained soil")
        sym, border, notes = fine_symbol_is(ll, pl, boundary_tol)
        return Classification(SYSTEM, sym, _fine_name(sym), border,
                              (ORGANIC_NOTE,) + tuple(notes))

    if not present(gravel, sand):
        return unclassified(SYSTEM, "Gravel and sand percentages missing")
    cu, cc = cu_cc(d10, d30, d60)
    tie = is_tie(gravel, sand)
    prefixes = ["G", "S"] if tie else [coarse_prefix(gravel, sand)]

    results = [_coarse(p, fines, ll, pl, cu, cc) for p in prefixes]
    for sym, _, notes in results:
        if sym is None:
            return unclassified(SYSTEM, *notes)

    if not tie:
        sym, border, notes = results[0]
        return Classification(SYSTEM, sym, coarse_name(sym), border, notes)

    s1, s2 = results[0][0], results[1][0]
    plain = "-" not in s1 and "-" not in s2
    combined = f"{s1}-{s2}" if plain else f"{s1}/{s2}"
    name = f"{coarse_name(s1)} / {coarse_name(s2)}"
    notes = (TIE_NOTE,) + results[0][2] + results[1][2]
    return Classification(SYSTEM, combined, name, True, notes)
