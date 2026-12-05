from __future__ import annotations

from .common import (
    Classification,
    a_line,
    coarse_name,
    coarse_prefix,
    cu_cc,
    fine_name,
    is_tie,
    present,
    unclassified,
)

SYSTEM = "USCS"
FINE_BASE = {
    "CL": "Lean clay", "CH": "Fat clay", "ML": "Silt",
    "MH": "Elastic silt", "CL-ML": "Silty clay",
}
ORGANIC_NOTE = "Assumed inorganic; organic soils (OL/OH) need an oven-dried LL test"
TIE_NOTE = ("Gravel equals sand: '{rule}' used (tie_rule). ASTM D2487-17 Table 1 "
            "places exactly 50 % in sand")


def fine_symbol(ll: float, pl: float) -> str:
    pi = ll - pl
    above = a_line(ll) <= pi
    high = 50.0 <= ll
    if above and 7.0 < pi:
        return "CH" if high else "CL"
    if above and 4.0 <= pi:
        return "CL-ML"
    return "MH" if high else "ML"


def classify_uscs(gravel, sand, fines, ll, pl, d10, d30, d60,
                  tie_rule: str = "gravel", cobbles: bool = False) -> Classification:
    if not present(fines):
        return unclassified(SYSTEM, "Fines percentage missing")

    if 50.0 <= fines:
        if not present(ll, pl):
            return unclassified(SYSTEM, "LL and PL needed for fine-grained soil")
        sym = fine_symbol(ll, pl)
        name, name_notes = fine_name(FINE_BASE[sym], fines, sand, gravel, cobbles)
        return Classification(SYSTEM, sym, name, sym == "CL-ML",
                              (ORGANIC_NOTE,) + name_notes)

    if not present(gravel, sand):
        return unclassified(SYSTEM, "Gravel and sand percentages missing")
    p = coarse_prefix(gravel, sand, tie_rule)
    notes = [TIE_NOTE.format(rule=tie_rule)] if is_tie(gravel, sand) else []
    other = sand if p == "G" else gravel
    cu, cc = cu_cc(d10, d30, d60)
    cu_min = 4.0 if p == "G" else 6.0

    def done(sym, border, extra=()):
        return Classification(SYSTEM, sym, coarse_name(sym, other, cobbles), border,
                              tuple(notes) + tuple(extra))

    if fines < 5.0:
        if cu is None:
            return unclassified(SYSTEM, "D10/D30/D60 needed for grading")
        well = cu_min <= cu and 1.0 <= cc <= 3.0
        return done(p + ("W" if well else "P"), False)

    if not present(ll, pl):
        return unclassified(SYSTEM, "LL and PL of the fines needed")
    fs = fine_symbol(ll, pl)

    if fines <= 12.0:
        if cu is None:
            return unclassified(SYSTEM, "D10/D30/D60 needed for grading")
        well = cu_min <= cu and 1.0 <= cc <= 3.0
        extra = ()
        if fs == "CL-ML":
            extra = ("Fines plot as CL-ML in the 5-12 % band; clay (C) assumed. "
                     "Verify against ASTM D2487",)
        letter = "M" if fs in ("ML", "MH") else "C"
        return done(f"{p}{'W' if well else 'P'}-{p}{letter}", True, extra)

    if fs == "CL-ML":
        return done(f"{p}C-{p}M", True)
    return done(p + ("M" if fs in ("ML", "MH") else "C"), False)
