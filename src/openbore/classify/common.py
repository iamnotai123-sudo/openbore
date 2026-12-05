from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

TIE_TOL = 1e-9
GRADING_WORD = {"W": "well-graded", "P": "poorly graded"}
FINES_WORD = {"M": "silt", "C": "clay"}
SINGLE_ADJ = {"W": "well-graded", "P": "poorly graded", "M": "silty", "C": "clayey"}


@dataclass(frozen=True)
class Classification:
    system: str
    symbol: str | None
    name: str
    borderline: bool = False
    notes: tuple = ()


def unclassified(system: str, *notes: str) -> Classification:
    return Classification(system, None, "Not classified", False, tuple(notes))


def present(*values) -> bool:
    return all(pd.notna(v) for v in values)


def a_line(ll: float) -> float:
    return 0.73 * (ll - 20.0)


def cu_cc(d10, d30, d60):
    if not present(d10, d30, d60):
        return None, None
    if d10 <= 0 or d30 <= 0 or d60 <= 0:
        return None, None
    return d60 / d10, d30 ** 2 / (d10 * d60)


def is_tie(gravel: float, sand: float) -> bool:
    return abs(gravel - sand) <= TIE_TOL


def coarse_prefix(gravel: float, sand: float, tie_rule: str = "gravel") -> str:
    if tie_rule not in ("gravel", "sand"):
        raise ValueError("tie_rule must be 'gravel' or 'sand'")
    if is_tie(gravel, sand):
        return "G" if tie_rule == "gravel" else "S"
    return "G" if sand < gravel else "S"


def _capitalise(text: str) -> str:
    return text[0].upper() + text[1:]


def _cobbles(name: str) -> str:
    joiner = " and " if " with " in name else " with "
    return name + joiner + "cobbles or boulders"


def coarse_name(symbol: str, other_pct=None, cobbles: bool = False) -> str:
    """Group name. other_pct = % sand for gravels, % gravel for sands (whole sample)."""
    kind, other = ("gravel", "sand") if symbol[0] == "G" else ("sand", "gravel")
    has_other = present(other_pct) and 15.0 <= other_pct if other_pct is not None else False
    if "-" not in symbol:
        name = f"{SINGLE_ADJ[symbol[1]]} {kind}"
        if has_other:
            name += f" with {other}"
    else:
        first, second = symbol.split("-")
        if first[1] in "WP":
            name = f"{GRADING_WORD[first[1]]} {kind} with {FINES_WORD[second[1]]}"
            if has_other:
                name += f" and {other}"
        else:
            name = f"silty, clayey {kind}"
            if has_other:
                name += f" with {other}"
    if cobbles:
        name = _cobbles(name)
    return _capitalise(name)


def fine_name(base: str, fines: float, sand, gravel, cobbles: bool = False):
    """ASTM D2487 fine-grained group name with sand/gravel modifiers."""
    notes: list[str] = []
    name = base.lower()
    plus200 = 100.0 - fines
    if 15.0 <= plus200:
        if not present(sand, gravel):
            notes.append("Sand/gravel split missing; 'with/sandy/gravelly' modifier omitted")
        else:
            if is_tie(gravel, sand):
                notes.append("Sand equals gravel; sand taken as predominant")
            sandy = gravel <= sand
            if plus200 < 30.0:
                name += " with sand" if sandy else " with gravel"
            else:
                name = ("sandy " if sandy else "gravelly ") + name
    if cobbles:
        name = _cobbles(name)
    return _capitalise(name), tuple(notes)
