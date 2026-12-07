"""PDF report: cover, summary, plan, cross-section, one page per borehole, appendix."""
from __future__ import annotations

import inspect
import io
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepInFrame,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from openbore.plan_map import plot_plan_map
from openbore.plots import borehole_log, cross_section

FONT, FONT_B = "DejaVuSans", "DejaVuSans-Bold"
HEX = colors.HexColor
NAVY, GRID, ZEBRA = HEX("#1f3a5f"), HEX("#b8c0cc"), HEX("#f1f4f8")
DASH = "\u2013"

_MODEL = {"model", "gm", "ground_model"}
_SPT = {"spt_results", "spt_result", "spt_df", "results", "analysis", "spt_analysis", "spt"}
_ID = {"borehole_id", "bid", "bh_id", "bh", "borehole", "hole", "hole_id"}
_IDS = {"borehole_ids", "ids", "boreholes", "bh_ids", "order", "holes"}

DISCLAIMER = (
    "Preliminary, SPT-based estimates for screening only. Confirm with laboratory testing "
    "and engineering judgement before any design use."
)


def _register_fonts():
    if FONT in pdfmetrics.getRegisteredFontNames():
        return
    base = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont(FONT, str(base / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont(FONT_B, str(base / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFontFamily(FONT, normal=FONT, bold=FONT_B, italic=FONT, boldItalic=FONT_B)


def _styles():
    def ps(name, size, lead=None, font=FONT, **kw):
        return ParagraphStyle(name, fontName=font, fontSize=size, leading=lead or size * 1.25, **kw)

    return {
        "title": ps("title", 28, font=FONT_B, textColor=NAVY),
        "sub": ps("sub", 13, textColor=HEX("#444444")),
        "h2": ps("h2", 11, font=FONT_B, textColor=NAVY, spaceAfter=3),
        "body": ps("body", 8),
        "small": ps("small", 6.8),
        "tiny": ps("tiny", 5.8, textColor=HEX("#333333")),
        "cell": ps("cell", 6.3, lead=7.4),
        "bar": ps("bar", 15, font=FONT_B, textColor=colors.white),
        "bar_r": ps("bar_r", 8, textColor=colors.white, alignment=2),
        "banner": ps("banner", 11, font=FONT_B, textColor=colors.white, alignment=1),
    }


def _f(v, nd=1):
    if isinstance(v, (bool, np.bool_)):
        return "Y" if v else DASH
    try:
        if v is None or pd.isna(v):
            return DASH
    except (TypeError, ValueError):
        pass
    if isinstance(v, str):
        return v if v else DASH
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def _p(text, style):
    return Paragraph(escape(str(text)), style)


def _rich(text, style):
    return Paragraph(str(text), style)


def _tbl(data, widths, header=True, font=6.5, zebra=True):
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [
        ("FONTNAME", (0, 0), (-1, -1), FONT),
        ("FONTSIZE", (0, 0), (-1, -1), font),
        ("GRID", (0, 0), (-1, -1), 0.25, GRID),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.1),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.1),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
    ]
    if header:
        st += [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), FONT_B),
        ]
    if zebra:
        st.append(("ROWBACKGROUNDS", (0, 1 if header else 0), (-1, -1), [colors.white, ZEBRA]))
    t.setStyle(TableStyle(st))
    return t


def _kv(rows, widths):
    t = _tbl(rows, widths, header=False, font=6.8)
    t.setStyle(TableStyle([("FONTNAME", (0, 0), (0, -1), FONT_B), ("BACKGROUND", (0, 0), (0, -1), ZEBRA)]))
    return t


def _find_fn(module, preferred):
    for name in preferred:
        fn = getattr(module, name, None)
        if callable(fn):
            return fn
    for n, fn in inspect.getmembers(module, inspect.isfunction):
        if fn.__module__ == module.__name__ and n.startswith(("plot", "draw", "make", "render")):
            return fn
    raise ImportError(f"No plotting function found in {module.__name__}")


def _call_fig(fn, model, spt, bid=None, all_ids=None):
    sig = inspect.signature(fn)
    kwargs = {}
    for i, (name, p) in enumerate(sig.parameters.items()):
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        required = p.default is inspect.Parameter.empty
        if name in _MODEL or (i == 0 and name not in _ID | _SPT | _IDS):
            kwargs[name] = model
        elif name in _SPT:
            kwargs[name] = spt
        elif name in _ID and bid is not None:
            kwargs[name] = bid
        elif name in _IDS and (required or all_ids is not None):
            kwargs[name] = all_ids
        elif required:
            raise TypeError(f"Cannot map required parameter {name!r} of {fn.__name__}{sig}")
    res = fn(**kwargs)
    fig = res[0] if isinstance(res, tuple) else res
    if fig is not None and not hasattr(fig, "savefig") and hasattr(fig, "get_figure"):
        fig = fig.get_figure()
    if fig is None or not hasattr(fig, "savefig"):
        fig = plt.gcf()
    return fig


def _png(fig, dpi=200):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _img(buf, max_w, max_h):
    iw, ih = ImageReader(buf).getSize()
    buf.seek(0)
    s = min(max_w / iw, max_h / ih)
    return Image(buf, width=iw * s, height=ih * s)


def _locator_png(bhs, bid):
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    other = bhs[bhs["borehole_id"] != bid]
    this = bhs[bhs["borehole_id"] == bid]
    ax.scatter(other["x"], other["y"], s=20, c="lightgrey", edgecolor="grey", zorder=2)
    ax.scatter(this["x"], this["y"], s=75, c="crimson", edgecolor="k", zorder=3)
    for r in bhs.itertuples():
        ax.annotate(str(r.borehole_id), (r.x, r.y), xytext=(4, 4), textcoords="offset points", fontsize=6)
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.25)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.annotate("N", xy=(0.95, 0.93), xytext=(0.95, 0.68), xycoords="axes fraction",
                textcoords="axes fraction", ha="center", fontsize=7,
                arrowprops=dict(arrowstyle="-|>", lw=1))
    ax.set_title("Location within borehole group (plan)", fontsize=7)
    return _png(fig, 220)


def _classify(layers):
    from openbore.classify.api import classify_layers

    out = {"uscs": classify_layers(layers, "uscs").reset_index(drop=True), "is": None}
    for name in ("is1498", "is", "IS1498"):
        try:
            out["is"] = classify_layers(layers, name).reset_index(drop=True)
            break
        except ValueError:
            continue
    return out


def _lookup(layers, cls_df):
    out = {}
    if cls_df is None:
        return out
    lay = layers.reset_index(drop=True)
    for i, r in lay.iterrows():
        c = cls_df.iloc[i]
        key = (str(r["borehole_id"]), round(float(r["from_depth"]), 3), round(float(r["to_depth"]), 3))
        out[key] = (c.get("symbol"), c.get("name"), bool(c.get("borderline", False)))
    return out


SPT_COLS = [
    ("depth", "Depth\n(m)", 1),
    ("layer_symbol", "Layer", None),
    ("n_field", "N", 0),
    ("n60", "N60", 1),
    ("n1_60", "(N1)60", 1),
    ("n_design", "N\ndesign", 1),
    ("phi", "\u03c6\n(\u00b0)", 1),
    ("dr", "Dr", 2),
    ("cu", "cu\n(kPa)", 0),
    ("cu_basis", "cu\nbasis", None),
    ("vs", "Vs\n(m/s)", 0),
    ("sigma_v_eff", "\u03c3'v\n(kPa)", 0),
    ("gamma", "\u03b3\n(kN/m\u00b3)", 1),
    ("gamma_source", "\u03b3\nsource", None),
    ("below_wt", "Below\nWT", None),
    ("dilatancy", "Dil.\nflag", None),
    ("qa_allowable", "qa allow.\n(kPa)", 0),
    ("qa_governing", "qa\ngoverns", None),
]
_ALWAYS = {"depth", "n_field"}
_BOOL = {"below_wt", "dilatancy"}


def _keep_col(df, key):
    if key not in df.columns:
        return False
    if key in _ALWAYS:
        return True
    s = df[key]
    if key in _BOOL:
        return bool(s.fillna(False).astype(bool).any())
    return bool(s.notna().any())


def _cellstr(c):
    return c.getPlainText() if hasattr(c, "getPlainText") else str(c)


def _spt_block(sp, S, width):
    if sp.empty:
        return [_p("No SPT results for this borehole.", S["small"])]
    cols = [c for c in SPT_COLS if _keep_col(sp, c[0])]
    notes_map, rows = {}, []
    for r in sp.itertuples(index=False):
        d = r._asdict()
        ref = ""
        note = d.get("notes")
        if isinstance(note, str) and note.strip():
            parts = [x.strip() for x in note.split(";") if x.strip()]
            ref = ",".join(str(notes_map.setdefault(x, len(notes_map) + 1)) for x in parts)
        row = []
        for key, _h, nd in cols:
            v = d.get(key)
            if key == "n_field":
                txt = _f(v, 0) + ("*" if d.get("refusal") in (1, True) else "")
            else:
                txt = _f(v, nd if nd is not None else 0)
            if key != "n_field" and len(txt) > 5 and any(ch.isalpha() for ch in txt):
                txt = _p(txt, S["cell"])
            row.append(txt)
        row.append(ref or DASH)
        rows.append(row)
    header = [c[1] for c in cols] + ["Note"]
    def _weight(i):
        words = _cellstr(header[i]).split() + [x for r in rows for x in _cellstr(r[i]).split()]
        return max(4, min(11, max(len(x) for x in words)))

    weights = [_weight(i) for i in range(len(header))]
    widths = [width * x / sum(weights) for x in weights]
    tbl = _tbl([header] + rows, widths, font=6.3)
    out = [tbl]
    if notes_map:
        out.append(Spacer(1, 3))
        out.append(_p("   ".join(f"[{n}] {t}." for t, n in notes_map.items()), S["tiny"]))
    out.append(Spacer(1, 2))
    out.append(_p(
        "* refusal (N of 50 or more for less than 450 mm penetration). N design = (N1)60 for "
        "granular layers and N60 for cohesive layers. cu design = lowest of the methods listed "
        "in the basis column.", S["tiny"]))
    return out


def _layers_block(lay, bid, us, isl, S, width):
    header = ["Depth (m)", "Thick.\n(m)", "Description", "USCS", "USCS name", "IS 1498",
              "IS 1498 name", "G / S / F\n(%)", "LL / PL / PI", "\u03b3\n(kN/m\u00b3)"]
    rows, star = [], False
    for r in lay.itertuples():
        key = (str(bid), round(float(r.from_depth), 3), round(float(r.to_depth), 3))
        u = us.get(key, (None, None, False))
        i = isl.get(key, (None, None, False))
        star = star or u[2] or i[2]
        gsf = "/".join(_f(getattr(r, c, np.nan), 0) for c in ("gravel_pct", "sand_pct", "fines_pct"))
        ll, pl = getattr(r, "ll", np.nan), getattr(r, "pl", np.nan)
        pi = ll - pl if pd.notna(ll) and pd.notna(pl) else np.nan
        rows.append([
            f"{r.from_depth:.1f}\u2013{r.to_depth:.1f}",
            f"{r.to_depth - r.from_depth:.1f}",
            _p(r.description, S["cell"]),
            _f(u[0]) + ("*" if u[2] else ""),
            _p(_f(u[1]), S["cell"]),
            _f(i[0]) + ("*" if i[2] else ""),
            _p(_f(i[1]), S["cell"]),
            DASH if gsf == "/".join([DASH] * 3) else gsf,
            f"{_f(ll, 0)}/{_f(pl, 0)}/{_f(pi, 0)}",
            _f(getattr(r, "unit_weight", np.nan), 1),
        ])
    fixed = [48, 30, 0, 34, 92, 38, 92, 56, 60, 36]
    fixed[2] = width - sum(fixed)
    out = [_tbl([header] + rows, fixed, font=6.3)]
    if star:
        out.append(_p("* borderline classification. Grain-size and plasticity data are laboratory "
                      "values where present; rock layers are not classified as soil.", S["tiny"]))
    return out


def _hole_page(bid, model, spt, cls, issues, bhs, depths, fig_log, S, AW):
    r = bhs[bhs["borehole_id"] == bid].iloc[0]
    lay = model.layers[model.layers["borehole_id"] == bid].sort_values("from_depth")
    sp = spt[spt["borehole_id"] == bid].sort_values("depth") if "borehole_id" in spt else spt.iloc[0:0]
    total = depths.get(bid, np.nan)
    wt = r.get("water_table_depth", np.nan)
    gl = r["ground_rl"]

    bar = Table(
        [[_p(f"Borehole {bid}", S["bar"]),
          _p(f"E {r['x']:.1f}   N {r['y']:.1f}   |   Ground RL {gl:.2f} m   |   "
             f"Depth {_f(total)} m", S["bar_r"])]],
        colWidths=[AW * 0.4, AW * 0.6],
    )
    bar.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY),
                             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                             ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))

    n_ref = int((sp["refusal"].fillna(0) > 0).sum()) if "refusal" in sp else 0
    collar_rows = [
        ["CRS", str(getattr(model, "crs", DASH))],
        ["Base RL (m)", _f(gl - total if pd.notna(total) else np.nan, 2)],
        ["Water table depth (m)", _f(wt)],
        ["Water table RL (m)", _f(gl - wt if pd.notna(wt) else np.nan, 2)],
        ["Water strike depth (m)", _f(r.get("water_strike_depth", np.nan))],
        ["Hammer energy ratio (%)", _f(r.get("hammer_energy_ratio", np.nan), 0)],
        ["Layers logged", str(len(lay))],
        ["SPT tests (refusals)", f"{len(sp)} ({n_ref})"],
    ]
    collar = Table([[_kv(collar_rows[:4], [105, 90]), _kv(collar_rows[4:], [105, 90])]],
                   colWidths=[205, 205])
    collar.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                ("LEFTPADDING", (0, 0), (-1, -1), 0)]))

    mine = issues[issues["borehole_id"].astype(str) == str(bid)] if not issues.empty else issues
    if mine.empty:
        iss = [_p("Validation: no issues recorded for this borehole.", S["small"])]
    else:
        iss = [_rich(f"<b>Validation issues ({len(mine)})</b>", S["small"])]
        for x in mine.head(5).itertuples():
            d = f" at {x.depth:.1f} m" if pd.notna(x.depth) else ""
            iss.append(_p(f"[{x.severity}] {x.code}{d}: {x.message}", S["tiny"]))
        if len(mine) > 5:
            iss.append(_p(f"... and {len(mine) - 5} more.", S["tiny"]))

    right = [collar, Spacer(1, 5), _img(_locator_png(bhs, bid), 230, 90), Spacer(1, 4)] + iss
    top = Table([[_img(fig_log, 273, 199), right]], colWidths=[283, AW - 283])
    top.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))

    us = _lookup(model.layers, cls["uscs"])
    isl = _lookup(model.layers, cls["is"])
    page = [bar, Spacer(1, 5), top, Spacer(1, 5), _p("Layer description and classification", S["h2"])]
    page += _layers_block(lay, bid, us, isl, S, AW)
    page += [Spacer(1, 5), _p("SPT results and derived parameters", S["h2"])]
    page += _spt_block(sp, S, AW)
    return page


def build_report(model, path="report.pdf", *, project="Geotechnical borehole report",
                 client=None, spt_results=None, section_ids=None) -> Path:
    """Write the PDF and return its path. One page per borehole, strictly."""
    from openbore.spt_analysis import analyse_spt
    from openbore.validate import validate

    _register_fonts()
    S = _styles()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    bhs = model.boreholes.reset_index(drop=True)
    ids = list(bhs["borehole_id"])
    n = len(ids)
    spt = analyse_spt(model) if spt_results is None else spt_results
    issues = validate(model)
    cls = _classify(model.layers)
    depths = model.layers.groupby("borehole_id")["to_depth"].max().to_dict()
    source = str(getattr(model, "source", "") or "")
    synthetic = source.lower() == "synthetic"
    try:
        ver = metadata.version("openbore")
    except metadata.PackageNotFoundError:
        ver = "dev"
    stamp = datetime.now(timezone.utc).strftime("%d %B %Y, %H:%M UTC")
    total_pages = 5 + n

    doc = SimpleDocTemplate(str(path), pagesize=landscape(A4), leftMargin=28, rightMargin=28,
                            topMargin=38, bottomMargin=36, title=project, author="openbore",
                            subject="Borehole report")
    AW, AH = doc.width - 12, doc.height - 14
    sev = issues["severity"].value_counts().to_dict() if not issues.empty else {}

    def deco(canvas, _doc):
        w, h = landscape(A4)
        canvas.saveState()
        canvas.setStrokeColor(GRID)
        canvas.setLineWidth(0.5)
        canvas.line(28, h - 31, w - 28, h - 31)
        canvas.line(28, 28, w - 28, 28)
        canvas.setFont(FONT, 7)
        canvas.setFillColor(HEX("#444444"))
        canvas.drawString(28, h - 26, project)
        if synthetic:
            canvas.setFillColor(colors.firebrick)
            canvas.drawRightString(w - 28, h - 26, "SYNTHETIC DATA \u2013 illustrative only")
        else:
            canvas.drawRightString(w - 28, h - 26, f"Source: {source or DASH}")
        canvas.setFillColor(HEX("#666666"))
        canvas.setFont(FONT, 6.3)
        canvas.drawString(28, 18, f"openbore {ver}  |  generated {stamp}")
        canvas.drawCentredString(w / 2, 18, "Preliminary SPT-based estimates \u2013 confirm with laboratory testing")
        canvas.drawRightString(w - 28, 18, f"Page {canvas.getPageNumber()} of {total_pages}")
        canvas.restoreState()

    pages = []

    # Page 1: cover
    cover = [Spacer(1, 50), _p(project, S["title"]), Spacer(1, 6),
             _p("Borehole classification, SPT analysis and stratigraphy", S["sub"]), Spacer(1, 18)]
    if synthetic:
        ban = Table([[_p("SYNTHETIC DATA \u2013 generated for demonstration. Ground conditions "
                         "shown are not real and must not be used for design.", S["banner"])]],
                    colWidths=[AW])
        ban.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.firebrick),
                                 ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
        cover += [ban, Spacer(1, 14)]
    cover.append(_kv([
        ["Project", project], ["Client", client or DASH], ["Data source", source or DASH],
        ["Coordinate system", str(getattr(model, "crs", DASH))], ["Boreholes", str(n)],
        ["Generated", stamp], ["Software", f"openbore {ver}"]], [130, 420]))
    cover += [Spacer(1, 14), _p("Contents", S["h2"])]
    toc = [["1", "Cover"], ["2", "Project summary and validation"], ["3", "Plan: borehole locations"],
           ["4", "Geological cross-section (ground between boreholes is inferred)"]]
    toc += [[str(5 + i), f"Borehole {b}"] for i, b in enumerate(ids)]
    toc.append([str(5 + n), "Methods, definitions and limitations"])
    cover.append(_kv(toc, [40, 510]))
    pages.append(cover)

    # Page 2: summary
    tot_m = sum(v for v in depths.values() if pd.notna(v))
    n_spt = len(spt)
    n_ref = int((spt["refusal"].fillna(0) > 0).sum()) if "refusal" in spt else 0
    stats = _kv([
        ["Boreholes", str(n), "Total drilled (m)", f"{tot_m:.1f}"],
        ["Layers logged", str(len(model.layers)), "SPT tests (refusals)", f"{n_spt} ({n_ref})"],
        ["Ground RL range (m)", f"{bhs['ground_rl'].min():.2f} to {bhs['ground_rl'].max():.2f}",
         "Water table depth (m)", f"{_f(bhs['water_table_depth'].min())} to {_f(bhs['water_table_depth'].max())}"],
        ["Validation errors", str(sev.get("ERROR", 0)), "Validation warnings", str(sev.get("WARNING", 0))],
    ], [110, 160, 110, 160])
    summ_rows = [["Borehole", "Easting", "Northing", "Ground RL", "Depth (m)", "WT depth (m)",
                  "SPT tests", "Max N", "Refusals"]]
    for b in ids:
        r = bhs[bhs["borehole_id"] == b].iloc[0]
        sp = spt[spt["borehole_id"] == b] if "borehole_id" in spt else spt.iloc[0:0]
        refs = int((sp["refusal"].fillna(0) > 0).sum()) if "refusal" in sp else 0
        mx = sp["n_field"].max() if "n_field" in sp and len(sp) else np.nan
        summ_rows.append([str(b), f"{r['x']:.1f}", f"{r['y']:.1f}", f"{r['ground_rl']:.2f}",
                          _f(depths.get(b)), _f(r.get("water_table_depth", np.nan)),
                          str(len(sp)), _f(mx, 0), str(refs)])
    page2 = [_p("Project summary", S["h2"]), stats, Spacer(1, 8),
             _p("Borehole summary", S["h2"]), _tbl(summ_rows, [AW / 9] * 9), Spacer(1, 8),
             _p("Data validation", S["h2"])]
    if issues.empty:
        page2.append(_p("No validation issues were found.", S["body"]))
    else:
        rows = [["Severity", "Code", "Borehole", "Depth (m)", "Message"]]
        for x in issues.head(16).itertuples():
            rows.append([str(x.severity), str(x.code), str(x.borehole_id), _f(x.depth),
                         _p(x.message, S["cell"])])
        page2.append(_tbl(rows, [55, 120, 55, 50, AW - 280]))
        if len(issues) > 16:
            page2.append(_p(f"... and {len(issues) - 16} further issues (see validate(model)).", S["tiny"]))
    pages.append(page2)

    # Page 3: plan
    plan = _png(plot_plan_map(model, section=[str(b) for b in ids]), 220)
    coord = _tbl([["Borehole", "Easting (m)", "Northing (m)", "RL (m)"]] +
                 [[str(r.borehole_id), f"{r.x:.1f}", f"{r.y:.1f}", f"{r.ground_rl:.2f}"]
                  for r in bhs.itertuples()], [58, 75, 80, 55])
    pnote = _p("Dashed line joins the boreholes in order; the ground between them is inferred, "
               "not observed. No basemap is drawn by default.", S["small"])
    plan_tbl = Table([[_img(plan, 460, AH - 40), [coord, Spacer(1, 8), pnote]]],
                     colWidths=[470, AW - 470])
    plan_tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    pages.append([_p("Plan: borehole locations", S["h2"]), plan_tbl])

    # Page 4: cross-section
    xs_fn = _find_fn(cross_section, ("plot_cross_section", "plot_section", "cross_section_figure"))
    xs = _png(_call_fig(xs_fn, model, spt, all_ids=section_ids or ids), 200)
    pages.append([_p("Geological cross-section", S["h2"]), _img(xs, AW, AH - 50),
                  _p("Dashed contacts between boreholes are interpolated, not observed. "
                     "Numbers beside boreholes are field SPT N values.", S["small"])])

    # Pages 5..: one per borehole
    log_fn = _find_fn(borehole_log, ("plot_borehole_log", "plot_log", "borehole_log_figure"))
    for b in ids:
        fig_buf = _png(_call_fig(log_fn, model, spt, bid=b, all_ids=ids), 200)
        pages.append(_hole_page(b, model, spt, cls, issues, bhs, depths, fig_buf, S, AW))

    # Appendix
    app = [_p("Methods, definitions and limitations", S["h2"]),
           _rich("<b>SPT corrections.</b> N60 = N \u00d7 (ER/60) \u00d7 CB \u00d7 CR \u00d7 CS, where ER is the hammer "
              "energy ratio, CB the borehole diameter factor, CR the rod length factor and CS the "
              "sampler factor. Every assumed factor is recorded in the row notes of each borehole page. "
              "(N1)60 applies an overburden correction CN to N60 for granular layers.", S["body"]),
           Spacer(1, 4),
           _rich("<b>Design values.</b> Granular layers use (N1)60 for friction angle and relative density; "
              "cohesive layers use N60. Undrained shear strength cu is estimated by the Hara, "
              "Terzaghi\u2013Peck and Stroud correlations, and the lowest available value is adopted as the "
              "design cu unless another method was selected. Shear-wave velocity uses the Imai\u2013Tonouchi "
              "correlation.", S["body"]),
           Spacer(1, 4),
           _rich("<b>Classification.</b> Layers are classified to USCS and IS 1498 from laboratory grading and "
              "plasticity data. Organic soils are not identified unless tested; borderline results are "
              "starred.", S["body"]),
           Spacer(1, 4),
           _rich("<b>Inferred ground.</b> Contacts and water levels between boreholes are interpolated. They are "
              "not observations and may differ from actual conditions.", S["body"]),
           Spacer(1, 4),
           _rich(f"<b>Limitations.</b> {DISCLAIMER}", S["body"])]
    if synthetic:
        app += [Spacer(1, 6), _rich("<b>Synthetic data.</b> All boreholes, layers and SPT results in this "
                                 "report are generated for demonstration purposes.", S["body"])]
    pages.append(app)

    assert len(pages) == total_pages
    story = []
    for i, pg in enumerate(pages):
        import warnings
        need = 0
        for f in pg:
            try:
                need += f.wrap(AW, AH)[1]
            except AttributeError:
                pass
        if need > AH / 0.9:
            warnings.warn(f"report page content shrunk to {AH / need:.0%}")
        story.append(KeepInFrame(AW, AH, pg, mode="shrink"))
        if i < len(pages) - 1:
            story.append(PageBreak())
    doc.build(story, onFirstPage=deco, onLaterPages=deco)
    return path
