"""OpenBore - borehole data to ground model, SPT analysis and PDF report."""
from __future__ import annotations

import io
import tempfile
import zipfile
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from openbore import synthetic
from openbore.ingest import load_ags4, load_csv, load_excel
from openbore.plan_map import plot_plan_map
from openbore.plots.borehole_log import plot_borehole_log
from openbore.plots.cross_section import plot_cross_section
from openbore.plots.scene_3d import plot_3d
from openbore.report import build_report
from openbore.spt import CN_INFO, Footing
from openbore.spt_analysis import CU_METHODS, SPTOptions, analyse_spt
from openbore.validate import has_errors, validate

st.set_page_config(page_title="OpenBore", layout="wide")

DEF = SPTOptions()
DEF_F = Footing()
_UNUSED_SPT_KEYS = ["o_cn", "o_cls", "o_phi", "o_dr", "o_cu", "o_qs", "o_qc", "o_ref",
            "o_gamma", "o_stick", "o_liner", "o_shape", "o_w", "o_l", "o_d",
            "o_s", "o_fos"]


# ------------------------------------------------------------------ helpers
def fig_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    return buf.getvalue()


def show_fig(fig):
    st.pyplot(fig, use_container_width=True)


def to_excel(tables: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in tables.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
    return buf.getvalue()


def to_zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


INFO_KEYS = ("Summary of data", "Metadata")


def real_ags_issues(errs):
    if isinstance(errs, dict):
        return {k: v for k, v in errs.items() if k not in INFO_KEYS}
    return errs


def count_ags_issues(errs) -> int:
    errs = real_ags_issues(errs)
    if isinstance(errs, dict):
        return sum(len(v) for v in errs.values())
    try:
        return len(errs)
    except TypeError:
        return 0


# ------------------------------------------------------------------ sidebar
st.sidebar.title("OpenBore")

st.sidebar.header("1. Project")
project = st.sidebar.text_input("Project name", "Geotechnical borehole report")
client = st.sidebar.text_input("Client name", "")

st.sidebar.header("2. Data")
source = st.sidebar.radio("Source", ["Synthetic demo", "CSV (3 files)",
                                     "Excel workbook", "AGS4 file"])
crs = "EPSG:32643"
model = None
ags_errors = None

if source == "Synthetic demo":
    seed = st.sidebar.number_input("Random seed", 0, 9999, 42)
    n_bh = st.sidebar.slider("Boreholes", 3, 12, 6)
    model = synthetic.generate(seed=int(seed), n_boreholes=int(n_bh))
else:
    crs = st.sidebar.text_input("Coordinate system (CRS)", "EPSG:32643",
                                help="Jaipur is in UTM zone 43N (EPSG:32643).")
    try:
        if source == "CSV (3 files)":
            fb = st.sidebar.file_uploader("boreholes.csv", type="csv")
            fl = st.sidebar.file_uploader("layers.csv", type="csv")
            fs = st.sidebar.file_uploader("spt.csv", type="csv")
            if fb and fl and fs:
                model = load_csv(fb, fl, fs, crs=crs)
        elif source == "Excel workbook":
            fx = st.sidebar.file_uploader(
                "Workbook with sheets: boreholes, layers, spt", type=["xlsx", "xls"])
            if fx:
                model = load_excel(fx, crs=crs)
        else:
            fa = st.sidebar.file_uploader("AGS4 file", type=["ags", "ags4", "txt"])
            if fa:
                model, ags_errors = load_ags4(fa, crs=crs)
    except Exception as e:  # noqa: BLE001
        st.sidebar.error(f"Could not read the file: {e}")
        model = None

st.sidebar.header("3. SPT analysis")
st.sidebar.caption("Defaults are used unless you change them.")

DEFAULTS = {
    "o_cn": DEF.cn_method, "o_cls": DEF.classification, "o_phi": DEF.phi_method,
    "o_dr": DEF.dr_method, "o_cu": DEF.cu_method, "o_qs": DEF.qa_sand_method,
    "o_qc": DEF.qa_clay_method, "o_ref": DEF.refusal,
    "o_gamma": float(DEF.gamma_default), "o_stick": float(DEF.rod_stickup),
    "o_liner": float(DEF.cs_no_liner), "o_shape": DEF_F.shape,
    "o_w": float(DEF_F.width), "o_l": 3.0, "o_d": float(DEF_F.depth),
    "o_s": float(DEF_F.settlement_mm), "o_fos": float(DEF_F.fos),
}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)


def reset_defaults():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


st.sidebar.button("Reset to defaults", on_click=reset_defaults)


def pick(label, key, options):
    return st.selectbox(label, list(options), key=key)


with st.sidebar.expander("Corrections and correlations", expanded=False):
    cn = pick("Overburden correction (CN)", "o_cn", CN_INFO)
    cls = pick("Soil classification", "o_cls", ["uscs", "is1498"])
    phi = pick("Friction angle", "o_phi", ["hatanaka_uchida", "kulhawy_mayne"])
    dr = pick("Relative density", "o_dr", ["meyerhof_60"])
    cu = pick("Undrained strength (cu)", "o_cu", CU_METHODS)
    qs = pick("Allowable pressure, sand", "o_qs", ["bowles"])
    qc = pick("Allowable pressure, clay", "o_qc", ["is6403"])
    ref = pick("Refusal handling", "o_ref", ["skip", "lower_bound"])
    gamma = st.number_input("Default unit weight (kN/m3)", 10.0, 25.0, key="o_gamma")
    stick = st.number_input("Rod stick-up (m)", 0.0, 3.0, key="o_stick")
    liner = st.number_input("Cs, sampler without liner", 1.0, 1.3, key="o_liner")

with st.sidebar.expander("Footing", expanded=False):
    shape = st.selectbox("Shape", ["strip", "square", "circle", "rectangle"], key="o_shape")
    width = st.number_input("Width / diameter B (m)", 0.3, 20.0, key="o_w")
    length = None
    if shape == "rectangle":
        if st.session_state["o_l"] < width:
            st.session_state["o_l"] = max(width, 3.0)
        length = st.number_input("Length L (m)", width, 50.0, key="o_l")
    fdepth = st.number_input("Founding depth Df (m)", 0.0, 10.0, key="o_d")
    settle = st.number_input("Allowable settlement (mm)", 5.0, 100.0, key="o_s")
    fos = st.number_input("Factor of safety", 1.0, 5.0, key="o_fos")

# ------------------------------------------------------------------ main
st.title(project or "OpenBore")
if client:
    st.caption(f"Client: {client}")

if model is None:
    st.info("Choose a data source in the sidebar. Start with **Synthetic demo** "
            "to see how it works. Uploaded files are processed in memory and not stored.")
    with st.expander("Expected input format"):
        st.markdown(
            "- **CSV / Excel**: tables `boreholes`, `layers`, `spt`. "
            "Excel needs sheets with those names.\n"
            "- **AGS4**: needs a LOCA group. ISPT, GEOL, and grading groups are used when present.\n"
            "- Download the demo as a template under *Downloads*.")
    st.stop()

is_synth = str(model.source).lower() == "synthetic"
if is_synth:
    st.warning("SYNTHETIC DATA. Illustrative only, not a real site. "
               "Geology between boreholes is inferred.")

try:
    footing = Footing(shape=shape, width=width, length=length, depth=fdepth,
                      settlement_mm=settle, fos=fos)
    opts = SPTOptions(cn_method=cn, classification=cls, phi_method=phi, dr_method=dr,
                      cu_method=cu, qa_sand_method=qs, qa_clay_method=qc, refusal=ref,
                      gamma_default=gamma, rod_stickup=stick, cs_no_liner=liner,
                      footing=footing)
except ValueError as e:
    st.error(f"Invalid settings: {e}")
    st.stop()

issues = validate(model)
spt_results = None
spt_error = None
try:
    spt_results = analyse_spt(model, opts)
except Exception as e:  # noqa: BLE001
    spt_error = str(e)

ids = list(model.boreholes["borehole_id"])

tabs = st.tabs(["Overview", "Validation", "Borehole log", "Cross-section",
                "Plan map", "3D view", "SPT results", "Downloads"])

with tabs[0]:
    c = st.columns(4)
    c[0].metric("Boreholes", len(ids))
    c[1].metric("Layers", len(model.layers))
    c[2].metric("SPT tests", len(model.spt))
    c[3].metric("CRS", model.crs)
    if ags_errors is not None:
        n = count_ags_issues(ags_errors)
        (st.warning if n else st.success)(f"AGS4 format check: {n} issue(s).")
        if n:
            with st.expander("AGS4 check details"):
                st.write(real_ags_issues(ags_errors))
    st.dataframe(model.boreholes, use_container_width=True)

with tabs[1]:
    if has_errors(issues):
        st.error("Validation found errors. Results may be unreliable.")
    elif len(issues):
        st.warning(f"{len(issues)} warning(s).")
    else:
        st.success("No issues found.")
    st.dataframe(issues, use_container_width=True)

with tabs[2]:
    bid = st.selectbox("Borehole", ids)
    fig = plot_borehole_log(model, bid, spt_results=spt_results)
    show_fig(fig)
    st.download_button("Download log (PNG)", fig_png(fig), f"{bid}_log.png", "image/png")
    plt.close(fig)

with tabs[3]:
    sec = st.multiselect("Boreholes along the section, in order", ids, default=ids)
    if len(sec) < 2:
        st.info("Select at least two boreholes.")
    else:
        try:
            fig = plot_cross_section(model, sec, spt_results=spt_results)
            show_fig(fig)
            st.caption("Contacts between boreholes are inferred.")
            st.download_button("Download section (PNG)", fig_png(fig),
                               "cross_section.png", "image/png")
            plt.close(fig)
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not draw the section: {e}")

with tabs[4]:
    cols = [c for c in ("total_depth", "ground_rl") if True]
    color = st.selectbox("Colour by", ["total_depth", "ground_rl", "none"])
    sec_line = st.session_state.get("plan_section", ids)
    try:
        fig = plot_plan_map(model, section=ids if len(ids) > 1 else None,
                            color_by=None if color == "none" else color)
        show_fig(fig)
        st.download_button("Download plan (PNG)", fig_png(fig), "plan_map.png", "image/png")
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not draw the plan map: {e}")

with tabs[5]:
    c = st.columns(4)
    ve = c[0].slider("Vertical exaggeration", 1.0, 10.0, 3.0, 0.5)
    rad = c[1].slider("Borehole radius (m)", 0.5, 5.0, 1.5, 0.5)
    contacts = c[2].checkbox("Inferred contacts", True)
    wt = c[3].checkbox("Water table", True)
    fig3d = plot_3d(model, vertical_exaggeration=ve, radius=rad,
                    show_contacts=contacts, show_water_table=wt)
    st.plotly_chart(fig3d, use_container_width=True)

with tabs[6]:
    st.caption("Preliminary estimates from SPT correlations. Not a substitute for "
               "engineering judgement or a design check.")
    if spt_error:
        st.error(f"SPT analysis failed: {spt_error}")
    elif spt_results is not None:
        st.dataframe(spt_results, use_container_width=True)
        with st.expander("Settings used"):
            st.json({k: (v if not hasattr(v, "__dict__") else asdict(v))
                     for k, v in asdict(opts).items()})

with tabs[7]:
    st.subheader("Data")
    d = st.columns(3)
    d[0].download_button("Boreholes (CSV)", csv_bytes(model.boreholes), "boreholes.csv")
    d[1].download_button("Layers (CSV)", csv_bytes(model.layers), "layers.csv")
    d[2].download_button("SPT field data (CSV)", csv_bytes(model.spt), "spt.csv")
    d = st.columns(3)
    d[0].download_button("Validation issues (CSV)", csv_bytes(issues), "validation.csv")
    if spt_results is not None:
        d[1].download_button("SPT results (CSV)", csv_bytes(spt_results), "spt_results.csv")

    tables = {"boreholes": model.boreholes, "layers": model.layers, "spt": model.spt,
              "validation": issues}
    if spt_results is not None:
        tables["spt_results"] = spt_results
    d[2].download_button("Everything (Excel)", to_excel(tables), "openbore_data.xlsx")

    st.subheader("Visuals")
    st.download_button("3D scene (interactive HTML)",
                       fig3d.to_html(include_plotlyjs="cdn").encode(), "scene_3d.html",
                       "text/html")

    st.subheader("PDF report")
    sec_pdf = st.multiselect("Boreholes in the report cross-section", ids, default=ids,
                             key="pdf_sec")
    if st.button("Build PDF report"):
        with st.spinner("Building report..."):
            try:
                with tempfile.TemporaryDirectory() as td:
                    p = build_report(model, Path(td) / "report.pdf",
                                     project=project or "Geotechnical borehole report",
                                     client=client or None, spt_results=spt_results,
                                     section_ids=sec_pdf if len(sec_pdf) > 1 else None)
                    st.session_state["pdf"] = Path(p).read_bytes()
            except Exception as e:  # noqa: BLE001
                st.error(f"Report failed: {e}")
    if "pdf" in st.session_state:
        st.download_button("Download PDF report", st.session_state["pdf"],
                           "openbore_report.pdf", "application/pdf")

    st.subheader("Bundle")
    files = {f"{k}.csv": csv_bytes(v) for k, v in tables.items()}
    files["scene_3d.html"] = fig3d.to_html(include_plotlyjs="cdn").encode()
    if "pdf" in st.session_state:
        files["report.pdf"] = st.session_state["pdf"]
    st.download_button("ZIP of all files", to_zip(files), "openbore_bundle.zip")
