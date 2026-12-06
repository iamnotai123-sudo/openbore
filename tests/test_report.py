import matplotlib

matplotlib.use("Agg")
import pytest
from pypdf import PdfReader

from openbore.report import build_report
from openbore.synthetic import generate


@pytest.fixture(scope="module")
def pdf(tmp_path_factory):
    m = generate()
    path = build_report(m, tmp_path_factory.mktemp("rep") / "r.pdf", client="Test client")
    return m, PdfReader(str(path))


def test_page_count_is_exact(pdf):
    m, rd = pdf
    assert len(rd.pages) == 5 + len(m.boreholes)


def test_one_borehole_per_page(pdf):
    m, rd = pdf
    ids = [str(b) for b in m.boreholes["borehole_id"]]
    for i, bid in enumerate(ids):
        text = rd.pages[4 + i].extract_text()
        assert f"Borehole {bid}" in text
        for other in ids:
            if other != bid:
                assert f"Borehole {other}" not in text


def test_synthetic_labelled_on_every_page(pdf):
    _, rd = pdf
    assert all("SYNTHETIC" in p.extract_text() for p in rd.pages)


def test_cover_and_appendix_text(pdf):
    _, rd = pdf
    assert "Contents" in rd.pages[0].extract_text()
    assert "Limitations" in rd.pages[-1].extract_text()


def test_hole_page_has_tables(pdf):
    _, rd = pdf
    text = rd.pages[4].extract_text()
    assert "Layer description and classification" in text
    assert "SPT results and derived parameters" in text


def test_no_raw_markup_in_any_page(pdf):
    _, rd = pdf
    for page in rd.pages:
        text = page.extract_text()
        assert "<b>" not in text and "</b>" not in text
