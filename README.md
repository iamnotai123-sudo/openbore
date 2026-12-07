# openbore

[![CI](https://github.com/iamnotai123-sudo/openbore/actions/workflows/ci.yml/badge.svg)](https://github.com/iamnotai123-sudo/openbore/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-blue)
![Licence](https://img.shields.io/badge/licence-AGPL--3.0--or--later-green)

Open-source Python library for borehole data: soil classification (USCS and IS 1498), SPT analysis, AGS4 and tabular ingestion, validation, stratigraphic plots and PDF reports.
The web app built on it is [BoreSight](https://boresight.streamlit.app/).

> **Engineering disclaimer.** Results are preliminary estimates from empirical correlations. Geology between boreholes is inferred. Outputs must be checked by a qualified geotechnical engineer and are not a substitute for project-specific design.

## Features

- **Ingestion:** CSV, Excel and AGS4 into one ground model (boreholes, layers, SPT tests).
- **Validation:** data checks with clear messages, plus AGS4 format checking through `python-ags4`.
- **Classification:** USCS and IS 1498. If data needed for a class is missing (for example LL and PL of the fines), the layer is left unclassified with a note saying what to add, instead of guessing.
- **SPT analysis:** N60 corrections, overburden correction (CN), design N, friction angle, relative density, shear-wave velocity, undrained shear strength (Hara, Terzaghi-Peck, Stroud), unit weight and allowable bearing capacity (Bowles for sand, IS 6403 for clay). Refusal handling is included, and per-row notes record every assumption.
- **Plots and reports:** borehole logs, cross-sections, plan map, 3D scene and PDF reports.
- **Demo data:** a synthetic Jaipur dataset in `data/`, with an error-seeded variant for testing validation.

## Install

```bash
pip install "openbore @ git+[https://github.com/iamnotai123-sudo/openbore.git@v0.1.0](https://github.com/iamnotai123-sudo/openbore.git@v0.1.0)"
```

Optional extras: `map` (contextily basemaps), `bedrock` (bedrock-ge) and `dev` (tests and lint).

## Quick start

```python
from openbore.ingest import load_ags4
from openbore.spt_analysis import analyse_spt

model, _ = load_ags4("my_project.ags")
results = analyse_spt(model)
print(results[["borehole_id", "depth", "layer_symbol", "group", "phi", "cu", "notes"]])
```

The `notes` column records every assumption, and the reason a value was not computed, such as an assumed rod length, an estimated unit weight, a refusal, or a missing LL and PL.

## Development

```bash
git clone [https://github.com/iamnotai123-sudo/openbore.git](https://github.com/iamnotai123-sudo/openbore.git)
cd openbore
pip install -e ".[dev]"
ruff check src tests
pytest -q
```

Layout: `src/openbore/` (library), `tests/` (with AGS4 fixtures in `tests/data/`), `data/` (demo data) and `docs/` (sample report and images).

## Licence

AGPL-3.0-or-later. See [LICENSE](LICENSE).
