# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/).

## [0.1.0] - 2026-12-07

### Added
- Ingestion of CSV, Excel and AGS4 into a ground model.
- USCS and IS 1498 classification, including AGS4 grading and Atterberg-limit data.
- SPT analysis with N60 corrections, strength, density, Vs and bearing-capacity correlations.
- Borehole log, cross-section, plan map and 3D scene plots, and PDF reports.
- SPT notes that explain unclassified layers, and a prompt to add LL and PL when they are missing.
- AGS4 test fixture with lab-data groups.

### Changed
- openbore is now a pure library. The Streamlit app lives in BoreSight.
