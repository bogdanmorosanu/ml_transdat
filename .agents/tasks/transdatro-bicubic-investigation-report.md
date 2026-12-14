# Task: TransDatRO Bicubic Interpolation Mathematical Investigation Report

**Date**: 2026-12-14  
**Branch**: `report/transdatro-bicubic-investigation`  
**Status**: Completed  
**Scope**: Evaluation / Documentation  

## Objective
Produce a standalone, reproducible mathematical and empirical investigation report (`reports/transdatro_bicubic_investigation/report.md`) analyzing the 16-node bicubic grid-shift interpolation formula in `TransDatRO` / `RomGEO` (`rom_grid3d_25.09.spg`), verified against both the published ANCPI specifications and official production tools.

## Key Activities & Implementation
- Created dedicated branch `report/transdatro-bicubic-investigation` and standalone investigation folder `reports/transdatro_bicubic_investigation/`.
- Implemented reproducible verification and plotting script [`reports/transdatro_bicubic_investigation/generate_figures.py`](../../reports/transdatro_bicubic_investigation/generate_figures.py) generating:
  - Symbolic `SymPy` proofs (`data/symbolic_proofs.json`): basis kernels, exact quadratic reproduction vs. $2\times$ cubic truncation error on $x^3$, $-\frac{1}{2}\Delta^4 g_k$ wall slope-jump identity, parabolic-arc blend equivalence $(1-x)Q_{\text{right}}(x) + xQ_{\text{left}}(x)$, and cusped impulse-response kernel $W_{\text{TD}}(t)$.
  - Onshore vs. offshore/buffer wall continuity audit (`data/national_continuity_audit.json`): `1,977` onshore East walls (`18.81 ppm` mean, `71.04 ppm` max) and `1,977` onshore North walls (`18.27 ppm` mean, `79.10 ppm` max), plus `13,900`-point onshore round-trip closure (`0.137 mm` mean, `0.188 mm` max).
  - Worked onshore numerical example (`data/worked_cell_example.json`) and 6-scheme comparison (`data/scheme_comparison_11km.csv`), documenting exact midpoint ($x=0.5$) agreement vs. quarter-point (`57.37 mm` max, `14.28 mm` RMS) divergence with centered Catmull-Rom.
  - Seven 300-DPI diagnostic figures (`figures/fig1..fig7.png`).
- Executed four-way parity verification across `pytransdat`, the official ANCPI desktop app (`0.000010"` / `0.318 mm` max), the official RomGEO web portal (`0.000 mm` max), and live `api.romgeo.ro/api/v1` (`grid_version: 25.09`, `0.173 mm` max) via `data/official_transdatro_verification_points.csv`, `data/romgeo_portal_etrs89_input.txt`, and `data/romgeo_api_comparison.csv`.
- Authored [`reports/transdatro_bicubic_investigation/report.md`](../../reports/transdatro_bicubic_investigation/report.md) and updated `.gitignore` to keep local correspondence/outreach drafts excluded from version control.

## Verification & Results
- `generate_figures.py` executed cleanly (exit code `0`) and passed `ruff check` with zero warnings.
- Verified `0` occurrences of ML-specific terminology across `reports/transdatro_bicubic_investigation/`.
- Confirmed via `git status -s` that local outreach directories remain ignored by git.
