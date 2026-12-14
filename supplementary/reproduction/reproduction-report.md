# Resubmission reproduction report

Date: 2026-12-14. Scope: local candidate for a later update of lcxlight/lk-anomalous-landau-levels, based on public commit `0e7f6eff4bbfc23ab433ff14954acdca546d38ac`. No new release tag is assigned. No push or release was performed.

## Authority and migration

The author-approved resubmission main text, Supplemental Material and embedded figure assets are authoritative. The copied TeX changes only figure paths to repository-relative locations; equations, prose and revision colors are preserved. Accepted PDF figure assets are byte-identical to the resubmission. PNG companions are rendered from those PDFs to avoid retaining stale alternate exports. Source and data hashes are recorded in `resubmission-source-manifest.json`.

The existing numerical CSVs were retained unchanged. The main wrapper now uses the same field sampling, background subtraction, saved windows and p=1 fits as the SM pipeline for every panel of main Fig. 3. Main Fig. 4 uses the accepted mass CSV and the current mass label. Main Fig. 1 uses the revised kx range and tick locations; main Fig. 2 uses the submitted magnetization labels. Numerical model and response routines are unchanged.

## Numerical reproduction

- All four main figures and all seven SM figures were regenerated in an isolated copied tree.
- Six production CSVs: 252 rows and 3,552 numeric cells; regenerated CSVs are byte-identical to accepted files.
- These include 48 thermodynamic summaries, six FFT rows, 18 windows, 144 amplitudes, 18 fit rows and 18 effective masses.
- The 1,800-row dense electron diagnostic was independently recomputed. Its values match the accepted CSV. Maximum fixed-density residual: 8.8583e-11 nm^-2.
- All printed SM table entries agree at their displayed precision: 36 window endpoints, six periods, six span ratios, 16 masses and two intentional omissions.
- `verify_data.py` also checks 1,350 cross-file relations and the six main-text representative masses.
- Main Fig. 3/4 colored curve geometry matches exactly. Main Fig. 1/2 maximum symmetric polyline discrepancy is below 0.021/0.0012 pt, with identical text. These bounds describe plotted colored curves. A filled black font-glyph outline in main Fig. 2 differs by about 0.111 pt although extracted text is identical; this is reported separately as typography, and the accepted PDF is retained. This is export geometry, not changed numerical data. Comparing vertices by index alone is inappropriate because Matplotlib can simplify nearly collinear segments differently.
- SM B.1 PNG is byte-identical; all SM D figure PDF text and vector drawing records match the accepted assets.

Checks that preserve accepted inputs and safe regeneration commands are in `../../code/figure-reproduction/README.md`. The full runner records execution status, comparisons and canonical hash preservation under its ignored generated directory. The public aggregate evidence is `figure-reproduction-check.json`. All scientific generators exited 0. The full driver initially exited 1 because font outlines were included in data-curve tolerance; a geometry-only follow-up exited 0 after typography was separately reported. The JSON records both actual statuses and the unchanged canonical hashes. Numerical generators were not rerun solely for that comparator correction.

## Equations and PDFs

Historical Wolfram checks passed 26/26 and 17/17; current sign, absolute-value and LK checks passed 11/11. Eq. (D.13)'s zero-mode-inclusive electron LL set matches production code across 900 fields and its density constraints across 14,400 field/temperature/density cases. All 169 source-label references resolve. See `analytic-audit-current.md` for scope and historical equation mapping.

The candidate main text (9 pages) and SM (17 pages) compiled successfully. All 26 pages have identical extracted text and identical 72-dpi rendered pixels to the authoritative PDFs. Contact sheets were inspected. Final logs contain no undefined citations/references. Small pre-existing layout warnings remain: main overfull box 1.20552 pt; SM overfull box 0.81572 pt and float height excess 1.94418 pt. The corresponding rendered pages show no new clipping. Per-page comparison: `paper-build-comparison.json`.

## Limits

This validates the supplied calculations, data links and selected analytical identities, not every possible parameter regime or every scientific claim. High-temperature fit limitations remain as stated in the paper. PDF metadata/PNG bytes may depend on export software. Wolfram and TeX are additional requirements for those reruns; figure reproduction requires the pinned scientific Python dependencies. A fresh combined environment installation was not tested; the recorded run used a scientific Python environment plus a separate PyMuPDF interpreter.

Referee correspondence, Word reply, chat/session logs and private working paths are excluded. Publication approval, tag selection and release-manifest generation belong to a later publication step.
