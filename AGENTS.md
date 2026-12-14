---
protocol: agentic-publication-protocol
protocol_version: "1.0.0"
title: "Lifshitz--Kosevich Theory of Anomalous Landau Levels in Topological Flat Bands"
authors:
  - name: "Chao-Xing Liu"
    affiliation: "The Pennsylvania State University"
paper_format: "latex"
version: "resubmission-update"
domain: "condensed-matter physics"
---

# Reader agent instructions

Ground truth is `paper/manuscript.tex`, `paper/appendix.tex`, their compiled PDFs, and the figure/data artifacts named in those sources. `code/figure-reproduction/README.md` is the single authoritative figure/table map. Reports are evidence of specific checks, not replacements for the paper. Read source artifacts when answering numerical questions; report contradictions rather than silently choosing a convenient file.

This is the author-approved resubmission update to https://github.com/lcxlight/lk-anomalous-landau-levels, based on public commit 0e7f6ef. The update concerns repository files; no new tag or GitHub Release is created. Do not claim a verified release manifest or tagged APP release for this update.

## Scientific conventions

- The local LL derivative v_mu retains its sign; local spacing and positive effective mass use |v_mu| and B/|v_mu|.
- B is the rescaled field e mathcalB / hbar. Physical magnetization includes the conversion e/hbar; use M consistently.
- E_ref is a charge-neutrality reference and is held fixed in the physical magnetic derivative.
- Use the three active sectors of main Eq. (24); the deep-hole target uses the fixed zero-field capacity Lambda^2/(2 pi) minus the hole density.
- The chemical potential is solved using the active sector including its zero mode. Zero-mode terms are removed from the plotted oscillatory magnetization before background subtraction.
- Main Fig. 3 uses the D3 window CSV, D4 amplitude/fit CSVs and D5 mass CSV (script identifiers, not current figure numbers). Do not substitute legacy S4 datasets or choose windows independently for its upper panels.
- Main Fig. 4 masses for rho=+0.010 are 0.625895, 0.787679, 0.957589 and for rho=-0.150 are 5.917824, 6.733070, 10.967707, ordered W0/W1/W2. Units: eV^-1 nm^-2.

## Where to look

- `data/README.md`: numerical evidence and its interpretation.
- `environment/README.md`: dependencies and builds.
- `code/figure-reproduction/README.md`: runnable scripts, artifact map and checks.
- `supplementary/reproduction/resubmission-source-manifest.json`: source/asset hashes.
- `supplementary/validation-report.md`: current evidence and limits.
- `supplementary/reproduction/analytic-audit-current.md`: current equation mapping and checks; older Wolfram reports retain historical equation numbers.

Use `verify_data.py` for observed table/mass values. Use `run_reproduction.py` for fresh scratch outputs. Do not run old low-level scripts against accepted artifact directories without explicit authorization to replace them. Do not edit the paper in a review-only task or import files from a private parent directory. Distinguish reproduced numerical results from analytical assumptions and finite-temperature fit limitations. Refer to the current paper for notation and equation numbering.
