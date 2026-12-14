# APP resubmission candidate validation

Date: 2026-12-14. Stage: full local staging validation. Target: lcxlight/lk-anomalous-landau-levels. Baseline: commit 0e7f6eff4bbfc23ab433ff14954acdca546d38ac (v1.1.0). New tag: not assigned.

Result: **passed for the local candidate, with disclosed nonblocking rendering/environment limits**. No unresolved numerical-data consistency errors were found in the checked artifacts. This is not certification of a public tagged release.

## Checked evidence

- Author-approved resubmission TeX copied with figure-path substitutions only; exact accepted PDF assets retained. Source/asset hashes are recorded in `reproduction/resubmission-source-manifest.json`.
- Both candidate papers compiled; 9 main + 17 SM pages match authoritative PDFs in extracted text and 72-dpi raster. No undefined references/citations remain.
- All 4 main and 7 SM figures regenerated; six production CSVs match byte-for-byte, including all 144 amplitudes and 18 fitted masses. Independent dense-electron recomputation covers 1,800 rows. Both manually typeset SM tables agree at printed precision.
- Current equation checks pass 11/11; historical Wolfram checks pass 26/26 and 17/17. Eq. D.13 and 169 source-label references checked against current files. Detailed coverage: `reproduction/analytic-audit-current.md`.
- Main figure wrapper corrected to use the accepted Appendix pipeline consistently. A safe scratch runner and read-only numerical checker are provided; direct low-level generation is explicitly distinguished.
- README, AGENTS, environment instructions and the complete figure/table map use current artifacts and current figure numbering. Historical symbolic file names are mapped explicitly to current equations.

## Packaging and limits

The public candidate excludes correspondence, chat history, environments, caches and build logs. Existing MIT/CC BY 4.0 licenses are retained. No release manifest is required for this local staging validation, and no public APP release certification is claimed. The next tag and any public upload remain a separate authorized step.

Known nonblocking limits: existing small TeX layout warnings (main 1.20552 pt; SM 0.81572 pt and 1.94418 pt); minor fresh main-Fig.1/2 plotted-curve export differences below 0.021 pt and a separately reported main-Fig.2 font-outline difference of about 0.111 pt; no independent clean installation of the combined dependency environment; symbolic coverage is selected rather than an exhaustive proof. No manuscript changes were made to address these during validation.

## Final checks

- The full scientific generation completed with every generator exiting 0; canonical source/data/figure hashes are unchanged. The initial aggregate command exited 1 because its geometry comparator included font outlines in the data-curve tolerance. After separating typography from data geometry, the geometry-only follow-up exited 0. The aggregate evidence is `reproduction/figure-reproduction-check.json`; it preserves both actual command statuses. All 12 checked assets pass numerical/geometry criteria, with typography differences separately disclosed. No source data or canonical figure was changed to make the comparison pass.
- The fresh reader-agent test passed: it independently read staged CSVs, observed the six masses and ratios, executed 1,350 consistency checks, and traced the Fig. 3 input pipeline. See `paper-agent-test.md`. Its one wording finding about the checker's generated JSON output was clarified.
- All documented main/SM includegraphics paths and all figure-map generator/artifact pointers resolve. Candidate publication files were scanned for credentials and private filesystem paths, including PDF extracted text/metadata; no matches requiring removal were found. Build logs and caches are excluded by `.gitignore`.
- The public repository and baseline v1.1.0 tree were accessible through the GitHub connector. No external experimental dataset is required. The frozen public checkout remains unchanged.
- All 38 protected resubmission TeX/PDF/Markdown/bibliography files retain their original hashes. Word was not modified.

## Remaining publication actions

No numerical-data blocker remains for preparing the GitHub update. Remote HEAD should be checked again when publishing. Actual push, release/tag selection and any release manifest are separate steps; they were not performed or claimed here. No sandbox deferrals or unresolved private-data findings remain. The disclosed environment-installation limitation is not a claim that a clean setup was tested.


## Repository update after validation

The author subsequently authorized uploading the validated repository files. Only README/AGENTS/publication-metadata status text was adjusted for an untagged repository update; scientific sources, data and figure assets are unchanged. The updated documentation was checked for paths and private information before upload. The validation results above describe the pre-upload checks; no new tagged release or release-manifest certification is implied.
