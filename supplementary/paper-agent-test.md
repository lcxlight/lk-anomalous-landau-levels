# Fresh staged-repository reader-agent test

Date: 2026-12-14. Result: passed. A fresh agent with no inherited task history was given only this repository root and the test questions. It read staged files only, made no edits, and did not use private parent artifacts or the historical reader-test report. Full simulation reproduction was performed separately.

## Questions and observed answers

1. **What is authoritative and what is published?** The agent identified `paper/manuscript.tex`, `paper/appendix.tex`, their PDFs and referenced artifacts as scientific authority, and `code/figure-reproduction/README.md` as the reproduction map. It correctly described this as a local resubmission candidate based on 0e7f6ef, with no new tag or verified release claim.
2. **What do the staged data actually say?** It executed the actual staged checker's `verify()` function with bytecode disabled, then independently read the D5 CSV. The check returned `passed`, with 1,350 cross-file relations, both SM tables, and six main-text masses verified. The invocation below avoids even the normal generated JSON report:

```console
python -B -c "import runpy,json; ns=runpy.run_path('code/figure-reproduction/verify_data.py'); print(json.dumps(ns['verify'](),indent=2))"
```

| Window | Normal mass, rho=+0.010 | Anomalous mass, rho=-0.150 | Ratio |
|---|---:|---:|---:|
| W0 | 0.6258952434575867 | 5.917823971903094 | 9.454975147616873 |
| W1 | 0.7876785130570491 | 6.733070421879670 | 8.547993007639674 |
| W2 | 0.9575885299966331 | 10.967707379354534 | 11.453465696161896 |

Mass units: eV^-1 nm^-2. All six representative rows have `plotted=True`. The two intentionally excluded W2 rows, rho=-0.020 and -0.140, are correctly omitted from the printed SM mass table.

3. **How is main Fig. 3 internally consistent?** The agent inspected `get_window_traces_all_t`: it uses D1's 900-point inverse-field grid (10 to 100), eight sampled thermal energies (0.0002 to 0.004 eV), exact active-sector chemical-potential solution, zero-mode removal from plotted magnetization, and the same background subtraction as D4. Saved D3 endpoints are loaded through D4. Lower markers read the D4 amplitudes; curves read the D5 masses propagated from D4 fits. Fig. 4 reads the same D5 CSV. It verified that the old differently sampled helper is not called by current Fig. 3.
4. **How can a reader reproduce safely?** It identified `python code/figure-reproduction/run_reproduction.py --main` for main figures using accepted CSVs and the same command without `--main` for the full regenerated chain. `--pdf-python PATH` supports a separate PyMuPDF interpreter. Runs should be sequential because they share the scratch directory.

## Findings and disposition

No scientific-data blocker was found. The reader identified one wording issue: the checker was called read-only although its CLI writes `generated/data_check.json`. Documentation now explicitly says accepted inputs are unchanged and identifies that generated report. Historical low-level script docstrings use old D3/D4/D5 figure identifiers; the authoritative map explicitly supplies current figure numbering. A clean combined dependency installation remains untested and is disclosed. The reader confirmed PyMuPDF version 2.1 in the available PDF interpreter.

This test verifies reader usability and observed cached results. It does not replace the independent full numerical rerun or claim exhaustive analytical correctness.
