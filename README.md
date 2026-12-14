# Lifshitz--Kosevich Theory of Anomalous Landau Levels in Topological Flat Bands

Chao-Xing Liu, The Pennsylvania State University

This repository update follows the author-approved PRB resubmission. It updates the repository files without creating a new tagged release. Public baseline: [commit 0e7f6ef](https://github.com/lcxlight/lk-anomalous-landau-levels/commit/0e7f6eff4bbfc23ab433ff14954acdca546d38ac) (v1.1.0 baseline), commit `0e7f6ef`. The next release tag is not assigned.

## Paper and evidence

- `paper/manuscript.tex` and `paper/manuscript.pdf`: main text.
- `paper/appendix.tex` and `paper/appendix.pdf`: Supplemental Material.
- `figures/`: exact accepted figure assets and numerical CSVs.
- `data/README.md`: data provenance and conventions.
- `code/figure-reproduction/README.md`: authoritative figure/table map and commands.
- `environment/README.md`: tested environment and build instructions.
- `supplementary/validation-report.md`: current validation scope, results and limitations.
- `supplementary/paper-agent-test.md`: independent reader-agent test.

The copied TeX differs from the resubmission only in repository-relative figure paths. The paper's equations, wording and revision colors are preserved. Fig. 3 uses Appendix D sampling, background subtraction and saved windows consistently in all four panels; Fig. 4 uses the same D.5 mass data. The existing numerical CSVs are unchanged.

## Reproduction

Install `environment/validation-requirements.txt`, then run from this repository root:

```console
python code/figure-reproduction/verify_data.py
python code/figure-reproduction/run_reproduction.py
```

The second command writes scratch results below `code/figure-reproduction/generated/`; it does not overwrite the accepted figures or datasets. See the figure map for individual scripts and symbolic checks. Paper builds require TeX and BibTeX; run main, appendix, then main again to resolve cross-document references.

Representative fitted masses in W0/W1/W2 are `(0.625895, 0.787679, 0.957589)` for normal electrons and `(5.917824, 6.733070, 10.967707)` for anomalous deep holes, in eV^-1 nm^-2. These are windowed p=1 thermal-scale fits, not precision measurements of a unique band mass.

## Reuse and publication state

Existing license terms are retained: MIT for code and CC BY 4.0 for non-code content; see `LICENSE`. Referee correspondence, reply letters and chat/session history are excluded. No new release manifest or tag is claimed for this repository update. A tagged release remains a separate step.
