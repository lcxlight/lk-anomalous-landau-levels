# Current resubmission analytic checks

Validation date: 2026-12-14. These checks accompany the revised sources in `paper/`. They supplement, rather than replace, the historical equation audits in this directory.

## Reproduce from the repository root

```powershell
python supplementary/reproduction/check_current_count_refs.py
wolframscript -file supplementary/reproduction/check_current_resubmission_signs.wls
```

The Python check requires the project's NumPy/SciPy/Matplotlib environment; the symbolic check requires an available Wolfram kernel. Each command overwrites only its own result file in `supplementary/reproduction/`. Neither command changes manuscript sources, canonical PDFs, figure files, or numerical datasets. The Python script resolves all inputs relative to this repository root and suppresses bytecode writes for the imported project modules.

## Results from the current staged tree

- `check_current_resubmission_signs.wls`: **11 checks passed, 0 failed, exit 0**. It checks the negative spin-up anomalous slope, positive spin-down anomalous slope, both positive masses `B/Abs[v]`, the LK prefactor containing `Abs[v]`, even thermal damping, unit thermal-kernel integral, and numerical Fourier integrals at positive and negative arguments. Numerical Fourier errors were below `4.44e-33` using explicit 30-digit accuracy/precision goals and 50-digit working precision. Result: `check_current_resubmission_signs.out`.
- `check_current_count_refs.py`: **exit 0**. The explicit Eq. (D.13) electron-sector LL set agrees exactly with the staged production code at all 900 sampled magnetic fields. It includes both upper n>=1 branches and the zero mode selected above the reference energy. Across both normal densities, 0.010 and 0.020 nm^-2, and all eight sampled temperatures, the maximum fixed-density residual is **8.8583e-11 nm^-2**. Energy mismatch is zero. Exactly one zero mode is selected at every sampled field. Result: `check_current_count_refs.json`.
- The same Python check found **59 main-text and 110 SM references**, with no unresolved source labels or duplicate labels, including external cross-document references. Source SHA256 values in the JSON identify the exact staged TeX files checked.

The Wolfram check contains independently specified expressions corresponding to the manuscript; it does not parse TeX equations automatically. The Python density check uses the actual production field grid and parameters. It does not assert validity for arbitrary parameters or for the exactly degenerate zero-mode boundary. The source-label check verifies reference structure, not every manually typed equation number or bibliographic statement.

## Historical audit mapping

The retained `check_deeper_equation_audit.wls` and `check_appendix_C3_effective_mass.wls` were rerun during this validation: respectively **26/26** and **17/17** checks passed, with exit 0. Their historical equation labels and terminology have deliberately not been rewritten. In particular, their positive anomalous `vUpMinus` variable is a spacing magnitude; the revised manuscript defines `v` as the derivative and uses `Abs[v]` for positive spacings and masses.

| Historical identifier | Current identifier |
|---|---|
| SM C.3, Effective mass formulas | SM C.2, Effective mass formulas |
| C.28, spin-up anomalous mass | C.17 |
| C.29, spin-down anomalous mass | C.18 |
| C.30, leading bulk mass | C.19 |
| C.31-C.32, fixed-density index and momentum | C.20-C.21 |
| C.33, chemical-potential scaling | C.22 |
| C.34, inverse-field geometric mass | C.23 |

The current signed derivative is defined in main Eq. (8), with lower-branch expressions in SM Eqs. (C.5) and (C.12). The current main inverse-index expansion retains `1/v`; the absolute Jacobian, LK amplitude, and thermal argument use the appropriate absolute value. The current Eq. (D.13) check separately verifies the recently explicit zero-mode term against production electron-sector selection.

## Scope

No new analytic discrepancy was found in these checked expressions. The historical audits additionally cover the model eigensystems, quantum geometry, LL block algebra, gap asymptotes, local slopes and masses, LK prefactor, and fixed-density thermodynamic derivative cancellation. These are selected symbolic and numerical checks, not an exhaustive proof of every manuscript statement. Figure regeneration, raw numerical provenance, PDF rendering, and APP packaging are separate validation evidence.
