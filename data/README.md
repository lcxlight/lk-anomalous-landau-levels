# Numerical data

This model study generates its numerical evidence from the equations in the paper; no external experimental dataset is required. Accepted small CSVs live beside their figures at `figures/appendix_numerics_fresh/` and `figures/spin_counting_diagnostics/`. These CSVs are unchanged from public baseline 0e7f6ef; the resubmission updates presentation and code-to-figure consistency.

| Artifact | Meaning |
|---|---|
| appD1_lambda1_deltaOmega_M_wide_metrics.csv | 48 density/temperature thermodynamic summaries |
| appD2_lambda1_magnetization_fft_peaks.csv | 6 density rows of FFT and counting-frequency evidence |
| appD3_lambda1_zero_aligned_windows.csv | 18 W0/W1/W2 windows, endpoints and representative fields |
| appD4_lambda1_window_p1_damping.csv | 144 p=1 amplitudes (6 densities, 3 windows, 8 temperatures) |
| appD4_lambda1_window_p1_fit_summary.csv | 18 one-parameter LK fits |
| appD5_lambda1_effective_mass_summary.csv | 18 fitted masses, theory comparison and plotted flags |
| electron_LL_near_fermi_summary_dense_public.csv | 1800 dense field/density points for SM Fig. D.3 |

Two W2 mass rows have `plotted=False`; they remain in the evidence CSV but are omitted from the corresponding SM table/figure because their damping signals are unreliable. Printed table values are rounded. Finite-window FFT peak positions need not exactly equal counting frequencies.

Use `python code/figure-reproduction/verify_data.py` to check the paper's tables and representative numerical claims. The full safe rerun is documented in the figure map. Main Fig. 3 and Fig. 4 both use the canonical D3/D4/D5 script and CSV chain, including the same upper-panel windows in Fig. 3. No legacy S4 amplitude/mass CSV is a current input.
