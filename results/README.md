# Measured results

Written by [`python/scripts/run_experiments.py`](../python/scripts/run_experiments.py) (protocol in
[docs/06_experiments_and_ablation.md](../docs/06_experiments_and_ablation.md)). One row per test
image and configuration; metrics on the 8-bit output against the HR reference.

| File | Study | Rows | Key columns |
|---|---|---|---|
| `main_results.csv` | main comparison | 16 images × 7 methods | `method` ∈ {nearest, bilinear, bicubic, lanczos3, wzp_db8, wzp_db8sym, proposed}; `PSNR, SSIM, FSIM, EPSNR, EPSNR_LH, EPSNR_HL, EPSNR_HH`; `seconds` (interpolation time, best of 2); `height, width` |
| `ablation.csv` | ablation study | 16 images × 12 variants | `variant` (A1 … A11); `PSNR, SSIM, EPSNR, EPSNR_LH, EPSNR_HL, EPSNR_HH` |
| `gallery_size.csv` | gallery size | 16 images × 8 sizes × 3 galleries × 3 learners | `J` ∈ {1, 2, 5, 10, 20, 30, 40, 50}; `seed` ∈ {7, 11, 13}; `learner` ∈ {HDP-HMM, HDP-HMM with equal pair weights, least squares}; `train_seconds`; `n_states` |
| `sweeps.csv` | sampling budget | 16 images × 4 budgets | `final_sweeps` ∈ {10, 100, 1,000, 10,000}; `train_seconds`; `n_states` |
| `degradation.csv` | degradation adaptivity | 16 images × 2 test degradations × 4 methods | `test_degradation` ∈ {bicubic, average}; `method` |
| `extended_results.csv` | extended test set ([docs/13](../docs/13_effect_gallery.md)) | 10 images × 7 methods | as `main_results.csv`; fold `S` (bundled model) |
| `extended_stages.csv` | stages of the method | 10 images × (5 stages, LR rounded + 3 stages, LR float) | `stage` ∈ {bicubic, Daub-8 start (WZP), learned filter (WZP), proposed, oracle details}; `lr_quantised`; `PSNR, SSIM, EPSNR`; `err_std` |
| `extended_mtf.csv` | slanted-edge MTF | 8 curves | `method` (HR and every interpolator), `freq` (cycles/pixel), `mtf`, `mtf50` |
| `extended_gratings.csv` | grating modulation | 7 methods × 2 orientations × 8 frequencies | `orientation`, `freq`, `modulation` (output / HR amplitude) |

Every file above has the columns `image` and `fold` (A–D, S), except the MTF and grating curves.

Gibbs-sampler test runs ([docs/10](../docs/10_gibbs_sampling.md)), written by
[`run_gibbs_runs.py`](../python/scripts/run_gibbs_runs.py):

| File | Run | Key columns |
|---|---|---|
| `gibbs_filter_diagnostics.csv` | four chains of the filter learner (fold-A gallery, 3,000 sweeps, burn-in 1,000) | `quantity` (amplitudes a1–a7, occupied states, α, γ, log-likelihood); `mean, sd, q05, q95, rhat, ess, draws` |
| `gibbs_filter_coassignment.csv` | the same chains | 7 × 7 matrix $`P(z_s = z_t)`$ of the frequency bins π/8 … 7π/8 |
| `gibbs_truncation.csv` | truncation K = 2 … 30 | `K, occupied_states, a1 … a7, psnr_foldA, ms_per_sweep` |
| `gibbs_prior_sensitivity.csv` | NIG prior and fixed concentrations | `setting, occupied_states, a1 … a7, psnr_foldA` |
| `gibbs_hmm_samplers.csv` | FFBS against single-site updates, synthetic HMM | `scheme, chain, matched_error_last50, purity_error_last50, sweeps_to_purity_5pct, states_last50, ms_per_sweep, rhat_loglik, ess_loglik` |
| `gibbs_interscale_budget.csv` | inter-scale sampler, 150 and 600 sweeps | `sweeps, burn_in, thin, psnr_foldA, median_abs_gain, p99_abs_gain, seconds` |

`results/gibbs/*.npz` hold the traces drawn in the figures of chapter 10. `results/cache/` (not versioned) holds the
trained models and interpolated images of a local run.
