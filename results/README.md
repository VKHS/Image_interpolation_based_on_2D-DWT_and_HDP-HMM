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

Inference engines ([docs/15](../docs/15_inference_comparison.md)): `results/inference/`, written by
[`run_inference.py`](../python/scripts/run_inference.py) (files listed in [docs/07, Sect. 7.4](../docs/07_python_guide.md)).

Gibbs sampling and EM as stochastic processes ([docs/16](../docs/16_gibbs_as_a_stochastic_process.md),
[17](../docs/17_gibbs_against_em.md), [18](../docs/18_wavelet_trees_and_images.md)): `results/stochastic/`, written by
[`run_stochastic.py`](../python/scripts/run_stochastic.py):

| File | Stage | One row per |
|---|---|---|
| `validation_exact.csv` | five samplers against the exact law over 877 partitions | sampler × forest |
| `validation_sbc.csv` | simulation-based calibration: histogram of the ranks and p-value, with posterior draws at several distances in sweeps | sampler × forest × quantity × distance |
| `validation_long.csv` | the two samplers of the exact HDP, 40 runs of a million sweeps | sampler × quantity |
| `chain_spectrum.csv` | the filter learner's sampler as a Markov chain: eigenvalues, relaxation, mixing and hitting times | problem (68 galleries) |
| `chain_coexistence.csv`, `chain_ridge.csv` | two levels δ apart: relaxation time on a δ × J grid and along the line of equal probability | grid point; J |
| `chain_tv.csv` | distance to the posterior after every sweep, collapsed chain and 4,000 runs of the repository's sampler | problem × start × sweep |
| `chain_clt.csv`, `chain_clt_*.npz` | error bars of averages: exact and estimated | quantity; run |
| `chain_temperature.csv`, `chain_annealing.csv` | powers of the likelihood; success of annealing, restarts and the sampler | power; budget |
| `em_gibbs_rates.csv` | eigenvalues of the EM rate matrix and of the lag-one matrix of Gibbs | problem (24) |
| `ladder.csv`, `ladder_traces.npz` | hard EM, EM, stochastic EM and Gibbs from the same 400 random starts | problem × start × algorithm |
| `ladder_noise.csv` | what stops a noisy algorithm: draw or mode of the parameters, transition rows and emissions apart | variant × start |
| `escape.csv`, `escape_jumps.csv` | sweeps until four merged states are separated | chain; visit to a merge pattern |
| `processes.csv`, `process_truth.csv`, `process_traces.npz` | twelve learners on twelve processes | process × data set × learner |
| `processes_smoothing.csv` | the EM learners again with one pseudo-count per transition, or only per initial state | process × data set × learner |
| `length.csv`, `phase.csv` | data length; persistence × distance | setting × data set × learner |
| `coverage.csv` | 90 % credible and Wald intervals | setting × data set × parameter × method |
| `tree_truth.csv`, `tree_runs.csv`, `tree_example.npz` | synthetic wavelet trees | state; J × set × image × learner |
| `image_methods.csv`, `image_trees.csv`, `image_reliability.csv`, `image_maps.npz` | 42 test images | image × method; image × orientation × learner; class |
| `galleries.csv`, `gallery_reference.csv`, `gallery_problems.npz` | the filter learner on galleries of 1–16 pairs | fold × gallery × J × engine × image |

Learners of the benchmark ([docs/17, Sect. 17.11](../docs/17_gibbs_against_em.md)): `results/benchmark/`, one file per
contributed learner, `learner\|process\|rep\|excess_loss\|seconds`, written by
`python -m dwt_hdphmm.stochastic.benchmark --save` ([CONTRIBUTING.md](../CONTRIBUTING.md)).

Reproducibility ([docs/19](../docs/19_reproducibility.md)), written by [`reproduce.py`](../python/scripts/reproduce.py):

| File | Content |
|---|---|
| `MANIFEST.csv` | for every stored file: size, checksum, command, seeds, run time, chapter, and the figures and tables that use it |
| `environment.json` | versions of Python, packages, compiler and C library, and the processor, of the last complete run |
| `reproduction_check.csv` | the last complete check: which part was computed again, how many values agree, the largest deviation |

`results/gibbs/*.npz` hold the traces drawn in the figures of chapter 10. `results/cache/` (not versioned) holds the
trained models and interpolated images of a local run.
