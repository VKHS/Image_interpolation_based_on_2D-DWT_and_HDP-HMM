# 8. MATLAB guide

The MATLAB implementation in [`matlab/`](../matlab) is a function-by-function counterpart of the
Python package. It uses base MATLAB only (R2016b or newer for implicit expansion, `repelem` and
local functions in scripts); no Image Processing, Wavelet or Statistics toolbox is needed — the
resizing, the metrics and the random number generator are part of the code.

## 8.1 Setup and quick start

```matlab
>> cd matlab
>> setup_paths                 % adds core/, metrics/, baselines/, demos/, tests/
>> demo_quickstart             % 2x interpolation of 'camera' with the bundled fold-A model
>> run_all_tests               % parity with Python + properties + smoke test
```

`demo_quickstart` loads `models/dwt_hdphmm_bicubic_x2_foldA.mat` (trained without `camera`),
degrades `camera` with the MATLAB-compatible bicubic down-sampling, interpolates it, prints PSNR
and SSIM of bicubic interpolation and of the method, and shows a zoom. The same computation in
Python gives 29.90 dB / 0.8641 (bicubic) and 30.71 dB / 0.8870 (proposed). Set `TRAIN = true` at
the top of the demo to train the model in MATLAB instead.

## 8.2 Main functions

| Task | Function |
|---|---|
| configuration | `cfg = dh_config()` · `dh_config('paper')` (10,000 sweeps per cycle) · `dh_config('fast')` |
| test images, folds, galleries | `dh_datasets('load', 'camera')`, `dh_datasets('training_for', 'A')`, `[pairs, info] = dh_datasets('gallery', names, 30, 128, 7)` |
| degradation | `lr = dh_image_utils('degrade', hr, 'bicubic')` (or `'average'`) |
| training | `model = dh_train(pairs, cfg, verbose)` → filter learning (`dh_learn_filter`) + inter-scale model (`dh_train_interscale`) |
| interpolation | `[y, parts] = dh_interpolate(model, lr)`; `parts.bands`, `parts.gains`, `parts.shapes` |
| model files | `dh_save_model(model, 'm.mat')`, `model = dh_load_model('m.mat')` — the same file layout as Python's `Model.save('m.mat')` |
| filters | `dh_filters('daub8')`, `'full'`, `'half'`, `'amp'`, `'qmf'`, `'grid'`, `'dct'`, `'haar'`, `'freqz'`; `dh_daub_magnitude`, `dh_daubechies_filter` |
| 2D-DWT | `dh_dwt2`, `dh_idwt2`, `dh_wavedec2` (`dec.LL`, `dec.details{j} = {LH, HL, HH}`), `dh_waverec2`, `dh_wzp`, `dh_analysis_matrix` |
| trans-band | `dh_transband(B, 'LH')`, `dh_spline_matrix`, `dh_cpcf_expand`, `dh_minmod` |
| HDP-HMM | `DhHdpHmm` (handle class: `sweep`, `sweep_shared_collapsed`, `ffbs`, `sample_tables`, `sample_emissions`, `sample_hyper`, `crp_seat`, `init_params_from_assignment`), `dh_nig_log_evidence`, `dh_nig_log_evidence_w` |
| random numbers | `DhRng(seed)` (`uniform`, `normal`, `log_gamma`, `gamma`, `beta`, `dirichlet`), `dh_categorical` |
| inference engines (chapter 14) | `P = dh_inf_problem(Y, W, prior)`; `post = dh_exact_posterior(P, 'model', 'weak-limit' \| 'hdp', 'hyper', 'integrate' \| 'fixed')` (all Bell(7) partitions, α and γ integrated on a grid); `dh_em_fit(P, K, DhRng(seed))` (Baum–Welch, MAP emissions); `dh_sva_cost`, `dh_sva_exact` (small-variance asymptotics); `dh_set_partitions`, `dh_franchise_terms`, `dh_log_prior_partition`, `dh_forward_backward` |
| Gibbs sampling and EM on a forest (chapters 16–18) | `parent` (n × 1, `parent(i) < i`, 0 = root) describes sequences and quad-trees; `st = dh_forest_start(parent, y, z, K, prior)`; `[st, tr] = dh_forest_gibbs(parent, y, st, prior, sweeps, DhRng(seed), 'sticky', false, 'leaf', [])` (blocked weak-limit HDP-HMM); `[st, trace, G] = dh_forest_em(parent, y, st, prior, max_iter, tol)`; `dh_forest_upward`, `dh_forest_loglik`; `ch = dh_partition_chain(ex.log_weights)` (877 × 877 transition matrix, eigenvalue, hitting times, distance to the posterior, CLT variance) |
| metrics | `dh_psnr`, `dh_ssim`, `dh_fsim`, `dh_phase_congruency`, `dh_edge_metrics('epsnr' \| 'mask' \| 'pool' \| 'subband', ...)` |
| baselines | `dh_baseline('nearest' \| 'bilinear' \| 'bicubic' \| 'lanczos3' \| 'wzp_db8' \| 'wzp_db8sym', lr)`, `dh_imresize` |

Indices follow MATLAB conventions (1-based); HMM states are numbered 1…K and the two-state seed
uses 1 = blue, 2 = red. Everything else — shapes, orientation naming, defaults — is the same as in
Python.

## 8.3 Demos

| Demo | What it does |
|---|---|
| `demo_quickstart` | load the fold-A model (or train it), interpolate `camera`, print PSNR/SSIM, show a zoom |
| `demo_walkthrough` | the whole algorithm on `chelsea`: gallery, Daub-8 start vs learned amplitude on the 16-point grid, Gibbs traces (occupied states, α, γ), three-level decomposition, trans-band shapes and gain maps, evaluation |
| `demo_evaluate_all` | the cross-validated protocol of Sect. 6.1 (five folds, four methods, PSNR/SSIM/FSIM/EPSNR) → `results/matlab_results.csv` |
| `demo_gibbs_side_examples` | chapter 10: Gibbs sampling of a correlated Gaussian (ESS against theory, blocked draws), label switching in a mixture, FFBS against single-site state updates in `DhHdpHmm` |
| `demo_dirichlet_processes` | chapter 11: stick breaking, Chinese restaurant process, CRT distribution, weak-limit prior, HDP-HMM prior draws |
| `demo_wavelet_design` | chapter 12: cascade algorithm, vanishing moments, five coefficient designs on the fold-A test images, ramp error and noise gain, filter-bank distortion |
| `demo_effect_gallery` | chapter 13: the stages of the method on the ten extended images with the bundled model, and the `cell` control |
| `demo_inference_engines` | chapter 14: the fold-A gallery (30 pairs), its exact posterior over the 877 partitions of the bins (weak limit and HDP), EM with K chosen by BIC, and the global minimum of the small-variance-asymptotics objective — the same numbers as Python (log p(Y) = 408.863, P(bins 6, 7 tied) = 0.963) |
| `demo_stochastic` | chapters 16–17: the filter learner's sampler as a Markov chain on 877 partitions (relaxation time, hitting times, distance to the posterior), and one hidden Markov sequence learned by the blocked Gibbs sampler and by EM from the same start |

The four demos of chapters 10–13 print the Python values of the chapters next to their own; they
use the side-example functions `dh_mcmc_diagnostics`, `dh_dp` and `dh_wavelet_tools` (base MATLAB).

## 8.4 Tests

`run_all_tests` runs fourteen test groups and prints `PASS`/`FAIL` per group:

* **Golden-vector parity** (`test_*_golden`): the MATLAB result of every module is compared with
  vectors written by the Python implementation ([`python/scripts/make_golden.py`](../python/scripts/make_golden.py),
  stored in `matlab/tests/golden/`). Because both languages draw from the same portable generator
  in the same order, the samplers are compared sweep by sweep and state paths must match exactly.
  The tolerances are listed in [Sect. 4.8](04_implementation_details.md#48-python--matlab-parity).
* **Inference engines** (`test_inference_golden`): the 877 partitions, the weak-limit and HDP partition
  priors, the exact posterior (partition law, log evidence, amplitude moments, co-assignment, α and γ),
  one EM run with the portable generator and the small-variance-asymptotics objective of every partition
  against Python (tolerance 10⁻⁸–10⁻¹¹; the partitions and the SVA minimiser exactly).
* **Stochastic processes** (`test_stochastic_golden`): 20 sweeps of the forest sampler, blocked with
  regression leaves and sticky, state by state against Python; 12 EM iterations on the same forest; the
  exact partition chain: transition probabilities, second eigenvalue, hitting times, distance to the
  posterior and the variance constant of the central limit theorem (tolerance 10⁻⁷–10⁻¹³).
* **Properties** (`test_properties`): perfect reconstruction (Haar in symmetric mode, Daub-8 in
  periodic mode), near-perfect reconstruction with the symmetrised Daub-8, orientation of LH/HL,
  WZP of a constant, antisymmetric QMF, CPCF exact on quadratics, the quarter-offset grid.
* **Smoke test** (`smoke_test`): training with `dh_config('fast')` on a small gallery,
  interpolation, output range, save/load round trip.

After a change in the Python implementation, `python python/scripts/make_golden.py` regenerates
the golden vectors; `make_golden.py hdphmm inference` (names without the `golden_` prefix) writes
only the files named.
