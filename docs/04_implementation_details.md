# 4. Implementation details

## 4.1 Repository layout

```text
.
├── python/
│   ├── dwt_hdphmm/            the Python package
│   │   ├── rng.py             portable MINSTD generator (uniform, normal, gamma, beta, Dirichlet)
│   │   ├── filters.py         Daub-8 magnitude, symmetric filter bank, DCT design matrix, QMF
│   │   ├── dwt.py             matrix 2D-DWT, inverse, multi-level, wavelet zero padding
│   │   ├── resize.py          MATLAB-compatible imresize (nearest, bilinear, bicubic, lanczos3)
│   │   ├── imageio_utils.py   loading, luma, YCbCr, rounding, degradation
│   │   ├── transband.py       trans-band computation: cubic spline + curvature-preserving fit
│   │   ├── hdphmm.py          weak-limit HDP-HMM, blocked Gibbs sampler, CRP seating, NIG evidence
│   │   ├── filter_learning.py highest-PSNR fits (LM), sequential HDP-HMM filter learning
│   │   ├── interscale.py      inter-scale chains, training, gain prediction
│   │   ├── model.py           Config, Model (interpolate, save, load), train, make_pairs
│   │   ├── metrics.py         PSNR, SSIM, FSIM (phase congruency), EPSNR, sub-band EPSNR
│   │   ├── baselines.py       nearest, bilinear, bicubic, Lanczos-3, Daub-8 wavelet zero padding
│   │   ├── datasets.py        test images, folds, galleries
│   │   ├── evaluation.py      evaluation protocol shared by scripts and tests
│   │   ├── diagnostics.py     MCMC diagnostics: autocorrelation, IAT, ESS, split R-hat, co-assignment
│   │   ├── inference/         fifteen inference engines for the filter learner (chapters 14-15):
│   │   │                      core (problem, partitions, franchise prior, Posterior), exact enumeration,
│   │   │                      samplers, EM / hard EM / SVA, VB / SVI / memoized VB, HMM tools,
│   │   │                      synthetic scenarios, synthetic image galleries, pilot data and
│   │   │                      per-image diagnostics
│   │   ├── stochastic/        chapters 16-18: C kernel (_kernel.c) and front-end of six HDP-HMM samplers,
│   │   │                      EM, stochastic EM and hard EM on sequences and trees; exact partition
│   │   │                      chain, twelve synthetic processes, wavelet trees, exact scores;
│   │   │                      GibbsHMM and EMHMM (estimators.py), the benchmark (benchmark.py)
│   │   ├── examples/          side examples of chapters 10-13: gibbs, dp, wavelets, targets, effects;
│   │   │                      learners/ contributed to the benchmark
│   │   ├── data/              the default model, so that an installed package can interpolate
│   │   └── cli.py             python -m dwt_hdphmm interpolate | evaluate | train
│   ├── tests/                 156 pytest tests (unit, property, sampler, inference engines, stochastic processes, synthetic data, side examples, documentation, smoke)
│   ├── requirements-lock.txt  exact versions behind the stored results
│   └── scripts/               experiments, figures, block diagrams, moving figures, notebooks, tables, golden vectors;
│                              reproduce.py checks the stored results (chapter 19)
├── notebooks/                 three executed notebooks: interpolation, Gibbs sampling against EM, benchmark
├── matlab/
│   ├── core/                  the same algorithm, function by function (dh_*.m, DhRng, DhHdpHmm),
│   │                          and dh_mcmc_diagnostics, dh_dp, dh_wavelet_tools for the side examples
│   ├── inference/             exact posterior by enumeration, Baum-Welch EM, small-variance asymptotics;
│   │                          forest sampler, EM on a forest, partition chain (dh_forest_*, dh_partition_chain)
│   ├── metrics/               dh_psnr, dh_ssim, dh_fsim, dh_phase_congruency, dh_edge_metrics
│   ├── baselines/             dh_baseline
│   ├── demos/                 demo_quickstart, demo_walkthrough, demo_evaluate_all, and the demos of
│   │                          chapters 10-13 (Gibbs sampling, Dirichlet processes, wavelet design, effect gallery)
│   └── tests/                 parity tests against golden vectors, property tests, smoke test
├── models/                    pre-trained models (.npz for Python, .mat for MATLAB)
├── data/test_images/          16 test images (+ colour versions) and 10 extended test images
├── data/synthetic/            32 generated images of the synthetic galleries of chapter 15 + manifest.csv
├── results/                   measured results (CSV) of every experiment; results/inference/ holds the
│                              engine comparison (CSV, NPZ) and the checkpoints of the pilot folds,
│                              the synthetic image galleries and the simulated problems;
│                              results/stochastic/ holds the runs of chapters 16-18
├── paper_results/             Tables 1–6 of the article transcribed to CSV
└── docs/                      this documentation, figures/, diagrams/, motion/ (moving figures) and media/ (front page)
```

## 4.2 Article → code

| Article | Python | MATLAB |
|---|---|---|
| Fig. 1 — three-level 2D-DWT of the LR image | `dwt.wavedec2` | `dh_wavedec2` |
| Fig. 2 / Fig. 9 — inverse 2D-DWT with the LR image as LL | `dwt.idwt2`, `Model.interpolate` | `dh_idwt2`, `dh_interpolate` |
| Fig. 3 — flowchart (training box) | `model.train` → `learn_filter` → `train_interscale` | `dh_train` |
| Fig. 3 inset — Daub-8 in the frequency domain | `filters.daub8_start`, `paper_grid_amplitude` | `dh_filters('daub8')`, `dh_filters('grid')` |
| Figs. 4–5, Eq. (2) — two-state model | `hdphmm.two_state_assignment`, `HDPHMM.init_params_from_assignment` | `dh_two_state_assignment`, `DhHdpHmm.init_params_from_assignment` |
| Eq. (1), (3), Fig. 6 — DPMM, HDP, HDP-HMM | `hdphmm.HDPHMM` | `DhHdpHmm` |
| Eqs. (4)–(10) — CRP conditionals | `HDPHMM.crp_seat`, `sweep_shared_collapsed` | `DhHdpHmm.crp_seat`, `sweep_shared_collapsed` |
| Fig. 3 steps 1–3 — hyper-parameters, mixture parameters, posterior of the clusters | `sample_hyper`, `sample_emissions`, `ffbs` / collapsed update | same method names |
| "highest PSNR for each binary set" | `filter_learning.lm_fit` | `dh_lm_fit` |
| "posterior ... sampled 10,000 times ... takes the output as initial distribution for the next LR–HR set" | `filter_learning.learn_filter`, `Config.paper()` | `dh_learn_filter`, `dh_config('paper')` |
| "symmetricizing operation of the coefficients" | `filters.amplitude_to_half`, `half_to_full` | `dh_filters('half')`, `dh_filters('full')` |
| Sect. 2-C — inter-scale dependencies (HDP) | `interscale.train_interscale`, `forward_gain`, `predict_details` | `dh_train_interscale`, `dh_forward_gain`, `dh_predict_details` |
| Sect. 2-E, Figs. 7–8 — trans-band computation | `transband.transband` | `dh_transband` |
| Tables 2–3 — PSNR, SSIM, FSIM, EPSNR of LH/HL/HH | `metrics`, `evaluation.evaluate` | `dh_psnr`, `dh_ssim`, `dh_fsim`, `dh_edge_metrics` |
| Tables 5–6 — galleries Ga.1–Ga.5 | `scripts/run_experiments.py gallery` | `dh_datasets('gallery', ...)` |

## 4.3 Design decisions

The article describes the method at the level of its blocks; an implementation has to fix every
detail. Each decision below states what the article gives, what the code does, and why.

**D1. Daub-8 is the 16-tap Daubechies filter with 8 vanishing moments.** The inset of Fig. 3 of
the article plots 16 frequency samples rising to $`\sqrt2`$ at the centre — the sampling grid of
a 16-tap filter with $`|H(0)| = \sqrt2`$.

**D2. Symmetric (linear-phase) filters, parameterised by 8 numbers.** The article symmetrises
the coefficients after every sampling operation. The code represents the filter by its half
filter, so every filter it ever evaluates is symmetric; the amplitude samples are an exact
re-parameterisation (scaled DCT-II). The ablation (A1, A1b) shows why: the extremal-phase Daub-8
loses 13.9 dB through its group delay, and still 3.2 dB after the best integer shift.

**D3. The DC amplitude is a constraint, not a learned coefficient.** $`A_0 = \sum h = \sqrt2`$
keeps $`LL_0 = 2X`$ a valid LL sub-band. If the DC bin is left free, it can join the state of the
boosted mid-band bins, and tying then scales the brightness of every output image. The HDP-HMM
therefore models the 7 bins $`\pi/8 \dots 7\pi/8`$.

**D4. Highest-PSNR filter of a pair by Levenberg–Marquardt.** The WZP reconstruction is bilinear
in the taps, so the Jacobian is exact and 8 iterations converge from the previous posterior. The
fit also yields the Laplace covariance used in D7.

**D5. One hidden path shared by all pairs (the tying).** Every LR–HR pair observes the same
filter, so the frequency-coefficient sequences of all pairs are emissions of one hidden state
path over the 7 bins. Giving each pair its own path lets the states fit each pair separately and
quantises the posterior mean to the cluster means of individual pairs.

**D6. Collapsed node-block updates.** The state of a bin is resampled with the emission
parameters integrated out (the conditionals of Eqs. 4–10 applied to the block of $`J`$
observations of the bin). With uncollapsed updates a state whose parameters sit between two
groups of bins cannot split, because moving one block alone never raises the likelihood under
the current parameters; with the evidence ratio an empty state is a proper new cluster and
splits happen. The remaining blocked steps (CRT, $`\beta`$, $`\pi`$, emissions, $`\alpha`$,
$`\gamma`$) follow every sweep.

**D7. Precision weights.** Each pair enters with the precision of its own likelihood,
$`y \sim \mathcal N(\mu, \sigma^2/w)`$, $`w`$ from the Laplace variances relative to their median.
A nearly flat patch carries almost no information about the high-frequency bins, and its weight
there is correspondingly small. The gallery-size study measures the effect against equal weights
(Sect. 6.7): with five pairs the weights make the result better and less variable
(30.782 ± 0.018 dB against 30.768 ± 0.048 dB), from ten pairs on the two differ by less than
0.005 dB, and with two pairs one of the three galleries is better served by equal weights.

**D8. The Daub-8 start seeds the model but is not an observation.** The two-state split of the
Daub-8 coefficients initialises the state parameters and the path, and the first pair is seated
against it (Eqs. 4–10). Daub-8 is not appended to the data: as a pseudo-observation it would pull
the posterior back towards Daub-8 in every sweep and merge bins that the pairs separate.

**D9. Prior of the filter emissions.** NIG with $`m_0 = 0.5`$ (the middle of the amplitude
range), $`k_0 = 10^{-3}`$, $`a_0 = 2`$, $`b_0 = 4\cdot10^{-4}`$ (prior noise s.d. of a
coefficient ≈ 0.02). The small $`k_0`$ lets a state mean move anywhere in the amplitude range: the
prior variance of $`\mu`$ is $`\sigma^2/k_0`$.

**D10. Pixel-centre alignment and half-sample symmetric extension.** The analysis window of
output $`k`$ is centred at $`2k + \tfrac12`$, the alignment of MATLAB's bicubic and box
down-sampling, and the borders are extended half-sample symmetrically, the extension that keeps a
symmetric filter bank symmetric at the borders. Combined with D2, the WZP output has no shift
relative to the HR grid.

**D11. Trans-band geometry and curve fitting.** The article describes the expansion in words and
in Fig. 8. The code places level-0 samples at quarter offsets from their parents (the geometry of
the symmetric filter bank) and keeps the literal grid alignment of Fig. 8 as variant A10. The
curvature-preserving fit is a minmod-limited quadratic (Sect. 2.9): it maintains the curvature of
a hillside, follows the convexity of the changes, and never overshoots across an inflection —
the three properties the article asks of it.

**D12. Inter-scale observations.** The two-state model is a model of coefficient magnitude
(large/small), so the chain observations are $`\log_2(1 + |W|)`$, standardised per orientation.
The logarithm turns the heavy-tailed magnitudes (Fig. 4) into near-Gaussian state emissions.

**D13. From the hidden level-0 state to level-0 values.** The hidden finest state selects a gain
$`a_k`$ that scales the trans-band shape (leaf regression $`w \sim \mathcal N(a_k t, s_k^2)`$).
The targets are the detail sub-bands of the residual $`Y - \mathrm{WZP}(X)`$: the details must add
what the learned LL path leaves out, not what an ideal transform would hold.

**D14. Bit-reproducible sampling in both languages.** Python and MATLAB draw from the same
portable generator (MINSTD $`x_{n+1} = 48271\,x_n \bmod (2^{31}-1)`$, Box–Muller normals,
Marsaglia–Tsang gamma variates with a log-space boost for shapes below 1, Dirichlet and Beta from
normalised gamma variates) and consume the numbers in the same order. A trained model, a sampler
trace or a gallery is the same in both languages, and the MATLAB tests compare the samplers sweep
by sweep with Python.

**D15. MATLAB-compatible resizing without toolboxes.** `imresize` (antialiased bicubic
down-sampling, Keys kernel $`a = -0.5`$, and the nearest/bilinear/bicubic/Lanczos-3 baselines) is
implemented as explicit resize matrices from MATLAB's contribution rule, so that degradations and
baselines are identical in Python and MATLAB and the MATLAB code needs no Image Processing
Toolbox.

**D16. Evaluation on 8-bit outputs.** Every method's output is rounded half up and clipped to
0…255 before any metric, as an 8-bit image would be stored.

## 4.4 Hyper-parameters

| Parameter | Default | Meaning | Where |
|---|---|---|---|
| `half_length` $`M`$ | 8 | half filter length (16 taps) | `FilterLearningConfig` |
| `lm_iters` | 8 | Levenberg–Marquardt iterations per pair | `FilterLearningConfig` |
| `sweeps_per_pair` | 100 | Gibbs sweeps after each new pair | `FilterLearningConfig` |
| `final_sweeps` | 1,000 | sweeps after the last pair (article: 10,000 → `Config.paper()`) | `FilterLearningConfig` |
| `burn_in_frac` | 0.5 | discarded fraction of each cycle | `FilterLearningConfig` |
| `two_state_threshold` | 0.5 | blue if $`a_k \ge 0.5`$ | `FilterLearningConfig` |
| `precision_weights` | True | Laplace precision of every pair | `FilterLearningConfig` |
| `K` | 12 | weak-limit truncation (both HDP-HMMs) | `HDPHMMConfig` |
| `alpha`, `gamma` | 1, 1 (initial) | concentrations, resampled with Ga(1, 1) priors | `HDPHMMConfig` |
| `m0, k0, a0, b0` (filter) | 0.5, 1e-3, 2, 4e-4 | NIG base measure of the frequency coefficients | `FilterLearningConfig.hdp` |
| `m0, k0, a0, b0` (inter-scale) | 0, 0.01, 2, 0.05 | NIG base measure of the standardised log-magnitudes | `InterscaleConfig.hdp` |
| `r0, l0, c0, d0` | 0, 1, 2, 1 | NIG prior of the leaf regression gains | `InterscaleConfig.hdp` |
| `sweeps`, `burn_in`, `thin` | 150, 75, 15 | inter-scale sampler (5 kept samples) | `InterscaleConfig` |
| `max_chains_per_pair` | 512 | chains per pair and orientation | `InterscaleConfig` |
| `gain_model` | `"hdp"` | `"hdp"`, `"constant"`, `"edge"`, `"none"`, `"oracle"` | `InterscaleConfig` |
| `transband_mode`, `alignment` | `"paper"`, `"centered"` | trans-band rule and geometry | `InterscaleConfig` |
| `seed` | 2022 | seed of the portable generator | `Config` |
| gallery | 30 pairs, 128 × 128 HR, seed 7 | training data | `datasets.gallery` |

`Config.fast()` (10/40 filter sweeps, 20 inter-scale sweeps) is the budget of the smoke tests;
`Config.paper()` sets 10,000 sweeps per cycle.

## 4.5 Random-number consumption order

The order is part of the specification, because it is what makes the two implementations
produce identical samples:

* **collapsed filter sweep:** one uniform per bin (bins 1 … 7) → CRT (one uniform per customer,
  restaurants in the order [initial, state 0, …, state K−1], states inner) → $`\beta`$ (K
  log-gammas) → $`\pi_0`$ (K) → $`\pi_j`$, $`j = 0..K-1`$ (K each) → emissions
  ($`k = 0..K-1`$: gamma, then normal) → $`\alpha`$ (per restaurant: beta, uniform; then gamma)
  → $`\gamma`$ (beta, uniform, gamma);
* **inter-scale sweep:** FFBS (nodes $`T-1 \dots 0`$, one uniform per chain each) → the same
  blocked steps, with the leaf gains (gamma, normal per state) after the Gaussian emissions;
* **gallery:** two uniforms per patch position;
* **CRP seating:** one uniform per seated observation.

## 4.6 Metrics

All metrics compare the 8-bit output with the HR reference on the full image.

| Metric | Definition |
|---|---|
| PSNR | $`10\log_{10}(255^2/\mathrm{MSE})`$ |
| SSIM | Wang et al. (2004): 11 × 11 Gaussian window, $`\sigma = 1.5`$, $`K = (0.01, 0.03)`$, mean over the valid region |
| FSIM | Zhang et al. (2011): phase congruency (log-Gabor bank, 4 scales × 4 orientations, Kovesi noise compensation) and Scharr gradient magnitude, $`T_1 = 0.85`$, $`T_2 = 160`$, images averaged and down-sampled by $`F = \max(1, \mathrm{round}(\min(H, W)/256))`$ |
| EPSNR | PSNR over the edge pixels of the HR reference: Sobel gradient energy above 4× its mean (MATLAB's automatic Sobel threshold), no thinning |
| EPSNR of LH₀ / HL₀ / HH₀ | the output and the reference are both decomposed one level with a fixed filter bank (the symmetrised Daub-8), and the PSNR of each detail sub-band is taken over the HR edge map pooled 2 × 2 onto the sub-band grid. The fixed filter bank measures every method — wavelet-based or not — identically |

## 4.7 Model files

`Model.save` writes `.npz` (Python) or `.mat` (read by MATLAB's `load`; `dh_save_model` writes the same layout) with the same fields:

| Field | Content |
|---|---|
| `c`, `h`, `g` | half filter, 16-tap scaling filter, highpass filter |
| `seed`, `degradation`, `gain_model`, `transband_mode`, `alignment` | configuration |
| `{LH,HL,HH}_mean`, `_std` | standardisation of the chain observations |
| `{LH,HL,HH}_const_gain` | least-squares constant gain (variant A7) |
| `{LH,HL,HH}_pi0`, `_Pi`, `_mu`, `_sig2`, `_ra` | posterior samples: initial and transition probabilities, emission means and variances, leaf gains |
| `{LH,HL,HH}_nsamples` | number of kept samples |

Bundled models: `models/dwt_hdphmm_bicubic_x2` (fold S: trained on 30 pairs from all fourteen
photographs; the general-purpose model) and `models/dwt_hdphmm_bicubic_x2_foldA` (fold A: trained
without `camera`, `brick`, `rocket` and `hubble`, used by the quick-start examples so that the
example image is unseen).

## 4.8 Python ↔ MATLAB parity

[`python/scripts/make_golden.py`](../python/scripts/make_golden.py) writes reference vectors to
`matlab/tests/golden/*.mat`; the MATLAB tests compare their own results with them:

| Test | Compares | Tolerance |
|---|---|---|
| `test_rng_golden` | uniform stream, normals, log-gamma, Beta, Dirichlet | exact / 1e-12 |
| `test_filters_golden` | DCT matrix, Daub-8 magnitude and start, grid, QMF, time-domain Daub-8 | 1e-12 (1e-9 for the root-finding Daub-8) |
| `test_dwt_golden` | one- and three-level DWT, inverse, Haar, periodic Daub-8 | 1e-10 – 1e-11 |
| `test_resize_golden` | every imresize kernel, the degradations | 1e-13, LR images exact |
| `test_transband_golden` | spline matrix, CPCF (both alignments), LH/HL/HH, spline-only | 1e-11 – 1e-12 |
| `test_metrics_golden` | PSNR, SSIM, phase congruency, FSIM, Sobel mask, EPSNR | 1e-9 – 1e-12, mask exact |
| `test_hdphmm_golden` | two-state starts, CRP seating, CRT tables, state paths sweep by sweep (Gaussian, leaf and shared-path samplers) | exact |
| `test_filter_learning_golden` | LM fit, per-pair estimates, learned filter, occupied-state and hyper-parameter traces, final path | 1e-7, paths exact |
| `test_interscale_golden` | chain observations, standardisation, constant gains, final states, gain map, LH₀/HL₀/HH₀ | 1e-8 – 1e-12, states exact |
| `test_inference_golden` | Bell(7) partitions, weak-limit and HDP partition priors, exact posterior (partition law, log evidence, amplitude moments, co-assignment, α, γ), one EM run, SVA objective of every partition and its minimiser | 1e-8 – 1e-11, partitions and minimiser exact |
| `test_stochastic_golden` | forest sampler with regression leaves and sticky forest sampler over 20 sweeps, EM on a forest (12 iterations), start values, exact partition chain (transition row, stationarity, second eigenvalue, hitting times, distance to the posterior, CLT variance) | 1e-7 – 1e-13, state paths exact |
| `test_pipeline_golden` | gallery, end-to-end training on a small gallery, interpolated patch | 1e-6 – 1e-7, gallery exact |

Discrete quantities (state paths, table counts, galleries) are compared exactly: one differing
random number would change them.
