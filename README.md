# Image interpolation based on 2D-DWT and HDP-HMM

**Abdolvahab Khalili Sadaghiani** · Department of Electrical Engineering, Linköping University ·
[ORCID 0000-0003-4870-2768](https://orcid.org/0000-0003-4870-2768)

Python and MATLAB implementation, documentation and experiments for the method of the article

> A. Khalili Sadaghiani and B. Forouzandeh, **"Image interpolation based on 2D-DWT and HDP-HMM"**,
> *Pattern Analysis and Applications* 25, 361–377 (2022). [doi:10.1007/s10044-022-01057-4](https://doi.org/10.1007/s10044-022-01057-4)

The method magnifies an image 2× by treating the low-resolution (LR) image as the LL sub-band of
the high-resolution (HR) image and **learning the 2D-DWT filter bank itself** from a small gallery
of LR–HR pairs. The 16-tap scaling filter starts from Daubechies-8 described in the frequency
domain, where its coefficients form the two states of the classic wavelet model — large passband
(blue) and small stopband (red) coefficients. A hierarchical Dirichlet process hidden Markov
model (HDP-HMM) lets the data decide how many states the filter needs, and a blocked Gibbs
sampler learns it sequentially, pair by pair. The learned filter bank decomposes the LR image
three levels; a direction-aware **trans-band computation** carries the level-1 detail sub-bands
to level 0; an inter-scale HDP-HMM over coarse-to-fine wavelet chains sets their gains; and an
inverse 2D-DWT produces the HR image.

![Complete workflow](docs/diagrams/pipeline_overview.png)

## At a glance

* **Every block of the article is implemented** — Daub-8 frequency-domain start, two-state model,
  HDP-HMM with Chinese-restaurant seating (Eqs. 4–10) and blocked Gibbs sampling, sequential
  learning, symmetrising step, three-level 2D-DWT, trans-band computation, inter-scale model,
  inverse 2D-DWT — in **Python** ([`python/`](python)) and **MATLAB** ([`matlab/`](matlab)).
* **One sample path in both languages:** Python and MATLAB draw from one portable random number
  generator in the same order, and the MATLAB tests compare their Gibbs samples with Python's
  sweep by sweep.
* **Measured on 16 redistributable test images** with 4-fold cross-validation (a test image never
  enters its own training gallery): **30.80 dB** mean PSNR against 29.60 dB for bicubic
  interpolation, better than bicubic on every image (+0.28 to +2.08 dB) and better than Lanczos-3
  on every image.
* **A 12-variant ablation study** isolates each block: symmetrisation of Daub-8 (+13.9 dB), the
  learned filter bank (+0.47 dB over the Daub-8 start), the nonparametric state space (+0.99 dB
  over the two-state model) and the trans-band and inter-scale stage (±0.00 dB; +2.17 dB with the
  true level-0 sub-bands, the bound for any detail predictor).
* **Ten further test images** never used in training — slanted edge, sine gratings, dead leaves,
  fractal noise, checkerboard, phantom, blobs, rendered text and two photographs — measure the
  effect stage by stage: +1.14 dB over bicubic on average, MTF50 0.238 instead of 0.194
  cycles/pixel, full contrast up to 0.18 cycles/pixel, and one image where the method loses, with
  the two mechanisms behind it isolated ([chapter 13](docs/13_effect_gallery.md)).
* **The samplers under test** ([chapter 10](docs/10_gibbs_sampling.md)): four chains of the filter
  learner from four initial states reach the same posterior in one sweep (R̂ ≤ 1.003 for every
  quantity); truncation, prior and budget studies; FFBS against single-site updates.
* **Fifteen inference engines for the filter learner** ([chapter 14](docs/14_inference_engines.md),
  [chapter 15](docs/15_inference_comparison.md)): the exact posterior over all 877 partitions of the
  seven frequency bins, six MCMC samplers (the repository's, blocked FFBS, particle Gibbs, direct
  assignment, beam, split–merge), EM with BIC, hard EM, small-variance asymptotics, and mean-field,
  stochastic and memoized variational Bayes — compared on pilot data, simulated problems and
  synthetic image galleries with per-image diagnostics, checkpoints and 18 figures. The
  repository's sampler is within total variation 0.002–0.032 of the exact posterior on every fold;
  every engine that reaches its target gives the same PSNR within 0.002 dB on every test image; EM
  and the variational engines commit to one partition, and with 1–4 training pairs EM + BIC and
  memoized VB lose up to 1.07 dB.
* **Synthetic data stored with the code:** 94 simulated problems with a known partition and
  amplitude profile, and 32 procedural images in five synthetic galleries
  ([`data/synthetic/`](data/synthetic)) that go through the whole pipeline — with every engine's
  checkpoints and per-image diagnostics. A gallery of the same kind of image is no better than a
  gallery of photographs (−0.07 to +0.03 dB on every synthetic test image): the learned filter
  undoes the degradation, not the image content.
* **Dirichlet processes and wavelets explained from the ground up** with numerical side examples
  ([chapter 11](docs/11_dirichlet_processes.md), [chapter 12](docs/12_wavelets_and_filter_design.md)):
  stick breaking to HDP-HMM; cascade algorithm, vanishing moments, frequency tiling, coefficient
  design and PSNR landscapes.
* **Fully documented:** methodology with every equation, a figure-by-figure walkthrough, the
  mapping from the article to the code, 105 Python tests and a MATLAB parity suite.
* **[Figure tour](#figure-tour)** below: every figure of the repository that carries a result,
  with an extended explanation.

## Results measured in this repository

Mean over the 16 test images (2× magnification, LR = MATLAB `imresize(HR, 0.5, 'bicubic')`,
30 training pairs per fold, outputs rounded to 8 bits; EPSNR = PSNR on the edge pixels of the HR
image, and of its level-0 sub-bands). Python, one CPU thread; training (about 30 s per model) not
included in the time.

<!-- BEGIN:main_mean -->
| Method (mean over 16 images) | PSNR (dB) | SSIM | FSIM | EPSNR (dB) | EPSNR LH₀ | EPSNR HL₀ | EPSNR HH₀ | ms / image |
|---|---|---|---|---|---|---|---|---|
| Nearest | 27.72 | 0.8380 | 0.9476 | 20.20 | 18.82 | 18.48 | 30.88 | 3 |
| Bilinear | 28.47 | 0.8319 | 0.9219 | 22.93 | 22.90 | 22.55 | 31.95 | 3 |
| Bicubic | 29.60 | 0.8597 | 0.9416 | 23.77 | 22.86 | 22.52 | 31.92 | 3 |
| Lanczos-3 | 30.09 | 0.8683 | 0.9457 | 24.43 | 23.37 | 22.97 | 31.90 | 3 |
| WZP, Daub-8 (no symmetrisation) | 16.38 | 0.3918 | 0.6777 | 12.90 | 22.31 | 21.91 | 31.75 | 5 |
| Daub-8 start (WZP) | 30.32 | 0.8757 | 0.9505 | 24.34 | 23.14 | 22.78 | 31.95 | 5 |
| **Proposed (2D-DWT + HDP-HMM)** | 30.80 | 0.8832 | 0.9533 | 24.99 | 23.56 | 23.14 | 31.89 | 153 |
<!-- END:main_mean -->

PSNR of every method on every image, zooms and edge profiles: [figure tour, group 2](#2-results-on-the-16-test-images).
The gain of the method comes from the learned filter bank: its response rises to
$`|H|/\sqrt2 \approx 1.3`$ near $`0.39\pi`$, partly inverting the attenuation of the bicubic
degradation, and falls faster than Daub-8 above $`0.6\pi`$
([walkthrough, step 4](docs/03_algorithm_walkthrough.md#step-4--learning-the-filter-bank-with-the-hdp-hmm)).
The detail path locates the lost details but not their sign, so its learned gains are close to
zero; [Sect. 6.5](docs/06_experiments_and_ablation.md) shows why, with a controlled experiment.

## Ablation study

<!-- BEGIN:ablation -->
| Variant | PSNR (dB) | ΔPSNR vs A2 | SSIM | EPSNR | EPSNR LH₀ | EPSNR HL₀ | EPSNR HH₀ |
|---|---|---|---|---|---|---|---|
| A1 Daub-8, no symmetrisation | 16.382 | -13.942 | 0.3918 | 12.90 | 22.31 | 21.91 | 31.75 |
| A1b Daub-8, no symm., best shift | 27.075 | -3.249 | 0.8192 | 20.63 | 22.81 | 22.36 | 31.80 |
| A2 Daub-8 symmetrised (start) | 30.324 | +0.000 | 0.8757 | 24.34 | 23.14 | 22.78 | 31.95 |
| A3 least-squares filter (no HDP) | 30.811 | +0.487 | 0.8839 | 24.97 | 23.54 | 23.14 | 31.92 |
| A4 HDP-HMM filter, two states (K=2) | 29.813 | -0.511 | 0.8551 | 24.12 | 22.80 | 22.48 | 31.77 |
| A5 HDP-HMM filter (WZP, no details) | 30.798 | +0.473 | 0.8832 | 24.99 | 23.56 | 23.15 | 31.99 |
| A6 + trans-band, fixed gain √2 | 25.937 | -4.387 | 0.7718 | 19.80 | 18.87 | 18.55 | 25.33 |
| A7 + trans-band, constant LS gain | 30.797 | +0.473 | 0.8832 | 24.98 | 23.55 | 23.14 | 31.91 |
| A8 full: + inter-scale HDP-HMM gains | 30.798 | +0.473 | 0.8832 | 24.99 | 23.56 | 23.14 | 31.89 |
| A9 full, spline-only trans-band | 30.797 | +0.473 | 0.8832 | 24.98 | 23.56 | 23.14 | 31.90 |
| A10 full, grid alignment (Fig. 8 literal) | 30.798 | +0.474 | 0.8832 | 24.99 | 23.56 | 23.14 | 31.89 |
| A11 oracle level-0 sub-bands | 32.967 | +2.642 | 0.9470 | 28.91 | 27.08 | 27.08 | 31.82 |
<!-- END:ablation -->

Details, the gallery-size and sampling-budget studies and the degradation study are in
[docs/06_experiments_and_ablation.md](docs/06_experiments_and_ablation.md).

## Effect on ten further images

Ten images chosen to probe one property each, never part of a training gallery, interpolated
with the bundled model ([chapter 13](docs/13_effect_gallery.md)):

| Image | bicubic (dB) | Lanczos-3 | Daub-8 start (WZP) | proposed | proposed − bicubic |
|---|---|---|---|---|---|
| `cell` (smooth phase image) | 55.58 | 55.12 | 54.54 | 53.28 | −2.30 |
| `clock` (motion-blurred photograph) | 46.49 | 46.83 | 46.96 | 47.04 | +0.55 |
| `slanted_edge` | 38.48 | 38.90 | 39.15 | 39.54 | +1.06 |
| `gratings` | 20.81 | 21.83 | 22.45 | 24.38 | +3.57 |
| `dead_leaves` | 24.40 | 24.99 | 25.24 | 25.86 | +1.45 |
| `fractal_noise` | 28.79 | 29.03 | 29.21 | 29.46 | +0.67 |
| `checkerboard` | 19.04 | 19.56 | 19.83 | 20.69 | +1.66 |
| `phantom` | 28.64 | 29.49 | 29.73 | 30.87 | +2.22 |
| `blobs` | 28.03 | 28.56 | 28.83 | 29.36 | +1.32 |
| `document` (rendered text) | 20.03 | 20.41 | 20.65 | 21.20 | +1.16 |

* The learned filter returns the full amplitude of sine gratings up to 0.18 cycles/pixel, where
  bicubic keeps 62 %, and raises MTF50 from 0.194 to 0.238 cycles/pixel — its coefficients invert
  the attenuation of the down-sampling to within 2 % up to $`3\pi/8`$
  ([Sect. 12.11](docs/12_wavelets_and_filter_design.md#1211-designs-follow-the-degradation)).
* As on the main test set, the gain is the learned filter: the detail path changes the PSNR by
  −0.01 to +0.02 dB, although the true detail sub-bands would be worth 0.5–5.6 dB.
* On `cell` the method loses 2.30 dB. Two costs of the learned design are isolated: a white-noise
  gain of 1.63 (bicubic 0.66) that amplifies the 8-bit rounding noise of the LR image, and a
  single vanishing moment, so ramps come back with an alternating error of 0.076 grey levels per
  unit slope. SSIM also falls slightly on binary images (`blobs`, `phantom`) because of ringing at
  sharp edges ([Sects. 13.6–13.7](docs/13_effect_gallery.md#136-where-the-method-loses-cell)).

## Figure tour

Every figure of the repository that carries a result, in eight groups, each with what it shows, how
to read it and what it says. All numbers are measured in this repository (the chapter linked under
each group has the tables, the code and the reproduction commands).

| Group | Figures | Chapter |
|---|---|---|
| [1. The method step by step](#1-the-method-step-by-step) | test images, Daub-8 start, sub-band statistics, filter learning, sequential posterior, trans-band computation, inter-scale model | [3](docs/03_algorithm_walkthrough.md) |
| [2. Results on the 16 test images](#2-results-on-the-16-test-images) | PSNR per image, zooms, edge profile, ablation, gallery size, sampling budget and degradation, runtime, the sign problem of the detail path | [6](docs/06_experiments_and_ablation.md) |
| [3. Ten further images](#3-ten-further-images) | the extended test set, what changes image by image, MTF, grating modulation, radial spectra, stage gains, where the method loses | [13](docs/13_effect_gallery.md) |
| [4. The Gibbs sampler under test](#4-the-gibbs-sampler-under-test) | correlated targets, label switching, FFBS against single-site updates, traces, diagnostics, co-assignment, truncation | [10](docs/10_gibbs_sampling.md) |
| [5. Dirichlet processes from the ground up](#5-dirichlet-processes-from-the-ground-up) | Dirichlet distribution, stick breaking, CRP, DP mixture, HDP, franchise, CRT, weak limit, HDP-HMM prior | [11](docs/11_dirichlet_processes.md) |
| [6. Wavelets and filter design](#6-wavelets-and-filter-design) | cascade, Daubechies family, frequency tiling, sub-band statistics, sparsity, coefficient design, PSNR landscape, distortion and alias, degradation-specific designs | [12](docs/12_wavelets_and_filter_design.md) |
| [7. Fifteen inference engines compared](#7-fifteen-inference-engines-compared) | engine map, exact posterior, pilot folds, per-image diagnostics, accuracy against cost, co-assignment, convergence, mixing, bank size, variational objectives, SVA path, per-pair influence | [14](docs/14_inference_engines.md), [15](docs/15_inference_comparison.md) |
| [8. Synthetic data](#8-synthetic-data) | simulated scenarios, recovery, calibration, synthetic image galleries, image-level error against the truth | [15](docs/15_inference_comparison.md) |

### 1. The method step by step

#### 1.1 The test images

![Test images](docs/figures/fig01_test_images.png)

Sixteen redistributable images (CC0 / public domain and two generated charts) chosen to stress an
interpolator in different ways: smooth shading (`retina`), periodic texture (`brick`), stochastic
texture (`grass`, `gravel`), point sources (`hubble`), thin dark strokes (`text`), pure step edges
on a binary silhouette (`horse`), and two charts whose frequencies reach the Nyquist limit
(`zoneplate`, `siemens`). The fourteen photographs are split into four cross-validation folds A–D:
the gallery that trains the model for a test image comes from the other folds only, and the two
charts (fold S) are tested with a gallery drawn from all fourteen photographs. Every number in this
README follows this protocol.

#### 1.2 Daub-8 in the frequency domain and the two-state seed

![Daub-8 start](docs/figures/fig02_daub8_two_state_start.png)

The learned filter starts from Daubechies-8 described by its magnitude at the article's 16
frequency samples (a): the large passband samples form the *blue* state, the small stopband
samples the *red* state — the two Gaussian components of the classic wavelet model (b). Daub-8 is
extremal-phase; the start keeps its magnitude at the grid frequencies and makes the filter
symmetric (c), and the symmetrised start is power-complementary to within 2·10⁻³ (d), so it is a
valid filter bank before any learning. Without this symmetrising step the reconstruction is
shifted and loses 13.9 dB (ablation A1).

#### 1.3 Why two states: the statistics of wavelet coefficients

![Sub-band patterns and the two-state model](docs/figures/fig04_subband_patterns_two_state.png)

Top: the detail sub-bands of `chelsea` — LH responds to horizontal structure, HL to vertical, HH to
diagonals, the patterns of Fig. 7 of the article. Bottom: at every level the histogram of the
coefficients is a two-state mixture, a narrow red component (smooth regions) and a wide blue one
(edges), fitted here by EM. The heavy tails on the logarithmic axis are why a single Gaussian
cannot describe wavelet coefficients, and why the article models them with hidden states.

#### 1.4 Learning the filter bank with the HDP-HMM

![Filter learning](docs/figures/fig05_filter_learning.png)

(a) Each grey curve is the highest-PSNR filter of one of the 30 LR–HR pairs (Levenberg–Marquardt
in the frequency domain), orange the Daub-8 start, blue the HDP-HMM posterior mean with ±2
posterior standard deviations. The pairs agree on a clear departure from Daub-8: the bins 2π/8 and
3π/8 are raised to 1.06 and 1.29, 4π/8 lowered to 0.87, 5π/8 to 0.13. (b) The states of the last
sample: six occupied states for seven bins — bins 6π/8 and 7π/8 share one state (amplitude
0.003). The rise above 1 partly inverts the attenuation of the bicubic down-sampling; this learned
filter is the whole PSNR gain of the method (Sect. 2 of this tour).

#### 1.5 Sequential learning, pair by pair

![Sequential posterior](docs/figures/fig06_sequential_posterior.png)

One panel per free frequency bin. Grey dots are the estimates of each pair on its own, the blue
line the posterior mean after pair *j*, which becomes the prior of pair *j* + 1. The posterior moves
during the first five pairs and is stable after about ten, which is why galleries of 10–50 pairs
give the same result (Table 5 of the article: +0.02 dB from 30 to 50 pairs). Outliers — the low
values of bin 4π/8 at pairs 14 and 24 — move it little, because every pair enters with the
precision of its own likelihood.

#### 1.6 The trans-band computation

![Trans-band geometry](docs/figures/fig07_transband_geometry.png)

The detail path carries the level-1 sub-bands of the LR image to the missing level 0. (a) The
quad-tree of the article in HR pixel units: with the symmetric filter bank a level-1 coefficient
sits at HR position 4k + 1.5 and its two children at level-1 coordinates k ∓ ¼, so every level-0
value is a new sample. (b) Across a hill — the detail response across an edge — the cubic spline
overshoots at the top and undershoots at the tails; the curvature-preserving fit follows the
hillside. (c) On a step the spline rings on both sides, the curvature-preserving fit does not. The
method therefore uses the spline along an edge and the curvature-preserving fit across it.

#### 1.7 The detail path on an image

![Trans-band on an image](docs/figures/fig08_transband_on_image.png)

Left to right: the level-1 sub-bands of the LR `camera` image, their trans-band expansions, the
inter-scale gain maps, the predicted level-0 bands and the true level-0 bands of the HR residual.
The shapes find *where* the lost details are — the correlation between |T| and |W₀| is 0.47 (LH),
0.50 (HL) and 0.42 (HH) — but not their sign: the signed correlation is 0.006, 0.025 and 0.003.
The learned gains are therefore close to zero (medians +0.015, +0.027, −0.005), and the detail
path changes PSNR by ±0.00 dB on average (Sect. 2.10 of this tour explains why).

#### 1.8 The inter-scale HDP-HMM

![Inter-scale model](docs/figures/fig09_interscale_states.png)

(a) Emission densities of the occupied states on the standardised log-magnitude axis, shared by
levels 3, 2 and 1. (b) The transition matrix: each row concentrates on one or two successors, so
the state at a coarser level predicts the state at the next finer one — the inter-scale
persistence of wavelet magnitudes. (c) The regression gain of each state at the hidden level-0
node: the states that hold 95 % of the chains have gains between −0.06 and +0.05. (d, e) The
chains of `camera` coloured by the predicted gain, and the resulting LH gain map. (f) The
probability that the shape and the true level-0 coefficient have the same sign is 0.5 at every
decile of |T| and in every orientation.

### 2. Results on the 16 test images

#### 2.1 PSNR on every test image

![PSNR per image](docs/figures/fig12_psnr_per_image.png)

PSNR of every interpolator on every test image (2×, LR = MATLAB `imresize(HR, 0.5, 'bicubic')`).
The method is the best on all 16 images: +0.28 dB (`zoneplate`) to +2.08 dB (`ihc`) over bicubic
interpolation, +1.20 dB on average, and +0.04 to +0.70 dB over Lanczos-3. The largest gains are on
fine, high-contrast detail — stained tissue, handwriting, brick and gravel texture, point sources —
the smallest on the smooth `retina` and on the zone plate, whose highest frequencies are aliased in
the LR image and cannot be recovered by any linear interpolator.

#### 2.2 What the gain looks like

![Zoom on text](docs/figures/fig10_zoom_text.png)

On `text` the learned filter bank gives 34.65 dB against 32.72 dB for bicubic interpolation and
33.55 dB for Lanczos-3: the strokes come out darker and narrower, closer to the HR reference. The
right panel maps |e_proposed| − |e_bicubic|: blue where the method is closer to the HR image.

![Zoom on horse](docs/figures/fig10_zoom_horse.png)

On the binary `horse` the PSNR rises from 24.48 dB (bicubic) to 25.53 dB: the edge transition is
closer (blue core of the difference map). The red fringes beside the edge are the side lobes of the
learned filter — a faint ripple on the flat regions next to an edge — which is why its SSIM is
lower than bicubic's on this image (0.939 against 0.957). More zooms:
[camera](docs/figures/fig10_zoom_camera.png) · [coffee](docs/figures/fig10_zoom_coffee.png) ·
[chelsea](docs/figures/fig10_zoom_chelsea.png) · [siemens](docs/figures/fig10_zoom_siemens.png).

#### 2.3 An edge profile

![Edge profile](docs/figures/fig11_edge_profile.png)

A row through the Siemens star. The learned filter bank has steeper transitions than bicubic
interpolation and the Daub-8 start and recovers more of the contrast of the narrow spokes on the
right. The price is visible too: its side lobes overshoot the two spoke levels (20 and 235) by up to
about 20 grey levels and add a small ripple on the wide flat spoke on the left.

#### 2.4 The ablation study

![Ablation](docs/figures/fig13_ablation.png)

Twelve variants, each changing one element and evaluated with the same protocol (ΔPSNR against the
symmetrised Daub-8 start, A2). The symmetrising step is worth 13.9 dB (A1; the best integer shift
recovers 10.7 dB, the rest is frequency-dependent delay). The learned filter adds +0.47 dB (A5),
and an HDP-HMM restricted to two states loses 0.99 dB against it (A4): two amplitude levels cannot
shape a passband. Least squares on all 30 pairs gives the same filter within 0.014 dB (A3). The
detail path — trans-band computation and inter-scale gains — adds ±0.00 dB (A5 → A8), while the
true level-0 sub-bands would add +2.17 dB (A11), the bound for any detail predictor.

#### 2.5 How many training pairs

![Gallery size](docs/figures/fig14_gallery_size.png)

Three learners on galleries of 1 to 50 pairs (three galleries per size). Least squares reaches its
plateau with two pairs, the HDP-HMM with five to ten; from ten pairs on all three are within
0.015 dB of each other, and going from 10 to 50 pairs adds 0.007 dB. With one or two pairs the
sampler can tie bins that should differ (−0.50 dB against least squares for one gallery of two
pairs). The number of occupied states grows with the data — 4.2 for one pair, 6–7 for 10–50 — and
learning time grows linearly, 2.4 s for one pair to 15 s for 50.

#### 2.6 Sampling budget and degradation

![Budget and degradation](docs/figures/fig15_budget_and_degradation.png)

(a, b) From 10 to 10,000 posterior sweeps in the last learning cycle the PSNR changes by 0.0005 dB
while the learning time grows from 0.8 s to 92 s: with collapsed block updates on seven bins the
posterior filter is settled after ten sweeps, so the article's 10,000 sweeps change the run time,
not the result. (c) Filters learned on bicubic and on 2×2-average degradations, each tested on
both: each is best on the degradation it was trained for — the filter bank learns the inverse of a
specific degradation. The bicubic-trained filter falls below the Daub-8 start on average-degraded
images (30.233 against 30.340 dB), while the average-trained filter keeps 0.25 dB over it on
bicubic images.

#### 2.7 Runtime

![Runtime](docs/figures/fig16_runtime.png)

Interpolating one image takes 47–225 ms (0.07–0.27 megapixels, mean 153 ms) in Python on one
thread. Wavelet zero padding with the learned filter alone —
which gives the same PSNR — takes about 5 ms, like bicubic interpolation (3 ms). Training takes
about 30 s per model.

#### 2.8 Why the detail path cannot predict the sign

![Sign vs magnitude](docs/figures/fig17_sign_vs_magnitude.png)

On six test images the magnitude of the trans-band shape |T| correlates with the magnitude of the
true level-0 coefficients (0.2–0.64 in every orientation), but the signed correlation is between
−0.06 and +0.03 and the sign agrees in about half of the cases at every decile of |T| — even among
the strongest 10 % of the shapes (42–54 %).

![Edge phase](docs/figures/fig18_parity.png)

A controlled experiment explains it: an ideal step edge is moved through every sub-pixel position
(1/16-pixel steps). The correlation between T and W₀ is periodic in the edge position, with the
period of one level-1 sample (4 HR pixels), and swings between +0.56 and −0.79; its average over
all positions is +0.03 and the average sign agreement 0.52 — the values measured on the test
images. Both detail bands are critically sampled, so the sign pattern of an edge depends on where
it falls relative to each sampling grid; the trans-band computation does not know that position.

### 3. Ten further images

#### 3.1 The extended test set

![Extended test set](docs/figures/effects/e01_extended_images.png)

Ten images that probe one property each, never part of a training gallery and interpolated with
the fold-S model: a slanted edge (sharpness, ISO 12233), sine gratings (frequency response), dead
leaves (edges at every scale), fractal noise (a 1/f² texture), a rotated checkerboard (aliasing),
the Shepp–Logan phantom, binary blobs, rendered text, and two photographs — a smooth phase image
(`cell`) and a motion-blurred `clock`. The synthetic targets are generated with supersampling and
portable random numbers, so they can be re-created exactly.

#### 3.2 What changes, image by image

![Effect on synthetic targets](docs/figures/effects/e02_effect_synthetic.png)

![Effect on text and photographs](docs/figures/effects/e03_effect_photos_and_text.png)

HR crop, bicubic, the method, and the error maps. On `gratings` and `checkerboard` the contrast of
the fine bars and squares comes back and the error maps lose most of their structure; on
`phantom`, `blobs` and `dead_leaves` the edges are steeper and the difference map is a thin
positive/negative pair along every edge — the restored mid band; on `document` letters of all sizes
are sharper. On the motion-blurred `clock` there is little to restore (+0.55 dB), and on `cell`
the error of the method shows a ring along the cell boundary (Sect. 3.6 of this tour).

#### 3.3 Sharpness: the slanted-edge MTF

![Slanted-edge MTF](docs/figures/effects/e04_slanted_edge_mtf.png)

The modulation transfer function measured on the slanted edge. The method keeps the contrast at
0.96–1.0 up to 0.17 cycles/pixel, where bicubic has fallen to 0.65, and moves the half-contrast
point (MTF50) from 0.194 to 0.238 cycles/pixel — close to the LR Nyquist frequency of 0.25, above
which the down-sampling has removed the signal. The steeper edge comes with ringing: up to 20 grey
levels of overshoot (bicubic: 11).

#### 3.4 Frequency response on an image: grating modulation

![Grating modulation](docs/figures/effects/e05_grating_modulation.png)

The returned amplitude of sine gratings of eight frequencies. Up to 0.18 cycles/pixel the method
returns the full amplitude (0.985–1.030); bicubic loses 38 % of it at 0.18. This is the end-to-end
pass band of the learned design — flat to within 2 % up to 3π/8 — measured on an image.

#### 3.5 Radial power spectra

![Radial spectra](docs/figures/effects/e06_radial_spectra.png)

The same on whole images: between 0.10 and 0.22 cycles/pixel the output-to-HR amplitude ratio is
0.99 (`dead_leaves`), 1.00 (`fractal_noise`) and 0.92 (`phantom`) for the method, against 0.75,
0.76 and 0.72 for bicubic. Above the LR Nyquist frequency every interpolator falls: what the
down-sampling removed is not recreated. On `cell` the outputs show more power than the HR image
(ratio 1.97 for the method, 1.43 for bicubic): interpolated rounding noise of the LR image.

#### 3.6 Where the gain comes from, and where the method loses

![Stage gains](docs/figures/effects/e07_stage_gains.png)

PSNR stage by stage. Wavelet zero padding with the learned filter is within 0.02 dB of the complete
method on every image; against the Daub-8 start it adds +0.09 (`clock`) to +1.93 dB (`gratings`)
on nine images and loses 1.27 dB on `cell`. The detail path adds −0.01 to +0.02 dB, while the true
level-0 sub-bands (grey triangles) would add +0.5 to +5.6 dB: the information is there, the
predictor does not recover it.

![Cell analysis](docs/figures/effects/e08_cell_failure_analysis.png)

Why `cell` is lost (−2.30 dB against bicubic). First, the noise gain: the mid-band boost that
restores what the down-sampling attenuated also amplifies noise — unit-variance white noise comes
out with variance 1.631 after the learned filter, 0.657 after bicubic — and the 8-bit rounding
noise of the LR image is a large part of what remains on this very smooth image. Second, the
learned filter has one vanishing moment, so linear ramps come back with an alternating error of
0.076 grey levels per unit slope.

### 4. The Gibbs sampler under test

#### 4.1 Correlation slows single-site Gibbs sampling

![Bivariate normal](docs/figures/gibbs/g01_bivariate_normal.png)

A bivariate normal with correlation ρ. With ρ = 0.5 axis-parallel Gibbs moves cover the target in a
few sweeps; with ρ = 0.99 every move is confined to the narrow ridge. The empirical autocorrelation
follows ρ^(2k), and the effective sample size per 1,000 sweeps follows 1000 (1 − ρ²)/(1 + ρ²),
about 10 at ρ = 0.99, while drawing both coordinates jointly — the blocked sampler — keeps it near
1,000 at every ρ. This is the reason the filter learner updates whole blocks.

#### 4.2 Label switching

![Label switching](docs/figures/gibbs/g02_mixture_label_switching.png)

A two-component mixture. With well-separated components each chain stays in the labelling it
started in, so two correct chains give R̂(μ₁) = 1.8; the label-invariant summary min(μ₁, μ₂) gives
1.002. With overlapping components the labels switch 150 times in 3,000 sweeps and the raw marginal
of μ₁ is meaningless. The filter learner has the same symmetry, so every diagnostic in this
repository uses label-invariant quantities: amplitudes per bin, co-assignment, number of states.

#### 4.3 Blocked FFBS against single-site updates in an HMM

![FFBS vs single-site](docs/figures/gibbs/g03_hmm_ffbs_vs_single_site.png)

A persistent four-state HMM. All four forward-filtering backward-sampling chains find the true
segmentation (purity error ≤ 1.24 %); no single-site chain does. A single-site move can change one
node only if its neighbours agree, so a run of persistent states can only grow or shrink at its
ends. The FFBS chains reach the right answer at very different sweeps (60 to 352): each jump is a
split or merge of whole segments.

#### 4.4 The filter learner: traces from four starts

![Filter sampler traces](docs/figures/gibbs/g04_filter_sampler_traces.png)

Four chains of the filter learner from four initial states (sweep 0 is the initial state; linear
axis up to 10 sweeps, logarithmic beyond). Whatever the start, the amplitudes reach their
posterior range in the first sweep and all chains settle on six occupied states after one sweep:
the collapsed re-seating can move a bin to any state in a single update, so there is no slow phase.

#### 4.5 Convergence diagnostics

![Filter sampler diagnostics](docs/figures/gibbs/g05_filter_sampler_diagnostics.png)

Split R̂ ≤ 1.003 for every quantity of four chains (8,000 draws). The amplitudes of bins 1–5 have an
effective sample size close to the number of draws; the concentrations and the number of states
mix more slowly (ESS 1,100–4,500). The posterior is narrow — the widest 90 % interval of an
amplitude is ±0.033 (bin 4π/8) — while α is barely identified (90 % interval 0.05–2.84): seven bins
say little about it, and the filter does not depend on it.

#### 4.6 Which bins share a state

![Co-assignment](docs/figures/gibbs/g06_filter_coassignment.png)

The co-assignment matrix P(z_s = z_t | Y) is the label-invariant picture of the clustering: bins
6π/8 and 7π/8 share a state in 96.4 % of the draws, every other pair of bins never does. The
posterior uses six states for seven bins — one per passband and transition bin and one for the
stopband — the nonparametric answer to the question of the two-state model, and the reason two
states cost 0.99 dB.

#### 4.7 The truncation level

![Truncation](docs/figures/gibbs/g07_truncation.png)

The weak-limit sampler with K = 2 … 30 states. Below six states the sampler uses every state it has
and the filter becomes a staircase of tied bins (with K = 2: bins 1–4 share one amplitude and bins
5–7 another — the two-state model), costing 0.39 dB (K = 4) to 1.19 dB (K = 3). From K = 6 on the
posterior uses six states whatever K allows, and the PSNR is the same.

#### 4.8 The inter-scale sampler

![Inter-scale traces](docs/figures/gibbs/g08_interscale_sampler_traces.png)

The inter-scale HDP-HMM is a harder problem — many chains, twelve states that all stay occupied —
and its complete-data log-likelihood is still rising after 150 sweeps. The output does not depend
on it: a four times longer run changes the PSNR by 0.0003 dB, because the sampled gains that
multiply the trans-band shapes are close to zero in both runs (median 0.009–0.010).

### 5. Dirichlet processes from the ground up

#### 5.1 The Dirichlet distribution

![Dirichlet distribution](docs/figures/dp/d01_dirichlet_simplex.png)

Draws on the probability simplex. The total of the parameters sets the concentration, their ratios
the mean: with all α_k = 0.1 almost all mass falls on one or two categories, α_k = 1 is uniform,
α_k = 10 concentrates around the centre. Sparse draws are what lets the weak-limit HDP use only a
few of its K states.

#### 5.2 Stick breaking

![Stick breaking](docs/figures/dp/d02_stick_breaking.png)

The GEM(α) construction of the Dirichlet-process weights. With α = 1 a few pieces take almost the
whole stick, with α = 20 it breaks into many small pieces; the expected weights decay
geometrically, and the number of pieces needed for 99 % of the stick grows almost linearly with α
(5.5, 24.1 and 93.2 on average for α = 1, 5 and 20).

#### 5.3 Draws from a Dirichlet process

![DP draws](docs/figures/dp/d03_dp_draws.png)

A draw of a DP is discrete — countably many atoms with weights — even when the base measure is
continuous; as α grows the atoms become many and light and the draw approaches the base measure.
Discreteness is what the method needs: two observations can share an atom exactly, which is what
*being in the same state* means.

#### 5.4 The Chinese restaurant process

![Chinese restaurant process](docs/figures/dp/d04_chinese_restaurant_process.png)

Integrating out the DP gives sequential seating: rich get richer, so 500 customers with α = 5
occupy 30 tables, a few large and many small. The number of tables grows logarithmically,
E[K_n] ≈ α log(1 + n/α), and its exact distribution follows from the unsigned Stirling numbers of
the first kind — the same numbers that make the exact posterior of chapter 14 computable.

#### 5.5 A DP mixture by collapsed Gibbs sampling

![DP mixture](docs/figures/dp/d05_dp_mixture_collapsed_gibbs.png)

Data from four Gaussian components. The posterior predictive density recovers the four components,
but the number of occupied clusters is 8.3 on average: the sampler keeps opening clusters of one to
a few points in the tails. Counting only clusters that hold at least 3 % of the data gives 5.2, and
exactly four in 34 % of the draws; the posterior similarity matrix shows the four groups as blocks.
*Number of occupied clusters* and *number of components* are different questions.

#### 5.6 The hierarchical DP: shared atoms

![HDP shared atoms](docs/figures/dp/d06_hdp_shared_atoms.png)

Three groups drawn from an HDP place their spikes on the atoms of the common base G₀, each with its
own weights; three independent DPs with a continuous base measure have no atoms in common. Sharing
atoms across groups is what lets the HDP-HMM share states across the rows of its transition matrix.

#### 5.7 The Chinese restaurant franchise

![Chinese restaurant franchise](docs/figures/dp/d07_chinese_restaurant_franchise.png)

Three restaurants of 40, 30 and 50 customers share eight dishes; dish 3 is served at five tables,
dishes 4, 7 and 8 at one. Two counts matter for inference: the customers of a restaurant eating a
dish, and the tables serving it. The global weights depend on the data only through the table
counts.

#### 5.8 The Chinese restaurant table distribution

![CRT distribution](docs/figures/dp/d09_crt_distribution.png)

The number of tables that n customers occupy in a restaurant with concentration a: 3,000 draws as a
sum of Bernoulli variables against the exact distribution computed with Stirling numbers (means
2.93, 4.50 and 18.34 for (n, a) = (10, 1), (50, 1), (50, 10)). Drawing these counts is step ③ of the
sampler; they update the global weights β.

#### 5.9 The weak-limit approximation

![Weak limit](docs/figures/dp/d08_weak_limit.png)

The sorted prior weights of Dir(γ/K) approach those of GEM(γ) as K grows (γ = 3): the number of
weights above 1 % rises from 4.5 (K = 5) to 6.8 (K = 12), 7.6 (K = 20) and 8.6 (K = 50), against
9.4 for the untruncated process. The truncation only has to exceed the number of states the
posterior uses — six for the filter learner.

#### 5.10 The HDP-HMM prior

![HDP-HMM prior](docs/figures/dp/d10_hdp_hmm_prior.png)

Prior draws of the transition matrix with K = 12: γ sets how many states are popular (γ = 1
concentrates β on three to four states, γ = 20 spreads it), α how closely each row follows β
(α = 1: every row picks its own few destinations; α = 20: every row is close to β). The filter
learner settles at α ≈ 1 and γ ≈ 3.

### 6. Wavelets and filter design

#### 6.1 Scaling functions and wavelets

![Cascade](docs/figures/wavelets/w01_cascade_scaling_and_wavelet.png)

The cascade algorithm draws the continuous scaling function φ and wavelet ψ of each filter. Haar
gives the box; extremal-phase Daubechies functions are asymmetric and smoother with more vanishing
moments; the symmetrised start and the learned filter give symmetric functions. The learned φ is
taller (1.25 against 1.10) with deeper negative side lobes: the learned interpolator sharpens more
than the start.

#### 6.2 The Daubechies family, vanishing moments and symmetry

![Daubechies family](docs/figures/wavelets/w02_daubechies_family_and_symmetry.png)

All filters pass DC and stop ω = π; more taps give a steeper transition. The learned filter is
different in kind: its amplitude rises to 1.29 at 3π/8 before falling — it amplifies the band the
down-sampling attenuated. The number of vanishing moments is the order of the zero of H(ω) at π,
the slope on a log–log plot; the learned filter keeps one.

#### 6.3 A one-dimensional decomposition

![1-D decomposition](docs/figures/wavelets/w03_multilevel_1d_decomposition.png)

A sine, a step, a chirp and a narrow bump decomposed four levels with Haar, Daub-4 and the
symmetrised start. Smooth parts give almost no details when the filter has enough vanishing moments
(at level 1, 186 of 512 Haar coefficients exceed 0.01 against 82 for the start); the step leaves
coefficients at every level at the same place — the cone of influence that the inter-scale model
exploits.

#### 6.4 Frequency tiling on a zone plate

![Zone plate](docs/figures/wavelets/w04_zone_plate_frequency_tiling.png)

A zone plate maps frequency to position, so each sub-band lights up the region of the frequency
plane it passes. The share of each band's energy inside its ideal region is 60–67 % for Haar,
85–87 % for the symmetrised Daub-8 start and 88–89 % for the learned filter: Haar's slow transition lets a
third of every band leak into its neighbours. The rings are aliasing of the decimated bands.

#### 6.5 Statistics of the sub-bands

![Sub-band statistics](docs/figures/wavelets/w05_subband_statistics.png)

Three levels with the learned filter on ten images. Where the detail energy sits depends on the
image (on `camera` 13 %, 30 % and 57 % in levels 1–3; on `cell` 95 % in level 3), and every band is
heavy-tailed (level-1 kurtosis 14.5 on `camera`, 56–59 on `phantom` and `gratings`): most
coefficients are near zero and a few are large — the two-state picture of Sect. 1.3.

#### 6.6 Sparse approximation

![Sparse approximation](docs/figures/wavelets/w06_sparse_approximation.png)

Keeping only the largest coefficients. More vanishing moments help where the image is smooth
between edges (`dead_leaves`: +0.87 dB from Haar to Daub-8); Haar wins on piecewise-constant
content (`document`: 21 % of its Haar coefficients are non-zero). The same PSNR can hide different
artefacts: blocks for Haar (28.42 dB on `camera` at 2 %), ringing for Daub-8 (28.30 dB).

#### 6.7 Designing the filter from eight amplitude values

![Design examples](docs/figures/wavelets/w07_coefficient_design_examples.png)

The symmetric 16-tap filter is fixed by its amplitude at eight frequencies, so a design is a choice
of seven numbers. Five designs, used for wavelet zero padding: a smooth roll-off blurs (1.5 dB below
the start); the truncated brick wall rings and does not compensate the down-sampling; the learned
design follows 1/D(ω), the inverse of the bicubic attenuation, up to 3π/8 and then falls steeply;
an over-boosted design creates halos and loses 0.61 dB (gallery) and 0.44 dB (test images) against
the learned one.

#### 6.8 The PSNR landscape of the design

![Landscape](docs/figures/wavelets/w08_amplitude_landscape.png)

(a) Moving one amplitude by ±0.3 around the learned design costs 4.49 dB for a₇ and 3.58 dB for a₁
but only 0.53–0.60 dB for a₃ and a₄: the stopband and the lowest band are stiff, the transition
band is where the design has freedom — and where the learned filter departs from Daub-8. (b) In the
(a₃, a₄) plane the grid maximum is 33.204 dB; the HDP-HMM design gives 33.200 dB. (c) Along the line
from the start (t = 0) to the learned design (t = 1), the PSNR of the gallery peaks at t = 1.0 and
the PSNR of the unseen fold-A test images at t = 1.1: the design learned from 30 patches carries over
to whole images.

#### 6.9 The filter bank as a transform: distortion and alias

![Filter bank](docs/figures/wavelets/w09_filter_bank_distortion_alias.png)

The mirror construction of the wavelet filter cancels the alias term for any low-pass filter
(|A| ≤ 6·10⁻¹⁵). Perfect reconstruction then needs power complementarity: Haar and the orthogonal
Daub-8 have it, the symmetrised start nearly has it, the learned bank does not — its distortion
term reaches 1.705 at 0.40π. The learned bank is an interpolator, not a perfect-reconstruction
transform: the magnification uses only its synthesis low-pass branch.

#### 6.10 Designs follow the degradation

![Degradation-specific designs](docs/figures/wavelets/w10_degradation_specific_designs.png)

Filters learned on bicubic and on 2×2-average pairs, one per fold. Each design inverts the
attenuation of its own degradation: with the matched filter the end-to-end pass band is flat to
within 2 % up to 3π/8 (largest overshoot 1.028), while bicubic interpolation, whose pass band
equals the degradation's, attenuates twice (0.58 at 3π/8).

### 7. Fifteen inference engines compared

The filter learner has one posterior question: which of the seven frequency bins share a state, and
what are their amplitudes. Chapter 14 answers it with fifteen engines behind one interface — the
exact posterior by enumeration, six MCMC samplers, five point estimates and three variational
methods — and chapter 15 measures them against the exact answer, on the pilot galleries and on
synthetic data, down to the PSNR of every test image. Every engine can replace the sampler inside
the learner (`cfg.filter.engine = "exact"`, `train --engine split-merge`, …).

#### 7.1 What each engine does with each variable

![Engine map](docs/figures/inference/i01_engine_map.png)

Rows are engines, columns the variables of the model: the state path z, the transitions π, the
global weights β, the emissions (μ, σ²), the concentrations α and γ, and the number of states. Each
cell says whether the engine samples the variable, integrates it out, enumerates it, gives it a
variational factor, a point estimate, or fixes it. The map explains most results below: the
collapsed samplers integrate out the emissions and mix fast; the uncollapsed ones (FFBS, particle
Gibbs, beam) must sample emissions for empty states from a vague prior and open new states slowly;
EM and SVA have no prior over the number of states and need a criterion or a penalty; VB and SVI
fix a point β.

#### 7.2 The exact posterior

![Exact posterior](docs/figures/inference/i02_exact_posterior.png)

Seven bins have 877 partitions (the Bell number B₇), so the posterior of the filter learner can be
summed exactly, with α and γ integrated on an 81 × 81 grid: 0.3–0.4 s per gallery. On fold A (a) it
reproduces the long run of the repository's sampler — P(bins 6 and 7 tied) = 0.963 against 0.964,
amplitudes equal to four decimals. (b) The most probable partitions under the weak-limit prior,
the exact HDP and the HDP with α = γ = 1. (c, d) The concentrations: the data leave α at its
Gamma(1, 1) prior (posterior mean 1.00 on every fold) and pull γ up (3.26–3.81). (e) The co-assignment matrix. (f) The one
undecided question on every fold: bins 6 and 7 are tied with probability 0.96–0.99 on folds A, B
and S and separated on C and D (0.21 and 0.01).

#### 7.3 The pilot folds: who keeps the uncertainty

![Pilot filters](docs/figures/inference/i09_pilot_filters.png)

(a) P(bins 6 and 7 share a state) for every engine on every fold. The exact posteriors and the
collapsed samplers report the open question of fold C (P between 0.09 and 0.25, depending on the
prior); EM + BIC, hard EM and memoized VB tie the bins on every fold, and EM with K = 12, the greedy
SVA solver and VB never do — the answer depends on the method, not on the data. (b) The learned
low-pass responses of the five folds lie on top of each other. (c) Posterior-mean amplitudes minus
the exact ones in units of the exact posterior s.d.: at most 0.24 for the collapsed samplers (the
difference between the weak-limit and HDP priors), 3.2–4.3 for the point and variational engines —
which commit to one partition — and up to 16 for the beam sampler, which still merges bins.

#### 7.4 Per-image diagnostics

![Per-image diagnostics](docs/figures/inference/i10_per_image.png)

(a) PSNR of every test image interpolated with every engine's filter, minus the PSNR with the exact
posterior's filter. Engines that reach their target agree within 0.002 dB on every image. The
point and variational engines stay within 0.021 dB (mean 0.003 dB). (b) That is inside the
posterior's own spread: 200 filters drawn from the exact posterior give a 5–95 % PSNR range 0.003–
0.061 dB wide, and all 128 PSNR values of the point and variational engines lie inside it. The beam
sampler, which still merges states, loses 0.16 dB on average and 0.56 dB on `ihc`. The exact
posterior-mean filter gives 30.798 dB on the 16 images — the repository's own learned filter.

#### 7.5 Accuracy against cost

![Accuracy against cost](docs/figures/inference/i04_accuracy_cost.png)

Total-variation distance of each engine's law over partitions to its exact target against the wall
time of one run (log–log; pilot folds left, synthetic S1–S3 right). The exact posterior costs a
median 0.39 s; the samplers need 2–10 s for 3000 sweeps, VB 1.9 s, memoized VB 8.6 s, EM 0.17 s and
SVA 1 ms. For a chain of seven bins the reference is cheaper than every engine that approximates
it, except EM, hard EM and the two SVA solvers — whose answers lie between TV 0.01 and 0.99
depending on the fold.

#### 7.6 An ambiguous problem in detail

![Co-assignment grid](docs/figures/inference/i05_coassignment_grid.png)

The co-assignment matrices of every engine on one S3 problem (three amplitude levels 0.02 apart,
10 pairs; orange squares mark the truly tied bins). Here the data cannot decide: 71 % of the 21 bin
pairs are undecided (0.02 < P < 0.98) under the exact posterior and under all six samplers. EM +
BIC and memoized VB keep 29 % of that uncertainty, SVI 24 %, and VB, EM with K = 12, hard EM and
both SVA solvers none — they answer with a certainty the data do not support.

#### 7.7 Convergence

![Convergence](docs/figures/inference/i06_convergence.png)

(a, b) TV to the exact posterior of four pooled chains against the number of sweeps, on fold A and
on the S3 problem. The collapsed samplers (repository, direct assignment, split–merge) are within
TV 0.031 at every check from 25 sweeps on and within 0.003–0.005 after 3000; the beam sampler ends
at 0.29 on fold A. (c) The variational objectives approach but never pass the exact log evidence.
(d) BIC and ICL choose K = 6 states on fold A.

#### 7.8 Mixing

![Mixing](docs/figures/inference/i12_mixing.png)

Effective samples per second and the occupied states of four chains per sampler, started from the
two-state seed, from one state, from seven states and from a random partition. Direct assignment is
the cheapest sampler (0.77 ms per sweep, 950 effective draws of the number of states per second).
The uncollapsed samplers need tens to thousands of sweeps to open the states the data need: from
two states, one state and a random partition, FFBS reached six states after 205, 149 and 27 sweeps,
particle Gibbs after 241, 519 and 161, the beam sampler after 579, 1214 and 2272. For five of the six
samplers α is the slowest quantity (44–210 effective draws per second): the data say almost nothing
about it.

#### 7.9 How many pairs: the bank size

![Bank size](docs/figures/inference/i11_bank_size.png)

Nested fold-A galleries of 1–30 pairs. (a) TV to the exact target, (b) the posterior mean number of
states, (c) the posterior s.d. of the bin-3 amplitude relative to the exact one, (d) the mean PSNR
of the four fold-A test images. With 1–4 pairs memoized VB falls back to the two-state partition
1234|567 of the article's model and EM + BIC to two or three states; they lose up to 1.07 dB, while
the exact posterior keeps 4.4–5.6 states on average. The uncollapsed samplers and the beam sampler
lose 0.67–0.72 dB at J = 4. From J = 8 on every engine within TV 0.05 of its target agrees with the
exact filter within 0.008 dB. VB, EM with K = 12 and greedy SVA never tie bins and score 33.71–33.75
dB at every J.

#### 7.10 Variational objectives and model choice

![Variational gap](docs/figures/inference/i13_variational_gap.png)

(a) Objective minus the exact log evidence on every synthetic problem: no variational objective
exceeded the evidence; medians −3.2 (memoized VB), −21.5 (SVI) and −32.3 (VB). A higher objective
does not mean a better partition: on the folds VB's objective lies 6.9–15.0 above the memoized
bound while VB keeps seven states where the exact posterior ties two bins. (b) Posterior s.d.
against the exact s.d.: samplers 1.00, memoized VB 0.98, SVI 1.00, VB 1.25; EM reports zero.
(c) EM + BIC picks K = 6 on every fold — right where the exact posterior ties bins 6 and 7, one
state short where it does not.

#### 7.11 Small-variance asymptotics: the penalty path

![SVA path](docs/figures/inference/i14_sva_path.png)

The asymp-iHMM objective as its price of a state λ₂ varies from 10⁻³ to 10³ times its default.
(a) The greedy algorithm of the paper starts from one state and only creates states: on fold A it
ends with seven for every λ₂ up to 316 × the default, while the global minimum of the same
objective is the exact MAP partition 1|2|3|4|5|67 for λ₂ between 0.32 and 14.7 × the default.
(b) The exact posterior probability of the greedy answer: at most 0.037 on fold A; on S3 it finds
the exact MAP partition once (λ₂ ≈ 6.8 ×, probability 0.95). (c) The amplitudes follow the partition:
RMS error 0.0003–0.012 while the partition has at least as many blocks as the exact MAP partition,
0.019–0.10 when it has fewer.

#### 7.12 Per-pair diagnostics

![Pairs](docs/figures/inference/i15_pairs.png)

(a, b) Standardised residuals and precision weights of the 30 fold-A pairs under the exact
posterior; over the 150 pairs of the five folds the residuals have median magnitude 0.51 and
maximum 4.13 (bin 7 of pair 11 of fold B). (c) The influence of each left-out fold-A pair on the
amplitudes and on the tie; over all folds one pair moves a posterior-mean amplitude by at most 2.84
posterior s.d. (d) Leaving one pair out changes the mean PSNR of the fold's test images by −0.0025
to +0.010 dB. The open tie hangs on single pairs: without pair 11 of fold B, P(bins 6, 7 tied) falls
from 0.97 to 0.13; without pair 16 of fold C it rises from 0.21 to 0.63 — the only two of 150
leave-one-out runs in which the MAP partition changes.

### 8. Synthetic data

Synthetic data with a known answer at two levels: *simulated problems*, where the observations of
the filter learner are drawn from a known partition and amplitude profile, and *synthetic images*,
procedural images that go through the whole pipeline. Both are stored in the repository: every
simulated problem (`results/inference/synthetic_problems.npz`), the 32 generated images with their
generator, parameters and seed ([`data/synthetic/`](data/synthetic/)), the checkpoints of every
engine (`results/inference/checkpoints/synthetic/`, `…/synthetic_folds/`) and the per-image
diagnostics (`synthetic_images.csv`, `synthfold_images.csv`).

#### 8.1 Four simulated scenarios

![Synthetic scenarios](docs/figures/inference/i03_synthetic_scenarios.png)

One simulated data set per scenario (10 pairs), with the exact posterior. S1 copies the six-level
profile of the learned fold-A filter (bins 6 and 7 tied); S2 is the two-level picture of the
article's two-state model (1234|567); S3 places three levels only 0.02 apart; S4 draws partition,
concentrations and amplitudes from the prior itself (of 40 draws, 18 have one block, 15 two, 4 three
and 3 four). The precision weight of every simulated pair is that of a real fold-A pair, so the
heteroscedasticity of the real data is kept. Dot size is the weight, colour the true block, black
the true amplitude, grey the exact posterior ± 2 s.d.; below, the exact co-assignment matrices with
the truly tied bins framed.

#### 8.2 Recovery of the truth

![Recovery](docs/figures/inference/i08_recovery.png)

Mean over six replicates per scenario and size (J = 2, 10, 30 pairs): (a) adjusted Rand index of the
MAP partition, (b) posterior probability of the true partition, (c) amplitude error. The collapsed
samplers match the exact posterior (S1: median TV ≤ 0.001), FFBS and particle Gibbs reach TV 0.21
and 0.12, the beam sampler 1.0. S3 shows what data cannot do: even with 30 pairs the exact posterior
puts 0.54–0.99 on a two-block partition and at most 0.0005 on the true three-block one — levels 0.02
apart are not separable at this noise. VB returns seven states on every problem (adjusted Rand
index 0 against every truth with a tie).

#### 8.3 Calibration on data from the prior

![Calibration](docs/figures/inference/i07_calibration.png)

On 40 problems drawn from the prior (S4), where a calibrated posterior must cover the truth at its
nominal rate: the 50 % and 90 % intervals of the exact posterior and of the samplers cover 0.49–0.50
and 0.86–0.87 of the true amplitudes, and the true partition gets probability 0.95–0.96 on average.
Memoized VB is close (0.48 and 0.85; 0.93). The point estimates have zero-width intervals; VB's 90 %
intervals cover 0.94 — each bin keeps its own, wider posterior — but it never gives the true
partition any probability.

#### 8.4 Synthetic image galleries

![Synthetic image data](docs/figures/inference/i16_synthetic_data.png)

Five synthetic folds that mirror the five pilot folds with procedural images: dead leaves (DL,
edges at every scale), fractal noise (FN, a 1/f² spectrum like natural images), blobs (BL, two grey
levels with curved edges), charts (CH: checkerboards, sine gratings, slanted edges, a zone plate and
a Siemens star; tested on the bundled `zoneplate` and `siemens`) and a mixed gallery of all 26
gallery images (MX; tested on the eight synthetic images of chapter 13). Each fold gets 30 LR–HR
pairs drawn like the pilot galleries. (b) The LM fits of the synthetic pairs follow the natural
profile — bin 3 raised to 1.27–1.33, bin 5 lowered to 0.12–0.21 — except the charts, whose pairs
scatter widely in bins 3–5; (c) their precision weights range over a factor of 4,100, against
15–64 on DL, FN and BL.

#### 8.5 The engines on the synthetic galleries

![Synthetic folds](docs/figures/inference/i17_synthetic_folds.png)

(a) TV to each engine's exact target per synthetic fold, with the exact MAP partition below each
fold. The data settle the number of states, and it depends on the images: all seven bins apart on
dead leaves and blobs (P = 1.000), bins 6 and 7 tied on fractal noise and the mixed gallery
(P = 0.999); only the charts leave a choice (0.83 against 0.17). The collapsed samplers reach the
exact posterior on every fold (TV ≤ 0.03); FFBS and particle Gibbs fail on the charts, the beam
sampler on the charts and the mixed gallery. EM + BIC and hard EM tie bins 6 and 7 everywhere,
VB and greedy SVA never — each right on some folds and wrong on others. (b) The six learned
responses — five synthetic galleries and the natural one — lie on top of each other. (c) A gallery
of the same kind of image does not help: the filter learned on the image's own synthetic gallery is
within −0.066 to +0.030 dB of the filter learned on natural photographs on every synthetic test
image (both average 26.228 dB), and the natural-gallery filter is 0.08–1.93 dB above the Daub-8
start. The learned filter undoes the bicubic degradation, which is the same for every image. (d) Engines that reach their
target agree within 0.002 dB on every synthetic test image; the point and variational engines
within 0.029 dB except on the mixed fold (hard EM: 0.21 dB on `blobs`); the beam sampler loses up to
1.39 dB.

#### 8.6 Image-level error against the truth

![Image-level error](docs/figures/inference/i18_image_error_simulated.png)

Each simulated problem has a true amplitude profile and therefore a true filter. Every engine's
posterior-mean filter and the true filter interpolate the 16 synthetic test images, and the PSNR
between the two outputs measures how close the engine's images are to the images of the truth
(94 problems × 17 posteriors × 16 images). (a) Where the engines reach their target their images
are as close to the truth as the data allow — 40.0, 46.9 and 50.0 dB on S1 with 2, 10 and 30 pairs,
56.5–63.5 dB on S2. Merging distinct levels costs most: with two pairs EM + BIC, hard EM and
memoized VB are at 32.1 dB, the beam sampler 3.3–14.4 dB below the exact posterior on S1. Not tying
costs where the truth ties: on S2 the engines that keep every bin apart are 4.7–6.0 dB further from
the true images. (b, c) The image error follows the amplitude error (Spearman ρ = −0.97), not the
partition error (ρ = −0.26): a wrong partition matters for the image only through the amplitudes it
implies.

## Quick start

**Python** (3.9+; NumPy, SciPy, Pillow):

```bash
python -m pip install -e "python[experiments]"
python -m dwt_hdphmm interpolate data/test_images/camera.png camera_x2.png
python -m dwt_hdphmm evaluate data/test_images/rocket.png --model models/dwt_hdphmm_bicubic_x2_foldA.npz
python -m pytest python/tests -q
```

```python
from dwt_hdphmm import Model, degrade, load_gray, psnr
model = Model.load("models/dwt_hdphmm_bicubic_x2_foldA.npz")   # trained without 'camera'
hr = load_gray("data/test_images/camera.png")
print(psnr(hr, model(degrade(hr))))                            # 30.71 dB (bicubic: 29.90 dB)
```

**MATLAB** (base MATLAB, no toolboxes):

```matlab
>> cd matlab; setup_paths
>> demo_quickstart        % 2x interpolation of 'camera'
>> demo_walkthrough       % the algorithm step by step
>> run_all_tests          % parity with Python, properties, smoke test
```

## How the method works

| Step | What happens | Article | Documentation |
|---|---|---|---|
| 1 | LR–HR gallery of 10–50 pairs ("binary sets") | Sect. 2-A, Tables 5–6 | [data](data/README.md) |
| 2 | Daub-8 in the frequency domain → symmetric 16-tap start, two-state seed (blue / red) | Figs. 3–5, Eq. (2) | [2.1–2.2](docs/02_methodology.md#21-the-symmetric-filter-bank-and-its-frequency-domain-coefficients) |
| 3 | Highest-PSNR filter of each pair (Levenberg–Marquardt, exact Jacobian, Laplace precision) | Sect. 2-D | [2.4](docs/02_methodology.md#24-the-highest-psnr-filter-of-one-lrhr-pair) |
| 4 | HDP-HMM over the frequency coefficients: CRP seating, blocked Gibbs cycle, tied states | Eqs. (1)–(10), Fig. 6 | [2.5–2.7](docs/02_methodology.md#25-the-hdp-hmm) |
| 5 | Sequential learning: posterior of pair *j* → start of pair *j*+1; symmetrising step | Sect. 2-D | [2.8](docs/02_methodology.md#28-sequential-learning) |
| 6 | Three-level 2D-DWT of the LR image with the learned filter bank | Fig. 1 | [2.3](docs/02_methodology.md#23-the-2d-dwt-as-matrices) |
| 7 | Trans-band computation: spline along edges, curvature-preserving fit across them | Sect. 2-E, Figs. 7–8 | [2.9](docs/02_methodology.md#29-trans-band-computation-sect-2-e) |
| 8 | Inter-scale HDP-HMM over the chains level 3 → 2 → 1 → 0 sets the level-0 gains | Sect. 2-C | [2.10](docs/02_methodology.md#210-inter-scale-dependency-model-sect-2-c) |
| 9 | Inverse 2D-DWT with $`LL_0 = 2 \times`$ LR image | Figs. 2, 9 | [2.10](docs/02_methodology.md#210-inter-scale-dependency-model-sect-2-c) |

Each step with its figure: [figure tour, group 1](#1-the-method-step-by-step).

## Documentation

| Document | Contents |
|---|---|
| [01 Problem and overview](docs/01_problem_and_overview.md) | interpolation as sub-band estimation, target regime, vocabulary of the article ↔ code |
| [02 Methodology](docs/02_methodology.md) | the mathematics of every stage, with block diagrams |
| [03 Algorithm walkthrough](docs/03_algorithm_walkthrough.md) | the algorithm step by step on the test images, every figure explained |
| [04 Implementation details](docs/04_implementation_details.md) | article → code map, 16 design decisions, hyper-parameters, numerics, file formats, parity |
| [05 Innovation](docs/05_innovation.md) | contributions of the method and of this implementation, findings |
| [06 Experiments and ablation](docs/06_experiments_and_ablation.md) | protocol, results, ablation, edge-phase analysis, gallery size, sampling budget, degradation, runtime, published results |
| [07 Python guide](docs/07_python_guide.md) | installation, command line, API, training, reproduction |
| [08 MATLAB guide](docs/08_matlab_guide.md) | functions, demos, tests |
| [09 Tests and smoke tests](docs/09_smoke_tests.md) | what every test checks |
| [10 Gibbs sampling](docs/10_gibbs_sampling.md) | Gibbs sampling on three side examples (correlated Gaussian, label switching, FFBS vs single-site), the workflow of the filter learner, test runs: multi-chain diagnostics, truncation, prior sensitivity, inter-scale budget |
| [11 Dirichlet processes](docs/11_dirichlet_processes.md) | Dirichlet distribution, stick breaking, CRP, DP mixture, HDP, Chinese restaurant franchise, CRT distribution, weak limit, HDP-HMM prior — each with a numerical example |
| [12 Wavelets and filter design](docs/12_wavelets_and_filter_design.md) | cascade algorithm, vanishing moments and symmetry, frequency tiling, sub-band statistics, sparse approximation; coefficient design, PSNR landscapes, ramps and noise gain, distortion and alias, degradation-specific designs |
| [13 Effect gallery](docs/13_effect_gallery.md) | ten further test images: results stage by stage, MTF, grating modulation, radial spectra, where and why the method loses |
| [14 Inference engines](docs/14_inference_engines.md) | the inference problem of the filter learner; exact posterior by enumeration; MCMC (repository sampler, FFBS, particle Gibbs, direct assignment, beam, split–merge); EM, hard EM, small-variance asymptotics; mean-field, stochastic and memoized VB; checkpoints, API, tests |
| [15 Inference comparison](docs/15_inference_comparison.md) | all engines on pilot galleries, nested galleries, four simulated scenarios and five synthetic image galleries: accuracy against cost, per-image PSNR, calibration, mixing, bank size, variational objectives, SVA penalty path, per-pair influence, image-level error against the truth |

Block diagrams: [workflow](docs/diagrams/pipeline_overview.png) ·
[filter bank and trans-band](docs/diagrams/filter_bank.png) ·
[HDP-HMM graphical model](docs/diagrams/hdp_hmm_graphical_model.png) ·
[blocked Gibbs sweep](docs/diagrams/blocked_gibbs_cycle.png) ·
[two-state model](docs/diagrams/two_state_model.png) ·
[sequential learning](docs/diagrams/sequential_learning.png) ·
[Gibbs workflow](docs/diagrams/gibbs_workflow.png) ·
[from the Dirichlet distribution to the HDP-HMM](docs/diagrams/dp_hierarchy.png) ·
[coefficient design](docs/diagrams/filter_design_workflow.png)
(SVG next to each PNG, Graphviz sources of the flow diagrams).

## Published results of the article

The article evaluates 18 standard test images (Table 1) against twelve interpolation methods.
Its tables are transcribed in [`paper_results/`](paper_results) (Tables 1–6); the means below are
computed from that transcription. They are the article's numbers, on the article's images, and
are not directly comparable with the measurements above, which use a different, redistributable
image set.

<!-- BEGIN:paper_table2 -->
| Method (paper, Table 2, mean of 18 images) | PSNR | SSIM | FSIM | images with best PSNR |
|---|---|---|---|---|
| NEDI | 29.43 | 0.8436 | 0.9600 | 0 |
| LAZA | 29.57 | 0.8421 | 0.9544 | 0 |
| DFDF | 29.96 | 0.8439 | 0.9592 | 0 |
| ICBI | 29.69 | 0.8406 | 0.9585 | 0 |
| INEDI | 30.13 | 0.8519 | 0.9619 | 0 |
| RLLR | 30.51 | 0.8611 | 0.9629 | 0 |
| IGBLP | 30.87 | 0.8569 | 0.9673 | 6 |
| EGTSA | 30.42 | 0.8358 | 0.9557 | 1 |
| HBE | 30.28 | 0.8453 | 0.9572 | 0 |
| ACTB | 29.83 | 0.8291 | 0.9506 | 0 |
| EBMS | 30.22 | 0.8368 | 0.9501 | 0 |
| IGCB | 30.30 | 0.8482 | 0.9526 | 0 |
| Proposed | 31.11 | 0.8761 | 0.9651 | 11 |
<!-- END:paper_table2 -->

## Repository structure

```text
python/dwt_hdphmm/   Python package (filters, DWT, HDP-HMM, filter learning, inference engines, trans-band, inter-scale, metrics, CLI)
python/tests/        105 pytest tests
python/scripts/      experiments, figures, diagrams, tables, golden vectors, test-image export
matlab/              MATLAB implementation, demos and parity tests
models/              pre-trained models (.npz / .mat)
data/test_images/    16 test images + 10 extended test images (CC0 / public domain / generated)
data/synthetic/      32 generated images of the synthetic galleries (chapter 15) + manifest.csv
results/             measured results (CSV; results/inference/: engine runs, per-image diagnostics, checkpoints
                     of the pilot folds, the synthetic galleries and the simulated problems)
paper_results/       Tables 1–6 of the article (CSV)
docs/                documentation, figures, block diagrams
```

## Reproducing everything

```bash
python python/scripts/run_experiments.py all   # results/*.csv (about an hour on one core)
python python/scripts/make_figures.py          # docs/figures
python python/scripts/make_diagrams.py         # docs/diagrams (Graphviz)
python python/scripts/make_tables.py           # tables of this README and of docs/
python python/scripts/make_golden.py           # MATLAB parity vectors
python python/scripts/run_gibbs_runs.py all    # Gibbs-sampler test runs (chapter 10)
python python/scripts/figures_gibbs.py         # chapter 10 figures
python python/scripts/figures_dp.py            # chapter 11 figures
python python/scripts/figures_wavelets.py      # chapter 12 figures
python python/scripts/figures_effects.py       # chapter 13 figures
python python/scripts/prepare_test_images.py --synthetic-only   # data/synthetic (the synthetic galleries)
python python/scripts/run_inference.py all     # inference engines compared (chapter 15, about 50 min on two cores)
python python/scripts/figures_inference.py     # chapter 14-15 figures (18)
```

## Citation

This repository — code, documentation, figures and experiments — is the work of
**Abdolvahab Khalili Sadaghiani**, its sole author. To cite it (GitHub: *Cite this repository*,
from [CITATION.cff](CITATION.cff)):

```bibtex
@software{KhaliliSadaghiani_DWT_HDPHMM_2026,
  author  = {Khalili Sadaghiani, Abdolvahab},
  title   = {Image interpolation based on {2D-DWT} and {HDP-HMM}: Python and MATLAB implementation},
  year    = {2026},
  url     = {https://github.com/VKHS/Image_interpolation_based_on_2D-DWT_and_HDP-HMM},
  license = {MIT}
}
```

The method itself is published in the article (its published author list):

```bibtex
@article{KhaliliSadaghiani2022DWTHDPHMM,
  author  = {Khalili Sadaghiani, AbdolVahab and Forouzandeh, Behjat},
  title   = {Image interpolation based on {2D-DWT} and {HDP-HMM}},
  journal = {Pattern Analysis and Applications},
  volume  = {25},
  pages   = {361--377},
  year    = {2022},
  doi     = {10.1007/s10044-022-01057-4}
}
```

## License

Code, documentation and figures: [MIT License](LICENSE), © 2026 Abdolvahab Khalili Sadaghiani.
The test images in `data/` keep their own terms (CC0, public domain, or no known copyright
restrictions; see [data/README.md](data/README.md)).

## Author

**Abdolvahab Khalili Sadaghiani** (sole author of this repository) — Department of Electrical
Engineering, Linköping University, Linköping, Sweden ·
ORCID [0000-0003-4870-2768](https://orcid.org/0000-0003-4870-2768)
