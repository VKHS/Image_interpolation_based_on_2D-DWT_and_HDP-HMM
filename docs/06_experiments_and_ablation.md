# 6. Experiments and ablation study

Every number in Sects. 6.3–6.9 is measured with the code of this repository and stored in
[`results/`](../results); the tables are filled from those files by
[`python/scripts/make_tables.py`](../python/scripts/make_tables.py). Sect. 6.10 reproduces the
published results of the article, which were obtained on a different set of test images.

## 6.1 Protocol

* **Task.** 2× interpolation of 8-bit grayscale images. LR image = MATLAB-compatible
  `imresize(HR, 0.5, 'bicubic')` (antialiased), rounded half up to 8 bits.
* **Test images.** The 16 images of [data/README.md](../data/README.md): 14 photographs and two
  synthetic charts.
* **Cross-validation.** The photographs form four folds (A–D). Each fold is tested with a model
  trained on a gallery drawn only from the other three folds; the synthetic charts (fold S) are
  tested with a model trained on all photographs. No test pixel is ever used for training — the
  article's rule that "original input samples should not be used for the test".
* **Gallery.** $`J = 30`$ LR–HR pairs of 128 × 128 HR patches (seed 7), unless stated otherwise.
* **Model.** The default configuration (Sect. 4.4), seed 2022: 100 Gibbs sweeps per pair, 1,000 in
  the last cycle; inter-scale model 150 sweeps.
* **Evaluation.** Outputs rounded and clipped to 8 bits; PSNR, SSIM, FSIM, EPSNR on the whole
  image and EPSNR of the level-0 sub-bands LH₀, HL₀, HH₀ (definitions in
  [Sect. 4.6](04_implementation_details.md#46-metrics)). Times are wall-clock, Python, one thread,
  best of two runs, training excluded.

## 6.2 Methods compared

| Method | Description |
|---|---|
| Nearest, Bilinear, Bicubic, Lanczos-3 | MATLAB-compatible `imresize(LR, 2, ...)` |
| WZP, Daub-8 (no symmetrisation) | wavelet zero padding with the original extremal-phase Daub-8, periodic extension |
| Daub-8 start (WZP) | wavelet zero padding with the symmetrised Daub-8 — the starting point of the learning |
| **Proposed** | learned filter bank + trans-band computation + inter-scale HDP-HMM gains |

## 6.3 Main results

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

**PSNR per image** (best in bold):

<!-- BEGIN:per_image_PSNR -->
| Image | Bicubic | Lanczos-3 | Daub-8 start | Proposed |
|---|---|---|---|---|
| astronaut | 30.42 | 30.92 | 31.19 | **31.73** |
| brick | 36.32 | 37.34 | 37.55 | **38.20** |
| camera | 29.90 | 30.22 | 30.40 | **30.71** |
| chelsea | 33.87 | 34.21 | 34.46 | **34.81** |
| coffee | 29.33 | 29.73 | 29.98 | **30.45** |
| coins | 27.35 | 27.70 | 27.94 | **28.30** |
| grass | 23.36 | 23.73 | 23.95 | **24.35** |
| gravel | 27.49 | 28.14 | 28.43 | **29.11** |
| horse | 24.48 | 24.80 | 25.03 | **25.53** |
| hubble | 32.90 | 33.48 | 33.75 | **34.35** |
| ihc | 33.09 | 33.89 | 34.29 | **35.17** |
| retina | 50.45 | 51.02 | 51.03 | **51.07** |
| rocket | 31.04 | 31.25 | 31.47 | **31.69** |
| siemens | 20.53 | 21.07 | 21.32 | **21.95** |
| text | 32.72 | 33.55 | 33.82 | **34.65** |
| zoneplate | 10.39 | 10.45 | 10.59 | **10.67** |
| **mean** | 29.60 | 30.09 | 30.32 | **30.80** |
<!-- END:per_image_PSNR -->

**SSIM per image:**

<!-- BEGIN:per_image_SSIM -->
| Image | Bicubic | Lanczos-3 | Daub-8 start | Proposed |
|---|---|---|---|---|
| astronaut | 0.9401 | 0.9451 | 0.9486 | **0.9511** |
| brick | 0.9701 | 0.9734 | **0.9752** | 0.9747 |
| camera | 0.8641 | 0.8716 | 0.8781 | **0.8870** |
| chelsea | 0.9066 | 0.9144 | 0.9201 | **0.9286** |
| coffee | 0.8763 | 0.8869 | 0.8945 | **0.9059** |
| coins | 0.8354 | 0.8456 | 0.8544 | **0.8613** |
| grass | 0.7690 | 0.7930 | 0.8067 | **0.8344** |
| gravel | 0.8775 | 0.8936 | 0.9013 | **0.9146** |
| horse | **0.9571** | 0.9535 | 0.9550 | 0.9393 |
| hubble | 0.8422 | 0.8498 | 0.8575 | **0.8648** |
| ihc | 0.9065 | 0.9215 | 0.9291 | **0.9430** |
| retina | 0.9919 | 0.9928 | 0.9928 | **0.9929** |
| rocket | 0.9068 | 0.9110 | 0.9161 | **0.9204** |
| siemens | 0.8974 | 0.9063 | 0.9124 | **0.9161** |
| text | 0.9089 | 0.9177 | 0.9225 | **0.9276** |
| zoneplate | 0.3049 | 0.3162 | 0.3475 | **0.3695** |
| **mean** | 0.8597 | 0.8683 | 0.8757 | **0.8832** |
<!-- END:per_image_SSIM -->

**EPSNR of the level-0 sub-bands** (Table 3 protocol of the article):

<!-- BEGIN:subband_epsnr -->
| Image | LH₀ Bicubic | LH₀ Daub-8 start | LH₀ Proposed | HL₀ Bicubic | HL₀ Daub-8 start | HL₀ Proposed | HH₀ Bicubic | HH₀ Daub-8 start | HH₀ Proposed |
|---|---|---|---|---|---|---|---|---|---|
| astronaut | 21.23 | 21.45 | 21.79 | 20.27 | 20.45 | 20.72 | 27.75 | 27.76 | 27.80 |
| brick | 35.42 | 36.12 | 36.53 | 27.54 | 28.19 | 28.37 | 44.06 | 44.08 | 44.07 |
| camera | 23.46 | 23.63 | 23.92 | 19.29 | 19.46 | 19.77 | 28.45 | 28.44 | 28.43 |
| chelsea | 26.24 | 26.36 | 26.57 | 26.83 | 26.99 | 27.28 | 34.12 | 34.11 | 34.12 |
| coffee | 19.58 | 19.70 | 19.93 | 22.46 | 22.65 | 23.12 | 23.33 | 23.33 | 23.34 |
| coins | 19.91 | 20.09 | 20.42 | 18.71 | 18.82 | 19.04 | 24.79 | 24.78 | 24.81 |
| grass | 16.32 | 16.47 | 16.72 | 19.59 | 19.88 | 20.35 | 21.80 | 21.79 | 21.80 |
| gravel | 22.34 | 22.71 | 23.32 | 21.96 | 22.33 | 22.91 | 30.02 | 30.02 | 30.04 |
| horse | 12.74 | 13.17 | 13.59 | 9.40 | 9.85 | 10.33 | 14.52 | 14.38 | 14.49 |
| hubble | 23.61 | 23.90 | 24.53 | 24.36 | 24.66 | 25.32 | 32.86 | 32.87 | 32.92 |
| ihc | 29.60 | 30.13 | 30.94 | 27.84 | 28.34 | 29.03 | 39.27 | 39.27 | 39.26 |
| retina | 46.08 | 46.56 | 47.15 | 47.80 | 48.08 | 48.37 | 54.90 | 54.98 | 54.86 |
| rocket | 21.27 | 21.31 | 21.35 | 19.72 | 19.79 | 19.94 | 25.90 | 25.89 | 25.89 |
| siemens | 14.90 | 15.15 | 15.58 | 14.90 | 15.15 | 15.59 | 20.53 | 20.52 | 20.55 |
| text | 23.29 | 23.74 | 24.58 | 29.92 | 30.06 | 30.12 | 33.33 | 33.31 | 33.32 |
| zoneplate | 9.77 | 9.78 | 10.01 | 9.77 | 9.78 | 10.01 | 55.15 | 55.69 | 54.62 |
| **mean** | 22.86 | 23.14 | 23.56 | 22.52 | 22.78 | 23.14 | 31.92 | 31.95 | 31.89 |
<!-- END:subband_epsnr -->

![PSNR per image](figures/fig12_psnr_per_image.png)

* The method has the highest PSNR on all 16 images: +0.28 dB (`zoneplate`) to +2.08 dB (`ihc`)
  over bicubic interpolation, +1.20 dB on average; +0.04 to +0.70 dB over Lanczos-3. The largest
  gains are on images with fine, high-contrast detail — stained tissue, handwriting, brick and
  gravel texture, point sources — the smallest on the smooth `retina` and on the zone plate,
  whose highest frequencies are aliased in the LR image and cannot be recovered by any linear
  interpolator.
* SSIM is highest on 14 of 16 images. The exceptions are `brick` (Daub-8 start 0.9752 against
  0.9747) and `horse`, a binary silhouette, where the side lobes of the learned filter add a faint
  ripple to the flat black and white regions next to an edge (0.9393 against 0.9571 for bicubic;
  [walkthrough, step 8](03_algorithm_walkthrough.md#step-8--inverse-2d-dwt-and-the-hr-image)).
* FSIM and the edge PSNR also put the method first (0.9533 and 24.99 dB); FSIM rates
  nearest-neighbour interpolation above bicubic, because phase congruency rewards sharp, blocky
  edges. The sub-band EPSNR shows where the gain is: +0.70 dB in LH₀ and +0.62 dB in HL₀ over bicubic interpolation, ±0.0 dB in HH₀ — the
  learned filter sharpens horizontal and vertical structure; the diagonal band, where the HR image
  has the least energy, is unchanged.

![Zoom: coffee](figures/fig10_zoom_coffee.png)

![Bicubic interpolation and the learned filter in turn, with the error beside them](motion/blink_test.gif)

*Moving figure, a blink test: crops of `document` ([chapter 13](13_effect_gallery.md)) and `camera`, bicubic interpolation and the learned filter in turn.*

## 6.4 Ablation study

Each variant changes one element and is evaluated with the same protocol (ΔPSNR relative to the
symmetrised Daub-8 start, A2).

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

![Ablation](figures/fig13_ablation.png)

| Variant | What it isolates | Result |
|---|---|---|
| A1, A1b | the symmetrising step | The extremal-phase Daub-8 loses 13.9 dB: its group delay shifts the reconstruction. The best integer shift recovers 10.7 dB; the remaining 3.2 dB are the frequency-dependent part of the delay, which no shift removes. |
| A3 vs A5 | the Bayesian model against plain least squares | A least-squares filter fitted to all 30 pairs jointly gives 30.811 dB, the HDP-HMM posterior filter 30.798 dB: the same filter within 0.014 dB (Sect. 6.7 for every gallery size). |
| A4 vs A5 | the nonparametric state space | Two states (the parametric two-state model, K = 2) cost 0.99 dB: two amplitude levels cannot describe a filter whose passband is shaped. |
| A5 → A8 | the detail path (trans-band computation + inter-scale gains) | ±0.00 dB on average (between −0.004 and +0.003 dB on every image). |
| A6 | the trans-band shapes with a fixed gain of $`\sqrt2`$ | −4.39 dB below A2: injected at full strength, the shapes add details with the wrong sign as often as with the right one. |
| A7 | a constant least-squares gain per orientation | identical to A5: the best constant gain is between −0.03 and +0.03. |
| A9, A10 | spline-only trans-band; grid alignment of Fig. 8 | identical to A8: with gains near zero the shape of the expansion does not matter. |
| A11 | the true level-0 sub-bands (oracle) | +2.64 dB over A2 (+2.17 dB over the learned filter alone): the upper bound of what a detail predictor can add on top of the learned LL path. |

## 6.5 Why the detail path is PSNR-neutral: edge phase

The trans-band shapes locate the lost details: on six test images the correlation between
$`|T|`$ and the magnitude of the true level-0 coefficients is 0.2–0.64 in every orientation. Their
sign does not: the signed correlation is between −0.06 and +0.03, the sign agrees in about half
of the cases at every decile of $`|T|`$ (0.49–0.52 on `camera`), and in 42–54 % of the cases among
the strongest 10 % on the six images (Figs. 9f and 17).

![Sign vs magnitude](figures/fig17_sign_vs_magnitude.png)

A controlled experiment explains it. An ideal vertical step edge is placed at every sub-pixel
position between 60 and 68 HR pixels (1/16-pixel steps); for each position the LR image, the
trans-band shape $`T`$ of HL₁ and the true level-0 band $`W_0`$ are computed with the learned
filter bank (Fig. 18).

![Edge phase](figures/fig18_parity.png)

* The correlation between $`T`$ and $`W_0`$ is periodic in the edge position, with the period of
  one level-1 sample (4 HR pixels), and swings between +0.56 and −0.79. Its average over all
  positions is +0.03 and the average sign agreement 0.52 — the values measured on the test images.
* Both detail bands are critically sampled. Each represents an edge by a pattern of coefficients
  whose signs depend on where the edge falls relative to its own sampling grid: moving the edge by
  2 HR pixels shifts the level-0 pattern by one coefficient (panels b and c: the same two strong
  negative coefficients), but moves it by half a sample on the level-1 grid, where the pattern
  changes — the shape $`T`$ turns from negative (b) to positive (c).
* The trans-band computation is a fixed interpolation of the level-1 band; it has no input that
  tells it the position of the edge relative to the HR grid. Edges in natural images fall at
  every position, so the positive and negative relations cancel, and the least-squares slope of
  $`W_0`$ on $`T`$ — which is what the inter-scale gains estimate — is close to zero.

The oracle variant (A11) shows that the level-0 sub-bands are worth +2.17 dB on top of the
learned filter. Reaching part of it needs a predictor that knows the sub-pixel position of an
edge (estimated from the LR samples, as edge-directed interpolators do implicitly) or a
representation whose detail magnitudes do not depend on that position (an undecimated or complex
wavelet transform), in place of a gain on a phase-blind shape.

## 6.6 Adaptation to the degradation

Filters learned on bicubic-degraded pairs and on 2×2-average pairs, each tested on both
degradations (mean PSNR, 16 images):

<!-- BEGIN:degradation -->
| Test degradation | bicubic interpolation | Daub-8 start | learned on bicubic pairs | learned on average pairs |
|---|---|---|---|---|
| test LR = 2×2 average | 29.771 | 30.340 | 30.233 | **30.502** |
| test LR = bicubic ↓2 | 29.602 | 30.324 | **30.798** | 30.574 |
<!-- END:degradation -->

Each learned filter is best on the degradation it was trained for: the filter bank learns the
inverse of a specific degradation, as an interpolator trained from LR–HR examples should. Across
degradations the two filters behave differently: the bicubic-trained filter falls below the
Daub-8 start on average-degraded images (30.233 dB against 30.340 dB), while the average-trained
filter keeps 0.25 dB over the Daub-8 start on bicubic images (30.574 dB against 30.324 dB).

![Budget and degradation](figures/fig15_budget_and_degradation.png)

## 6.7 Gallery size

Three learners on galleries of 1 to 50 pairs (three galleries per size: seeds 7, 11, 13; mean PSNR
over the 16 test images, mean ± s.d. over the three galleries; learning time of the filter stage):

<!-- BEGIN:gallery -->
| Gallery size J | HDP-HMM: PSNR (± s.d.) | HDP-HMM, equal weights: PSNR (± s.d.) | least squares: PSNR (± s.d.) | HDP-HMM: occupied states | HDP-HMM: time (s) | least squares: time (s) |
|---|---|---|---|---|---|---|
| 1 | 30.603 ± 0.126 | 30.646 ± 0.189 | 30.703 ± 0.109 | 4.2 | 2.4 | 0.0 |
| 2 | 30.629 ± 0.283 | 30.759 ± 0.061 | 30.797 ± 0.002 | 5.4 | 2.6 | 0.1 |
| 5 | 30.782 ± 0.018 | 30.768 ± 0.048 | 30.806 ± 0.004 | 5.9 | 3.4 | 0.2 |
| 10 | 30.794 ± 0.004 | 30.797 ± 0.003 | 30.808 ± 0.002 | 6.0 | 4.8 | 0.3 |
| 20 | 30.797 ± 0.003 | 30.801 ± 0.001 | 30.809 ± 0.003 | 6.2 | 7.4 | 0.7 |
| 30 | 30.799 ± 0.001 | 30.802 ± 0.000 | 30.809 ± 0.002 | 6.5 | 10.0 | 1.0 |
| 40 | 30.801 ± 0.001 | 30.804 ± 0.001 | 30.809 ± 0.001 | 6.8 | 12.6 | 1.3 |
| 50 | 30.801 ± 0.001 | 30.804 ± 0.000 | 30.810 ± 0.001 | 6.7 | 15.2 | 1.6 |
<!-- END:gallery -->

![Gallery size](figures/fig14_gallery_size.png)

* **Small galleries suffice**, as the article reports. Least squares reaches its plateau with two
  pairs; the HDP-HMM with five to ten. From ten pairs on, all three learners are within 0.015 dB
  of each other, and adding pairs from 10 to 50 raises the HDP-HMM result by 0.007 dB.
* **The HDP-HMM posterior stays slightly below least squares** at every size: −0.10 dB with one
  pair, −0.17 dB with two, 0.008–0.024 dB from five on. With one or two pairs the sampler can tie
  bins that should differ (gallery seed 11, two pairs: −0.50 dB against least squares); with more
  pairs the tying costs about 0.01 dB.
* **The state space grows with the data**: 4.2 occupied states for one pair, 6–7 for 10–50 pairs.
* **Learning time** grows linearly with the gallery: 2.4 s for one pair, 10 s for 30, 15 s for 50
  (Python, one thread, 100 sweeps per pair and 1,000 in the last cycle).

## 6.8 Sampling budget

<!-- BEGIN:sweeps -->
| Posterior sweeps in the last cycle | mean PSNR (dB) | filter-learning time (s) | occupied states |
|---|---|---|---|
| 10 | 30.7973 | 0.8 | 6.2 |
| 100 | 30.7974 | 1.5 | 6.2 |
| 1000 | 30.7978 | 9.9 | 6.4 |
| 10000 | 30.7978 | 91.5 | 6.4 |
<!-- END:sweeps -->

The budget is varied from 10 to 10,000 sweeps in the last cycle, with a tenth of it after each
earlier pair (the article samples 10,000 times per cycle; `Config.paper()` uses 10,000 after every
pair). The posterior filter, and with it the PSNR, is the same within 0.001 dB over the whole
range, while the learning time grows from 0.8 s to 92 s (Fig. 15a–b, Sect. 6.6). With the collapsed
node-block updates on seven frequency bins the posterior filter is settled after ten sweeps, so the
default budget of 1,000 sweeps is a safe margin; the article's budget of 10,000 changes the run
time, not the result.

## 6.9 Runtime

![Runtime](figures/fig16_runtime.png)

Interpolating one image takes 47–225 ms (0.07–0.27 megapixels; mean 153 ms) in Python on one
thread: the three-level DWT and the trans-band computation are matrix products, and the
inter-scale gains need a forward pass over 12 states for every level-1 coefficient and each of the
5 posterior samples. Wavelet zero padding with the learned filter alone — which gives the same
PSNR (A5) — takes about 5 ms, like bicubic interpolation (3 ms). Training takes about 30 s per
model (10 s filter learning, 19 s inter-scale model).

## 6.10 Published results of the article

The article compares the method with twelve interpolators on 18 standard test images (Table 1);
its Tables 1–6 are transcribed in [`paper_results/`](../paper_results), checked against the
printed pages (two values printed without their decimal point, `0981` and `0974`, are entered as
0.981 and 0.974). The values below are computed from that transcription.

**Table 2 of the article, means over its 18 images:**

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

**Tables 5–6 of the article, galleries Ga.1–Ga.5:**

<!-- BEGIN:paper_table56 -->
| Gallery (paper, Tables 5–6, mean of 18 images) | n_pairs | PSNR | SSIM | learning time (min) |
|---|---|---|---|---|
| Ga.1 | 10 | 30.884 | 0.8549 | 10.3 |
| Ga.2 | 20 | 31.042 | 0.8656 | 20.5 |
| Ga.3 | 30 | 31.110 | 0.8761 | 29.8 |
| Ga.4 | 40 | 31.115 | 0.8769 | 39.3 |
| Ga.5 | 50 | 31.127 | 0.8777 | 50.2 |
<!-- END:paper_table56 -->

**Table 4 of the article, run time:**

<!-- BEGIN:paper_table4 -->
| Method | mean time per image (s), as published (MATLAB 2018, Intel Core i3 2.0 GHz) |
|---|---|
| NEDI | 7.6 |
| LAZA | 2.2 |
| DFDF | 13.2 |
| ICBI | 4.5 |
| INEDI | 49.8 |
| RLLR | 51.7 |
| IGBLP | 65.2 |
| EGTSA | 29.2 |
| HBE | 26.0 |
| ACTB | 20.7 |
| EBMS | 85.0 |
| IGCB | 75.4 |
| Proposed | 33.1 |
<!-- END:paper_table4 -->

The article's test images are not redistributed here, so its numbers and the measurements of
Sects. 6.3–6.9 are on different images and are not directly comparable. Both show the method above
bicubic-type interpolation, and both show that 10–50 training pairs suffice; the article measures
a larger effect of the gallery size (+0.24 dB from 10 to 50 pairs) than this implementation
(+0.007 dB).

## 6.11 Reproducing

```bash
python python/scripts/run_experiments.py all    # writes results/*.csv
python python/scripts/make_figures.py           # docs/figures
python python/scripts/make_tables.py            # the tables of this chapter and of the README
```
