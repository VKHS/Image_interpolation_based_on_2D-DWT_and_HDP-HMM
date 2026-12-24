# 12. Wavelet decomposition and coefficient design

The method learns a 2D-DWT filter bank from eight numbers: the amplitudes of the 16-tap
symmetric scaling filter at the frequencies $`\pi k/8`$, $`k = 0,\dots,7`$ (Sect. 2.1). This
chapter explains what those numbers control. Part A looks at the decomposition itself —
scaling functions and wavelets, vanishing moments and symmetry, multi-level decomposition,
the tiling of the frequency plane, the statistics of the sub-bands — with a side example on
sparse approximation. Part B looks at the design: how eight amplitude values become a filter,
a kernel and an image, how PSNR depends on each value, what the learned design does to ramps
and noise, why the learned bank is no longer a perfect-reconstruction transform, and how the
design follows the degradation.

The examples are in [`dwt_hdphmm/examples/wavelets.py`](../python/dwt_hdphmm/examples/wavelets.py)
and [`examples/effects.py`](../python/dwt_hdphmm/examples/effects.py); the figures are drawn by
[`figures_wavelets.py`](../python/scripts/figures_wavelets.py); every number is measured by them.
"Learned (fold A)" is the filter of the fold-A model, trained on 30 LR–HR pairs from folds B–D;
"learned (fold S)" is the model trained on all fourteen photographs (the bundled model).

![Coefficient design workflow](diagrams/filter_design_workflow.png)

---

# Part A — the decomposition

## 12.1 Scaling function and wavelet: the cascade algorithm

A two-channel filter bank $`(h, g)`$ with $`g[n] = (-1)^n h[L-1-n]`$ defines, through the
two-scale relations

```math
\varphi(t) = \sum_{n} \sqrt2\,h[n]\,\varphi(2t - n),\qquad
\psi(t) = \sum_{n} \sqrt2\,g[n]\,\varphi(2t - n),
```

a scaling function $`\varphi`$ and a wavelet $`\psi`$. The cascade algorithm finds them by
iteration: start from one impulse, insert zeros, convolve with $`h`$, repeat;
$`\varphi(k/2^i) \approx 2^{i/2} x_i[k]`$ with $`x_{i+1} = (x_i \uparrow 2) * h`$. For the wavelet the
first step uses $`g`$ instead of $`h`$ (after $`i`$ steps the first filter sits at the coarsest
scale).

For the symmetric filters of the method the iteration has a direct meaning: one step
$`x \mapsto (x \uparrow 2) * \sqrt2 h`$ is one 1-D wavelet-zero-padding (WZP) magnification, so
**$`\varphi`$ is what repeated 2× WZP magnification makes of a single LR pixel.**

![Repeated filtering turns 16 taps into a smooth scaling function and a wavelet](motion/cascade.gif)

*Moving figure: eight rounds of the cascade for Daubechies-8, then the family with 2 to 16 taps.*

![Cascade](figures/wavelets/w01_cascade_scaling_and_wavelet.png)

* Haar gives the box and the Haar wavelet; the extremal-phase Daubechies functions are
  asymmetric and become smoother as the number of vanishing moments grows (2, 4, 8).
* The symmetrised Daub-8 start and the learned filter give symmetric functions centred at 7.5.
  The learned $`\varphi`$ is taller (1.25 against 1.10) with deeper negative side lobes: the
  learned interpolator sharpens more than the start.

## 12.2 The Daubechies family, vanishing moments and symmetry

![Daubechies family](figures/wavelets/w02_daubechies_family_and_symmetry.png)

**Magnitude (a).** All filters pass DC and stop $`\omega = \pi`$; more taps give a steeper
transition. The learned filter is different in kind: its amplitude rises to 1.29 at
$`3\pi/8`$ before falling — it amplifies the band that the down-sampling attenuated (Sect. 12.11).

**Vanishing moments (b).** The wavelet has $`N`$ vanishing moments,
$`\sum_n n^p g[n] = 0`$ for $`p \lt N`$, exactly when $`H(\omega)`$ has a zero of order $`N`$ at
$`\pi`$; on a log–log plot of $`|H(\pi - \varepsilon)|`$ the order is the slope. Measured: 1.0
(Haar), 2.0, 4.0 and 8.0 (Daub-2, -4, -8). Both symmetric 16-tap filters have slope **1.0**: one
vanishing moment. A symmetric even-length filter has a zero at $`\pi`$ by construction, but
matching the Daub-8 magnitude at eight frequencies does not carry over its eighth-order zero;
the start is very small near $`\pi`$ (it changes sign at $`0.877\pi`$, close to the grid point
$`7\pi/8`$ where its amplitude is $`10^{-4}`$) without being flat there, and the learned filter changes
sign three times in the stopband (the dips of the curves).

**Phase (c).** Extremal-phase filters delay different frequencies by different amounts — the
group delay of Daub-8 rises from 1.8 to 5.7 samples between $`\omega = 0`$ and $`0.8\pi`$. A symmetric filter delays
every frequency by $`(L-1)/2 = 7.5`$ samples, which the pixel-centre alignment of the matrix DWT
absorbs. This is why the method symmetrises Daub-8: without it the interpolated image loses
13.9 dB (ablation A1, Sect. 6.4), and the best integer shift recovers only 10.7 dB of that —
the frequency-dependent part of the delay cannot be shifted away. By Daubechies' theorem, no
compactly supported orthonormal wavelet except Haar is symmetric; the method gives up
orthogonality to keep linear phase (Sect. 12.10).

**Ramps (d).** One vanishing moment has a visible consequence: an interpolator reproduces
first-degree polynomials exactly only if its filter has a zero of order two at $`\pi`$. A ramp of
slope 1 grey level per pixel, down-sampled (bicubic, not rounded) and magnified again, comes back
with an error that alternates between even and odd output pixels:

| Interpolator | max \|error\| per unit slope |
|---|---|
| Haar WZP (= pixel replication) | 0.500 |
| learned filter, WZP (fold S) | 0.076 |
| Lanczos-3 | 0.040 |
| Daub-8 start, WZP | 0.019 |
| bicubic (Keys, approximation order 3) | 0.000 |

On natural images this error is far below everything else; on a smooth image with long steep
slopes it is not (the `cell` image, Sect. 13.6).

## 12.3 Multi-level decomposition of a 1-D signal

![1-D decomposition](figures/wavelets/w03_multilevel_1d_decomposition.png)

A piecewise signal — sine, step, chirp, narrow bump — decomposed four levels with Haar, Daub-4
and the symmetrised start:

* **Smooth parts** give (almost) no details when the filter has enough vanishing moments or a
  small response near $`\pi`$: Haar leaves visible coefficients on the sine at every level; at
  level 1, 186 of 512 Haar coefficients exceed 0.01, against 114 (Daub-4) and 82 (start).
* **The step** produces coefficients at every level at the same place — the cone of influence of
  a discontinuity, the structure that the inter-scale model follows from parent to child.
* **The chirp** moves from coarse to fine levels as its frequency rises: each level is an octave
  band.
* **Phase.** The Daub-4 coefficients and its approximation $`a_4`$ are displaced to the right of
  the features (the group delay of (c) above); the Haar and symmetric decompositions are not.

## 12.4 Frequency tiling in two dimensions: the zone plate

One level of the separable 2D-DWT splits the frequency plane into four quadrants: LL (low
horizontal, low vertical frequency), LH (low horizontal, high vertical — horizontal edges), HL
(high horizontal, low vertical — vertical edges) and HH. A zone plate,
$`\cos(k r^2)`$, makes this visible: its local frequency grows linearly with the distance from the
centre, so every pixel of the image *is* one frequency, and the energy map of a sub-band shows
which frequencies it takes.

![Zone plate](figures/wavelets/w04_zone_plate_frequency_tiling.png)

The dashed square marks the local frequency 0.25 cycles/pixel, the ideal boundary between low
and high. The share of each sub-band's energy that falls in its ideal region:

| Filter | LL | LH | HL | HH |
|---|---|---|---|---|
| Haar | 67.0 % | 63.2 % | 63.2 % | 60.1 % |
| Daub-8 symmetrised start | 86.7 % | 85.7 % | 85.7 % | 85.0 % |
| learned (fold A) | 88.6 % | 88.0 % | 88.0 % | 88.2 % |

Haar's slow transition ($`|H| = \sqrt2\cos(\omega/2)`$) lets a third or more of every band leak into its
neighbours; the 16-tap filters are sharply selective, the learned one most of all. The rings in
the maps are aliasing: each sub-band is decimated by two in both directions, so the energy it
takes is folded into its half-resolution grid.

## 12.5 Statistics of the sub-bands

![Sub-band statistics](figures/wavelets/w05_subband_statistics.png)

Three levels with the learned fold-S filter, ten images:

* **(a) Where the detail energy sits.** On `camera` 13 %, 30 % and 57 % of the detail energy are
  in levels 1, 2 and 3; on `document` the middle level dominates (48 %); on `cell` 95 % is in
  level 3 — almost nothing happens at fine scales.
* **(b) Heavy tails.** The level-1 kurtosis is 14.5 on `camera`, 16.9 on `document` and 56–59 on
  `phantom` and `gratings`: most coefficients are near zero and a few are large — the "small"
  and "large" states of the two-state wavelet model (Crouse et al. 1998) and the reason the
  HMMs of the method use state mixtures. `fractal_noise` is Gaussian (3.0) at every level, and so
  is the finest level of `cell` (3.5): its fine scale is the noise grain of the phase image.
* **(c) Persistence.** Large coefficients have large parents: the correlation of
  log-magnitudes between level 1 and level 2 is 0.64 on `camera` and 0.77 on `document` and
  `phantom`. This is the dependency the inter-scale HMM chains (level 3 → 2 → 1 → 0) are built
  on. `fractal_noise` has none (0.00): there is nothing to carry across scales.
* **(d) Histograms** of the level-1 HL band on a log scale: `camera` and `dead_leaves` have
  exponential tails reaching 8–10 standard deviations; `fractal_noise` follows the normal curve.

## 12.6 Side example: sparse approximation

The heavy tails mean that a few coefficients carry most of the image. Keeping only the
largest detail coefficients of an orthonormal decomposition (four levels; Haar with
half-sample symmetric extension, Daubechies with periodic extension — all perfect
reconstruction when everything is kept) gives the best $`N`$-term approximation:

![Sparse approximation](figures/wavelets/w06_sparse_approximation.png)

| PSNR with 1.95 % of the detail coefficients | Haar | Daub-2 | Daub-4 | Daub-8 |
|---|---|---|---|---|
| `camera` | 28.35 | 28.37 | 28.63 | 28.23 |
| `dead_leaves` | 18.49 | 19.04 | 19.33 | 19.36 |
| `document` | 18.31 | 18.97 | 18.80 | 18.95 |

* More vanishing moments help where the image is smooth between edges (`dead_leaves`: +0.87 dB
  from Haar to Daub-8).
* Haar wins at large budgets on piecewise-constant content: only 21 % of the Haar coefficients
  of `document` are non-zero, so keeping 30 % reconstructs it exactly.
* The same PSNR can hide different artefacts (bottom row): blocks for Haar (28.42 dB on
  `camera` at 2 %), ringing for Daub-8 (28.30 dB); on text, Daub-8 leaves halos around the letters.

---

# Part B — coefficient design

## 12.7 From eight amplitude values to a filter bank

The symmetric 16-tap filter is fixed by its half filter $`c = (c_0,\dots,c_7)`$, and $`c`$ is fixed
by the amplitude response at eight frequencies,

```math
A(\omega) = 2\sum_{m=0}^{7} c_m\cos\big(\omega (m + \tfrac12)\big),\qquad
A_k = A(\pi k/8) = \sum_m D_{km}\,c_m,\qquad D_{km} = 2\cos\big(\pi k (m+\tfrac12)/8\big),
```

an invertible scaled DCT-II (Sect. 2.1). The method works with the normalised values
$`a_k = A_k/\sqrt2`$: $`a_0 = 1`$ is fixed (DC gain 1), $`A(\pi) = 0`$ holds for every $`c`$, and the
seven values $`a_1,\dots,a_7`$ are what the HDP-HMM learns. From $`h`$ follow the wavelet filter
$`g[n] = (-1)^n h[15-n]`$, the analysis matrices of the DWT and — what matters for magnification —
the WZP interpolation kernel: HR pixel $`p`$ sits at LR coordinate $`p/2 - 1/4`$, and tap $`t`$ links
it to the LR pixel at distance $`d_t = t/2 - 3.75`$ with weight $`\sqrt2\,h[t]`$.

In motion: [the seven amplitudes as sliders](20_motion_figures.md#a-filter-with-seven-sliders).

## 12.8 Design examples

Five designs, WZP only (no detail sub-bands); PSNR on the 30 gallery pairs of fold A
(unrounded output) and on the four fold-A test images (8-bit output):

![Design examples](figures/wavelets/w07_coefficient_design_examples.png)

| Design | $`a_1 \dots a_7`$ | gallery PSNR | fold-A test PSNR |
|---|---|---|---|
| smooth roll-off | 0.97 0.85 0.62 0.38 0.18 0.06 0.01 | 31.25 | 31.80 |
| Daub-8 symmetrised start | 1.00 1.00 0.97 0.71 0.24 0.02 0.00 | 32.75 | 33.29 |
| brick wall at $`\pi/2`$ | 1 1 1 0.5 0 0 0 | 32.68 | 33.19 |
| **learned (fold A)** | 1.01 1.06 1.29 0.87 0.13 0.00 0.00 | **33.20** | **33.74** |
| over-boosted | 1.03 1.15 1.60 1.05 0.15 0 0 | 32.59 | 33.30 |

The dotted curve in the top row is $`1/D(\omega)`$, the gain that undoes the attenuation of the
bicubic down-sampling below the LR Nyquist frequency (Sect. 12.11).

* **Smooth roll-off** attenuates the upper half of the LR band: a short positive kernel, a
  blurred image, 1.5 dB below the start.
* **Brick wall** is the "ideal" low-pass. Truncated to 16 taps it rings (kernel lobes out to
  ±3.75 pixels, the ripple in the amplitude) and it does not compensate the down-sampling:
  0.1 dB below the start.
* **The learned design** follows $`1/D(\omega)`$ up to $`3\pi/8`$, then falls steeply; its kernel has
  a taller centre (1.06) and deeper side lobes than Keys and Lanczos-3.
* **Over-boosted** goes past $`1/D(\omega)`$: halos at every edge (bottom row), 0.61 dB (gallery) and
  0.44 dB (test images) less than the learned design.

## 12.9 The PSNR landscape of the design

The WZP output is bilinear in the half filter, $`\hat Y = A_c^{\top}(2X)A_c`$ with $`A_c = \sum_m c_m B_m`$,
so the basis matrices $`B_m`$ are built once and any design is evaluated in milliseconds
([`WZPEvaluator`](../python/dwt_hdphmm/examples/wavelets.py)).

![Landscape](figures/wavelets/w08_amplitude_landscape.png)

**(a) One value at a time.** Moving one value by ±0.3 around the learned design costs, on average
over the two signs: $`a_7`$ 4.49 dB, $`a_1`$ 3.58 dB, $`a_6`$ 1.87 dB, $`a_2`$ 1.23 dB, $`a_5`$ 0.89 dB,
$`a_3`$ 0.60 dB, $`a_4`$ 0.53 dB. The stopband ($`a_6, a_7`$ — any leak creates imaging at the HR
Nyquist frequency) and the lowest band ($`a_1`$ — where most image energy is) are stiff; the
transition band ($`a_3, a_4`$) is where the design has freedom, and where the learned filter
departs from Daub-8.

**(b) The transition-band plane** $`(a_3, a_4)`$, all other values at the learned design: the
grid maximum is 33.204 dB at $`(1.289, 0.841)`$; the HDP-HMM design $`(1.289, 0.874)`$ gives
33.200 dB and the pooled least-squares filter 33.198 dB. The full Daub-8 start (all seven values
different) gives 32.745 dB, 0.46 dB less.

**(c) Generalisation.** Along the line from the start ($`t = 0`$) to the learned design
($`t = 1`$) and beyond, the gallery PSNR peaks at $`t = 1.0`$ and the PSNR on the four fold-A test
images — never seen in training — at $`t = 1.1`$, with the same shape: the design learned from
30 small patches carries over to whole unseen images.

In motion: [three steps to the top of such a landscape](20_motion_figures.md#climbing-to-the-best-filter-of-one-image-pair).

## 12.10 The filter bank as a transform: distortion, alias and reconstruction

For analysis with $`(h, g)`$ and synthesis with their transposes, the output spectrum is

```math
\hat X(\omega) = T(\omega)\,X(\omega) + A(\omega)\,X(\omega + \pi),\qquad
T = \tfrac12\big(|H(\omega)|^2 + |G(\omega)|^2\big),\quad
A = \tfrac12\big(H(\omega)H^*(\omega+\pi) + G(\omega)G^*(\omega+\pi)\big).
```

![Filter bank](figures/wavelets/w09_filter_bank_distortion_alias.png)

* The mirror construction of $`g`$ cancels the alias term **for any** $`h`$ (measured
  $`|A| \le 6\cdot10^{-15}`$ for all four filters).
* Perfect reconstruction then needs $`T(\omega) = 1`$, i.e. power complementarity. Haar and the
  orthogonal Daub-8 have it; the symmetrised start nearly has it (analysis → synthesis PSNR
  74–83 dB); the learned bank does not: $`T`$ reaches 1.705 at $`0.40\pi`$ (panel b: the boosted
  branch $`|H|^2/2`$ is not balanced by its mirror), and analysis → synthesis returns the image at
  20–30 dB.

The learned bank is therefore no longer a perfect-reconstruction transform; it is an
interpolator. The magnification uses only the synthesis low-pass branch on the LR image
($`LL_0 = 2X`$, Sect. 2.3), and the detail sub-bands are estimated for this bank, not taken from
an orthogonal decomposition (the oracle sub-bands of ablation A11 are the residual
$`Y - \mathrm{WZP}(X)`$ analysed *with the learned bank*).

## 12.11 Designs follow the degradation

The LR images of training and test are made by a 2× down-sampling whose pre-filter $`D(\omega)`$
attenuates the upper part of the LR band: for MATLAB's antialiased bicubic reduction
$`D = 0.995, 0.936, 0.759`$ at $`\pi/8, 2\pi/8, 3\pi/8`$; for the 2×2 average
$`D = \cos(\omega/2)`$. Filters learned on each kind of pair (one per fold):

![Degradation-specific designs](figures/wavelets/w10_degradation_specific_designs.png)

| at $`\omega =`$ | $`\pi/8`$ | $`2\pi/8`$ | $`3\pi/8`$ |
|---|---|---|---|
| bicubic ↓2 → bicubic ×2: $`D\cdot B`$ | 0.991 | 0.877 | 0.576 |
| bicubic ↓2 → WZP, learned on bicubic pairs: $`D\cdot a`$ | 1.003 | 0.992 | 0.982 |
| 2×2 average ↓2 → WZP, learned on average pairs | 1.000 | 0.989 | 0.894 |
| bicubic ↓2 → WZP, learned on average pairs | 1.015 | 1.002 | 0.816 |
| 2×2 average ↓2 → WZP, learned on bicubic pairs | 0.988 | 0.978 | 1.076 |

* **Matched (c).** The learned design makes the end-to-end pass band flat to within 2 % up to
  $`3\pi/8`$ (largest overshoot 1.028 at $`0.33\pi`$) and rolls off above $`0.39\pi`$. Bicubic
  interpolation, whose own pass band equals $`D(\omega)`$, attenuates twice: 0.58 at $`3\pi/8`$.
  **The learned coefficients are, to within 2 %, the inverse of the degradation over most of
  the LR band** — the frequency-domain explanation of the +0.47 dB of the learned filter over the
  Daub-8 start (Sect. 6.4) and of the higher MTF in Sect. 13.3.
* **Mismatched (d).** A filter learned on 2×2-average pairs under-compensates bicubic LR images
  (0.82 at $`3\pi/8`$); one learned on bicubic pairs over-compensates average LR images (up to
  1.08 at $`0.36\pi`$). The PSNR consequences are measured in Sect. 6.6.

---

## 12.12 What the chapter establishes

1. The method's filter bank is a **linear-phase interpolator, not an orthogonal transform**:
   symmetric (group delay 7.5 at every frequency), one vanishing moment, alias-free by
   construction, power-complementary only for the start.
2. **Eight amplitude values are the whole design**: the learned values make the end-to-end pass
   band flat to 2 % up to $`3\pi/8`$, i.e. they invert the degradation where it can be inverted,
   and keep the stopband closed.
3. The learned design sits **at the PSNR optimum** of its own gallery (within 0.004 dB of the
   grid maximum on the transition-band plane) and the optimum **carries over** to unseen images.
4. Its two costs are measurable: **ramps are not reproduced exactly** (0.076 grey levels per unit
   slope) and **white noise is amplified** (variance gain 1.63 against 0.66 for bicubic,
   Sect. 13.6). Both are negligible next to the restored mid band on natural images and decisive on
   an image as smooth as `cell`.
5. The sub-band statistics that the HMMs exploit — heavy tails and persistence across scales —
   are strong on natural and structured images and absent on Gaussian textures.

## 12.13 Reproduction

```bash
python python/scripts/figures_wavelets.py      # docs/figures/wavelets/*.png (about 2 min)
```

MATLAB: [`demo_wavelet_design.m`](../matlab/demos/demo_wavelet_design.m) (cascade, vanishing
moments, the five designs, ramp error and noise gain, filter-bank distortion) with
[`dh_wavelet_tools.m`](../matlab/core/dh_wavelet_tools.m).

## References

* I. Daubechies, *Ten Lectures on Wavelets*, SIAM (1992) — cascade algorithm, vanishing moments, regularity; no symmetric compactly supported orthonormal wavelet except Haar (Sect. 8.1).
* S. Mallat, *A Wavelet Tour of Signal Processing*, 3rd ed., Academic Press (2009) — multiresolution, cone of influence, non-linear approximation.
* G. Strang, T. Nguyen, *Wavelets and Filter Banks*, Wellesley-Cambridge (1996) — distortion and alias of two-channel banks, perfect reconstruction, approximation order.
* M. S. Crouse, R. D. Nowak, R. G. Baraniuk, "Wavelet-based statistical signal processing using hidden Markov models", *IEEE Trans. Signal Process.* 46 (1998) — heavy tails and persistence.
* R. G. Keys, "Cubic convolution interpolation for digital image processing", *IEEE Trans. ASSP* 29 (1981).
* T. Blu, M. Unser, "Quantitative Fourier analysis of approximation techniques: Part I — Interpolators and projectors", *IEEE Trans. Signal Process.* 47 (1999) — approximation order and polynomial reproduction of interpolators.
