# 1. Problem definition and overview

## 1.1 Image interpolation as sub-band estimation

A low-resolution (LR) image $`X`$ of size $`n_r \times n_c`$ is given. The task is the
high-resolution (HR) image $`Y`$ of size $`2n_r \times 2n_c`$ whose degraded version is $`X`$:

```math
X = \mathcal{Q}\big(\mathcal{D}(Y)\big),
\qquad \mathcal{D} = \texttt{imresize}(\cdot,\ 0.5,\ \texttt{'bicubic'}),
\qquad \mathcal{Q} = \text{rounding to 8 bits}.
```

The wavelet view of the problem (Figs. 1–2 of the article) takes the LR image as the
approximation sub-band of the HR image. With an orthonormally normalised scaling filter
($`\sum_n h[n] = \sqrt{2}`$) the LL sub-band of an image is twice its down-sampled version, so

```math
LL_0 = 2X, \qquad
\hat{Y} = \mathrm{IDWT}_{h,g}\big(LL_0,\ \widehat{LH}_0,\ \widehat{HL}_0,\ \widehat{HH}_0\big),
```

and interpolation becomes the estimation of the three level-0 detail sub-bands
$`LH_0, HL_0, HH_0`$ that the HR image has and the LR image has lost.

![An image is split into a small copy and three kinds of details; the small image holds only the copy](motion/wavelet_split.gif)

*Moving figure: the transform filters the rows, then the columns. The small copy (LL) is all that an LR image has; without the
details the way back gives a blurred image.*

Two parts of the formula decide the result:

| Part | What it does | Where it is learned |
|---|---|---|
| **LL path** — the synthesis filter bank $`(h, g)`$ applied to $`LL_0 = 2X`$ | turns the LR samples into an HR image ("wavelet zero padding", WZP, when the details are zero) | filter-bank learning with the HDP-HMM (intra-scale stage, Sects. 2-B and 2-D of the article) |
| **Detail path** — $`\widehat{LH}_0, \widehat{HL}_0, \widehat{HH}_0`$ | adds the high-frequency content of the HR image | trans-band computation of the level-1 sub-bands (Sect. 2-E) weighted by the inter-scale model (Sect. 2-C) |

## 1.2 The method in one paragraph

The method learns the 2D-DWT filter bank itself. It starts from the Daubechies-8 scaling
filter described in the frequency domain, where the wavelet coefficients fall into two groups:
large central (passband) coefficients — the **blue** state — and small marginal (stopband)
coefficients — the **red** state (Figs. 4–5). This two-state hidden Markov model is made
nonparametric with a hierarchical Dirichlet process (HDP): the number of states is inferred
from the data and the states share mixture components across groups (Eq. 3, Fig. 6). For each
LR–HR pair of a small gallery the filter that gives the highest PSNR is located, its
frequency-domain coefficients are seated in the Chinese restaurant of the HDP (Eqs. 4–10), and
a blocked Gibbs sampler draws the posterior; the posterior of one pair is the starting
distribution of the next ("sequential learning", 10,000 posterior samples per cycle in the
article). The learned filter bank decomposes the LR image three levels (Fig. 1); the trans-band
computation carries the three level-1 detail sub-bands to level 0 (cubic spline along an edge,
curvature-preserving curve fitting across it; Figs. 7–8); an inverse 2D-DWT with the LR image as
the LL sub-band gives the HR image (Fig. 9).

![Complete workflow](diagrams/pipeline_overview.png)

The same in motion, on a photograph that the filter has never seen:

![The method in five steps: learn a filter, split the small image, spread its details, weigh them, join](motion/whole_method.gif)

[Chapter 20](20_motion_figures.md) has a moving figure for every part of the design.

## 1.3 Target regime

* **Magnification:** 2× (one DWT level). Larger factors follow by repetition but are not part of
  the article or of this repository's experiments.
* **Signal:** grayscale / luminance. Colour images are processed in YCbCr: luminance by the
  model, chrominance by bicubic interpolation (the metrics of the article are luminance metrics).
* **Degradation:** MATLAB `imresize(HR, 0.5, 'bicubic')` with antialiasing, the protocol of the
  article's comparison. A model can be trained for any other degradation (Sect. 6.6 shows the
  2×2 average).
* **Training data:** a *small* gallery — 10 to 50 LR–HR pairs; the article contrasts this with
  HMM-based wavelet methods trained on several hundred images.
* **Model size:** one 16-tap symmetric filter (8 free numbers, 7 after the DC constraint) plus
  three small inter-scale chain models (12 states each). No neural network, no GPU.

## 1.4 Vocabulary: article ↔ code

| Term in the article | Meaning in this repository | Code |
|---|---|---|
| binary set, LR–HR set | one training pair $`(X_j, Y_j)`$ | `make_pairs`, `datasets.gallery` |
| wavelet coefficients of the mother function in the frequency domain | samples $`A_k = A(\pi k/M)`$ of the real amplitude response of the symmetric scaling filter, normalised $`a_k = A_k/\sqrt{2}`$ | `filters.half_to_amplitude` |
| Daub-8 as starting wavelet filter | $`A_k = \lvert H_{\mathrm{db8}}(\pi k/8)\rvert`$ imposed on a symmetric 16-tap filter | `filters.daub8_start` |
| red / blue state | small (stopband) / large (passband) coefficient state | `hdphmm.two_state_assignment` |
| tying the coefficients to clusters | frequency bins that share one HMM state share one mean amplitude | `HDPHMM.sweep_shared_collapsed` |
| full cycle; posterior sampled 10,000 times | the Gibbs sweeps run after a new pair enters | `FilterLearningConfig.sweeps_per_pair`, `final_sweeps` |
| symmetricizing operation | mapping the posterior amplitudes back to a symmetric (linear-phase) filter | `filters.amplitude_to_half`, `half_to_full` |
| highest PSNR for each binary set | Levenberg–Marquardt fit of the filter to one pair | `filter_learning.lm_fit` |
| trans-band computation | level-1 → level-0 expansion of a detail sub-band | `transband.transband` |
| inter-scale dependency (HDP) | HDP-HMM over the quad-tree chains level 3 → 2 → 1 → 0 | `interscale.train_interscale` |
| LR image as LL-0 | $`LL_0 = 2X`$ | `dwt.wzp`, `Model.interpolate` |

## 1.5 Map of the documentation

| Document | Contents |
|---|---|
| [02 Methodology](02_methodology.md) | the mathematics: filter parameterisation, Daub-8 start, matrix 2D-DWT, HDP-HMM, Chinese-restaurant seating, blocked Gibbs sampler, sequential learning, trans-band computation, inter-scale model |
| [03 Algorithm walkthrough](03_algorithm_walkthrough.md) | the algorithm step by step on the test images, with every figure |
| [04 Implementation details](04_implementation_details.md) | article-to-code map, every design decision, hyper-parameters, numerics, Python/MATLAB parity |
| [05 Innovation](05_innovation.md) | what is new in the method and what this implementation contributes |
| [06 Experiments and ablation](06_experiments_and_ablation.md) | protocol, measured results, ablation study, gallery size, sampling budget, degradation, runtime, sign/magnitude analysis, published results |
| [07 Python guide](07_python_guide.md) | installation, API, command line, training, reproduction |
| [08 MATLAB guide](08_matlab_guide.md) | the MATLAB toolbox, demos and parity tests |
| [09 Smoke tests](09_smoke_tests.md) | what every test checks and why |
| [10 Gibbs sampling](10_gibbs_sampling.md) | Gibbs sampling explained on three side examples; the workflow of the filter learner; test runs: four chains from different initial states (R̂, ESS, co-assignment), truncation level, prior sensitivity, inter-scale sampler budget |
| [11 Dirichlet processes](11_dirichlet_processes.md) | from the Dirichlet distribution to the HDP-HMM: stick breaking, CRP, DP mixture, HDP, Chinese restaurant franchise, CRT distribution, weak limit — each with a numerical example |
| [12 Wavelets and filter design](12_wavelets_and_filter_design.md) | scaling functions and wavelets, vanishing moments and symmetry, frequency tiling, sub-band statistics, sparse approximation; coefficient design, PSNR landscapes, ramps and noise gain, distortion and alias, degradation-specific designs |
| [13 Effect gallery](13_effect_gallery.md) | ten further test images: results stage by stage, slanted-edge MTF, grating modulation, radial spectra, where and why the method loses |
| [14 Inference engines](14_inference_engines.md) | fifteen ways to answer the inference question of the filter learner: exact enumeration, six samplers, EM and other point estimates, three variational methods |
| [15 Inference comparison](15_inference_comparison.md) | the engines measured against the exact posterior on photographs, simulated problems and synthetic image galleries |
| [16 Gibbs sampling as a stochastic process](16_gibbs_as_a_stochastic_process.md) | six samplers validated against exact laws; the filter learner's sampler as a Markov chain on 877 partitions: spectrum, mixing, metastability, error bars, temperature; escape from a wrong mode |
| [17 Gibbs sampling against EM](17_gibbs_against_em.md) | one recursion, four algorithms: rate of EM and autocorrelation of Gibbs, basins of attraction, twelve synthetic processes, data length, persistence against distance, credible against Wald intervals |
| [18 Wavelet trees and images](18_wavelet_trees_and_images.md) | hidden Markov trees and chains of wavelet coefficients on synthetic trees and 42 test images, the complete method, a hundred small galleries |
| [19 Reproducibility](19_reproducibility.md) | one command that checks the stored results, why runs repeat to the last bit, what was checked, every experiment from scratch |
| [20 The design in motion](20_motion_figures.md) | twenty-three moving figures, from the wavelet transform to the check of the results, each with what to look at |
