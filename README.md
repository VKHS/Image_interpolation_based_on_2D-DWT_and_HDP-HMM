<div align="center">

# Image interpolation based on 2D-DWT and HDP-HMM

**Double the size of an image with a wavelet filter that Gibbs sampling has learned from thirty image pairs,<br>and find out, on problems with a known answer, when Gibbs sampling beats EM.**

[![tests](https://github.com/VKHS/Image_interpolation_based_on_2D-DWT_and_HDP-HMM/actions/workflows/tests.yml/badge.svg)](https://github.com/VKHS/Image_interpolation_based_on_2D-DWT_and_HDP-HMM/actions/workflows/tests.yml)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776ab)](docs/07_python_guide.md)
[![MATLAB and Octave](https://img.shields.io/badge/MATLAB-and%20Octave-e16737)](docs/08_matlab_guide.md)
[![MIT License](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)
[![Article](https://img.shields.io/badge/doi-10.1007%2Fs10044--022--01057--4-b31b1b)](https://doi.org/10.1007/s10044-022-01057-4)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VKHS/Image_interpolation_based_on_2D-DWT_and_HDP-HMM/blob/main/notebooks/01_interpolate_an_image.ipynb)

<img src="docs/media/filter_learning.gif" width="860" alt="The filter bank is learned pair by pair; on an unseen image it ends 1.9 dB above bicubic interpolation">

[Quick start](#quick-start) ·
[In motion](#the-design-in-motion) ·
[Findings](#what-the-experiments-say) ·
[Gibbs against EM](#gibbs-sampling-against-em) ·
[Benchmark](#bring-your-own-learner) ·
[Documentation](#documentation) ·
[Figure tour](#figure-tour) ·
[Reproduce](#reproduce-every-number)

</div>

This is the Python and MATLAB implementation of the article

> A. Khalili Sadaghiani and B. Forouzandeh, **"Image interpolation based on 2D-DWT and HDP-HMM"**,
> *Pattern Analysis and Applications* 25, 361–377 (2022). [doi:10.1007/s10044-022-01057-4](https://doi.org/10.1007/s10044-022-01057-4)

and a laboratory for the statistics behind it: hidden Markov models whose number of states is learned from the data.

| | What you get | Try it in the browser |
|---|---|---|
| **Interpolate images** | A 16-tap filter bank instead of a neural network: seven free numbers, trained in half a minute on a laptop. On average 1.2 dB above bicubic interpolation, and better on all 16 test images | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VKHS/Image_interpolation_based_on_2D-DWT_and_HDP-HMM/blob/main/notebooks/01_interpolate_an_image.ipynb) |
| **Learn hidden Markov models** | Six Gibbs samplers and the EM family on sequences and wavelet trees. The sampler finds the number of states itself | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VKHS/Image_interpolation_based_on_2D-DWT_and_HDP-HMM/blob/main/notebooks/02_gibbs_sampling_against_em.ipynb) |
| **Benchmark your own learner** | Twelve synthetic processes with exact likelihood, and a table of stored learners to beat | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VKHS/Image_interpolation_based_on_2D-DWT_and_HDP-HMM/blob/main/notebooks/03_benchmark_your_own_learner.ipynb) |

## Quick start

```bash
pip install "git+https://github.com/VKHS/Image_interpolation_based_on_2D-DWT_and_HDP-HMM#subdirectory=python"
```

```python
from dwt_hdphmm import upscale

upscale("photo.jpg", "photo_x2.png")         # grey or colour, any size
```

```python
from dwt_hdphmm.stochastic import GibbsHMM   # needs a C compiler (gcc or clang)

model = GibbsHMM().fit(y)                    # one or many sequences; NaN = missing
print(model)                                 # how many states, where, how long they last
states, score = model.predict(y), model.score(y_new)
```

MATLAB, without any toolbox: `cd matlab; setup_paths; demo_quickstart`. More in the [Python guide](docs/07_python_guide.md) and the
[MATLAB guide](docs/08_matlab_guide.md).

![Three images that the filter has not seen: input, bicubic, learned filter bank, original](docs/media/before_after.png)

## The design in motion

<div align="center">
<a href="docs/20_motion_figures.md"><img src="docs/motion/whole_method.gif" width="860" alt="The method in five steps: learn a filter, split the small image, spread its details, weigh them, join"></a>
</div>

<table>
<tr>
<td width="50%" valign="top"><a href="docs/20_motion_figures.md#what-a-small-image-loses"><img src="docs/motion/wavelet_split.gif" width="385" alt="An image is split into a small copy and three kinds of details"></a><br><b>What a small image loses.</b> The wavelet transform keeps a small copy and three kinds of details. A small image has only the copy.</td>
<td width="50%" valign="top"><a href="docs/20_motion_figures.md#a-filter-with-seven-sliders"><img src="docs/motion/equalizer.gif" width="385" alt="Seven sliders set the strength of seven frequencies of the filter"></a><br><b>A filter with seven sliders.</b> Each changes the image in its own way. Thirty image pairs teach where to put them.</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="docs/20_motion_figures.md#climbing-to-the-best-filter-of-one-image-pair"><img src="docs/motion/landscape.gif" width="385" alt="Three steps lead to the top of the PSNR landscape of one image pair"></a><br><b>The best filter of one image pair</b> is the top of a hill, three steps away. Every pair has its own hill.</td>
<td width="50%" valign="top"><a href="docs/20_motion_figures.md#one-sweep-of-the-sampler"><img src="docs/motion/gibbs_cycle.gif" width="385" alt="The Gibbs sampler takes one frequency after the other out of its group and seats it again"></a><br><b>One sweep of the sampler.</b> Which frequencies share a value? Its counts approach the exact probabilities.</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="docs/20_motion_figures.md#hidden-states-that-share-one-menu"><img src="docs/motion/franchise.gif" width="385" alt="A guest walks through restaurants that order from one common menu"></a><br><b>The HDP-HMM as a walk through restaurants.</b> The dish is the next state. Nobody fixes how many states there are.</td>
<td width="50%" valign="top"><a href="docs/20_motion_figures.md#coarse-details-announce-fine-ones"><img src="docs/motion/coarse_to_fine.gif" width="385" alt="From three scales of a small image hidden states predict the size of the lost details"></a><br><b>Coarse details announce fine ones.</b> Hidden states predict where the lost details are and how large.</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="docs/20_motion_figures.md#blink-test"><img src="docs/motion/blink_test.gif" width="385" alt="Bicubic interpolation and the learned filter in turn"></a><br><b>Blink test.</b> Bicubic interpolation and the learned filter in turn, with their errors.</td>
<td width="50%" valign="top"><a href="docs/20_motion_figures.md#how-fine-can-a-line-be"><img src="docs/motion/gratings.gif" width="385" alt="Stripes get finer; bicubic interpolation turns grey earlier than the learned filter"></a><br><b>How fine can a line be?</b> The learned filter holds the contrast where bicubic interpolation turns grey.</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="docs/20_motion_figures.md#gibbs-sampling-walks-along-the-axes"><img src="docs/motion/gibbs_ridge.gif" width="385" alt="Two Gibbs samplers, one with free steps and one on a narrow ridge"></a><br><b>Gibbs sampling walks along the axes.</b> On a narrow ridge a hundred sweeps are worth three draws.</td>
<td width="50%" valign="top"><a href="docs/20_motion_figures.md#two-explanations-of-equal-weight"><img src="docs/motion/two_valleys.gif" width="385" alt="A sampler stays in one of two valleys; split and merge moves jump over the ridge"></a><br><b>Two explanations of equal weight.</b> One sampler is stuck for hundreds of sweeps, the other jumps.</td>
</tr>
</table>

All twenty-three, with what to look at in each: [chapter 20](docs/20_motion_figures.md). Every frame is computed with the code of the experiments.

## What the experiments say

| Question | Answer | Chapter |
|---|---|---|
| How much does the learned filter gain? | 1.20 dB over bicubic on 16 test images (30.80 against 29.60 dB) and 1.14 dB on ten further ones, where it loses on one | [6](docs/06_experiments_and_ablation.md), [13](docs/13_effect_gallery.md) |
| Which block of the method earns it? | The filter that the HDP-HMM learns. The predicted details add nothing: their place can be predicted, their sign cannot | [6](docs/06_experiments_and_ablation.md) |
| Does the Gibbs sampler draw from the right law? | Yes: total variation 0.002–0.032 from the exact posterior over all 877 partitions | [15](docs/15_inference_comparison.md) |
| Where does it get stuck? | Between two explanations of equal weight, and longer with more data: 171 sweeps with 3 pairs, 5,854 with 500. Split–merge moves pass in nine | [16](docs/16_gibbs_as_a_stochastic_process.md) |
| Gibbs or EM? | EM is as good wherever BIC finds the right number of states, and faster when that number is known. Where states overlap, are rare or many, where the noise is not Gaussian or data are few, the HDP sampler predicts better. From 400 random starts EM finds an eight-state solution in 55 %, the sampler in 99 % | [17](docs/17_gibbs_against_em.md) |
| Do wavelet coefficients need a tree of hidden states? | Yes, whoever learns it. On 41 of 42 images the tree predicts the missing details better than chains do, on photographs their size within 25 %. The cheapest step, tried on synthetic trees: learn on chains, predict on the tree | [18](docs/18_wavelet_trees_and_images.md) |
| Does the choice matter for the image? | With 30 training pairs no: the filters of both algorithms gain 1.2 dB over bicubic and agree to a thousandth of a dB on the 16 test images. With four pairs yes: EM + BIC loses 0.47 dB, the Gibbs sampler 0.10, EM without a penalty on the number of levels 0.005 | [15](docs/15_inference_comparison.md), [18](docs/18_wavelet_trees_and_images.md) |
| Can I check these numbers? | One command recomputes a random sample of every table, and GitHub does so after every push | [19](docs/19_reproducibility.md) |

## Gibbs sampling against EM

<div align="center">
<img src="docs/media/gibbs_against_em.gif" width="860" alt="From the same bad start EM stays at a wrong maximum, the Gibbs sampler finds all four states">
</div>

Both start from the same bad guess: two states share one group of observations and one state covers two. EM climbs to the
nearest maximum of the likelihood and stays. The sampler draws the states instead of averaging over them, keeps a few
spare ones, and leaves.

| Situation | Take | Because |
|---|---|---|
| number of states known, at least 500 observations | EM with one pseudo-count and restarts, `EMHMM(K)` | as good as the average over the posterior, in 0.1 s |
| clearly separated states, one clean segmentation wanted | EM + BIC with one pseudo-count, `EMHMM()` | finds the exact number of states |
| states that overlap, are rare or many, number unknown | HDP sampler, `GibbsHMM()` | BIC stops too early |
| noise that is not Gaussian | HDP sampler | adds states as long as the data ask for them |
| fewer than 500 observations | HDP sampler | smaller loss, and better error bars for means and spreads |

[Chapter 17](docs/17_gibbs_against_em.md) has the evidence: 400 common starts, twelve processes with known likelihood, 49 combinations of
persistence and distance, seven data lengths from 100 to 10,000, and 2,700 data sets for the error bars. The cheapest improvement in it is
the pseudo-count: textbook EM gives unseen transitions probability zero, and adding one to every count closes the gap to the sampler
wherever the number of states is found.

**The same 400 random starts for five algorithms.** On the data set with eight hidden states (bottom) EM has found the right solution from 45 % of the starts
after ten passes and from 55 % at the end. The samplers go on and reach 95 and 99 %.

![Share of 400 random starts that reach the solution, for hard EM, EM, stochastic EM and two Gibbs samplers](docs/figures/stochastic/s08_ladder.png)

**Who predicts best on twelve processes?** Every number is a loss against the true process, and the orange frame marks the smallest of its row. The samplers win
where BIC finds too few states and where the noise is not Gaussian.

![Excess loss of fourteen learners on twelve processes](docs/figures/stochastic/s10_losses.png)

**The study behind it** climbs in seven stages from systems whose answer is known exactly to photographs:

![The study in seven stages](docs/diagrams/stochastic_study.png)

## Bring your own learner

```bash
python -m dwt_hdphmm.stochastic.benchmark                         # the stored learners
python -m dwt_hdphmm.stochastic.benchmark my_file.py:my_learner   # yours beside them
```

<!-- BEGIN:st_leaderboard_top -->
| Learner | loss against the truth (mnat per observation) | best on |
|---|---|---|
| GibbsHMM(), package default | 12.0 | 7 of 12 |
| Gibbs, sticky HDP | 12.6 | 0 of 12 |
| Gibbs, HDP blocked | 13.1 | 0 of 12 |
| EMHMM(), package default | 19.3 | 0 of 12 |
| Gibbs, true K | 19.6 | 4 of 12 |
| EM + BIC | 20.3 | 0 of 12 |
| hard EM + ICL | 32.2 | 0 of 12 |
| autoregression, order 3 | 187.4 | 0 of 12 |
<!-- END:st_leaderboard_top -->

The loss is the log density per observation that a learner gives away on new sequences against the process that generated
them, in thousandths of a nat, as a geometric mean over twelve processes with twenty data sets each. A learner is any function
that returns a log density: [notebook 3](notebooks/03_benchmark_your_own_learner.ipynb) builds one in ten lines, and
[CONTRIBUTING.md](CONTRIBUTING.md) says how to put yours into the table.

## How the method works

![Complete workflow](docs/diagrams/pipeline_overview.png)

The low-resolution (LR) image is the LL sub-band of the high-resolution (HR) image that we want, seen through a filter bank that has to be
learned. The 16-tap scaling filter starts from Daubechies-8 described in the frequency domain, where its coefficients form
two states: large in the passband (blue) and small in the stopband (red). A hierarchical Dirichlet process hidden Markov model
(HDP-HMM) lets the data decide how many states the filter needs, and a blocked Gibbs sampler learns it pair by pair.
A direction-aware *trans-band computation* carries the level-1 details to level 0, a second HDP-HMM over the scales
sets their gains, and the inverse transform gives the HR image.

<details>
<summary><b>The nine steps with their equations and chapters</b></summary>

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

</details>

## Results on the test images

Mean over the 16 test images (2×, LR = MATLAB `imresize(HR, 0.5, 'bicubic')`, 30 training pairs per fold, a test image never in its
own training gallery; EPSNR = PSNR on the edge pixels). Python, one CPU thread; training (about 30 s per model) not included in the time.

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

The gain comes from the learned filter: its response rises to $`|H|/\sqrt2 \approx 1.3`$ near $`0.39\pi`$, which undoes part of the attenuation of the
down-sampling, and falls faster than Daubechies-8 above $`0.6\pi`$.

<details>
<summary><b>Ablation: twelve variants, block by block</b></summary>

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

Gallery size, sampling budget and other degradations: [chapter 6](docs/06_experiments_and_ablation.md).

</details>

<details>
<summary><b>Ten further images, never used in training</b></summary>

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

</details>

<details>
<summary><b>The numbers of the article, on the article's 18 images</b></summary>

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

</details>

## Documentation

| Chapter | Contents |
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
| [16 Gibbs sampling as a stochastic process](docs/16_gibbs_as_a_stochastic_process.md) | the filter learner's sampler as an 877 × 877 matrix: spectrum, mixing, metastability, error bars, temperature; escape from a wrong mode by six samplers |
| [17 Gibbs sampling against EM](docs/17_gibbs_against_em.md) | rates near a maximum, 400 random starts, twelve synthetic processes, data length, persistence against distance, credible against Wald intervals, the benchmark |
| [18 Wavelet trees and images](docs/18_wavelet_trees_and_images.md) | hidden Markov trees and chains learned by Gibbs sampling and EM on synthetic trees, 42 test images and a hundred small galleries |
| [19 Reproducibility](docs/19_reproducibility.md) | one command that checks the stored results, why runs repeat to the last bit, what was checked, every command from scratch |
| [20 The design in motion](docs/20_motion_figures.md) | twenty-three moving figures, from the wavelet transform to the check of the results, each with what to look at |

Block diagrams: [workflow](docs/diagrams/pipeline_overview.png) ·
[filter bank and trans-band](docs/diagrams/filter_bank.png) ·
[HDP-HMM graphical model](docs/diagrams/hdp_hmm_graphical_model.png) ·
[blocked Gibbs sweep](docs/diagrams/blocked_gibbs_cycle.png) ·
[two-state model](docs/diagrams/two_state_model.png) ·
[sequential learning](docs/diagrams/sequential_learning.png) ·
[Gibbs workflow](docs/diagrams/gibbs_workflow.png) ·
[from the Dirichlet distribution to the HDP-HMM](docs/diagrams/dp_hierarchy.png) ·
[coefficient design](docs/diagrams/filter_design_workflow.png) ·
[the study in seven stages](docs/diagrams/stochastic_study.png) ·
[one pass, four ways down](docs/diagrams/one_pass_four_ways.png) ·
[six samplers](docs/diagrams/sampler_family.png) ·
[the sampler as a matrix](docs/diagrams/exact_chain.png) ·
[twelve processes](docs/diagrams/process_family.png) ·
[wavelet forest](docs/diagrams/wavelet_forest.png)
(SVG next to each PNG, Graphviz sources of the flow diagrams).

## Figure tour

Every figure of the repository that carries a result, in nine groups, each figure with what it shows and what it says.
The chapter linked in each group has the tables, the code and the commands.

### 1. The method step by step

<details>
<summary><b>8 figures: test images, Daubechies start, sub-band statistics, filter learning, sequential posterior, trans-band computation, inter-scale model</b> (chapter 3)</summary>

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

</details>

### 2. Results on the 16 test images

<details>
<summary><b>10 figures: PSNR per image, zooms, edge profile, ablation, gallery size, sampling budget, runtime, the sign problem of the details</b> (chapter 6)</summary>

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

</details>

### 3. Ten further images

<details>
<summary><b>8 figures: extended test set, image by image, MTF, grating modulation, spectra, stage gains, where the method loses</b> (chapter 13)</summary>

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

</details>

### 4. The Gibbs sampler under test

<details>
<summary><b>8 figures: correlated targets, label switching, FFBS against single-site updates, traces, diagnostics, co-assignment, truncation</b> (chapter 10)</summary>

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

</details>

### 5. Dirichlet processes from the ground up

<details>
<summary><b>10 figures: Dirichlet distribution, stick breaking, Chinese restaurants, DP mixture, HDP, weak limit, HDP-HMM prior</b> (chapter 11)</summary>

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

</details>

### 6. Wavelets and filter design

<details>
<summary><b>10 figures: cascade algorithm, Daubechies family, frequency tiling, sparsity, coefficient design, PSNR landscape, distortion and alias</b> (chapter 12)</summary>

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

</details>

### 7. Fifteen inference engines compared

The filter learner has one posterior question: which of the seven frequency bins share a state, and
what are their amplitudes. Chapter 14 answers it with fifteen engines behind one interface — the
exact posterior by enumeration, six MCMC samplers, five point estimates and three variational
methods — and chapter 15 measures them against the exact answer, on the pilot galleries and on
synthetic data, down to the PSNR of every test image. Every engine can replace the sampler inside
the learner (`cfg.filter.engine = "exact"`, `train --engine split-merge`, …).

<details>
<summary><b>12 figures: engine map, exact posterior, pilot folds, accuracy against cost, convergence, mixing, bank size, variational objectives</b> (chapter 15)</summary>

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
median 0.57 s; the samplers need 3–10 s for 3000 sweeps, VB 2.2 s, memoized VB 9.8 s, EM 0.19 s and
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
the cheapest sampler (0.88 ms per sweep, 830 effective draws of the number of states per second).
The uncollapsed samplers need tens to thousands of sweeps to open the states the data need: from
two states, one state and a random partition, FFBS reached six states after 205, 149 and 27 sweeps,
particle Gibbs after 241, 519 and 161, the beam sampler after 579, 1214 and 2272. For five of the six
samplers α is the slowest quantity (39–183 effective draws per second): the data say almost nothing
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

</details>

### 8. Synthetic data

Synthetic data with a known answer at two levels: *simulated problems*, where the observations of
the filter learner are drawn from a known partition and amplitude profile, and *synthetic images*,
procedural images that go through the whole pipeline. Both are stored in the repository: every
simulated problem (`results/inference/synthetic_problems.npz`), the 32 generated images with their
generator, parameters and seed ([`data/synthetic/`](data/synthetic/)), the checkpoints of every
engine (`results/inference/checkpoints/synthetic/`, `…/synthetic_folds/`) and the per-image
diagnostics (`synthetic_images.csv`, `synthfold_images.csv`).

<details>
<summary><b>6 figures: simulated scenarios, recovery, calibration, synthetic image galleries, image-level error against the truth</b> (chapter 15)</summary>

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

</details>

### 9. Gibbs sampling and EM as stochastic processes

<details>
<summary><b>19 figures: exact chains, metastability, error bars, escape, rates, random starts, twelve processes, data length, coverage, wavelet trees, photographs</b> (chapter 16–18)</summary>

Chapters 16–18 study the two ways to learn the hidden states of the method — sampling them or
averaging over them — as processes: seven stages that lead from chains whose every probability is
known to photographs. Six Gibbs samplers and the EM family share one recursion on sequences and
wavelet trees; every learner sees the same data and is scored against the process that generated
them.

![The study](docs/diagrams/stochastic_study.png)

#### 9.1 One upward pass, four ways down

![One pass, four ways down](docs/diagrams/one_pass_four_ways.png)

EM, stochastic EM, hard EM and the blocked Gibbs sampler start every iteration with the same pass
from the leaves to the root. On the way down EM averages over the states, hard EM takes the most
probable configuration, stochastic EM and Gibbs draw one; the Gibbs sampler then draws the
parameters too. Everything that differs between the learners below comes from these two boxes.

#### 9.2 Are the samplers right?

![Validation](docs/figures/stochastic/s01_validation.png)

(a, b) On forests of seven nodes the posterior over all 877 partitions can be enumerated. A million sweeps
of each sampler visit them with the right frequencies, and the mean number of states lies within 1.6 standard errors
of the exact one in all 14 cases. (c, d) With parameters and data drawn from the prior, the rank of the true value
among the posterior draws is uniform. The beam sampler needs draws 1,000 sweeps apart for that instead of 100: it is
right, and it has the longest memory of the five tested here.

#### 9.3 The filter learner's sampler as an 877 × 877 matrix

![Partition chain](docs/figures/stochastic/s02_partition_chain.png)

The state of the collapsed sampler of the filter learner is one of the 877 partitions of the seven
frequency bins, so its transition matrix (a) and its spectrum (b) can be computed instead of
simulated. (c) On a gallery of 30 pairs one sweep of the collapsed chain is an independent draw from
the posterior. The repository's sampler, which also draws the transition rows and the global
weights, approaches it at the rate of its memory: distance 0.23 after one sweep from the two-state
seed, 0.04 after ten (4,000 runs, fold C). (d) Small ambiguous galleries are the slow ones, up to 15
sweeps for S3 with two pairs.

#### 9.4 Where a sampler gets stuck

![Coexistence](docs/figures/stochastic/s03_coexistence.png)

Two amplitude levels δ apart, seen in J pairs. Where "one level" and "two levels" are equally
probable the relaxation time of single-bin moves grows from 171 sweeps (J = 3) to 5,854 (J = 500):
more data make both explanations sharper and raise the barrier between them. A run (d) sits in one
of them for hundreds of sweeps and then changes over within one or two. Three split–merge moves per
sweep go around the barrier, 8–9 sweeps at every J.

#### 9.5 The error bar of a run

![Error bars](docs/figures/stochastic/s04_error_bars.png)

The variance of a run's averages follows exactly from the transition matrix, and 4,000 runs obey it
(standard deviation of the standardised averages 1.00 and 1.01). Estimated from the run itself the
error bar is too small for rare events: 95 % intervals cover 93.5 % for the number of states and
87.5 % for an event that holds in 0.7 % of the sweeps.

#### 9.6 Temperature

![Temperature](docs/figures/stochastic/s05_temperature.png)

Powers of the likelihood lead from the prior to coordinate ascent. Where the posterior has four
maxima the chain freezes: its relaxation time grows from 3 sweeps at power 1 to 4,273 at power 4.
The exact probability of missing the best partition shows when noise helps the search: with low
barriers (c) the sampler at temperature 1 is best, with one deep trap (d) coordinate ascent with
restarts; annealing is best at neither.

#### 9.7 Escape from a wrong mode

![Escape](docs/figures/stochastic/s06_escape.png)

Four well-separated states merged into one at the start. The way out is a cascade that all but 7 of
1,000 blocked chains take in the same order (c); its last step is a chance event with an exponential
waiting time of 116 sweeps (d), the mark of a metastable state. The sticky model needs half the
sweeps because a new state keeps the path long enough to win a whole stretch; samplers that move one
observation at a time need 4–7 times as many, the beam sampler 22 times.

#### 9.8 Near the solution one matrix governs both algorithms

![Rates](docs/figures/stochastic/s07_rates.png)

The rate at which EM converges and the autocorrelation of the Gibbs sampler are both the fraction of
missing information. Measured separately — the Jacobian of the EM map, a vector autoregression fitted
to 58,000 sweeps — their five leading eigenvalues agree within 0.011 on the 16 problems with
persistent states. Overlap is expensive for both, persistence makes it cheap. With independent,
strongly overlapping states the information vanishes and EM stops converging, while the sampler goes
on.

#### 9.9 Far from the solution the start decides

![Random starts](docs/figures/stochastic/s08_ladder.png)

Five algorithms from the same 400 random starts. On eight states all climb nearly alike for ten
passes; then EM comes to rest at the nearest maximum (55 % of the starts solved) and the samplers go on
(95 % with the same number of states, 99 % with four spare ones). Stochastic EM draws the states too
but sets unseen transitions to zero, which closes the ways out: 41 %, against 73 % when the
transition rows are drawn as well.

#### 9.10 Twelve processes with a known likelihood

![Paths](docs/figures/stochastic/s09_processes.png)

One path of every process, coloured by the true state, with its autocorrelation. Eight processes lie inside the
model class: persistent, switching, cyclic with two states that look alike, a rare state, overlapping states, eight states,
left to right, drawn from the HDP. Four lie outside: drifting transitions, semi-Markov dwell times, heavy-tailed and
autocorrelated noise. Every process computes its own likelihood, so a learner is measured against the best possible
prediction and not against another learner.

#### 9.11 Who predicts best

![Losses](docs/figures/stochastic/s10_losses.png)

Fourteen learners, 240 data sets, loss in thousandths of a nat per observation. Textbook EM with BIC loses against the HDP
sampler on 11 of the 12 processes. One pseudo-count per transition (filled marks) takes away the small differences and leaves
the large ones: where BIC finds too few states (switching, rare, eight states, data from the HDP) and where the noise is not
Gaussian. The sticky HDP has the smallest loss on six processes and the smallest geometric mean over all.

#### 9.12 Where the differences come from

![Anatomy](docs/figures/stochastic/s11_anatomy.png)

(a) With the true number of states given, EM with one pseudo-count predicts as well as the average over a hundred posterior
draws; a single draw loses up to 2.2 times as much. The sampler's lead in 9.11 is therefore its prior over the number of states and
the way it searches, not the averaging. (b) The HDP spends 7 states on heavy tails and 14 on autocorrelated noise, BIC 4 and 7. (c)
All learners with a sensible number of states imply nearly the same memory. (d) In computing time per independent draw the sticky and the
blocked sampler lead.

#### 9.13 More data

![Length](docs/figures/stochastic/s12_length.png)

From 100 to 10,000 observations. With little data the prior decides: at 100 observations the HDP sampler loses 322 mnat on the
persistent process, EM + BIC 839 to 1,401. With enough data and the right model class EM catches up (1.4 against 2.5 mnat at
10,000). On heavy-tailed noise three states never get below 135 mnat; the sampler keeps adding states and falls from 252 to 6.8.

#### 9.14 Persistence against distance

![Phase diagram](docs/figures/stochastic/s13_phase.png)

49 combinations of how long states last and how far they are apart. One line divides the map: in the 24 cells where BIC finds
all three states EM is as good as the sampler (−0.6 mnat on average), in the other 25 the sampler leads (+3.6 on average, up to
+16.3). The lead is largest along the border, where the third state already helps the prediction but not enough for BIC.

#### 9.15 How sure is each of them

![Coverage](docs/figures/stochastic/s14_coverage.png)

How often a 90 % interval contains the true value. With 2,000 observations both are honest. With 200 nearly every EM fit puts an unseen
transition to zero, where the likelihood has no curvature (crosses: share of fits without a zero). Holding the zeros fixed
saves the intervals when the states are well apart (77 to 81 %), but not when they overlap (44 to 46 %). Credible intervals of means and
spreads hold from the start; those of the self-transitions (dotted) show the pull of a flat prior.


#### 9.16 An image drawn from a known tree of states

![Synthetic tree image](docs/figures/stochastic/s15_tree_example.png)

Three states run down the scales, from coarse (b) to fine (d), and set the size and the gain of every coefficient. The learner sees only the
low-resolution image (a). From four training pairs the Gibbs sampler recovers the gain of every missing block nearly as well as an
estimate that knows the true parameters (r.m.s. error 0.224 against 0.222); two states, the usual choice for wavelet trees, cannot (0.337).

#### 9.17 Learning the tree

![Learning curves on trees](docs/figures/stochastic/s16_tree_learning.png)

The process matters more than the learner. Reading the coefficients as chains, as the method does, costs 0.044 dB and 14 mnat even with
the true parameters, because every coarse coefficient is counted sixteen times; two states cost 0.20 dB. EM + BIC and the HDP
sampler on the tree both come within 0.02 dB of the best possible estimate from a single pair of images, EM slightly closer.

#### 9.18 What the states know about a photograph

![States on photographs](docs/figures/stochastic/s17_photographs.png)

(b) The details that a low-resolution image has lost, and (c, d) how large the learned tree and the learned chains expect them to be, from the
low-resolution image alone. (e) Over 14 photographs the prediction of the tree is right within 25 % from 1 to 22 grey levels; two states
are up to 1.9 times off, one Gaussian expects 12 everywhere. (f) Gibbs sampling and EM + BIC are equally good, the tree
is ahead of the chains on 41 of 42 images.

#### 9.19 The same models inside the interpolation

![Complete method](docs/figures/stochastic/s19_complete.png)

(a) Added to the learned filter, the predicted details change PSNR by less than 0.01 dB on 36 of 42 images: the states know the size of a
detail, not its sign. (b) The filter does the work, 1.24 dB over bicubic interpolation when Gibbs sampling learns it and 1.22 dB with EM + BIC.

#### 9.20 A filter from a few pairs

![Small galleries](docs/figures/stochastic/s18_galleries.png)

A hundred galleries, five engines. EM + BIC allows two or three amplitude levels for seven frequency bins and loses 0.47 dB with four training pairs;
the Gibbs sampler follows the exact posterior and loses 0.10 dB; EM without a penalty on the number of levels loses nothing from three pairs on.
With sixteen pairs only BIC still lags behind, by 0.05 dB.

</details>


## Reproduce every number

```bash
python -m pip install -r python/requirements-lock.txt   # the exact package versions
python python/scripts/reproduce.py           # a random sample of every table, 10 min
python python/scripts/reproduce.py figures   # every figure from the stored results
python python/scripts/reproduce.py all       # every experiment, about 9 h on two cores
```

The second command recomputes the sample, compares it with the stored values and says which ones differ.
Each run has its own random stream and can be repeated alone. The samplers give the same bits on every compiler and
processor, and a [`Dockerfile`](Dockerfile) keeps the environment. [Chapter 19](docs/19_reproducibility.md) has the
details, [`results/MANIFEST.csv`](results/MANIFEST.csv) lists for every stored file its command, seeds, run time and checksum, and
the figures and tables that use it.

<details>
<summary><b>Repository structure</b></summary>

```text
notebooks/           three notebooks for the browser
python/dwt_hdphmm/   Python package: filters, DWT, HDP-HMM, filter learning, trans-band and inter-scale model, inference engines;
                     stochastic/ holds the samplers, EM, the synthetic processes and the benchmark (C kernel)
python/tests/        156 tests
python/scripts/      experiments, figures, moving figures, diagrams, tables, notebooks, reproduce.py
matlab/              MATLAB implementation, demos and parity tests
models/              trained models (.npz, .mat)
data/test_images/    16 test images and 10 further ones (CC0, public domain or generated)
data/synthetic/      32 generated images of the synthetic galleries
results/             measured results (CSV and NPZ), manifest and environment
paper_results/       Tables 1–6 of the article (CSV)
docs/                twenty chapters, figures, block diagrams, moving figures
```

</details>

## Contributing

New learners, new processes, other images, questions: all welcome. [CONTRIBUTING.md](CONTRIBUTING.md) has tasks for an afternoon, for a few days
and for a research project. If the repository is useful to you, a star helps others to find it.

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
