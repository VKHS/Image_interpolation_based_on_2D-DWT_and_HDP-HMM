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
  stochastic and memoized variational Bayes — compared on synthetic and pilot data with per-image
  diagnostics, checkpoints and 15 figures. The repository's sampler is within total variation
  0.002–0.032 of the exact posterior on every fold; every engine that reaches its target gives the
  same PSNR within 0.002 dB on every test image; EM and the variational engines commit to one
  partition, and with 1–4 training pairs EM + BIC and memoized VB lose up to 1.07 dB.
* **Dirichlet processes and wavelets explained from the ground up** with numerical side examples
  ([chapter 11](docs/11_dirichlet_processes.md), [chapter 12](docs/12_wavelets_and_filter_design.md)):
  stick breaking to HDP-HMM; cascade algorithm, vanishing moments, frequency tiling, coefficient
  design and PSNR landscapes.
* **Fully documented:** methodology with every equation, a figure-by-figure walkthrough, the
  mapping from the article to the code, 98 Python tests and a MATLAB parity suite.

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

![PSNR per image](docs/figures/fig12_psnr_per_image.png)

![Zoom on text](docs/figures/fig10_zoom_text.png)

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

![Grating modulation](docs/figures/effects/e05_grating_modulation.png)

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

<table>
<tr>
<td><img src="docs/figures/fig05_filter_learning.png" alt="Filter learning"></td>
</tr>
<tr>
<td><img src="docs/figures/fig07_transband_geometry.png" alt="Trans-band computation"></td>
</tr>
</table>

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
| [15 Inference comparison](docs/15_inference_comparison.md) | all engines on pilot galleries, nested galleries and four synthetic scenarios: accuracy against cost, per-image PSNR, calibration, mixing, bank size, variational objectives, SVA penalty path, per-pair influence |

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
python/tests/        98 pytest tests
python/scripts/      experiments, figures, diagrams, tables, golden vectors, test-image export
matlab/              MATLAB implementation, demos and parity tests
models/              pre-trained models (.npz / .mat)
data/test_images/    16 test images + 10 extended test images (CC0 / public domain / generated)
results/             measured results (CSV; results/inference/: engine runs, per-image diagnostics, checkpoints)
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
python python/scripts/run_inference.py all     # inference engines compared (chapter 15, about 40 min on two cores)
python python/scripts/figures_inference.py     # chapter 14-15 figures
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
