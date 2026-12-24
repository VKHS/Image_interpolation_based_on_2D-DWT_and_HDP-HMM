# 7. Python guide

## 7.1 Installation

Python 3.9 or newer; NumPy, SciPy and Pillow for the package, pandas, matplotlib and pytest for the
experiments, figures and tests. The package alone, without cloning:

```bash
pip install "git+https://github.com/VKHS/Image_interpolation_based_on_2D-DWT_and_HDP-HMM#subdirectory=python"
```

To work with the repository, from its root:

```bash
python -m pip install -e "python[experiments]"
python -m pytest python/tests -q            # 156 tests, about 3 min
```

`python/requirements-lock.txt` has the exact versions behind the stored results ([chapter 19](19_reproducibility.md)). Three notebooks
in [`notebooks/`](../notebooks) run in the browser with Colab and show the parts of Sect. 7.3 at work.

The samplers of chapters 16–18 (`dwt_hdphmm.stochastic`) run in a small C kernel that is compiled on first
use with `cc`, `gcc` or `clang`; without a C compiler that sub-package raises an error that says so, its
tests are skipped, and the rest of the package works unchanged.

The editable install keeps the package next to the bundled images and models, which the
command line and `dwt_hdphmm.datasets` find relative to the repository. Without installing,
`export PYTHONPATH=python` (or `sys.path.insert(0, "python")`) works as well.

## 7.2 Command line

```bash
# 2x interpolation (grayscale; --color keeps colour: Y by the model, CbCr bicubic)
python -m dwt_hdphmm interpolate data/test_images/camera.png camera_x2.png
python -m dwt_hdphmm interpolate data/test_images/color/coffee.png coffee_x2.png --color

# degrade an HR image, interpolate it and report PSNR / SSIM / FSIM / EPSNR
python -m dwt_hdphmm evaluate data/test_images/rocket.png --model models/dwt_hdphmm_bicubic_x2_foldA.npz --save-dir out/

# train a model on your own HR images (30 random 128x128 pairs, LR by bicubic down-sampling)
python -m dwt_hdphmm train --images img1.png img2.png img3.png --pairs 30 --out my_model.npz
python -m dwt_hdphmm train --images img1.png img2.png --pairs 30 --paper --out my_model_paper.npz   # 10,000 sweeps per cycle
```

`evaluate` on `rocket` with the fold-A model prints (rocket is a fold-A test image, so the model
has not seen it):

```text
method            PSNR    SSIM    FSIM   EPSNR
bicubic          31.04  0.9068  0.9890   21.65
Daub-8 start     31.47  0.9161  0.9926   22.06
proposed         31.69  0.9204  0.9942   22.39
```

Any input size works: the command line pads the LR image symmetrically to a multiple of 8 (three
exact DWT levels) and crops the result. The default model is
`models/dwt_hdphmm_bicubic_x2.npz`, trained on 30 pairs from all fourteen bundled photographs.

## 7.3 Library

**In one line.** `upscale` takes a file, a PIL image or an array, grey or colour, of any size:

```python
from dwt_hdphmm import upscale

upscale("photo.jpg", "photo_x2.png")                   # from file to file
big = upscale(array)                                   # (H, W) or (H, W, 3), 0..255 -> uint8, twice the size
```

**Step by step.**

```python
import numpy as np
from dwt_hdphmm import Config, Model, train, make_pairs, degrade, load_gray, psnr, ssim, fsim, BASELINES

hr = load_gray("data/test_images/camera.png")          # float64, 0..255
lr = degrade(hr)                                       # imresize(hr, 0.5, 'bicubic'), 8-bit rounding

model = Model.load("models/dwt_hdphmm_bicubic_x2_foldA.npz")
out = model(lr)                                        # 8-bit range, rounded and clipped
print(psnr(hr, out), ssim(hr, out), fsim(hr, out))     # 30.71  0.8870  0.9959

Y, parts = model.interpolate(lr, return_parts=True)    # unrounded HR estimate and its parts
parts["bands"]    # (LH0, HL0, HH0)  predicted level-0 sub-bands
parts["shapes"]   # trans-band shapes T of LH1, HL1, HH1
parts["gains"]    # inter-scale gain maps G (level-1 size)
```

**Training.**

```python
from dwt_hdphmm.datasets import gallery, training_images_for

pairs, info = gallery(training_images_for("A"), 30)   # 30 LR-HR pairs, folds B, C, D
model = train(pairs, Config(), verbose=True)          # about 30 s
model.save("my_model.npz")                            # or .mat for MATLAB
res = model.filter_result                             # the learning trace
res.pair_estimates        # (J, 8) highest-PSNR half filters of the pairs
res.posterior_amplitude   # (J, 8) posterior amplitude after each pair
res.n_states_trace        # occupied states per Gibbs sweep
res.alpha_trace, res.gamma_trace
```

**Configuration.** `Config()` is the default of this repository (100 sweeps per pair, 1,000 in the
last cycle); `Config.paper()` uses 10,000 sweeps per cycle; `Config.fast()` is the budget of the
smoke tests. Every field of Sect. 4.4 can be changed:

```python
cfg = Config()
cfg.filter.final_sweeps = 5000
cfg.filter.hdp.K = 20                     # larger truncation
cfg.interscale.gain_model = "constant"    # ablation variant A7
cfg.degradation = "average"               # 2x2 box down-sampling
pairs = make_pairs(hr_patches, degradation="average")
```

**Inference engines** ([chapter 14](14_inference_engines.md)). The filter learner can run any of
fifteen inference engines instead of its sequential Gibbs sampler, and every engine can be used on
its own:

```python
cfg = Config()
cfg.filter.engine = "exact"               # gibbs (default) | exact | gibbs-ffbs | split-merge | vb | em | ...
model = train(pairs, cfg)

from dwt_hdphmm.inference import ENGINES, REFERENCE, compare, run
from dwt_hdphmm.inference.pilot import fold_problem, image_diagnostics, test_images
problem = fold_problem("A")               # (Y, W) of the 30 fold-A pairs, bins 1..7
post = run("memo-vb", problem)            # Posterior: law over partitions, amplitudes, co-assignment
print(post.top(3), post.amp_mean, post.amp_sd, post.log_evidence)
print(compare(post, run(REFERENCE["memo-vb"], problem)))
print(image_diagnostics(post.amp_mean, test_images("A")))   # PSNR, SSIM, EPSNR per test image

from dwt_hdphmm.inference import synthetic_images as SI     # the synthetic image galleries
problem, patches = SI.synthetic_fold_problem("DL")          # 30 pairs from the dead-leaves gallery
post = run("split-merge", problem)
print(SI.image_diagnostics(post.amp_mean, SI.test_names("DL")))
```

**Hidden Markov models for your own sequences.** `GibbsHMM` learns the number of states with a hierarchical
Dirichlet process, `EMHMM` fits by EM with restarts and chooses it by BIC. Both take one sequence `(T,)`,
several `(N, T)` or a list of sequences of different length, with `NaN` for missing values:

```python
from dwt_hdphmm.stochastic import EMHMM, GibbsHMM, plot_states

model = GibbsHMM(seed=1).fit(y)
print(model)                                         # number of states, means, spreads, how long they last
model.predict(y_new), model.predict_proba(y_new)     # most probable state; probabilities of the states
model.score(y_new)                                   # log predictive density per observation, averaged over the posterior
model.n_states_posterior_, model.rhat_               # posterior of the number of states; do the chains agree?
em = EMHMM(n_states="bic").fit(y)                    # the same attributes; em.bic_ has the criterion for every K
plot_states(y, model.states_)
```

`GibbsHMM` runs four chains, two from k-means clusters and two from a single state, and leaves out a chain that never
reaches the likelihood of the best one: on a process whose states show only in their order, half of the chains that
start from one state stay there (`model.stuck_` names them).

**The benchmark.** `python -m dwt_hdphmm.stochastic.benchmark my_file.py:my_learner` scores any learner on the twelve
processes of [chapter 17](17_gibbs_against_em.md) and prints it beside the stored ones; `benchmark.score`, `evaluate` and `leaderboard` do the
same from Python. See [CONTRIBUTING.md](../CONTRIBUTING.md).

**Gibbs sampling and EM on sequences and trees** ([chapters 16](16_gibbs_as_a_stochastic_process.md),
[17](17_gibbs_against_em.md) and [18](18_wavelet_trees_and_images.md)). One interface for six samplers, EM,
stochastic EM and hard EM on any forest:

```python
from dwt_hdphmm.stochastic import KernelRNG, Observations, Prior, em_fit, gibbs
from dwt_hdphmm.stochastic import processes, metrics

p = processes.make("persistent")                     # one of twelve synthetic processes
s = p.sample(KernelRNG(1))                           # s.Y (sequences), s.Z (states), exact likelihood and posterior
obs, prior = Observations.sequences(s.Y), Prior.scaled(s.Y.ravel())
run = gibbs(obs, "blocked", 20, prior, 2000, 1000, 10, KernelRNG(2))   # single-site | sticky | direct | beam | finite
fit = em_fit(obs, 4, prior, KernelRNG(3))            # mode="em" | "stochastic" | "hard"
new = Observations.sequences(p.sample(KernelRNG(4)).Y)
print(metrics.predictive_loss(new, run.theta), metrics.predictive_loss(new, fit.theta))   # nats per observation

from dwt_hdphmm.stochastic.chain import PartitionChain, log_target     # the filter learner's sampler as a matrix
from dwt_hdphmm.inference.pilot import fold_problem
ch = PartitionChain(log_target(fold_problem("A")))
print(ch.second_systematic(), ch.mixing_time(0.1))   # second eigenvalue, sweeps to distance 0.1 from the worst start
```

**Building blocks.**

```python
from dwt_hdphmm import dwt2, idwt2, wavedec2, wzp, daub8_start, half_to_full, qmf, transband
from dwt_hdphmm.filters import half_to_amplitude, amplitude_to_half, paper_grid_amplitude
from dwt_hdphmm.filter_learning import lm_fit, learn_filter, FilterLearningConfig
from dwt_hdphmm.hdphmm import HDPHMM, HDPHMMConfig
from dwt_hdphmm.rng import PortableRNG

h = half_to_full(daub8_start())           # symmetrised Daub-8, 16 taps
LL, LH, HL, HH = dwt2(hr, h)              # one level
dec = wavedec2(lr, h, 3)                  # {"LL": LL3, 1: (LH1, HL1, HH1), 2: ..., 3: ...}
T_LH = transband(dec[1][0], "LH")         # level-0 shape of LH
c, sse, cov = lm_fit(lr, hr, daub8_start())   # highest-PSNR filter of one pair
```

## 7.4 Reproducing the results, tables and figures

`python python/scripts/reproduce.py` checks a random sample of the stored results in about ten minutes, and
`reproduce.py all` runs everything below in order; [chapter 19](19_reproducibility.md) describes both.

```bash
python python/scripts/prepare_test_images.py      # only to re-export the test images (needs scikit-image)
python python/scripts/run_experiments.py all      # main, ablation, gallery, sweeps, degradation -> results/*.csv
python python/scripts/make_figures.py             # docs/figures/*.png
python python/scripts/make_diagrams.py            # docs/diagrams/* (needs Graphviz 'dot')
python python/scripts/make_tables.py              # fills the result tables of README.md and docs/
python python/scripts/make_golden.py              # matlab/tests/golden/*.mat for the MATLAB parity tests
python python/scripts/run_gibbs_runs.py all       # Gibbs-sampler test runs -> results/gibbs_*.csv (about 5 min)
python python/scripts/figures_gibbs.py            # docs/figures/gibbs/*.png   (chapter 10)
python python/scripts/figures_dp.py               # docs/figures/dp/*.png      (chapter 11)
python python/scripts/figures_wavelets.py         # docs/figures/wavelets/*.png (chapter 12)
python python/scripts/figures_effects.py          # docs/figures/effects/*.png (chapter 13)
python python/scripts/run_inference.py all        # inference-engine comparison -> results/inference/ (about 50 min, 2 cores)
python python/scripts/figures_inference.py        # docs/figures/inference/*.png (chapters 14-15)
python python/scripts/run_stochastic.py all       # stochastic-process study -> results/stochastic/ (about 7 h, 2 cores)
python python/scripts/figures_stochastic.py       # docs/figures/stochastic/*.png (chapters 16-18)
python python/scripts/make_media.py               # docs/media/* (animations and pictures of the front page)
python python/scripts/make_animations.py          # docs/motion/*.gif (the moving figures of chapter 20)
python python/scripts/make_notebooks.py           # notebooks/*.ipynb, executed
```

`run_experiments.py` caches the trained models of the five folds in `results/cache/` (not
versioned); a complete run takes about an hour on one CPU core (main comparison 4 min, ablation
5 min, gallery size 25 min, sampling budget 12 min, degradation 3 min, extended set 2 min).
Single studies run with `run_experiments.py main|ablation|gallery|sweeps|degradation|extended|stages`; `models` writes the bundled models.
The figure scripts of chapters 10–13 take one or more figure names (`figures_wavelets.py w07 w08`).

| Script | Output |
|---|---|
| `run_experiments.py main` | `results/main_results.csv` — 16 images × 7 methods: PSNR, SSIM, FSIM, EPSNR, sub-band EPSNR, time |
| `run_experiments.py ablation` | `results/ablation.csv` — 16 images × 12 variants |
| `run_experiments.py gallery` | `results/gallery_size.csv` — J ∈ {1, 2, 5, 10, 20, 30, 40, 50} × 3 galleries × 3 learners |
| `run_experiments.py sweeps` | `results/sweeps.csv` — 10 … 10,000 sweeps in the last cycle |
| `run_experiments.py degradation` | `results/degradation.csv` — bicubic / average training × test degradation |
| `run_experiments.py extended` | `results/extended_results.csv` (10 extended images × 7 methods), `extended_mtf.csv` (slanted-edge MTF), `extended_gratings.csv` (grating modulation) |
| `run_experiments.py stages` | `results/extended_stages.csv` — the stages of the method (start filter, learned filter, details, oracle details), LR rounded and not rounded |
| `run_inference.py problems \| pilot \| bank` | `results/inference/pilot_problems.npz`, `pilot_runs.csv` (17 posteriors × 5 folds), `pilot_images.csv` (16 images × 18 filters), `pilot_predictive.csv`, `pilot_posteriors.npz`, `checkpoints/`; `bank_runs.csv`, `bank_images.csv` (J = 1 … 30) |
| `run_inference.py synthfolds` | the five synthetic image galleries (`data/synthetic/`): `synthfold_problems.npz`, `synthfold_patches.csv`, `synthfold_runs.csv` (17 posteriors × 5 folds), `synthfold_images.csv` (16 synthetic test images × 19 filters), `synthfold_predictive.csv`, `synthfold_posteriors.npz`, `checkpoints/synthetic_folds/` |
| `run_inference.py synthetic \| mixing \| sva \| pairs \| vbinit` | `synthetic_runs.csv`, `synthetic_truth.csv`, `synthetic_examples.npz`, `synthetic_problems.npz` (every simulated problem), `synthetic_images.csv` (image-level error against the true filter), `checkpoints/synthetic/`; `mixing.csv`, `mixing.npz`; `sva_path.csv`, `em_criterion.csv`; `pairs.csv`; `vb_init.csv` |
| `prepare_test_images.py --synthetic-only` | `data/synthetic/*.png` and `manifest.csv` — the 32 generated images of the synthetic galleries (generator, parameters and seed of each) |
| `run_gibbs_runs.py filter` | `results/gibbs_filter_diagnostics.csv`, `gibbs_filter_coassignment.csv` — four chains of the filter learner: R̂, ESS, posterior summaries |
| `run_gibbs_runs.py truncation` / `prior` | `results/gibbs_truncation.csv`, `gibbs_prior_sensitivity.csv` |
| `run_gibbs_runs.py hmm` | `results/gibbs_hmm_samplers.csv` — FFBS against single-site updates on a synthetic HMM |
| `run_gibbs_runs.py interscale` | `results/gibbs_interscale_budget.csv` — inter-scale sampler, 150 against 600 sweeps |
| `run_stochastic.py validate` | `results/stochastic/validation_exact.csv`, `validation_sbc.csv` — five samplers against exact partition laws and by simulation-based calibration |
| `run_stochastic.py chain \| chaintv \| anneal` | `chain_spectrum.csv`, `chain_coexistence.csv`, `chain_ridge.csv`, `chain_clt*.csv/npz`, `chain_temperature.csv`, `chain_tv.csv`, `chain_annealing.csv` — the filter learner's sampler as a Markov chain on 877 partitions |
| `run_stochastic.py rates \| ladder \| noise \| escape` | `em_gibbs_rates.csv`, `ladder.csv`, `ladder_traces.npz`, `ladder_noise.csv`, `escape.csv`, `escape_jumps.csv` — EM and Gibbs near a maximum, from random starts, with parts of the noise switched off, and out of a wrong mode |
| `run_stochastic.py processes \| smoothing \| length \| phase \| coverage` | `processes.csv`, `process_truth.csv`, `process_traces.npz`, `processes_smoothing.csv`, `length.csv`, `phase.csv`, `coverage.csv` — twelve learners on twelve synthetic processes, EM with one pseudo-count, the same along data length, persistence and distance; credible against Wald intervals |
| `run_stochastic.py trees \| images \| galleries` | `tree_truth.csv`, `tree_runs.csv`, `tree_example.npz`, `image_methods.csv`, `image_trees.csv`, `image_reliability.csv`, `image_maps.npz`, `galleries.csv`, `gallery_reference.csv`, `gallery_problems.npz` — wavelet trees, 42 test images, a hundred small galleries |
