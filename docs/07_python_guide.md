# 7. Python guide

## 7.1 Installation

Python 3.9 or newer; NumPy, SciPy and Pillow for the package, pandas, matplotlib and pytest for the
experiments, figures and tests. From the repository root:

```bash
python -m pip install -e "python[experiments]"
python -m pytest python/tests -q            # 105 tests, about 80 s
```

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

```bash
python python/scripts/prepare_test_images.py      # only to re-export the test images (needs scikit-image)
python python/scripts/run_experiments.py all      # main, ablation, gallery, sweeps, degradation -> results/*.csv
python python/scripts/make_figures.py             # docs/figures/*.png
python python/scripts/make_diagrams.py            # docs/diagrams/* (needs Graphviz 'dot')
python python/scripts/make_tables.py              # fills the result tables of README.md and docs/
python python/scripts/make_golden.py              # matlab/tests/golden/*.mat for the MATLAB parity tests
python python/scripts/run_gibbs_runs.py all       # Gibbs-sampler test runs -> results/gibbs_*.csv (about 20 min)
python python/scripts/figures_gibbs.py            # docs/figures/gibbs/*.png   (chapter 10)
python python/scripts/figures_dp.py               # docs/figures/dp/*.png      (chapter 11)
python python/scripts/figures_wavelets.py         # docs/figures/wavelets/*.png (chapter 12)
python python/scripts/figures_effects.py          # docs/figures/effects/*.png (chapter 13)
python python/scripts/run_inference.py all        # inference-engine comparison -> results/inference/ (about 40 min, 2 cores)
python python/scripts/figures_inference.py        # docs/figures/inference/*.png (chapters 14-15)
```

`run_experiments.py` caches the trained models of the five folds in `results/cache/` (not
versioned); a complete run takes about an hour on one CPU core (main comparison 3 min, ablation
5 min, gallery size 35 min, sampling budget 10 min, degradation 2 min, extended set 1 min).
Single studies run with `run_experiments.py main|ablation|gallery|sweeps|degradation|extended|stages`.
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
