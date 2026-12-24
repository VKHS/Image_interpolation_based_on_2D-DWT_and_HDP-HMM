# 19. Reproducibility

Every number in this repository can be computed again. The samplers, EM and everything built on them repeat to
the last bit on another computer, another compiler and another version of Python; the steps that pass through a
linear-algebra library repeat to the last stored digit under the settings that the scripts make. This chapter
says how to check that, why it works, what was checked, and where the promise ends.

## 19.1 In one command

```bash
python -m pip install -r python/requirements-lock.txt      # the exact versions behind the stored results
python python/scripts/reproduce.py                         # recompute a sample of every stored table and compare
```

| Command | What it does | Time |
|---|---|---|
| `reproduce.py` or `reproduce.py check` | draws a random sample of the runs behind every stored table, computes them again with the functions of the experiment scripts and compares every value; writes nothing into `results/` | about 10 min |
| `reproduce.py check --seed 5` | another sample | about 10 min |
| `reproduce.py check --slow` | also the parts that take minutes each | about 1 h |
| `reproduce.py check --only ladder regimes` | some of the checks ([Sect. 19.3](#193-what-was-checked) lists their names) | seconds |
| `reproduce.py files` | compares the stored files with the checksums of [`results/MANIFEST.csv`](../results/MANIFEST.csv) | seconds |
| `reproduce.py figures` | draws every figure and fills every table of the documents from the stored results; reports a table that changes | 8 min, and 10 min more the first time for models that the older figures draw |
| `reproduce.py all` | runs every experiment from scratch, in order, and compares the result with the committed files | about 9 h |
| `reproduce.py list` | says which command makes which file | |

The sample of `check` is random but fixed by `--seed`, and the automatic check on GitHub uses the number of the
run as the seed. So every push and every pull request verifies a different part of the results, on an x86 and on an ARM
processor, and the [page of the run](https://github.com/VKHS/Image_interpolation_based_on_2D-DWT_and_HDP-HMM/actions/workflows/tests.yml)
shows the outcome. Each of the 80 result files and the two bundled models has a check, traces and posteriors included; 27 of
the files are made by runs of several minutes and come with `--slow` only.

The same in a container with the compiler, Graphviz and Octave:

```bash
docker build -t dwt-hdphmm .
docker run --rm dwt-hdphmm
```

## 19.2 Why a run repeats

**One random stream per run.** The study of chapters 16–18 draws from xoshiro256++, seeded by the pair
`KernelRNG(seed, stream)`: the seed belongs to the stage, the stream encodes the data set, the learner and the chain. No
run depends on what was computed before it, so a run can be repeated alone, in any order and on any number of
processes. The method itself and the MATLAB code use the portable generator of
[Sect. 4.5](04_implementation_details.md), and MATLAB repeats the sample path of Python sweep by sweep.

| Seed | Used for | Stream |
|---|---|---|
| `KernelRNG` 1, 2, 98 | exact validation, calibration, long runs | sampler, forest, chain or replicate |
| 3 | simulated error bars of the partition chain | 1 |
| 4 | rates of EM and Gibbs | persistence, separation |
| 5, 4242 | random starts, stochastic EM and samplers of the ladder; the eight-state data | problem, algorithm, start |
| 6 | escape from one state, parallel tempering | sampler, chain |
| 7, 8, 9, 70 | the twelve processes: data, samplers, EM; a reference draw of each marginal | process, data set, learner, chain |
| 10, 11, 12 | data length: data, samplers, EM | process, length, data set, learner |
| 13, 14, 15 | persistence against distance: data, samplers, EM | persistence, distance, data set |
| 16 | coverage of intervals | setting, data set |
| 20, 21, 22 | synthetic trees: data and learners; photographs: learners | data set, size, learner, orientation |
| `PortableRNG` 2022 | filter learning and inter-scale model of the method (chapters 3, 6, 13, 18) | |
| one per run | the 24,000 short runs of the repository's sampler in chapter 16 | |
| 101–104, 500–503 | chains of chapter 10 | |
| 2022 …, 4044 …, 5022 …, 7000 … | engines of chapter 15 on the pilot folds, small galleries, synthetic folds and simulated problems | |

![A stored run and the same run computed again coincide; another seed takes another path with the same distribution](motion/same_seed.gif)

*Moving figure: 150 sweeps of a stored run of chapter 17 (persistent process, true number of states), computed again with its own stream and with another one; then the
distribution over 1,000 sweeps.*

**Arithmetic of its own.** `exp`, `log`, the log-gamma function and the cosine differ in the last bit between
C libraries. Such a difference stays in the last digits of the parameters as long as every state is drawn as before; when a draw falls on the other
side of a boundary, the chain goes another way. The kernel therefore
computes these functions with additions, multiplications and divisions alone, forbids the compiler to fuse or
reorder them, and gives the same bits for every compiler, optimisation level and vector width.

**Pinned matrix kernels.** The Levenberg–Marquardt fits of the filter learner solve linear systems with OpenBLAS,
which picks its code by processor type. The fits stop after a fixed number of steps and carry the rounding of
that code along. For the 210 fitted amplitudes of the fold-A gallery:

| Kernels used by OpenBLAS | Largest difference to the stored amplitudes |
|---|---|
| `Haswell`, `Zen` (AVX2; set by the scripts) | 0 |
| `SkylakeX` (AVX-512) | 1.08 · 10⁻⁸ |
| `Sandybridge` (AVX) | 1.08 · 10⁻⁸ |
| `Nehalem` (SSE) | 1.10 · 10⁻⁸ |

The difference never reaches a published digit, but it would hide a real one from a check that asks for equality.

On AMD processors of the generations Zen 4 and Zen 5 the OpenBLAS of NumPy 2.5 also takes block sizes of its own. The scripts
state an L2 cache of 512 kB, which keeps the usual ones. Intel Xeon 6 and AMD EPYC with Zen 3, Zen 4 and Zen 5 then give the
same bits.

**Pinned elementary functions.** On processors with AVX-512 NumPy takes exp, log and power from another library than on the
others: of 100,000 values of exp 4.6 % come out one bit away.

[`python/scripts/_environment.py`](../python/scripts/_environment.py), which every script imports first, selects the AVX2 kernels of
OpenBLAS, switches the AVX-512 functions of NumPy off, and sets one thread.

## 19.3 What was checked

The table is one run of `reproduce.py check --slow`. *Identical* counts the values that round to the stored ones, bit for bit in
the `.npz` files; the deviation is relative and counts only what goes beyond the rounding of the file. The names in the first column
work with `--only`.

<!-- BEGIN:st_reproduction -->
| Check | what this sample recomputes | files | values | identical | largest deviation |
|---|---|---|---|---|---|
| `images` | fold S: model trained again, 7 methods and 12 variants | `main_results.csv`, `ablation.csv`, `dwt_hdphmm_bicubic_x2.npz` | 3,257 | 100 % | 0 |
| `images-galleries` | fold C, 10 pairs, seed 13; 100 sweeps; degradation of fold C | `degradation.csv`, `gallery_size.csv`, `sweeps.csv` | 156 | 100 % | 0 |
| `images-extended` | all ten images, model S trained again | `extended_results.csv`, `extended_mtf.csv`, `extended_gratings.csv`, `extended_stages.csv` | 1,612 | 100 % | 0 |
| `gibbs` | K = 4; first chain of both HMM samplers; 300 sweeps of filter chain 4 | `gibbs_truncation.csv`, `gibbs_hmm_samplers.csv`, `filter_chains.npz`, `hmm_runs.npz` | 21,051 | 100 % | 0 |
| `gibbs-long` (slow) | four chains of the filter learner, eight priors, two budgets of the inter-scale model | `gibbs_filter_diagnostics.csv`, `gibbs_prior_sensitivity.csv`, `gibbs_interscale_budget.csv`, `gibbs_filter_coassignment.csv`, `dwt_hdphmm_bicubic_x2_foldA.npz`, `interscale_runs.npz` | 7,657 | 100 % | 0 |
| `inference-pilot` | fold D: 30 filter fits, 17 engines, their filters on the test images | `pilot_problems.npz`, `pilot_runs.csv`, `pilot_images.csv`, `pilot_posteriors.npz`, `pilot_predictive.csv` | 92,354 | 100 % | 0 |
| `inference-small` | 2 pairs; simulated problems S1, J = 10, replicate 0 and S3, J = 10, replicate 3; synthetic fold BL | `bank_runs.csv`, `bank_images.csv`, `synthetic_runs.csv`, `synthetic_truth.csv`, `synthetic_images.csv`, `synthetic_problems.npz`, `synthetic_examples.npz`, `vb_init.csv`, `synthfold_problems.npz`, `synthfold_patches.csv` | 6,757 | 100 % | 0 |
| `inference-long` (slow) | mixing, small-variance path and pairs completely; engines on the synthetic fold CH | `mixing.csv`, `sva_path.csv`, `em_criterion.csv`, `pairs.csv`, `mixing.npz`, `synthfold_runs.csv`, `synthfold_images.csv`, `synthfold_predictive.csv`, `synthfold_posteriors.npz` | 1,682,518 | 100 % | 0 |
| `chain` | synthetic S2 S2, J = 30; 3 separations at J = 100; ridge at J = 20; fold A, J = 4 at 2 powers and 7 budgets | `chain_spectrum.csv`, `chain_coexistence.csv`, `chain_ridge.csv`, `chain_temperature.csv`, `chain_annealing.csv` | 111 | 100 % | 0 |
| `chain-long` (slow) | rates at stay = 0.5, separation 2.0; all 24,000 short runs; 4,000 chains for the central limit theorem | `em_gibbs_rates.csv`, `chain_tv.csv`, `chain_clt.csv`, `chain_clt_0.npz`, `chain_clt_1.npz` | 16,586 | 100 % | 0 |
| `ladder` | 3 starts with five algorithms, 4 runs with other noise | `ladder.csv`, `ladder_traces.npz`, `ladder_noise.csv` | 1,332 | 100 % | 0 |
| `escape` | 4 chains of each of six samplers, 1 of parallel tempering | `escape.csv`, `escape_jumps.csv` | 221 | 100 % | 0 |
| `processes` | process 'hdp', data set 0: twelve learners; the pseudo-count control on 2 data sets | `processes.csv`, `process_truth.csv`, `process_traces.npz`, `processes_smoothing.csv` | 32,249 | 100 % | 0 |
| `benchmark` | 3 learners on 'semimarkov', data set 11 and 'drift', data set 2 | `gibbshmm.csv`, `emhmm.csv`, `autoregression.csv` | 6 | 100 % | 0 |
| `regimes` | 3 lengths, 3 cells of the phase diagram, 4 data sets of the coverage study | `length.csv`, `phase.csv`, `coverage.csv` | 612 | 100 % | 0 |
| `validation` (slow) | single-site sampler on 'one sequence of 7', 4 x 250,000 sweeps; calibration of the beam sampler on trees; 80 x 10^6 sweeps on seven nodes | `validation_exact.csv`, `validation_sbc.csv`, `validation_long.csv` | 225 | 100 % | 0 |
| `trees` | synthetic trees, J = 1, set 7: all learners | `tree_runs.csv`, `tree_truth.csv` | 136 | 100 % | 0 |
| `trees-example` (slow) | synthetic trees, J = 4, set 0, with the maps drawn in chapter 18 | `tree_runs.csv`, `tree_example.npz` | 1,104,872 | 100 % | 0 |
| `galleries` | fold D, gallery 9: 16 filter fits, five engines on 1 to 4 pairs | `gallery_problems.npz`, `galleries.csv`, `gallery_reference.csv` | 591 | 100 % | 0 |
| `image-trees` (slow) | fold A: the complete method with every combination | `image_methods.csv`, `image_trees.csv`, `image_reliability.csv`, `image_maps.npz` | 281,436 | 100 % | 0 |
| **together** | 20 checks | 82 files | 3,253,739 | 100 % | 0 |
<!-- END:st_reproduction -->

**Other versions.** With Python 3.14, NumPy 2.5.5 and pandas 3.1.2, newer than the versions of the stored results, the short
check recomputes 158,088 values, and all of them are identical. The same check under Python 3.9 with NumPy 2.0.2 and SciPy
1.13.1, two years older than the versions of the stored results, recomputes 9,423 values of the tables, and 9,407 of them
round to the stored digits. All but one of the others belong to variational Bayes in chapter 15, which leans on an optimiser
of SciPy (L-BFGS-B): probabilities below 10⁻⁴ move in their fourth or fifth digit. The check reports such a table as different
and names the value. EM and every sampler take the same path as before, and the raw amplitudes in double precision agree to
10⁻¹³.

**Other processors.** The stored results come from an Intel Xeon of an older generation. Machines of GitHub have repeated
random samples on newer ones:

| Processor | Samples | Values | Not identical |
|---|---|---|---|
| Intel Xeon 6 (6975P-C) | 5 | 126,944 | 0 |
| AMD EPYC, Zen 3 (7763) | 8 | 158,062 | 0 |
| AMD EPYC, Zen 4 (9V74) | 6 and 7 | 286,742 | 0 |
| AMD EPYC, Zen 5 (9V45) | 5 | 126,944 | 0 |
| ARM | 3, 4 and 5, only chapters 16 to 18 and the benchmark | 73,094 | 56 |

On ARM everything that the kernel computes, states, parameters and likelihoods, is identical too. The 56 values belong to the
reference autocorrelation of a process, a product of matrices from OpenBLAS, and move by about 10⁻¹⁶.

Three tests guard the arithmetic of the kernel ([chapter 9](09_smoke_tests.md)): every sampler and EM give the same bits when compiled
with gcc and clang from `-O0` to `-O3`; the same again when the compiler fills every uninitialised variable, and the C
library all fresh memory, with garbage; and each of them agrees with a plain NumPy version of the same algorithm
that shares its random numbers.

**What the checks have found.** Seven faults came to light while this chapter was written:

* **Memory that was never set.** Under Python 3.9 one of the six samplers, direct assignment, gave other numbers. The row total of
  a state that opens for the first time was used before it was set, so the result depended on what the memory had held. All 640
  stored runs of that sampler were repeated with the corrected kernel, and none changed.
* **A table made from other inputs.** One table of chapter 16 had been computed with freshly fitted amplitudes instead of the
  stored ones, a difference in the eighth digit. The stage was repeated.
* **Signs of zeros.** Some dots of Figure 17 (chapter 6) moved with the matrix kernel. They count how often the signs of two
  coefficients agree, and some of these coefficients are zero up to rounding. Those are left out now.
* **A choice among equals.** With the AVX-512 functions switched off, EM in chapter 15 reported another of its six restarts.
  Several of them had climbed the same maximum, and the last bit decided whose number of passes went into the table. The first of
  them counts now, and the chapter was computed again.
* **Intervals that existed by chance.** The sample of another seed flagged the coverage study of
  [Sect. 17.9](17_gibbs_against_em.md#179-how-sure-credible-against-wald-intervals). Whether EM had an interval at all was read off the
  signs of eigenvalues, and in 57 % of the 2,700 data sets one of them is zero up to rounding. The study was repeated with a
  threshold in place of the sign. The conclusion changed, in favour of EM.
* **A crash on new AMD processors.** The automatic check ended in a segmentation fault on GitHub's machines with Zen 4 and
  Zen 5: the AVX2 kernels that the scripts ask for cannot work with the block sizes that OpenBLAS chose for these processors, and
  the first product of two large matrices failed. Now the scripts state the cache size that keeps the usual block sizes.
* **A one that is not quite one.** A test wanted the autocorrelation at lag zero to be exactly 1. On a Zen 3 processor it is
  1 + 2 · 10⁻¹⁶.

## 19.4 What is recorded

| File | Content |
|---|---|
| [`results/MANIFEST.csv`](../results/MANIFEST.csv) | for every stored result, model and data file: size, SHA-256 checksum, the command that makes it, its seeds and its run time in minutes, the chapter, and the figures and tables that use it |
| [`results/environment.json`](../results/environment.json) | versions of Python and the packages, compiler, C library and processor of the last complete run |
| [`python/requirements-lock.txt`](../python/requirements-lock.txt) | these versions with all their dependencies |
| [`Dockerfile`](../Dockerfile) | the same environment as a container |
| `results/gibbs/`, `results/inference/`, `results/stochastic/` | the problems, traces and posteriors from which the figures are drawn, so that no figure needs a new run |

## 19.5 Everything from scratch

`reproduce.py all` runs these commands in this order. Each can also be run alone; the stages of
`run_stochastic.py` take `--jobs` for the number of processes and `--resume` to continue after an interruption,
and neither changes a number.

<!-- BEGIN:st_commands -->
| Command (`python python/scripts/…`) | chapter | minutes | writes into `results/` |
|---|---|---|---|
| `run_experiments.py main` | 6 | 4 | `main_results.csv` |
| `run_experiments.py ablation` | 6 | 5 | `ablation.csv` |
| `run_experiments.py gallery` | 6 | 25 | `gallery_size.csv` |
| `run_experiments.py sweeps` | 6 | 12 | `sweeps.csv` |
| `run_experiments.py degradation` | 6 | 3 | `degradation.csv` |
| `run_experiments.py extended` | 13 | 1 | `extended_results.csv`, `extended_mtf.csv`, `extended_gratings.csv` |
| `run_experiments.py stages` | 13 | 1 | `extended_stages.csv` |
| `run_experiments.py models` | 4 | 1 | `../models/dwt_hdphmm_bicubic_x2.npz`, `../models/dwt_hdphmm_bicubic_x2_foldA.npz` |
| `run_gibbs_runs.py filter` | 10 | 1 | `gibbs_filter_diagnostics.csv`, `gibbs_filter_coassignment.csv`, `gibbs/filter_chains.npz` |
| `run_gibbs_runs.py truncation` | 10 | 1 | `gibbs_truncation.csv` |
| `run_gibbs_runs.py prior` | 10 | 1 | `gibbs_prior_sensitivity.csv` |
| `run_gibbs_runs.py hmm` | 10 | 1 | `gibbs_hmm_samplers.csv`, `gibbs/hmm_runs.npz` |
| `run_gibbs_runs.py interscale` | 10 | 2 | `gibbs_interscale_budget.csv`, `gibbs/interscale_runs.npz` |
| `run_inference.py problems` | 15 | 1 | `inference/pilot_problems.npz` |
| `run_inference.py pilot` | 15 | 7 | `inference/pilot_runs.csv`, `inference/pilot_images.csv`, `inference/pilot_predictive.csv`, `inference/pilot_posteriors.npz` |
| `run_inference.py bank` | 15 | 8 | `inference/bank_runs.csv`, `inference/bank_images.csv` |
| `run_inference.py synthfolds` | 15 | 6 | `inference/synthfold_problems.npz`, `inference/synthfold_patches.csv`, `inference/synthfold_runs.csv`, `inference/synthfold_images.csv`, `inference/synthfold_predictive.csv`, `inference/synthfold_posteriors.npz` |
| `run_inference.py synthetic` | 15 | 27 | `inference/synthetic_runs.csv`, `inference/synthetic_truth.csv`, `inference/synthetic_images.csv`, `inference/synthetic_examples.npz`, `inference/synthetic_problems.npz` |
| `run_inference.py mixing` | 15 | 5 | `inference/mixing.csv`, `inference/mixing.npz` |
| `run_inference.py sva` | 15 | 1 | `inference/sva_path.csv`, `inference/em_criterion.csv` |
| `run_inference.py pairs` | 15 | 1 | `inference/pairs.csv` |
| `run_inference.py vbinit` | 15 | 1 | `inference/vb_init.csv` |
| `run_stochastic.py validate` | 16 | 32 | `stochastic/validation_exact.csv`, `stochastic/validation_sbc.csv`, `stochastic/validation_long.csv` |
| `run_stochastic.py chain` | 16 | 9 | `stochastic/chain_spectrum.csv`, `stochastic/chain_coexistence.csv`, `stochastic/chain_ridge.csv`, `stochastic/chain_clt.csv`, `stochastic/chain_clt_0.npz`, `stochastic/chain_clt_1.npz`, `stochastic/chain_temperature.csv` |
| `run_stochastic.py chaintv` | 16 | 15 | `stochastic/chain_tv.csv` |
| `run_stochastic.py anneal` | 16 | 1 | `stochastic/chain_annealing.csv` |
| `run_stochastic.py rates` | 17 | 14 | `stochastic/em_gibbs_rates.csv` |
| `run_stochastic.py ladder` | 17 | 12 | `stochastic/ladder.csv`, `stochastic/ladder_traces.npz` |
| `run_stochastic.py noise` | 17 | 11 | `stochastic/ladder_noise.csv` |
| `run_stochastic.py escape` | 16 | 15 | `stochastic/escape.csv`, `stochastic/escape_jumps.csv` |
| `run_stochastic.py processes` | 17 | 61 | `stochastic/processes.csv`, `stochastic/process_truth.csv`, `stochastic/process_traces.npz` |
| `run_stochastic.py smoothing` | 17 | 13 | `stochastic/processes_smoothing.csv` |
| `run_stochastic.py length` | 17 | 90 | `stochastic/length.csv` |
| `run_stochastic.py phase` | 17 | 16 | `stochastic/phase.csv` |
| `run_stochastic.py coverage` | 17 | 15 | `stochastic/coverage.csv` |
| `run_stochastic.py trees` | 18 | 40 | `stochastic/tree_truth.csv`, `stochastic/tree_runs.csv`, `stochastic/tree_example.npz` |
| `run_stochastic.py galleries` | 18 | 40 | `stochastic/galleries.csv`, `stochastic/gallery_reference.csv`, `stochastic/gallery_problems.npz` |
| `run_stochastic.py images` | 18 | 35 | `stochastic/image_methods.csv`, `stochastic/image_trees.csv`, `stochastic/image_reliability.csv`, `stochastic/image_maps.npz` |
<!-- END:st_commands -->

## 19.6 Where the promise ends

* **Run times** depend on the machine. The tables mark them, and the comparison leaves them out.
* **Processors without AVX2** and ARM processors use other matrix kernels. Results that pass through a fit then agree to
  about 10⁻⁸ instead of exactly. Chapters 16 and 17 and the synthetic trees of chapter 18 are not affected, except for the
  exact chain on 877 partitions, which uses the eigenvalue solver of SciPy, and the reference autocorrelations of the processes.
* **Three reference values** use NumPy's own generator: the distance of independent draws in the validation tables and
  the posterior-predictive intervals of chapter 15. NumPy may change that stream in a new version; the lock file keeps it.
* **Pictures** are equal to the last bit only with the same versions of Matplotlib and its fonts. The numbers in them
  come from the stored files either way.
* **MATLAB and Octave** draw the same random numbers as Python. The parity tests allow deviations of 10⁻⁶ or less, most of
  them between 10⁻⁹ and 10⁻¹², because every language brings its own matrix library.
