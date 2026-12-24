# Contributing

Questions, bug reports, new learners for the benchmark and pull requests are welcome. A question or an idea
that is not finished yet is fine as an [issue](https://github.com/VKHS/Image_interpolation_based_on_2D-DWT_and_HDP-HMM/issues).

## Set up

```bash
git clone https://github.com/VKHS/Image_interpolation_based_on_2D-DWT_and_HDP-HMM
cd Image_interpolation_based_on_2D-DWT_and_HDP-HMM
python -m pip install -e "python[experiments]"      # Python 3.9 or newer; a C compiler (gcc or clang) for chapters 16-18
python -m pytest python/tests -q                    # about three minutes
```

The MATLAB code needs no toolbox and also runs under Octave: `cd matlab; setup_paths; run_all_tests`.

## Put your learner on the leaderboard

The benchmark has twelve synthetic processes with exact likelihood and twenty data sets each. A learner is a
function that takes training sequences and returns the log density of new ones; it does not have to be a
hidden Markov model.

```python
# my_learner.py
import numpy as np

def one_gaussian(Y, seed):                          # Y: training sequences, one per row
    m, s = Y.mean(), Y.std()
    return lambda Z: np.sum(-0.5 * np.log(2 * np.pi * s**2) - 0.5 * ((Z - m) / s) ** 2, axis=1)
```

```bash
python -m dwt_hdphmm.stochastic.benchmark my_learner.py:one_gaussian
```

Open a pull request with the file in `python/dwt_hdphmm/examples/learners/`, its results (`--name "My method" --save
results/benchmark/my_method.csv`), one line in the list `BENCHMARK` of `python/scripts/reproduce.py`, so that the automatic check
covers them, and two or three sentences on the method. [Notebook 3](notebooks/03_benchmark_your_own_learner.ipynb) goes through an example,
[chapter 17](docs/17_gibbs_against_em.md) describes the processes and the stored learners.

## Tasks to start with

**An afternoon**

* A learner that is missing from the table: variational Bayes, spectral (method-of-moments) learning, a Kalman filter,
  a small recurrent network.
* A thirteenth process: add it to `python/dwt_hdphmm/stochastic/processes.py` with its exact likelihood and see which
  learners break.
* Your own images: run `upscale` on photographs, scans or microscope images and report where the learned filter wins
  or loses against bicubic interpolation.

**A few days**

* Emissions other than one-dimensional Gaussians in the C kernel, for example Poisson counts or Gaussian vectors.
* Hidden semi-Markov dwell times or autoregressive noise. On the processes `semimarkov` and `arnoise` even the best stored
  learner loses 46 and 69 thousandths of a nat per observation, more than on any of the other ten.
* Magnification by 3 and 4, with a filter learned for each factor.

**A research question**

* *Split-merge moves for the hidden Markov sampler.* In the filter learner they cut the relaxation time from
  thousands of sweeps to nine (Sect. 16.5), and the samplers for sequences do not have them yet.
* *The sign of the lost details.* The true level-0 sub-bands would be worth another 2.2 dB, and Sect. 6.5 shows that the
  trans-band computation finds their place but not their sign. A predictor of the sign would be the largest step this
  method can still make.

## What a pull request needs

* **Numbers come from files.** Every number in the documentation is read from `results/`, and every file in `results/`
  is written by a script. If a change moves results, run the stage again (`python python/scripts/reproduce.py list` says
  which command writes which file), then `make_tables.py`, and commit both.
* **Fixed random streams.** Give each run its own `KernelRNG(seed, stream)`, so that it can be repeated alone.
* **A test** for new behaviour. A sampler is tested against an exact law, not against its own earlier output.
* `python python/scripts/reproduce.py` still passes. It recomputes a random sample of every stored result, and GitHub
  runs it on every pull request.

By contributing you agree that your work is published under the [MIT License](LICENSE) of this repository.
