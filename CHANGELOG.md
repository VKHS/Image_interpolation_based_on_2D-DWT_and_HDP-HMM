# Changelog

## 1.2.0 (December 2026)

**Gibbs sampling and EM as stochastic processes** (chapters 16–18)

* Six samplers of the hierarchical Dirichlet process hidden Markov model (blocked, single-site, sticky, finite, direct
  assignment, beam), annealing, parallel tempering, EM, stochastic EM and hard EM on sequences and trees, in one C kernel
  that gives the same bits with every compiler.
* The sampler of the filter learner as an exact Markov chain on 877 partitions: spectrum, mixing and hitting times,
  metastability, error bars, temperature.
* Twelve synthetic processes with exact likelihood and fourteen learners; data length, persistence and distance of the
  states; credible against Wald intervals.
* Hidden Markov trees and chains for wavelet coefficients on synthetic trees, 42 test images and a hundred small galleries.
* The same samplers, EM and partition chain in MATLAB, compared with Python sweep by sweep.

**For your own data**

* `upscale("photo.jpg", "photo_x2.png")`; the package installs with pip and brings its model along.
* `GibbsHMM` and `EMHMM` with `fit`, `predict`, `score` and `sample`.
* A benchmark for any learner of sequences, three notebooks that run in the browser, a contributing guide.

**The design in motion** (chapter 20)

* Twenty-three moving figures, one or more for every part of the design, drawn by `make_animations.py` from the code and the stored results of the
  experiments: the whole method, wavelet transform, filter, learning, Chinese restaurants, missing details, blink test, Gibbs sampling as a
  process, and Gibbs sampling against EM.

**Reproducibility** (chapter 19)

* `reproduce.py` recomputes a random sample of every stored result and compares it; GitHub does so after every push, on
  an x86 and on an ARM processor.
* Locked package versions, a Dockerfile, and a manifest: for every stored file the command, the seeds, the run time, the
  checksum, and the figures and tables that use it.
* All scripts select the same matrix kernels and block sizes of OpenBLAS and the same elementary functions of NumPy, so that
  every run repeats bit for bit on Intel and AMD processors. The results of chapters 10 and 15 and the bundled models were
  computed again under these settings: no published digit changed except run times.
* `em` and `em-k12` (chapter 15) keep the first of several restarts that climb the same maximum; before, the last bit decided.

## 1.1.0 (November and December 2026)

* Fifteen inference engines for the filter learner, compared with the exact posterior (chapters 14 and 15).
* Synthetic image galleries and simulated problems with a known answer.
* Gibbs sampling, Dirichlet processes, wavelet design and an effect gallery on ten further images (chapters 10–13).

## 1.0.0 (November 2026)

* The method in Python and MATLAB, with experiments, ablation study and documentation (chapters 1–9).
