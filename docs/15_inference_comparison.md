# 15. The inference engines compared on synthetic and pilot data

This chapter runs the fifteen engines of [chapter 14](14_inference_engines.md) (the exact
enumeration with its three targets, six samplers, five point estimates and three variational
methods) on the same problems and measures them against the exact posteriors: on the real LR–HR
galleries of the five folds (the *pilot data*), on nested galleries of 1–30 pairs, on four
families of simulated problems with a known answer, and on five galleries of synthetic images that
go through the whole pipeline. Every engine is also judged where it matters for the method: the
PSNR, SSIM and edge PSNR of every test image interpolated with the filter it learns — on the
simulated problems against the images of the true filter.

Every number below is measured: it comes from `results/inference/*.csv` and `*.npz`, written by
[`run_inference.py`](../python/scripts/run_inference.py); the figures are drawn by
[`figures_inference.py`](../python/scripts/figures_inference.py) and the tables are filled by
[`make_tables.py`](../python/scripts/make_tables.py).

---

## 15.1 Design

| Data | Problems | Engines | Reference |
|---|---|---|---|
| **pilot** | the gallery of every fold (A–D: 30 pairs from the other folds; S: 30 pairs from all fourteen photographs, for the two synthetic charts) | all, with checkpoints | the three exact posteriors |
| **bank size** | nested fold-A galleries, J = 1, 2, 4, 8, 16, 30 pairs | all | the same |
| **synthetic** | S1 filter-like, S2 two-level, S3 ambiguous: J = 2, 10, 30, six replicates each; S4: 40 draws from the prior, J = 10 | all, with checkpoints of the first replicate of every scenario and size | the exact posteriors and the truth (also as images: Sect. 15.14) |
| **synthetic images** | five synthetic folds of procedural images (dead leaves, fractal noise, blobs, charts, mixed; [`data/synthetic/`](../data/synthetic/)): 30 pairs each, 16 synthetic test images | all, with checkpoints | the three exact posteriors |
| **mixing** | fold A and one S3 problem (J = 10) | the six samplers, four chains from four starts, 3000 sweeps | the exact posteriors |

Budgets: samplers 3000 sweeps with 1000 burn-in on the pilot data and 2000 / 500 on the synthetic
data (the synthetic images get the pilot budget); VB 500 iterations; SVI 400 steps; memoized VB until its bound stops improving (23–37 laps on
the pilot data, at most 40); EM and hard EM six restarts for every K = 1..7. Every sampler starts
from the two-state seed of the learner, VB and SVI from seven states (one per bin), memoized VB from
one state. All runs use one CPU core.

Measures: the total-variation (TV) distance between an engine's law over partitions and the exact
one of its target; the probability that bins 6 and 7 share a state (the one tie the pilot data leave
open); the posterior mean and standard deviation of the seven amplitudes; on synthetic data the
adjusted Rand index of the MAP partition, the posterior probability of the true partition, the
amplitude RMSE and the coverage of 50 % and 90 % intervals (posterior mean ± 0.674 / 1.645 s.d.).
For the pilot data, every engine's posterior-mean amplitudes become a filter, and wavelet zero
padding with that filter interpolates every test image (the detail path of the method changes PSNR
by at most 0.004 dB, Sect. 6.4).

## 15.2 Synthetic scenarios

![synthetic scenarios](figures/inference/i03_synthetic_scenarios.png)

*Figure 15.1 — one data set of each scenario (J = 10) with the exact posterior.* The weights of
every synthetic pair are those of a randomly chosen fold-A pair, so the heteroscedasticity of the
real data is kept. S1 copies the six-level profile of the learned fold-A filter (bins 6 and 7
tied); S2 is the blue / red picture of the article; S3 places three levels 0.02 apart; S4 draws
the partition, α, γ and the emission parameters from the weak-limit model itself (of the 40 draws,
18 have one block, 15 two, 4 three and 3 four).

## 15.3 Pilot data: the posteriors

<!-- BEGIN:inf_exact_folds -->
| P(bins 6, 7 tied \| Y) | fold A | fold B | fold C | fold D | fold S |
|---|---|---|---|---|---|
| exact · weak limit | 0.963 (log p(Y) = 408.86) | 0.968 (log p(Y) = 457.78) | 0.208 (log p(Y) = 398.81) | 0.014 (log p(Y) = 424.76) | 0.986 (log p(Y) = 407.30) |
| exact · HDP | 0.913 (log p(Y) = 410.19) | 0.924 (log p(Y) = 459.10) | 0.094 (log p(Y) = 400.87) | 0.006 (log p(Y) = 426.95) | 0.966 (log p(Y) = 408.59) |
| exact · HDP, α = γ = 1 | 0.970 (log p(Y) = 408.83) | 0.974 (log p(Y) = 457.75) | 0.245 (log p(Y) = 398.62) | 0.017 (log p(Y) = 424.53) | 0.989 (log p(Y) = 407.27) |
<!-- END:inf_exact_folds -->

The data decide every bin except one tie: on folds A, B and S bins 6 and 7 share a state with
probability 0.96–0.99, on C and D they do not (0.79 and 0.99 against). The three priors agree on
the direction and differ by up to 0.15 in the probability (fold C: 0.25 with α = γ = 1, 0.21 for
the weak limit, 0.09 for the exact HDP).

<!-- BEGIN:inf_pilot -->
| Engine | compared with | TV fold A | TV fold B | TV fold C | TV fold D | TV fold S | max \|Δa\| / s.d. | mean \|ΔPSNR\| (dB) | max \|ΔPSNR\| (dB) | median time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| `gibbs-repo` | exact · weak limit | 0.009 | 0.010 | 0.032 | 0.002 | 0.003 | 0.07 | 0.0001 | 0.0004 | 5.80 |
| `gibbs-ffbs` | exact · weak limit | 0.027 | 0.032 | 0.208 | 0.014 | 0.014 | 0.43 | 0.0003 | 0.0011 | 6.16 |
| `pgibbs` | exact · weak limit | 0.005 | 0.075 | 0.215 | 0.009 | 0.014 | 0.45 | 0.0005 | 0.0018 | 6.95 |
| `gibbs-da` | exact · HDP | 0.001 | 0.003 | 0.022 | 0.001 | 0.003 | 0.19 | 0.0004 | 0.0017 | 2.32 |
| `beam` | exact · HDP | 0.438 | 0.076 | 0.799 | 0.994 | 0.039 | 16.44 | 0.1620 | 0.5552 | 9.93 |
| `split-merge` | exact · HDP | 0.000 | 0.007 | 0.001 | 0.001 | 0.002 | 0.24 | 0.0004 | 0.0015 | 5.13 |
| `em` (BIC) | exact · weak limit | 0.037 | 0.032 | 0.792 | 0.986 | 0.014 | 3.67 | 0.0025 | 0.0154 | 0.17 |
| `em-k12` | exact · weak limit | 0.963 | 0.968 | 0.208 | 0.014 | 0.986 | 4.29 | 0.0035 | 0.0152 | 0.20 |
| `hard-em` (ICL) | exact · weak limit | 0.037 | 0.032 | 0.792 | 0.986 | 0.014 | 3.67 | 0.0025 | 0.0154 | 0.04 |
| `sva` | exact · weak limit | 0.963 | 0.968 | 0.208 | 0.014 | 0.986 | 4.29 | 0.0035 | 0.0150 | 0.00 |
| `sva-exact` | exact · weak limit | 0.037 | 0.968 | 0.208 | 0.014 | 0.986 | 4.29 | 0.0024 | 0.0150 | 0.02 |
| `vb` | exact · HDP, α=γ=1 | 0.970 | 0.974 | 0.245 | 0.017 | 0.989 | 4.29 | 0.0035 | 0.0152 | 1.89 |
| `svi` | exact · HDP, α=γ=1 | 0.970 | 0.026 | 0.245 | 0.017 | 0.011 | 3.18 | 0.0037 | 0.0208 | 1.32 |
| `memo-vb` | exact · HDP, α=γ=1 | 0.030 | 0.026 | 0.755 | 0.983 | 0.011 | 3.67 | 0.0025 | 0.0154 | 8.64 |
<!-- END:inf_pilot -->

*TV = total-variation distance to the engine's own exact target; max |Δa| / s.d. = the largest
deviation of a posterior-mean amplitude from the weak-limit exact one, in units of the exact
posterior s.d., over the five folds; ΔPSNR over the 16 test images against the exact posterior's
filter; time = median wall time of one run.*

![pilot filters](figures/inference/i09_pilot_filters.png)

*Figure 15.2 — (a) the probability of the tie per engine and fold; (b) the learned low-pass
responses; (c) the amplitude deviations in units of the exact posterior s.d.*

* **The collapsed samplers reach their targets** on every fold: `gibbs-repo` within TV 0.002–0.032
  of the weak limit, `gibbs-da` and `split-merge` within 0.0002–0.022 of the exact HDP. The
  uncollapsed `gibbs-ffbs` and `pgibbs` reach TV 0.21–0.22 on fold C, where they visit the tie
  0.00 and 0.42 of the time against 0.21.
* **The beam sampler is still far from its target** on folds A, C and D after 3000 sweeps (TV 0.44,
  0.80, 0.99): its draws average 5.4, 4.2 and 4.4 states against 6.1, 6.9 and 7.0 for the exact HDP,
  so it still merges bins that the data separate (MAP partition 1234|5|67 on fold C, 134|2|5|67 on
  fold D). A new state gets its emission parameters from the vague prior (κ₀ = 10⁻³, a prior s.d.
  of about 0.6 for an amplitude whose posterior s.d. is 0.001–0.02), and the slice variables open
  new states rarely. In the mixing study (Sect. 15.8) its chains from the seed, from one state and
  from a random partition reached six states after 579, 1214 and 2272 sweeps.
* **Every point estimate and every variational engine returns one partition**: its probability of
  the tie is 0 or 1 on every fold (Fig. 15.2 a). Which one depends on the method more than on the
  data: EM + BIC, hard EM and memoized VB tie bins 6 and 7 on all five folds, EM with K = 12, the
  greedy SVA solver and VB keep them apart on all five, the SVA global minimum ties them on fold A
  only and SVI on folds B and S. Judged by the tie alone against the exact MAP partition (tied on A,
  B, S; apart on C, D), the first group is right on three folds, the second on two, the SVA minimum
  on three and SVI on four.

## 15.4 Per-image diagnostics

<!-- BEGIN:inf_images -->
| Image (fold) | PSNR, exact posterior-mean filter | posterior 5–95 % PSNR | Daub-8 start | max \|Δ\|, collapsed samplers & exact variants | max \|Δ\|, point & variational | Δ beam |
|---|---|---|---|---|---|---|
| camera (A) | 30.710 | 30.700 – 30.715 | 30.402 | 0.0001 | 0.0028 | -0.080 |
| brick (A) | 38.202 | 38.162 – 38.214 | 37.551 | 0.0009 | 0.0104 | -0.293 |
| rocket (A) | 31.690 | 31.682 – 31.696 | 31.466 | 0.0001 | 0.0009 | -0.026 |
| hubble (A) | 34.353 | 34.334 – 34.360 | 33.745 | 0.0005 | 0.0043 | -0.168 |
| astronaut (B) | 31.731 | 31.713 – 31.738 | 31.194 | 0.0008 | 0.0082 | -0.001 |
| grass (B) | 24.353 | 24.351 – 24.354 | 23.953 | 0.0001 | 0.0011 | 0.000 |
| text (B) | 34.655 | 34.648 – 34.661 | 33.818 | 0.0007 | 0.0058 | 0.000 |
| retina (B) | 51.070 | 51.042 – 51.089 | 51.032 | 0.0017 | 0.0208 | -0.001 |
| chelsea (C) | 34.816 | 34.801 – 34.820 | 34.463 | 0.0004 | 0.0041 | -0.359 |
| gravel (C) | 29.105 | 29.088 – 29.110 | 28.426 | 0.0002 | 0.0039 | -0.386 |
| coins (C) | 28.297 | 28.284 – 28.303 | 27.942 | 0.0007 | 0.0033 | -0.312 |
| coffee (D) | 30.454 | 30.441 – 30.458 | 29.981 | 0.0001 | 0.0047 | -0.272 |
| ihc (D) | 35.174 | 35.149 – 35.178 | 34.285 | 0.0002 | 0.0049 | -0.555 |
| horse (D) | 25.535 | 25.504 – 25.565 | 25.027 | 0.0002 | 0.0154 | -0.136 |
| zoneplate (S) | 10.667 | 10.660 – 10.672 | 10.591 | 0.0001 | 0.0012 | +0.002 |
| siemens (S) | 21.952 | 21.932 – 21.969 | 21.315 | 0.0001 | 0.0074 | -0.001 |
<!-- END:inf_images -->

![per-image diagnostics](figures/inference/i10_per_image.png)

*Figure 15.3 — (a) PSNR of every test image with every engine's filter, minus the exact posterior's;
(b) the spread of PSNR over 200 filters drawn from the exact posterior, against the engines'
differences.*

* The exact posterior-mean filter gives **30.798 dB** mean PSNR over the 16 images — the value of
  the repository's own learned filter without the detail path (variant A5 of the ablation, 30.798 dB,
  Sect. 6.4) — against 30.324 dB for the Daub-8 start.
* **Engines that reach their target interpolate identically**: the collapsed samplers and the
  exact variants differ from the exact filter by at most 0.0017 dB on any image, `gibbs-ffbs` and
  `pgibbs` by at most 0.0018 dB.
* **The point and variational engines differ by at most 0.021 dB** (mean |Δ| 0.003 dB), and all
  128 of their PSNR values (8 engines × 16 images) lie inside the 5–95 % range of PSNR over 200
  filters drawn from the exact posterior, a range 0.003–0.061 dB wide. The two choices of the open
  tie move PSNR in both directions: the engines that tie bins 6 and 7 (EM + BIC, hard EM, memoized
  VB) score from −0.016 dB (`retina`) to +0.015 dB (`horse`) against those that keep them apart (EM
  with K = 12, SVA, VB).
* **The beam sampler costs up to 0.56 dB** (`ihc`) and 0.16 dB on average: its posterior still holds
  merged states, and the largest losses are on the images of folds C and D.
* Averaging over the posterior is better than drawing from it: on every image the filter of the
  posterior mean scores 0.0003–0.009 dB above the mean PSNR of the 200 drawn filters.

## 15.5 Accuracy against cost

![accuracy against cost](figures/inference/i04_accuracy_cost.png)

*Figure 15.4 — TV distance to the exact target against the wall time of one run (pilot data and
synthetic S1–S3).*

The exact posterior itself costs a median 0.39 s on the pilot data (0.31 s for the exact HDP, 0.08 s
with fixed α, γ). The data-independent prior grid of each model is built once per process, which
makes the first call 1.6 s for the weak limit and 1.1 s for the HDP. The samplers
need 2–10 s for 3000 sweeps (`gibbs-da` 0.8 ms per sweep, the beam sampler 3.4 ms), VB 1.9 s,
memoized VB 8.6 s, EM + BIC 0.17 s, hard EM 0.04 s and SVA 1 ms. For a chain of seven bins **the
reference is cheaper than every engine that approximates it** except EM, hard EM and the two SVA
solvers, whose answers lie between TV 0.01 and 0.99 depending on the fold.

## 15.6 An ambiguous problem in detail

![co-assignment grid](figures/inference/i05_coassignment_grid.png)

*Figure 15.5 — co-assignment matrices of every engine on one S3 problem (J = 10).* On this problem
71 % of the bin pairs are undecided (0.02 < P(z_s = z_t) < 0.98) under the exact posterior and
under every sampler; EM + BIC and memoized VB keep 29 %, SVI 24 %, and VB, EM with K = 12, hard EM
and both SVA solvers none.

## 15.7 Recovery and calibration

<!-- BEGIN:inf_synthetic -->
| Engine | S1: TV | S1: ARI | S2: TV | S2: ARI | S3: TV | S3: ARI | S4: P(true) | S4: cover 50 % | S4: cover 90 % | median time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| exact · weak limit | — | 0.862 | — | 1.000 | — | 0.290 | 0.954 | 0.496 | 0.861 | 0.29 |
| exact · HDP | — | 0.862 | — | 1.000 | — | 0.290 | 0.952 | 0.496 | 0.861 | 0.27 |
| exact · HDP, α = γ = 1 | — | 0.862 | — | 1.000 | — | 0.290 | 0.952 | 0.500 | 0.864 | 0.06 |
| `gibbs-repo` | 0.001 | 0.862 | 0.010 | 1.000 | 0.022 | 0.290 | 0.956 | 0.496 | 0.864 | 3.29 |
| `gibbs-ffbs` | 0.207 | 0.811 | 0.017 | 1.000 | 0.033 | 0.290 | 0.958 | 0.500 | 0.861 | 3.85 |
| `pgibbs` | 0.119 | 0.819 | 0.020 | 1.000 | 0.037 | 0.290 | 0.951 | 0.493 | 0.861 | 4.39 |
| `gibbs-da` | 0.001 | 0.885 | 0.007 | 1.000 | 0.017 | 0.294 | 0.952 | 0.500 | 0.871 | 0.92 |
| `beam` | 1.000 | 0.497 | 0.028 | 1.000 | 0.047 | 0.290 | 0.955 | 0.493 | 0.861 | 1.35 |
| `split-merge` | 0.001 | 0.862 | 0.005 | 1.000 | 0.017 | 0.290 | 0.952 | 0.500 | 0.861 | 3.53 |
| `em` (BIC) | 0.997 | 0.463 | 0.029 | 1.000 | 0.099 | 0.294 | 0.925 | 0.000 | 0.000 | 0.95 |
| `em-k12` | 0.001 | 1.000 | 1.000 | 0.174 | 1.000 | 0.329 | 0.055 | 0.007 | 0.014 | 0.56 |
| `hard-em` (ICL) | 0.999 | 0.474 | 0.029 | 1.000 | 0.173 | 0.287 | 0.875 | 0.000 | 0.000 | 0.04 |
| `sva` | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 0.080 | 0.425 | 0.000 | 0.000 | 0.00 |
| `sva-exact` | 0.001 | 0.910 | 0.501 | 0.648 | 0.995 | 0.303 | 0.725 | 0.000 | 0.000 | 0.02 |
| `vb` | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.496 | 0.936 | 1.88 |
| `svi` | 1.000 | 0.000 | 1.000 | 0.159 | 0.992 | 0.196 | 0.240 | 0.461 | 0.879 | 1.36 |
| `memo-vb` | 0.002 | 0.697 | 0.036 | 1.000 | 0.140 | 0.286 | 0.925 | 0.475 | 0.854 | 0.38 |
<!-- END:inf_synthetic -->

*S1–S3: median TV to the engine's target and mean adjusted Rand index of the MAP partition against
the truth, over J = 2, 10, 30 and six replicates; S4: mean posterior probability of the true
partition and coverage of the 50 % and 90 % intervals of the seven amplitudes (40 draws).*

![recovery](figures/inference/i08_recovery.png)

*Figure 15.6 — recovery of the true partition and amplitudes by scenario and bank size.*

![calibration](figures/inference/i07_calibration.png)

*Figure 15.7 — calibration on data drawn from the prior (S4).*

* **On prior draws the intervals of the exact posterior and of the samplers are close to nominal**:
  50 % intervals cover 0.49–0.50 of the true amplitudes and 90 % intervals 0.86–0.87 (280 intervals
  each), and the true partition gets posterior probability 0.95–0.96 on average. Memoized VB is close
  to them (0.48 and 0.85; true partition 0.93).
* **Point estimates report no uncertainty**: their intervals have zero width and cover nothing
  (EM + BIC, hard EM, both SVA solvers), although the partition law of EM + BIC gives the true
  partition 0.93 on average.
* **VB keeps the number of states it starts with.** From seven states it returned seven on all 94
  synthetic problems and the five folds (adjusted Rand index 0 against every truth with a tie).
  Started from one state (`run_inference.py vbinit`, `vb_init.csv`), it stays with one on fold A
  and on the first S1 and S2 problems with J = 10, with objectives −281, −104 and −100 against 400,
  111 and 136 from seven states. Its 90 % intervals cover 0.94 on S4 because every bin keeps its own,
  wider, amplitude posterior.
* **On S3 the model itself prefers two states.** Even at J = 30 the exact posterior puts
  probability 0.54–0.99 on a two-block partition and at most 0.0005 on the true three-block one:
  levels 0.02 apart are explained by one state with a larger variance. Every engine inherits this.
* **The uncollapsed samplers converge more slowly on S1**, whose six levels must be opened from the
  two-state start: median TV 0.21 (`gibbs-ffbs`) and 0.12 (`pgibbs`) after 2000 sweeps, against
  ≤ 0.001 for the collapsed samplers; the beam sampler stays at TV 1.0.

## 15.8 Convergence and mixing

<!-- BEGIN:inf_mixing -->
| Problem | Sampler | ms / sweep | ESS/s states | ESS/s α | ESS/s γ | ESS/s log density | max split R̂ | TV after 3000 sweeps |
|---|---|---|---|---|---|---|---|---|
| fold A | `gibbs-repo` | 1.87 | 100 | 97 | 330 | 564 | 1.001 | 0.005 |
| fold A | `gibbs-ffbs` | 2.43 | 108 | 79 | 387 | 220 | 1.124 | 0.012 |
| fold A | `pgibbs` | 2.36 | 322 | 77 | 414 | 452 | 1.024 | 0.020 |
| fold A | `gibbs-da` | 0.77 | 948 | 209 | 865 | 948 | 1.007 | 0.003 |
| fold A | `beam` | 3.38 | 151 | 44 | 151 | 196 | 2.850 | 0.293 |
| fold A | `split-merge` | 1.66 | 714 | 571 | 525 | 544 | 1.001 | 0.004 |
| S3, J = 10 | `gibbs-repo` | 1.65 | 105 | 185 | 434 | 180 | 1.003 | 0.019 |
| S3, J = 10 | `gibbs-ffbs` | 1.97 | 12 | 114 | 218 | 18 | 1.045 | 0.046 |
| S3, J = 10 | `pgibbs` | 2.59 | 11 | 98 | 199 | 22 | 1.049 | 0.017 |
| S3, J = 10 | `gibbs-da` | 0.51 | 1058 | 541 | 1191 | 1367 | 1.003 | 0.009 |
| S3, J = 10 | `beam` | 0.70 | 364 | 436 | 645 | 295 | 1.209 | 0.088 |
| S3, J = 10 | `split-merge` | 1.92 | 430 | 411 | 426 | 377 | 1.000 | 0.011 |
<!-- END:inf_mixing -->

![convergence](figures/inference/i06_convergence.png)

*Figure 15.8 — (a, b) TV to the exact target of four pooled chains against the number of sweeps;
(c) the variational objectives against the exact log evidence on fold A; (d) the model-choice
criteria of EM and hard EM on fold A.*

![mixing](figures/inference/i12_mixing.png)

*Figure 15.9 — effective samples per second and the occupied states of four chains per sampler.*

* **The collapsed samplers mix in a few sweeps.** On fold A the four pooled chains of `gibbs-repo`,
  `gibbs-da` and `split-merge` are within TV 0.031 of the exact posterior at every check from 25
  sweeps on (the first 10 % of each chain discarded) and within 0.003–0.005 after 3000 sweeps, with
  split R̂ ≤ 1.007 for the number of states, α, γ and the log density. `gibbs-da` is the cheapest
  sampler (0.77 ms per sweep, 950 effective draws of the number of states per second); `split-merge`
  follows (1.7 ms, 710 per second).
* **The uncollapsed samplers need tens to thousands of sweeps to open states.** From two states, one
  state and a random partition, `gibbs-ffbs` reached six states after 205, 149 and 27 sweeps,
  `pgibbs` after 241, 519 and 161, the beam sampler after 579, 1214 and 2272 (Fig. 15.9). Split R̂ of
  the number of states: 1.12 (`gibbs-ffbs`), 1.02 (`pgibbs`), 2.85 (beam) on fold A; final TV 0.012,
  0.020 and 0.29.
* On the ambiguous S3 problem every sampler ends within TV 0.009–0.046 except the beam sampler
  (0.088); the uncollapsed samplers drop to 12 effective draws of the number of states per second.
* α is the slowest of the four quantities for five of the six samplers (44–210 effective draws per
  second on fold A): the data carry almost no information about it (Sect. 14.2.2), so the chains
  wander over its prior. The split–merge sampler, which slice-samples α given the partition, reaches
  570 per second.

## 15.9 Bank size

<!-- BEGIN:inf_bank -->
| J | exact · weak limit | `gibbs-repo` | `split-merge` | `beam` | `em` (BIC) | `em-k12` | `sva-exact` | `vb` | `memo-vb` |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 33.634 (4.4) | 33.639 (4.5) | 33.673 (4.8) | 33.671 (5.1) | 32.667 (2.0) | 33.752 (7.0) | 33.740 (6.0) | 33.752 (7.0) | 32.667 (2.0) |
| 2 | 33.732 (5.6) | 33.729 (5.5) | 33.739 (5.9) | 33.738 (5.9) | 33.425 (3.0) | 33.751 (7.0) | 33.751 (7.0) | 33.751 (7.0) | 32.663 (2.0) |
| 4 | 33.613 (5.4) | 33.569 (5.2) | 33.677 (5.8) | 32.894 (3.7) | 32.650 (2.0) | 33.706 (7.0) | 33.703 (6.0) | 33.706 (7.0) | 32.650 (2.0) |
| 8 | 33.734 (6.0) | 33.734 (6.0) | 33.734 (6.1) | 33.734 (6.1) | 33.067 (3.0) | 33.738 (7.0) | 33.734 (6.0) | 33.738 (7.0) | 33.734 (6.0) |
| 16 | 33.736 (6.0) | 33.736 (6.0) | 33.736 (6.0) | 33.604 (4.7) | 33.637 (4.0) | 33.739 (7.0) | 33.736 (6.0) | 33.739 (7.0) | 33.736 (6.0) |
| 30 | 33.739 (6.0) | 33.739 (6.0) | 33.739 (6.1) | 33.695 (5.3) | 33.738 (6.0) | 33.743 (7.0) | 33.738 (6.0) | 33.743 (7.0) | 33.738 (6.0) |
<!-- END:inf_bank -->

*Mean PSNR of the four fold-A test images with each engine's filter (posterior mean number of
states in brackets).*

![bank size](figures/inference/i11_bank_size.png)

*Figure 15.10 — nested fold-A galleries of 1–30 pairs.*

* **Small galleries separate the engines.** With J ≤ 4 pairs memoized VB chooses two states — the
  blue / red partition 1234|567 of the article's two-state model — at J = 1, 2 and 4, and EM + BIC at
  J = 1 and 4 (three states at J = 2); they lose up to 1.07 dB (32.65–33.43 dB against 33.61–33.73 dB
  for the exact posterior, which averages 4.4–5.6 states). EM + BIC still chooses three and four
  states at J = 8 and 16 (−0.67 and −0.10 dB).
* The uncollapsed samplers and the beam sampler do not reach their targets at J = 4 (TV 0.72–0.87)
  and lose 0.67–0.72 dB against the exact filter: their MAP partitions still merge bins
  (1|234|5|67, 1234|5|67, 1|2|34|5|67).
* With J ≥ 8, the engines within TV 0.05 of their target agree with the exact filter within
  0.008 dB (J = 8), 0.001 dB (J = 16) and 0.0003 dB (J = 30). Particle Gibbs did not converge in the
  J = 16 run (TV 0.73, −0.38 dB).
* **Never tying bins does well here**: VB, EM with K = 12 and the greedy SVA solver keep the seven
  bins apart at every J and score 33.71–33.75 dB, 0.12 and 0.09 dB above the exact posterior-mean
  filter at J = 1 and 4 — with one state per bin no amplitude is pulled toward the level of another
  bin.
* The posterior s.d. of the bin-3 amplitude under VB is 0.40 and 0.50 times the exact one at J = 1
  and 4 (memoized VB 0.22 and 0.19) and 0.99–1.00 times from J = 8 on.

## 15.10 Variational objectives and model choice

![variational gap](figures/inference/i13_variational_gap.png)

*Figure 15.11 — (a) objective minus the exact log evidence (HDP, α = γ = 1) on every synthetic
problem; (b) posterior s.d. against the exact one; (c) the BIC curves of EM on the five folds.*

* **No variational objective exceeded the exact log evidence** on any of the 94 synthetic problems
  or the five folds. Medians of objective − log p(Y | α = γ = 1): memoized VB −3.2 (range −17.0 to
  −1.1), SVI −21.5, VB −32.3 on the synthetic problems; on the folds VB −5.3 to −9.7, SVI −7.0 to
  −19.8 and memoized VB −16.4 to −20.3. The memoized objective is a lower bound by construction
  (Sect. 14.6, checked in the tests); the point-β objective of VB and SVI is not a bound in general,
  and it stayed below the evidence on every one of these problems.
* **A higher objective did not mean a better partition**: on every fold VB's objective lies
  6.9–15.0 above the memoized bound, yet on folds A, B and S VB keeps seven states where the exact
  posterior ties bins 6 and 7, and the memoized engine finds that tie (its MAP partition is the exact
  one, 1|2|3|4|5|67).
* Posterior s.d. against the exact s.d. (median over the S1–S3 problems of the median over bins):
  samplers 1.00, memoized VB 0.98, SVI 1.00, VB 1.25 — VB is wider because each bin keeps its own
  state and is estimated from its own observations only; the point estimates report zero.
* EM + BIC and hard EM + ICL choose K = 6 on every fold (Fig. 15.11 c), which is right where the
  exact posterior ties bins 6 and 7 (A, B, S) and one state short where it does not (C, D: posterior
  mean 6.79 and 6.99 states).

## 15.11 Small-variance asymptotics: the penalty path

![SVA path](figures/inference/i14_sva_path.png)

*Figure 15.12 — the asymp-iHMM solution as λ₂ (the price of a state) varies around its default.*

* With the default penalty the greedy algorithm of the paper ends with seven states on fold A,
  while the global minimum of the same objective ties bins 6 and 7 (exact posterior probability of
  the greedy answer 0.037, of the global minimum 0.963). The greedy algorithm starts from one state
  and only creates states; it ends with seven on fold A for every λ₂ up to 316 × the default and on
  S1 up to 100 ×. Of the 37 values of λ₂ it reaches the global minimum of its own objective for 15
  on fold A (all with seven states, λ₂ ≤ 0.22 × the default), 3 on S1 and 25 on S3.
* The global minimum passes through the exact MAP partition on part of the path: on fold A it is
  1|2|3|4|5|67 for λ₂ from 0.32 to 14.7 × the default, on S1 the true partition (also the exact MAP)
  from 0.002 to 2.2 ×, and on S3 the exact MAP partition 12|34567 from 2.2 to 14.7 ×. The greedy
  solver finds that partition once, on S3 at 6.8 × (exact posterior probability 0.95); its partition
  never exceeds probability 0.037 on fold A and 0.0003 on S1.
* Amplitudes follow the partition: the RMS difference to the exact posterior mean is 0.0003–0.012
  while the greedy partition has at least as many blocks as the exact MAP partition, and 0.019–0.10
  when it has fewer.

## 15.12 Per-pair diagnostics

![pairs](figures/inference/i15_pairs.png)

*Figure 15.13 — standardised residuals and weights of the fold-A pairs, and the influence of every
pair on the exact posterior and on the interpolation of its fold.*

* **Residuals.** Standardised residuals of the 150 pairs (five folds × 30) under the exact
  posterior have median magnitude 0.51, 90th percentile 1.67 and maximum 4.13, in bin 7 of pair 11
  of fold B. On fold A (Fig. 15.13 a) the residuals above 2.5 in magnitude sit in bins 1–4 of pairs
  4, 10, 14, 20, 24 and 30.
* **Influence.** Leaving one pair out moves a posterior-mean amplitude by at most 2.84 posterior
  s.d. (fold B, pair 11; median 0.18–0.32 s.d. per fold) and the mean PSNR of the fold's test images
  by −0.0025 to +0.010 dB.
* **The open tie hangs on single pairs.** Without pair 11 of fold B, P(bins 6, 7 tied) falls from
  0.97 to 0.13 and the MAP partition changes; without pair 16 of fold C it rises from 0.21 to 0.63.
  These are the only two of the 150 leave-one-out runs in which the MAP partition changes.

## 15.13 Synthetic image galleries

The scenarios of Sect. 15.2 test the engines on the problem the filter learner solves, but they
bypass the images. The five *synthetic folds* go through the whole pipeline — gallery, LM fits,
engine, filter, interpolation — with images whose generating process is known and reproducible
(Fig. 15.14): 26 gallery images of four procedural families and 16 test images, written to
[`data/synthetic/`](../data/synthetic/) with their generator, parameters and seed in
[`manifest.csv`](../data/synthetic/manifest.csv)
([`synthetic_images.py`](../python/dwt_hdphmm/inference/synthetic_images.py)).

* **DL** dead leaves: opaque discs with power-law radii — edges at every scale; **FN** fractal
  noise: Gaussian fields with a 1/f² spectrum, the power law of natural images; **BL** blobs:
  thresholded smooth random fields — two grey levels, curved edges; six gallery images and two new
  test instances each.
* **CH** charts: two rotated checkerboards, two sets of sine gratings, two slanted edges, a zone
  plate up to 0.30 cycles/pixel and a 24-spoke star; tested on the bundled zone plate and Siemens
  star (the test images of pilot fold S).
* **MX** mixed: all 26 gallery images; tested on the eight synthetic images of the effect gallery
  (chapter 13).

Each fold gets a gallery of 30 pairs, drawn exactly like the pilot galleries, every engine with the
pilot budget and checkpoints (`checkpoints/synthetic_folds/fold_*/`), per-image diagnostics,
200 posterior-predictive filters, and for comparison the filter learned on the natural gallery of
pilot fold S.

![synthetic data](figures/inference/i16_synthetic_data.png)

*Figure 15.14 — the synthetic image data: (a) gallery and test images of the five folds; (b) the LM
fits of the 30 pairs per fold against those of the natural galleries; (c) their precision weights.*

The LM fits of the synthetic pairs follow the natural profile: bin 3 raised to 1.27–1.33 and bin 5
lowered to 0.12–0.21 on DL, FN, BL and MX (fold means). The charts differ: their pairs scatter
widely in bins 3–5 (bin 4 at 1.13 ± 0.57, bin 5 at 0.41 ± 0.7, mean ± s.d.), and their precision
weights range over a factor of 4,100 (the mixed gallery, which contains them: 4,500), against
15–64 on DL, FN and BL.

<!-- BEGIN:inf_synthfolds -->
| Synthetic fold | exact MAP partition | P(MAP) | E[#states] | P(bins 6, 7 tied) | within TV 0.05 | their max \|ΔPSNR\| (dB) | further from their target (TV) |
|---|---|---|---|---|---|---|---|
| DL · dead leaves | 1\|2\|3\|4\|5\|6\|7 | 1.000 | 7.00 | 0.000 | 11 | 0.0001 | `beam` (0.16), `em` (BIC) (1.00), `hard-em` (ICL) (1.00) |
| FN · fractal noise | 1\|2\|3\|4\|5\|67 | 0.999 | 6.00 | 0.999 | 9 | 0.0002 | `em-k12` (1.00), `sva` (1.00), `vb` (1.00), `svi` (1.00), `memo-vb` (1.00) |
| BL · blobs | 1\|2\|3\|4\|5\|6\|7 | 1.000 | 7.00 | 0.000 | 12 | 0.0003 | `em` (BIC) (1.00), `hard-em` (ICL) (1.00) |
| CH · charts | 1\|2\|3\|4\|5\|67 | 0.828 | 5.83 | 1.000 | 3 | 0.0006 | `gibbs-ffbs` (0.83), `pgibbs` (1.00), `beam` (1.00), `em` (BIC) (1.00), `em-k12` (0.17), `hard-em` (ICL) (1.00), `sva` (1.00), `sva-exact` (0.17), `vb` (1.00), `svi` (0.24), `memo-vb` (0.76) |
| MX · mixed | 1\|2\|3\|4\|5\|67 | 0.999 | 6.00 | 0.999 | 8 | 0.0297 | `pgibbs` (0.08), `beam` (1.00), `em-k12` (1.00), `hard-em` (ICL) (1.00), `sva` (1.00), `vb` (1.00) |
<!-- END:inf_synthfolds -->

*Exact posterior of every synthetic fold and the engines within TV 0.05 of their target (with the
largest PSNR difference among them, on the fold's test images); the others with their TV.*

* **The data settle the number of states, and it depends on the images.** The exact posterior keeps
  all seven bins apart on dead leaves and blobs (P = 1.000) and ties bins 6 and 7 on fractal noise
  and the mixed gallery (P = 0.999). Only the charts leave a choice: 1|2|3|4|5|67 with probability
  0.83, 14|2|3|5|67 with 0.17.
* **The collapsed samplers reach the exact posterior on every fold** (TV of `gibbs-repo`
  0.000–0.027, `gibbs-da` 0.000–0.004, `split-merge` 0.000–0.010). On the charts `gibbs-ffbs` and `pgibbs` do not (TV
  0.83 and 1.00), nor does the beam sampler on the charts and the mixed gallery (1.00).
* **The point and variational engines repeat their fixed answers.** EM + BIC and hard EM tie bins 6
  and 7 on every fold, which is wrong on dead leaves and blobs; VB and the greedy SVA solver keep
  them apart on every fold, which is wrong on fractal noise, the charts and the mixed gallery.
  Memoized VB merges bins 1 and 2 on fractal noise (12|3|4|5|67) and bins 1 and 4 on the charts.

![synthetic folds](figures/inference/i17_synthetic_folds.png)

*Figure 15.15 — (a) TV to the exact target per engine and synthetic fold; (b) the learned filters
against the natural-gallery filter; (c) PSNR of the own-gallery filter and of the Daub-8 start
against the natural-gallery filter on every synthetic test image; (d) per-image PSNR of every
engine minus the exact posterior's.*

<!-- BEGIN:inf_synthfold_images -->
| Image (fold) | natural gallery (fold S) | own synthetic gallery | difference | Daub-8 start | posterior 5–95 % PSNR | max \|Δ\|, collapsed & exact | max \|Δ\|, point & variational | Δ beam |
|---|---|---|---|---|---|---|---|---|
| dl_test_1 (DL) | 25.299 | 25.311 | +0.012 | 24.705 | 25.309 – 25.312 | 0.0000 | 0.0049 | 0.000 |
| dl_test_2 (DL) | 24.911 | 24.920 | +0.009 | 24.326 | 24.919 – 24.921 | 0.0000 | 0.0025 | +0.001 |
| fn_test_1 (FN) | 28.524 | 28.537 | +0.013 | 28.287 | 28.536 – 28.537 | 0.0000 | 0.0066 | 0.000 |
| fn_test_2 (FN) | 29.086 | 29.095 | +0.009 | 28.854 | 29.095 – 29.096 | 0.0000 | 0.0014 | 0.000 |
| bl_test_1 (BL) | 28.782 | 28.812 | +0.030 | 28.268 | 28.807 – 28.812 | 0.0000 | 0.0227 | 0.000 |
| bl_test_2 (BL) | 29.086 | 29.116 | +0.030 | 28.543 | 29.113 – 29.118 | 0.0000 | 0.0207 | 0.000 |
| zoneplate (CH) | 10.667 | 10.679 | +0.012 | 10.591 | 10.654 – 10.694 | 0.0006 | 0.0022 | -0.027 |
| siemens (CH) | 21.952 | 21.954 | +0.002 | 21.315 | 21.869 – 21.975 | 0.0016 | 0.0291 | -0.431 |
| slanted_edge (MX) | 39.544 | 39.521 | -0.023 | 39.154 | 39.388 – 39.552 | 0.0000 | 0.1520 | -1.110 |
| gratings (MX) | 24.379 | 24.313 | -0.066 | 22.450 | 24.096 – 24.461 | 0.0000 | 0.1035 | -1.086 |
| dead_leaves (MX) | 25.858 | 25.854 | -0.004 | 25.243 | 25.796 – 25.859 | 0.0000 | 0.0538 | -0.537 |
| fractal_noise (MX) | 29.459 | 29.460 | +0.001 | 29.213 | 29.434 – 29.465 | 0.0000 | 0.0114 | -0.158 |
| checkerboard (MX) | 20.696 | 20.657 | -0.038 | 19.825 | 20.566 – 20.726 | 0.0000 | 0.1001 | -0.695 |
| phantom (MX) | 30.853 | 30.879 | +0.026 | 29.733 | 30.761 – 30.922 | 0.0001 | 0.0877 | -0.904 |
| blobs (MX) | 29.351 | 29.334 | -0.018 | 28.832 | 29.147 – 29.365 | 0.0001 | 0.2140 | -1.389 |
| document (MX) | 21.196 | 21.198 | +0.002 | 20.652 | 21.162 – 21.215 | 0.0000 | 0.0231 | -0.197 |
<!-- END:inf_synthfold_images -->

*PSNR (dB) of every synthetic test image with the filter of the natural gallery (pilot fold S) and
with the exact posterior-mean filter of its own synthetic gallery, the posterior-predictive range,
and the largest deviations of the engines from the exact filter.*

* **A gallery of the same kind of image does not help.** The filter learned on the image's own
  synthetic gallery is within −0.066 to +0.030 dB of the filter learned on natural photographs on
  every synthetic test image; over the 16 images both average 26.228 dB. The natural-gallery filter
  is 0.08 (`zoneplate`) to 1.93 dB (`gratings`) above the Daub-8 start, 0.60 dB on average. The learned filter undoes
  the bicubic degradation, which is the same for every image: the six learned responses of
  Fig. 15.15 b lie on top of each other.
* **Engines that reach their target give the same images**: within 0.002 dB of the exact filter
  on every synthetic test image. The point and variational engines stay within 0.029 dB on the
  DL, FN, BL and CH test images and reach 0.21 dB on the mixed fold (hard EM, `blobs`).
* **Small errors in dB are still outside the posterior.** On dead leaves and blobs the
  posterior-predictive 5–95 % range of PSNR is only 0.002–0.005 dB wide, and EM + BIC — which ties
  bins 6 and 7 against the data — lies outside it on all four test images; so does memoized VB on
  both fractal-noise images and hard EM on four of the eight mixed-fold images. On the mixed
  gallery the range is 0.03–0.37 dB wide.
* **The uncollapsed samplers fail where they fail on the pilot data**: `pgibbs` loses 0.47 dB on
  `siemens`, the beam sampler up to 1.39 dB on the mixed fold (`blobs`), where its posterior still
  merges bins 3 and 4.

## 15.14 Image-level error on the simulated problems

The simulated problems have a true amplitude profile, and so a *true filter*. Every engine's
posterior-mean filter and the true filter interpolate the 16 synthetic test images of Sect. 15.13
(`synthetic_images.csv`: 94 problems × 17 posteriors × 16 images); two measures follow per image:
the PSNR between the engine's output and the true filter's output — how close the engine's images
are to the images of the truth (higher is closer, identical images give ∞) — and the change in
PSNR against the HR image (ΔPSNR, engine minus true filter). The first replicate of every scenario
and size (S4: the first two draws) keeps the checkpoints of every engine
(`checkpoints/synthetic/<scenario>_J<J>_r<rep>/`), and every simulated problem — Y, W, the true
partition, amplitudes, state means and s.d., α and γ — is stored in `synthetic_problems.npz`.

![image-level error](figures/inference/i18_image_error_simulated.png)

*Figure 15.16 — (a) PSNR between each engine's output and the output of the true filter (median
over the 16 synthetic test images, then over the problems); (b, c) the same per problem against the
TV distance of the partition and against the amplitude error.*

<!-- BEGIN:inf_synthetic_images -->
| Engine | S1: PSNR to the true-filter output | S2: PSNR to the true-filter output | S3: PSNR to the true-filter output | S4: PSNR to the true-filter output | S1: ΔPSNR | S2: ΔPSNR | S3: ΔPSNR | S4: ΔPSNR |
|---|---|---|---|---|---|---|---|---|
| exact · weak limit | 46.7 | 60.3 | 54.5 | 61.1 | -0.026 | -0.004 | +0.025 | 0.000 |
| exact · HDP | 46.7 | 60.3 | 54.5 | 61.3 | -0.026 | -0.002 | +0.025 | 0.000 |
| exact · HDP, α = γ = 1 | 46.7 | 60.3 | 54.5 | 61.1 | -0.026 | -0.004 | +0.025 | 0.000 |
| `gibbs-repo` | 46.7 | 60.3 | 54.5 | 61.2 | -0.026 | -0.004 | +0.025 | 0.000 |
| `gibbs-ffbs` | 42.5 | 60.3 | 54.6 | 61.2 | -0.120 | -0.002 | +0.025 | 0.000 |
| `pgibbs` | 41.5 | 60.3 | 54.4 | 61.3 | -0.120 | -0.004 | +0.025 | 0.000 |
| `gibbs-da` | 46.7 | 60.3 | 54.6 | 61.3 | -0.026 | -0.002 | +0.025 | 0.000 |
| `beam` | 36.8 | 60.3 | 54.5 | 61.2 | -0.421 | -0.004 | +0.024 | 0.000 |
| `split-merge` | 46.7 | 60.3 | 54.4 | 61.2 | -0.026 | -0.002 | +0.025 | 0.000 |
| `em` (BIC) | 34.4 | 60.3 | 53.9 | 61.1 | -0.704 | -0.005 | +0.025 | 0.000 |
| `em-k12` | 46.7 | 55.2 | 53.6 | 57.9 | -0.026 | +0.011 | +0.015 | +0.002 |
| `hard-em` (ICL) | 34.3 | 60.3 | 53.0 | 61.1 | -0.706 | -0.005 | +0.027 | 0.000 |
| `sva` | 46.6 | 55.1 | 53.8 | 59.3 | -0.025 | -0.001 | +0.010 | 0.000 |
| `sva-exact` | 46.7 | 58.2 | 54.2 | 60.5 | -0.026 | -0.001 | +0.022 | 0.000 |
| `vb` | 46.6 | 55.1 | 53.7 | 56.8 | -0.025 | -0.001 | +0.013 | +0.001 |
| `svi` | 46.7 | 54.7 | 53.2 | 58.5 | -0.026 | -0.018 | +0.017 | 0.000 |
| `memo-vb` | 46.7 | 60.3 | 53.8 | 61.1 | -0.026 | -0.005 | +0.025 | 0.000 |
<!-- END:inf_synthetic_images -->

*Median over the problems of each scenario: PSNR (dB) between each engine's output and the true
filter's output (median over the 16 images), and ΔPSNR against the HR image (mean over the images;
engine minus true filter).*

* **Where the engines reach their target, their images are as close to the truth as the data
  allow**: the exact posteriors and the collapsed samplers give the same image error (within
  0.5 dB), 40.0, 46.9 and 50.0 dB on S1 with 2, 10 and 30 pairs, 56.5–63.5 dB on S2, 47.9–56.0 on S3
  and 61.1 on S4 (exact posterior, weak limit).
* **The image error follows the amplitudes, not the partition**: over every approximate engine and
  S1–S3 problem its Spearman correlation with the amplitude RMSE is −0.97, with the TV distance of
  the partition −0.26 (Fig. 15.16 b, c). A wrong partition costs image accuracy only through the
  amplitudes it implies.
* **Merging distinct levels costs most.** With two pairs, EM + BIC, hard EM and memoized VB merge
  levels of S1 and their images are 32.1 dB from the truth, against 40.0 dB for the exact posterior
  (EM + BIC and hard EM still 33.9 and 34.0 dB with ten pairs); over S1, EM + BIC and hard EM lose
  0.70 dB against the true filter (median over the problems), the exact posterior 0.026 dB. The beam sampler stays 3.3–14.4 dB below
  the exact posterior on S1 (36.7, 38.8 and 35.6 dB) and loses 0.42 dB.
* **Not tying costs where the truth ties.** On S2 — two blocks of four and three bins — the engines
  that keep every bin apart (EM with K = 12, greedy SVA, VB, SVI) estimate each amplitude from its
  own bin and are 4.7–6.0 dB further from the true images than the exact posterior (50.5–58.8
  against 56.5–63.5 dB).
* **ΔPSNR against the HR image measures something else.** The true filters of the scenarios are
  simulation parameters, not optimal interpolators (S1's true filter gives 26.2 dB on average, S3's
  16.3 dB), so an estimation error can raise the PSNR against the HR image — by up to 0.80 dB (VB
  on S2) — or lower it, by up to 2.32 dB (`gibbs-ffbs` on S1 with two pairs). The image-level
  accuracy of an engine is the PSNR to the true filter's output.

## 15.15 What the comparison establishes

1. **The exact posterior is cheap and settles every comparison.** Seven bins have 877 partitions;
   with α and γ integrated on a grid the posterior takes 0.3–0.4 s (0.08 s with α = γ = 1) and
   reproduces the long run of the repository's sampler in Sect. 10.6 (fold A: P(tie) 0.963 against
   0.964, amplitudes equal to four decimals, Sect. 14.2.2). The MATLAB port reproduces it within
   10⁻⁹–10⁻¹¹ (EM within 10⁻⁸).
2. **The repository's sampler is accurate for this problem**: TV 0.002–0.032 to the exact weak-limit
   posterior on the five folds and medians of 0.001, 0.010 and 0.022 on S1, S2 and S3, with
   R̂ ≤ 1.003 in four chains. Collapsing the emissions is what makes it work; the uncollapsed
   samplers (FFBS, particle Gibbs, beam) need tens to thousands of sweeps to open the states the
   data need.
3. **For the interpolation the engines are interchangeable once they reach their target**: within
   0.002 dB on every test image. The point estimates and variational engines stay within 0.021 dB,
   and each of their PSNR values lies inside the 5–95 % range of PSNR under the exact posterior. The
   beam sampler, still merging states, loses up to 0.56 dB.
4. **The engines differ in what they say about uncertainty and model size.** Only the exact
   posteriors and the collapsed samplers report the open tie on fold C (P between 0.09 and 0.25); EM,
   hard EM, SVA and the three variational engines commit to one partition on every fold, and which
   one depends on the method. On prior draws the intervals of the exact posterior and of the samplers
   cover close to their nominal level (0.49–0.50 and 0.86–0.87 for 0.5 and 0.9); those of the point
   estimates have zero width.
5. **Model choice by a criterion or a bound fails with small galleries**: with 1–4 pairs EM + BIC and
   memoized VB fall back to two or three states and lose up to 1.07 dB, while the exact posterior
   keeps 4.4–5.6 states on average. VB ends with the number of states it starts with.
6. **EM returns one parameter set, not a posterior.** With K = 12 and no criterion it keeps the seven
   bins apart on every fold, recovers S1 (median TV 0.001) and misses S2 and S3 (TV 1.0); with BIC
   it chooses K = 6 on every fold and too few states with small galleries. Small-variance asymptotics
   gives a fast single answer whose quality depends on λ₂ and on the optimiser: the greedy moves of
   the paper never merge states, and the global minimum of the same objective follows the exact MAP
   partition only over part of the λ₂ path.
7. **Synthetic images confirm the pilot results and add one.** On five galleries of procedural
   images the collapsed samplers again reach the exact posterior and the engines that reach their
   target give the same images within 0.002 dB; the number of states the data support depends on
   the image family (seven on dead leaves and blobs, six on fractal noise). A gallery of the same
   kind of image is not better than a gallery of photographs: the learned filter undoes the
   degradation, not the image content. On the simulated problems an engine's image-level error
   follows its amplitude error (ρ = −0.97), not its partition error (ρ = −0.26).

## 15.16 Reproduction

```bash
python python/scripts/run_inference.py all        # results/inference/ (about 50 min on two cores)
python python/scripts/figures_inference.py        # docs/figures/inference/*.png
python python/scripts/make_tables.py              # the tables of this chapter
```

Single studies: `run_inference.py problems | pilot | bank | synthfolds | synthetic | mixing | sva | pairs |
vbinit`. `pilot`, `synthfolds` and `synthetic` write the checkpoints of every engine to
`results/inference/checkpoints/fold_*/`, `synthetic_folds/fold_*/` and
`synthetic/<scenario>_J<J>_r<rep>/`; the synthetic images are written by
`python python/scripts/prepare_test_images.py --synthetic-only` (and drawn from their seeds when
missing).
MATLAB: `demo_inference_engines` reproduces the exact posterior, EM + BIC and the SVA minimum of
fold A ([chapter 8](08_matlab_guide.md)).
