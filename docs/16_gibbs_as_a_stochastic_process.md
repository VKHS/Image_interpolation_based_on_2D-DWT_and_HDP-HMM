# 16. Gibbs sampling as a stochastic process

A Gibbs sampler is a Markov chain whose stationary law is the posterior. [Chapter 10](10_gibbs_sampling.md)
and [chapter 15](15_inference_comparison.md) looked at what the samplers return; this chapter looks at
the process itself: how fast it forgets its start, where it gets stuck, how large the error of its
averages is, and what happens when it is cooled down to an optimiser. For the filter learner the chain
lives on the 877 partitions of the seven frequency bins, so its transition matrix is written down and
these questions are answered by linear algebra. For longer sequences six samplers of the HDP-HMM are
validated against exact laws and then timed on their way out of a wrong mode.

[Chapter 17](17_gibbs_against_em.md) puts EM beside the sampler on twelve synthetic processes, and
[chapter 18](18_wavelet_trees_and_images.md) takes both to wavelet trees, photographs and small galleries.

Every number is measured: it comes from `results/stochastic/*.csv` and `*.npz`, written by
[`run_stochastic.py`](../python/scripts/run_stochastic.py). The figures are drawn by
[`figures_stochastic.py`](../python/scripts/figures_stochastic.py), the tables are filled by
[`make_tables.py`](../python/scripts/make_tables.py), and the code is the package
[`dwt_hdphmm.stochastic`](../python/dwt_hdphmm/stochastic).

---

## 16.1 The study in seven stages

![The seven stages](diagrams/stochastic_study.png)

The study climbs from systems whose answer is known exactly to images:

* **Stage 0** checks every sampler against exact laws.
* **Stage 1** treats the sampler of the filter learner as a finite Markov chain (Sects. 16.4–16.7).
* **Stage 2** compares Gibbs sampling and EM on the same recursion: near the solution, far from it, and
  out of a wrong mode (Sects. 16.8, 17.2, 17.3).
* **Stages 3 and 4** score both on twelve synthetic processes with known likelihood, and along the axes
  data length, persistence and distance of the states (Sects. 17.4–17.9).
* **Stages 5 and 6** move to hidden Markov trees of wavelet coefficients: synthetic trees with known
  states and gains, 42 test images, and a hundred small galleries (chapter 18).

All random numbers come from one generator with one stream per data set and per chain, and the numerical
kernel gives bit-identical results for every compiler and optimisation level, so each stage can be
repeated alone and reproduces its file ([chapter 19](19_reproducibility.md)). `python python/scripts/run_stochastic.py all` runs
everything (about seven hours on two cores), `--quick` runs a smoke test in minutes.

## 16.2 One model, one recursion, six samplers

**The model.** All experiments of chapters 16–18 use one model class, a hidden Markov model on a
*forest*. Every node $`i`$ has a parent $`\mathrm{pa}(i)`$ or is a root, carries a hidden state $`z_i`$
and emits an observation:

```math
z_{\mathrm{root}} \sim \pi_0, \qquad z_i \mid z_{\mathrm{pa}(i)} = j \;\sim\; \Pi_j, \qquad
y_i \mid z_i = k \;\sim\; \mathcal N(\mu_k, \sigma_k^2).
```

A sequence is a forest in which every node has one child. A wavelet quad-tree is a forest in which it
has four; its leaves carry regression pairs $`w \sim \mathcal N(a_k t, s_k^2)`$, the inter-scale
model of the method (chapter 18).

**The recursion.** One upward pass, from the children to the parents, collects everything the data
below a node say about its state:

```math
B_i(k) \;=\; p(y_i \mid z_i = k) \prod_{c \,\in\, \mathrm{children}(i)} \; \sum_l \Pi_{kl}\, B_c(l).
```

At the roots it yields the likelihood $`p(y \mid \theta) = \prod_{\mathrm{roots}} \sum_k \pi_{0k} B_i(k)`$.
On the way down a sampler draws $`z_i`$ from $`P(z_i = k \mid z_{\mathrm{pa}(i)} = j, y) \propto \Pi_{jk} B_i(k)`$,
which is an exact joint draw of all states. EM uses the same pass and averages instead
([Sect. 17.1](17_gibbs_against_em.md#171-one-upward-pass-four-ways-down)).

**The prior.** The number of states is left open by the hierarchical Dirichlet process of
[chapter 11](11_dirichlet_processes.md): global weights $`\beta \sim \mathrm{Dir}(\gamma/K, \dots, \gamma/K)`$
and rows $`\Pi_j \sim \mathrm{Dir}\big(S\,[(1-\rho)\beta + \rho\,\delta_j]\big)`$ with total concentration
$`S = \alpha + \kappa`$ and self-transition bias $`\rho = \kappa/(\alpha+\kappa)`$ (zero except in the sticky
model).

![One sweep of the sampler family](diagrams/sampler_family.png)

| Sampler | States | Everything else | Target |
|---|---|---|---|
| **blocked** | all at once, upward pass and downward draw | tables, concentrations, β, rows, emissions drawn | weak limit, K states |
| **single-site** | one node at a time given its neighbours | as blocked | weak limit, K states |
| **sticky** | as blocked | with the self-transition bias ρ and its override variables | sticky weak limit |
| **finite** | as blocked | rows from a symmetric Dirichlet(1), no HDP | Bayesian HMM with K states |
| **direct assignment** | one node at a time, on sequences | rows and emissions integrated out, new states broken off β | exact HDP |
| **beam** | blocked, on the finitely many moves above random slices | as blocked, sticks broken when needed | exact HDP |

They share one C kernel ([`_kernel.c`](../python/dwt_hdphmm/stochastic/_kernel.c)), which is compiled on
first use. The sweep is also written out in plain NumPy
([`reference.py`](../python/dwt_hdphmm/stochastic/reference.py)) and in MATLAB
([`dh_forest_gibbs.m`](../matlab/inference/dh_forest_gibbs.m)); with the portable generator of the
repository all three visit the same states, sweep by sweep.

## 16.3 Are the samplers right?

![Validation](figures/stochastic/s01_validation.png)

*Figure 16.1 — the samplers against exact laws.* (a, b) On forests of seven nodes the posterior over all
877 partitions of the nodes is computed by enumeration, with the concentrations integrated on a grid
(for the sticky model they are fixed). (c, d) Simulation-based calibration: parameters, states and data
are drawn from the prior, the sampler runs on the data, and the rank of the true value among its posterior
draws must be uniform (Talts et al. 2018). Each row of (c) is a histogram of 2,000 ranks among 19 draws that lie 100 sweeps
apart; the last eight rows repeat the beam sampler with 1,000 replicates and 1,000 sweeps between the draws.

<!-- BEGIN:st_validation -->
| Sampler | target | TV to the exact law | TV of as many independent draws | E[states], sampled − exact | largest \|z\| | calibration tests | smallest p-value, draws 20 / 100 / 1,000 sweeps apart |
|---|---|---|---|---|---|---|---|
| blocked | weak limit | 0.010 / 0.006 / 0.008 | 0.006 / 0.005 / 0.005 | −0.0096 / +0.0033 / +0.0029 | 1.5 | 8 | 0.044 / 0.064 / — |
| single-site | weak limit | 0.008 / 0.009 / 0.010 | 0.006 / 0.005 / 0.005 | +0.0014 / +0.0057 / +0.0076 | 1.5 | 8 | 0.004 / 0.009 / — |
| sticky | sticky weak limit | 0.007 / 0.005 / 0.005 | 0.006 / 0.005 / 0.005 | +0.0001 / −0.0004 / −0.0010 | 0.7 | 10 | 0.053 / 0.030 / — |
| direct assignment | exact HDP | 0.007 / 0.005 | 0.006 / 0.004 | +0.0015 / −0.0015 | 0.5 | 4 | 0.027 / 0.064 / — |
| beam | exact HDP | 0.013 / 0.010 / 0.011 | 0.006 / 0.004 / 0.006 | +0.0075 / +0.0043 / +0.0113 | 1.5 | 8 | 3 · 10⁻⁷ / 6 · 10⁻⁵ / 0.003 |
<!-- END:st_validation -->

**Against the exact law.** A million sweeps visit the 877 partitions with the right frequencies: the distance to the
exact law is 0.005–0.013 in total variation, where as many independent draws would leave 0.004–0.006, and the mean number of
states lies within 1.6 standard errors in all 14 cases. The memory of the samplers makes up the difference. On these small
problems the autocorrelation time is 4–6 sweeps for the sticky sampler with fixed concentrations, 9–11 for direct
assignment, 20–46 for blocked and single-site updates and 44–58 for the beam sampler.

**Calibration.** For four of the five samplers the ranks are uniform when the draws lie 100 sweeps apart: the smallest of
30 p-values is 0.009. The beam sampler fails (p = 6 · 10⁻⁵). Its ranks pile up at both ends, which is the mark of draws that are still
correlated, but it could also be the mark of a wrong sampler, so two longer runs decide:

* With 1,000 sweeps between the draws the ends are level. The smallest of eight p-values is 0.003, from one class of an
  otherwise flat histogram; the next is 0.07.
* Forty runs of a million sweeps each give 2.8889 ± 0.0014 states against 2.8890 from the exact law and a share of 0.4257 ± 0.0004 neighbours
  in the same state against 0.4259. An error of 0.3 % would have shown.

The beam sampler is right and slow. In every sweep its slice variables close most of the transitions, and a state that is
reached through a small probability has to wait for a small slice.

**A lesson for reading such tests.** With draws 20 sweeps apart, nothing unusual for a calibration run, the beam sampler fails at
p = 3 · 10⁻⁷ and the single-site sampler at 0.004. A rank test of a Markov chain tests the sampler and the spacing
of the draws together. Figure 16.1d therefore judges every sampler at a spacing that is long against its memory. There
the 38 p-values are as good as uniform (Kolmogorov–Smirnov test: p = 0.46), with 20 sweeps they are not (0.02).

## 16.4 The filter learner's sampler written down

![Exact chain analysis](diagrams/exact_chain.png)

With the transition rows, the global weights, the emissions and the concentrations integrated out, the
state of the filter learner's sampler is the partition $`x`$ of the seven frequency bins into blocks of
equal amplitude, one of $`\mathrm{Bell}(7) = 877`$. Its posterior $`\pi(x)`$ is known exactly
([Sect. 14.2](14_inference_engines.md#142-the-exact-posterior)). Updating bin $`t`$ redraws its block given the other
six bins. On the partitions this is the matrix

```math
P_t(x, y) \;=\; \frac{\pi(y)}{\sum_{y' \in N_t(x)} \pi(y')} \quad \text{for } y \in N_t(x),
```

where $`N_t(x)`$ holds the partitions that agree with $`x`$ on the other bins. One sweep is the product
$`K = P_1 P_2 \cdots P_7`$. From $`K`$ follow

* the **relaxation time** $`1/(1-|\lambda_2|)`$, from the second eigenvalue: the number of sweeps after
  which the memory of the start has decayed by a factor $`e`$;
* the **distance** $`\lVert K^s(x,\cdot) - \pi \rVert_{\mathrm{TV}}`$ after $`s`$ sweeps from any start, and the
  mixing time, the first $`s`$ at which the worst start is within a given distance;
* **hitting times**, the expected number of sweeps until a set of partitions is entered, from the linear
  system $`(I - K_{\bar A \bar A})\,h = 1`$;
* the **variance of averages**, from the Poisson equation (Sect. 16.6).

![The probability of 877 groupings flows from any start to the exact posterior](motion/partition_flow.gif)

*Moving figure: the law of the chain, update by update, for the first pair of fold A. Every square is a partition, sorted by the number of blocks and by its
posterior probability; the scale is logarithmic.*

![The partition chain](figures/stochastic/s02_partition_chain.png)

*Figure 16.2 — the chain on 877 partitions.* (a) Transition matrix among the most probable partitions of
a small gallery. (b) Spectrum of the reversible version, seven updates of randomly chosen bins. (c)
Distance to the posterior sweep by sweep: lines, exact chain; marks, 4,000 runs of the repository's own
sampler. (d) Relaxation time against the size of the gallery (marks: mean, bars: range of six simulated
problems).

<!-- BEGIN:st_chain -->
| Problems | J | number | effective partitions | λ₂ of a sweep | with split–merge | sweeps to 1 % distance | expected sweeps to the best partition, worst start | local maxima |
|---|---|---|---|---|---|---|---|---|
| folds A–D, S | 30 | 5 | 1.15 (1.08–1.67) | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 1 (1–1) | 1.0 (1.0–1.3) | 1 (1–1) |
| fold A, first pairs | 1 | 1 | 9.17 | 0.204 | 0.190 | 6 | 5.7 | 1 |
| fold A, first pairs | 2 | 1 | 3.12 | 0.042 | 0.036 | 4 | 2.7 | 1 |
| fold A, first pairs | 4 | 1 | 6.76 | 0.403 | 0.383 | 5 | 4.0 | 1 |
| fold A, first pairs | 8 | 1 | 1.22 | 0.000 | 0.000 | 1 | 1.1 | 1 |
| fold A, first pairs | 16 | 1 | 1.04 | 0.000 | 0.000 | 1 | 1.0 | 1 |
| S1, six levels | 2 | 6 | 3.23 (1.16–8.06) | 0.181 (0.032–0.658) | 0.161 (0.020–0.610) | 4 (3–12) | 3.2 (2.2–5.4) | 1 (1–2) |
| S1, six levels | 10 | 6 | 1.01 (1.00–1.24) | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 1 (1–2) | 1.0 (1.0–1.1) | 1 (1–1) |
| S1, six levels | 30 | 6 | 1.00 (1.00–1.00) | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 1 (1–1) | 1.0 (1.0–1.0) | 1 (1–1) |
| S2, two levels | 2 | 6 | 1.42 (1.26–4.21) | 0.308 (0.224–0.476) | 0.173 (0.137–0.241) | 5 (4–7) | 2.1 (1.9–3.3) | 1 (1–2) |
| S2, two levels | 10 | 6 | 1.19 (1.09–1.25) | 0.230 (0.114–0.697) | 0.127 (0.076–0.364) | 4 (3–13) | 1.9 (1.7–3.8) | 1 (1–2) |
| S2, two levels | 30 | 6 | 1.05 (1.03–1.06) | 0.251 (0.173–0.331) | 0.140 (0.098–0.178) | 4 (4–5) | 1.9 (1.7–2.1) | 1 (1–1) |
| S3, close levels | 2 | 6 | 2.62 (1.58–11.84) | 0.633 (0.379–0.935) | 0.301 (0.123–0.697) | 14 (6–68) | 5.7 (3.2–20.6) | 2 (1–4) |
| S3, close levels | 10 | 6 | 2.40 (1.63–2.99) | 0.385 (0.210–0.581) | 0.195 (0.087–0.270) | 6 (5–10) | 2.8 (2.3–4.0) | 2 (1–2) |
| S3, close levels | 30 | 6 | 1.45 (1.08–3.93) | 0.267 (0.173–0.447) | 0.109 (0.095–0.205) | 6 (4–7) | 2.6 (2.1–4.2) | 1 (1–1) |
<!-- END:st_chain -->

* **On the galleries of the method one sweep is one independent draw.** With 30 pairs every fold has a
  posterior that is concentrated up to one tie (bins 6 and 7). After one sweep of the collapsed chain the
  distance to the posterior is zero to machine precision, whatever the start: a sweep forgets the one
  before.
* **Conditioning on what could be integrated out costs an order of magnitude.** The repository's
  sampler integrates the emissions but draws $`\Pi`$, $`\beta`$, $`\alpha`$ and $`\gamma`$ and conditions the next
  partition on them. From the two-state seed its distance on fold C is 0.225 after one sweep, 0.108
  after five and 0.040 after ten; the collapsed chain is exact after one. On S3 with two pairs it is
  0.233 after fifteen sweeps against 0.003. This is the ordering of Liu, Wong and Kong (1994) in
  numbers. The method runs 100 sweeps after every pair and 1,000 at the end, far beyond these times.
* **Less data does not always mean faster mixing.** The slowest chains are those of small, ambiguous
  galleries: relaxation times of up to 15 sweeps for S3 with two pairs, where the posterior has up to
  four local maxima, against at most 3.3 for S1 and S2.
* A systematic sweep is not reversible — up to 60 % of its stationary flux between partitions is not
  balanced by the reverse flux — and it is faster than seven random updates in every problem.

## 16.5 Where the sampler is slow: two explanations of equal weight

A single-site sampler moves one bin at a time. To see when this is a problem, bins 1–4 are placed at one
level and bins 5–7 at a second one, δ away, with residuals of fixed spread, and the exact chain is
computed for 81 distances δ and 15 gallery sizes J.

![One frequency at a time the sampler stays in a valley for hundreds of sweeps; split and merge moves jump over the ridge](motion/two_valleys.gif)

*Moving figure: J = 30 on the line of equal probability. The height of the ridge is $`-\log_{10}`$ of the probability along the path that takes bins 7, 6 and 5 across. Right: three
split–merge moves after every sweep.*

![Coexistence](figures/stochastic/s03_coexistence.png)

*Figure 16.3 — relaxation time where one level and two levels compete.* (a, b) Relaxation time of the
exact chain; the orange line marks equal probability of "one level" and "two levels". (c) Along this
line. (d, e) One long run on the line, J = 30. (f) Posterior probability along the path that takes the
bins across one by one.

* Along the line of equal probability the relaxation time grows from 171 sweeps (J = 3) to 5,854 (J =
  500), as $`J^{0.77}`$ from 30 pairs on. More data make the two explanations sharper, not the
  sampler faster.
* The reason is a barrier. Both ends of the path are equally probable, but the first bin that leaves its
  block passes through a partition of probability $`3\cdot10^{-4}`$ (J = 4) to $`10^{-5}`$ (J = 500). The
  chain sits in one mode for hundreds of sweeps and then changes over within one or two: it is
  *metastable*. In the run of (d) the number of levels changes 16 times in 12,000 sweeps.
* Moves that split or merge whole blocks (Jain and Neal 2004) go around the barrier. Three of them per
  sweep bring the relaxation time to 8–9 sweeps for every J, and the number of changes in (e) to 751.
* The region is narrow. At J = 30 the relaxation time exceeds 40 sweeps only for distances between about
  0.6 and 1.2 residual standard deviations. The five folds of the method are far away from it.

The practical point: a chain that keeps its number of states for a thousand sweeps has not shown that it
has converged. Several starts, or split–merge moves, are the test.

## 16.6 The error bar of a run

The average of a function $`f`$ over $`n`$ sweeps obeys a central limit theorem,
$`\sqrt n\,(\bar f_n - \pi f) \to \mathcal N(0, v_f)`$, with

```math
v_f \;=\; \mathrm{Var}_\pi(f)\,\Big(1 + 2\sum_{s \ge 1} \rho_f(s)\Big) \;=\; 2\langle f_c, g\rangle_\pi - \langle f_c, f_c\rangle_\pi,
\qquad (I - K)\,g = f_c = f - \pi f .
```

The bracket is the integrated autocorrelation time. In practice it is estimated from the run itself; here
the exact value is available, and 4,000 independent runs of 2,000 sweeps on the ambiguous S3 problem show
what the estimate is worth.

![Error bars](figures/stochastic/s04_error_bars.png)

*Figure 16.4 — the central limit theorem of the sampler.* (a) Standardised averages of 4,000 runs. (b)
Exact autocorrelation functions. (c) Autocorrelation times estimated from single runs.

The exact variance is right: the standardised averages have standard deviation 1.00 and 1.01. The
estimated one is smaller. For the number of states (exact time 4.59) the median estimate is 4.35 and
the 95 % intervals contain the truth in 93.5 % of the runs. For "bins 3 and 4 share a state", which is
false in only 0.7 % of the sweeps, the median estimate is 1.94 instead of 2.37 and the coverage falls to
87.5 %: a run that has seen few of the rare excursions also underestimates how long they last. Error
bars of probabilities close to 0 or 1 deserve a longer run than their size suggests.

## 16.7 Temperature: from the prior to coordinate ascent

Raising the likelihood to a power $`b`$ interpolates between the prior ($`b = 0`$), the posterior ($`b = 1`$)
and its maximum ($`b \to \infty`$). At the cold end every update takes the best block: the Gibbs sampler
becomes coordinate ascent, a relative of hard EM. With the exact chain the whole range can be computed,
including the success probability of simulated annealing (Kirkpatrick et al. 1983), as a product of the
transition matrices along the cooling schedule.

![Temperature](figures/stochastic/s05_temperature.png)

*Figure 16.5 — temperature.* (a) Effective number of partitions (exponential of the entropy). (b)
Relaxation time. (c, d) Exact probability of *not* finding the most probable partition with a budget of n
sweeps, from a uniformly random start: coordinate ascent with restarts, the sampler at temperature 1
(best state it has visited), and annealing with a geometric schedule (posterior to the power 0.1 → 20).

* Where the posterior has a single maximum (fold A, four pairs) cooling speeds the chain up. Where it has
  four (S3, two pairs) the relaxation time explodes, from 2.8 sweeps at $`b = 1`$ to 4,273 at $`b = 4`$: the
  chain freezes in the maximum it happens to be in.
* **With low barriers noise helps the search.** On S3 coordinate ascent finds the best partition from 32 %
  of the starts. The sampler at temperature 1 has visited it with probability 0.95 after ten sweeps,
  restarts of coordinate ascent need twenty for the same, annealing thirty.
* **With one deep trap restarts win.** For two levels 0.9 s.d. apart coordinate ascent succeeds from 90 %
  of the starts, so ten sweeps with restarts fail with probability $`2\cdot10^{-5}`$. The sampler falls into
  the wrong mode with probability 0.02 and leaves it with a relaxation time of 430 sweeps; annealing
  freezes into it more often, with 5–100 sweeps in 6–8 % of the runs.

## 16.8 Escape from a wrong mode

On sequences the state space is too large for a matrix, so the question of Sect. 16.5 is put to many
chains instead. The data are the four-state sequences of [Sect. 10.5](10_gibbs_sampling.md) (3,000
observations, neighbouring means 3 s.d. apart). Every chain starts with all observations in *one* state and
has room for twelve; the sweeps are counted until the segmentation error falls below 5 %.

![Escape](figures/stochastic/s06_escape.png)

*Figure 16.6 — escape from the one-state start.* (a) Share of chains that have not found the four states yet.
(b) Median and quartiles of the computing time. (c) One chain of the blocked sampler of median length: colour =
mean of the sampled state of each of 300 observations; the strip on the left shows the truth. (d) Time spent
in the two intermediate arrangements by a thousand chains (124|3 = the true states 1, 2 and 4 share a sampled
state).

<!-- BEGIN:st_escape -->
| Sampler | chains | solved | median sweeps | 90 % of the chains within | median time (s) |
|---|---|---|---|---|---|
| sticky | 1000 | 100.0 % | 50 | 84 | 0.023 |
| blocked | 1000 | 100.0 % | 107 | 259 | 0.050 |
| blocked, annealed | 400 | 100.0 % | 280 | 493 | 0.267 |
| direct assignment | 400 | 100.0 % | 457 | 835 | 0.306 |
| single-site | 300 | 100.0 % | 794 | 1,903 | 0.470 |
| beam | 300 | 98.7 % | 2,330 | 5,800 | 2.015 |
| blocked, 7 tempered replicas | 200 | 100.0 % | 90 | 186 | 1.074 |
| blocked, 4 tempered replicas | 200 | 100.0 % | 103 | 212 | 0.710 |
<!-- END:st_escape -->

* **The way out is a cascade.** 993 of the 1,000 blocked chains pass through the same arrangements in the
  same order. After one sweep a narrow state has settled on group 3, the one closest to the overall mean,
  while a wide state holds the other three (124|3). After 20 sweeps on average group 4 separates (12|3|4),
  and after another 116 the last two groups.
* **The last step is a chance event.** Its waiting time is close to exponential (mean 116, s.d. 109): once
  the arrangement has settled, about 1 % of the remaining chains leave it in every sweep, no matter how long
  they have been there. A sweep succeeds when an empty state happens to be drawn with a mean, a spread and
  transition rows that let it take over a stretch of the merged group. A chain that shows a stable trace
  for a hundred sweeps is therefore no evidence of convergence.
* **A prior that knows about persistence makes the event likely.** In the sticky model a state that is
  entered keeps the path for a while, so a new state wins a whole stretch at once. The last step takes 36
  sweeps instead of 116, the median escape 50 instead of 107.
* **Moving one observation at a time is slower.** Direct assignment and single-site updates need 457 and
  794 sweeps, although the first integrates the rows and the emissions out: a new state has to grow from one
  observation while the transitions into and out of it are still improbable. The beam sampler, which opens
  states only below its slices, needs 2,330, and 4 of its 300 chains are not done after 12,000.
* **Temperature does not pay here.** Annealing (power 0.02, raised by 3 % per sweep, 1 after 133 sweeps)
  delays the escape to 280 sweeps: what the hot chain finds is not kept. Tempered replicas save sweeps (103
  and 90) but each of their sweeps is four or seven. With 3,000 observations neighbouring temperatures hardly
  share configurations: in 90 % and 79 % of the runs at least one pair of neighbours never exchanged.

## 16.9 What the chapter says

* **For the method the sampler is not the bottleneck.** On a gallery of 30 pairs one sweep of the collapsed chain
  is an independent draw from the posterior. The repository's sampler, which also draws the transition rows and the
  weights, is within 0.04 of it after ten sweeps, and it runs a thousand.
* **A Gibbs sampler is slow where two explanations are equally good, and more data make it slower.** Along the line of
  equal probability the relaxation time grows from 171 sweeps with 3 pairs to 5,854 with 500. Moves that split and merge
  whole blocks go around the barrier in 8–9 sweeps.
* **A stable trace is no proof.** The last step out of a merged mode is a chance event with an exponential waiting time
  of 116 sweeps, and error bars that a run estimates from itself cover 93.5 % and 87.5 % instead of 95 %. Several
  chains from different starts are the test; `GibbsHMM` ([Sect. 7.3](07_python_guide.md#73-library)) starts half of its chains from
  clusters and half from one state, and says which of them were stuck.
* **What a sweep can change decides how fast a sampler leaves a wrong mode.** Against the blocked sampler, a prior that expects
  persistence halves the escape time, moving one observation at a time multiplies it by four to seven, and opening states
  only below random slices by twenty-two.
* **Temperature did not pay on any problem of this chapter.** Annealing was never the best way to the most probable
  partition, and tempered replicas saved sweeps but not computing time.

## References

* Geman, S. and Geman, D. (1984). Stochastic relaxation, Gibbs distributions, and the Bayesian restoration of images. *IEEE TPAMI* 6(6), 721–741.
* Jain, S. and Neal, R. M. (2004). A split-merge Markov chain Monte Carlo procedure for the Dirichlet process mixture model. *J. Comput. Graph. Stat.* 13(1), 158–182. [doi:10.1198/1061860043001](https://doi.org/10.1198/1061860043001)
* Kirkpatrick, S., Gelatt, C. D. and Vecchi, M. P. (1983). Optimization by simulated annealing. *Science* 220, 671–680. [doi:10.1126/science.220.4598.671](https://doi.org/10.1126/science.220.4598.671)
* Levin, D. A., Peres, Y. and Wilmer, E. L. (2009). *Markov Chains and Mixing Times*. American Mathematical Society. [doi:10.1090/mbk/058](https://doi.org/10.1090/mbk/058)
* Liu, J. S., Wong, W. H. and Kong, A. (1994). Covariance structure of the Gibbs sampler with applications to the comparisons of estimators and augmentation schemes. *Biometrika* 81(1), 27–40. [doi:10.1093/biomet/81.1.27](https://doi.org/10.1093/biomet/81.1.27)
* Fox, E. B., Sudderth, E. B., Jordan, M. I. and Willsky, A. S. (2011). A sticky HDP-HMM with application to speaker diarization. *Ann. Appl. Stat.* 5(2A), 1020–1056. [doi:10.1214/10-AOAS395](https://doi.org/10.1214/10-AOAS395)
* Swendsen, R. H. and Wang, J.-S. (1986). Replica Monte Carlo simulation of spin-glasses. *Phys. Rev. Lett.* 57, 2607–2609. [doi:10.1103/PhysRevLett.57.2607](https://doi.org/10.1103/PhysRevLett.57.2607)
* Talts, S., Betancourt, M., Simpson, D., Vehtari, A. and Gelman, A. (2018). Validating Bayesian inference algorithms with simulation-based calibration. [arXiv:1804.06788](https://arxiv.org/abs/1804.06788)
* Teh, Y. W., Jordan, M. I., Beal, M. J. and Blei, D. M. (2006). Hierarchical Dirichlet processes. *JASA* 101(476), 1566–1581. [doi:10.1198/016214506000000302](https://doi.org/10.1198/016214506000000302)
* Van Gael, J., Saatci, Y., Teh, Y. W. and Ghahramani, Z. (2008). Beam sampling for the infinite hidden Markov model. *ICML*, 1088–1095. [doi:10.1145/1390156.1390293](https://doi.org/10.1145/1390156.1390293)
