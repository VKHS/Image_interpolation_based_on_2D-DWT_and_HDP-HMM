# 17. Gibbs sampling against EM

EM and Gibbs sampling run the same recursion over the data and differ only in what they do with it:
EM averages over the hidden states and moves to the best parameters, Gibbs draws both. This chapter
compares them as stochastic and deterministic processes — near the solution, where one matrix governs
both; far from it, where the start decides — and as learners, on twelve synthetic processes whose
likelihood is known exactly. Every learner sees the same data, uses the same emission prior, and is
scored on new sequences against the process that generated them.

[Chapter 16](16_gibbs_as_a_stochastic_process.md) introduced the model, the samplers and the staged
study; [chapter 18](18_wavelet_trees_and_images.md) repeats the comparison on wavelet trees and images.
Numbers: `results/stochastic/*.csv`; code: [`dwt_hdphmm.stochastic`](../python/dwt_hdphmm/stochastic),
[`run_stochastic.py`](../python/scripts/run_stochastic.py),
[`figures_stochastic.py`](../python/scripts/figures_stochastic.py).

---

## 17.1 One upward pass, four ways down

![One pass, four ways down](diagrams/one_pass_four_ways.png)

![Messages climb a small tree; then Gibbs sampling draws, EM averages and hard EM decides](motion/up_and_down.gif)

*Moving figure: a tree of seven nodes with two states. The shares on the way up count what lies below a node; on the way down EM keeps the marginals given the whole tree. Hard EM
takes the most probable configuration as a whole, so a single node (here the one in the middle on the right) can be in a state that is not its own most probable one.*

After the upward pass of [Sect. 16.2](16_gibbs_as_a_stochastic_process.md#162-one-model-one-recursion-six-samplers)
the four algorithms part:

| Algorithm | Way down | Parameters | As a process | Result |
|---|---|---|---|---|
| **Gibbs sampling** | draw $`z`$ | draw $`\theta`$ given $`z`$ | Markov chain on $`(z, \theta)`$, stationary law = posterior | average over draws |
| **stochastic EM** | draw $`z`$ | mode of $`\theta`$ given $`z`$ | Markov chain on $`\theta`$ around a mode (Nielsen 2000) | best iterate, then EM |
| **EM** | expected counts | mode of $`\mathbb E[\log p(y, z \mid \theta)]`$ | deterministic map, monotone in $`p(\theta \mid y)`$ | a local maximum |
| **hard EM** | most probable $`z`$ | mode of $`\theta`$ given $`z`$ | deterministic, stops after finitely many steps | a configuration |

All four work on the same posterior: a flat Dirichlet(1) prior for $`\pi_0`$ and the rows of $`\Pi`$, and a
normal-inverse-gamma prior for $`(\mu_k, \sigma_k^2)`$ centred at the mean of the data with prior variance one
tenth of theirs. The Gibbs sampler with the true number of states draws from it. EM needs a point estimate of
the rows from the expected counts $`n_{jk}`$, and there are two natural ones: the mode
$`n_{jk} / \sum_l n_{jl}`$, which is maximum likelihood and the textbook choice, and the mean
$`(n_{jk}+1) / \sum_l (n_{jl}+1)`$, called *counts + 1* below. They differ wherever a transition has not been
seen: the first rules it out, the second does not. Sect. 17.6 shows how much of the difference between EM and
the sampler hangs on this choice. The nonparametric samplers and EM with BIC add the choice of the number of
states.

EM restarts ten times from random centres (k-means++ seeds, transition rows half diagonal and half random)
and keeps the best; the number of states is raised until BIC — ICL for hard EM — has not improved for
three values. The samplers run 2,000 sweeps, discard 1,000 and keep every tenth.

## 17.2 Near the solution: one matrix for both

Close to a maximum $`\theta^\ast`$ the EM map is linear,
$`\theta_{s+1} - \theta^\ast \approx J\,(\theta_s - \theta^\ast)`$, with the rate matrix

```math
J \;=\; I - I_{\mathrm{com}}^{-1} I_{\mathrm{obs}} \;=\; I_{\mathrm{com}}^{-1} I_{\mathrm{mis}},
```

the share of the complete-data information that is missing because the states are hidden (Dempster et al.
1977, Louis 1982). The Gibbs sampler that alternates $`z \mid \theta`$ and $`\theta \mid z`$ takes the same
step on average and adds noise: in the Gaussian approximation
$`\mathbb E[\theta_{s+1} \mid \theta_s] = \theta^\ast + J(\theta_s - \theta^\ast)`$, so the lag-one matrix of the
chain has the eigenvalues of $`J`$ (Sahu and Roberts 1999). Its largest eigenvalue $`\lambda`$ sets the
speed of both: EM needs $`\ln 10 / \ln(1/\lambda)`$ passes for one more decimal digit, the sampler
$`(1+\lambda)/(1-\lambda)`$ sweeps for one more independent draw.

![Rates](figures/stochastic/s07_rates.png)

*Figure 17.1 — the rate of EM and the autocorrelation of Gibbs, measured separately.* 24 problems with two
states, 10,000 observations each: three self-transition probabilities, eight distances of the states. The
rate matrix is the numerical Jacobian of the EM map at its fixed point; the lag-one matrix is a vector
autoregression fitted to 58,000 sweeps. (a) The five leading eigenvalues of both. (b) The leading one.
(c) What it costs.

* For the 16 problems with persistent states (self-transition 0.9 and 0.98) the five leading eigenvalues of
  the two algorithms agree within 0.011, with a root-mean-square difference of 0.005.
* Overlap is expensive for both, persistence is cheap. At self-transition 0.98 one digit costs EM 6.4
  passes when the states are 0.8 s.d. apart and 0.9 passes at 4 s.d.; with independent states (0.5) it
  costs 369 passes at 2 s.d. and 7.4 at 4 s.d.
* With independent states closer than about 1.25 s.d. the correspondence ends. The information matrix
  becomes singular — two overlapping states without memory can be exchanged for one wider state — and the
  rate of EM reaches 1.000: it stops converging. The sampler goes on, kept finite by the prior, and mixes
  with an autocorrelation of 0.99.

An improvement for one algorithm is thus an improvement for the other. It also means that a slow EM is a
warning about the sampler, and that neither is "faster" near a well-defined maximum.

## 17.3 Far from the solution: the start decides

The likelihood of a hidden Markov model has many local maxima. The typical one has two states sharing one
group of observations while a third state covers two groups. To see who gets out of them, five algorithms
start from the same 400 random parameter sets (k-means++ centres, half diagonal transition rows) on two data
sets: the four-state sequences of [Sect. 10.5](10_gibbs_sampling.md) (3,000 observations) and one draw of the
eight-state process of Sect. 17.4 (2,000 observations). The segmentation error — the share of observations
outside the majority group of their state — is recorded after every pass over the data. A start is solved when
it is below 5 % (four states) or 3.8 % (eight states, twice the error of the best possible segmentation).

![400 random starts for EM and for the Gibbs sampler; EM solves 55 %, the sampler all of them](motion/random_starts.gif)

*Moving figure: eight states; every dot is one start, at the same place for both algorithms, and lights up when the segmentation error first falls below 3.8 %.*

![From random starts](figures/stochastic/s08_ladder.png)

*Figure 17.2 — the same 400 starts for five algorithms.* (a, e) Share of starts that have reached the
solution. (b, f) Share that is at the solution after the last pass. (c, d, g, h) Segmentation error along
forty of the paths.

<!-- BEGIN:st_ladder -->
| Algorithm | four states: solved at the end | four states: passes until half of the starts are | four states: median error | eight states: solved at the end | eight states: passes until half of the starts are | eight states: median error |
|---|---|---|---|---|---|---|
| hard EM | 93.2 % | 1 | 0.5 % | 45.8 % | — | 8.8 % |
| EM | 94.5 % | 1 | 0.4 % | 55.0 % | 22 | 2.4 % |
| stochastic EM | 94.2 % | 1 | 0.6 % | 41.0 % | — | 5.5 % |
| Gibbs, same K | 98.5 % | 1 | 0.5 % | 94.8 % | 24 | 3.0 % |
| Gibbs, HDP | 100.0 % | 1 | 0.5 % | 99.0 % | 11 | 2.8 % |
<!-- END:st_ladder -->

* **For ten passes all five climb nearly alike; then EM comes to rest and the sampler goes on.** On eight
  states 45 % of the EM runs and 43 % of the Gibbs runs with the same number of states have found the
  solution after ten passes. EM solves its last start after 216 passes and ends at 55 %: the others sit in
  the maximum nearest to their start. The sampler takes the same average step and leaves such a maximum
  sooner or later: 66 % after 100 sweeps, 88 % after 500, 98 % after 2,000. It solves 172 of the 180 starts
  on which EM fails.
* **Spare states shorten the way out.** With eight states for eight groups a merged group can be split
  only after two other states have been merged, through configurations of low probability. The HDP sampler has
  four spare states: it opens one on the merged group and closes the superfluous one later. The median number
  of sweeps to the solution falls from 24 to 11, the time by which 90 % have arrived from 608 to 207, and
  every one of the 800 starts is solved.
* **Noise in the states alone is not enough.** Stochastic EM draws the states but sets the parameters to
  their mode. A transition that has not been drawn gets probability zero and can never be drawn again, so the
  ways to another arrangement of the states close one after the other. Repeating the eight-state experiment
  with single parts of the parameters drawn confirms it:

<!-- BEGIN:st_noise -->
| Transition rows given the states | means and variances |  | solved within 500 passes | solved after the last pass | transitions with probability zero |
|---|---|---|---|---|---|
| mode (counts) | mode | stochastic EM | 48.8 % | 41.5 % | 27 of 64 |
| mode (counts) | drawn |  | 47.8 % | 37.0 % | 28 of 64 |
| posterior mean (counts plus one) | mode |  | 68.0 % | 67.8 % | 0 of 64 |
| drawn | mode |  | 73.8 % | 72.8 % | 0 of 64 |
| drawn | drawn | Gibbs sampling | 89.2 % | 86.8 % | 0 of 64 |
<!-- END:st_noise -->

  Drawing the means and variances does not help. Adding one to every transition count raises the success from
  42 % to 68 %, drawing the rows to 73 %, drawing everything to 87 %. What the sampler has over stochastic EM
  is that it never rules a transition out.
* **Restarts do for EM what time does for the sampler.** With a success rate of 55 % six restarts reach the
  best maximum with probability 0.99, about 460 passes; the HDP sampler needs 623 sweeps for the same. EM
  can tell its good restarts from the bad ones by the likelihood (−3,970 against −4,080), so the learners of
  Sect. 17.5 use ten.

## 17.4 Twelve processes

![Twelve processes](diagrams/process_family.png)

![Twelve synthetic processes draw noisy numbers; then the hidden states behind them appear](motion/twelve_processes.gif)

*Moving figure: the numbers that a learner sees, then the hidden states.*

Each process draws sequences together with their hidden states and evaluates its own likelihood and state
posterior exactly — with the forward recursion for the hidden Markov models, with time-varying matrices
for the drift, on pairs (state, remaining time) for the semi-Markov process, and with the previous
residual for the autoregressive noise. Learners are therefore compared with the best that any method could
do. Eight processes lie inside the model class, four outside.

| Process | States | What it does |
|---|---|---|
| persistent | 4, neighbours 3 s.d. apart | self-transition 0.95 |
| fast switching | the same emissions | the state is drawn anew at every step |
| cyclic, two states alike | 4 at −2, 0, 2, 0 (s.d. 0.8) | visited in order with probability 0.90; states 2 and 4 emit the same law and differ only in what follows |
| rare state | 3 at −1.5, 1.5, 4.5 | the third holds about 1 % of the time |
| overlapping states | 3, neighbours 1.2 s.d. apart | self-transition 0.95 |
| eight states | 8, neighbours 2.5 s.d. apart | self-transition 0.85, the rest on few successors; a new matrix for every data set |
| left to right | 5 | 20 short sequences of 100 that end in an absorbing state |
| drawn from the HDP | up to 40 | transition matrix and emissions drawn from the prior of the samplers |
| drifting transitions | 3, 2 s.d. apart | the self-transition falls from 0.99 to 0.60 along the sequence |
| semi-Markov dwell times | 3, 2 s.d. apart | the state lasts 1 + Poisson(19) steps, not a geometric time |
| heavy-tailed noise | 3 | Student t noise with 3 degrees of freedom |
| autocorrelated noise | 3 | AR(1) noise with coefficient 0.7 |

Unless stated otherwise a data set has four sequences of 500 observations. Twenty data sets are drawn from
every process, and eight new sequences test what was learned.

![Paths](figures/stochastic/s09_processes.png)

*Figure 17.3 — one path of every process.* Colours: true states, ordered by their mean. Right: sample
autocorrelation of the data set (bars) and exact autocorrelation of the process (line, where it is
stationary). The title gives the error of the best possible segmentation.

The score is the **excess predictive loss**

```math
\Delta \;=\; \frac{1}{n_{\mathrm{new}}} \sum_{\mathrm{new\ sequences}} \Big[ \log p_{\mathrm{true}}(y) - \log \tfrac1S \sum_{s=1}^{S} p(y \mid \theta_s) \Big],
```

with $`S = 100`$ draws for the samplers and $`S = 1`$ for EM. It estimates the Kullback–Leibler divergence
rate between the true and the learned process, in millinats per observation (1 mnat = 0.0014 bit): zero for
the truth, positive for everything else.

## 17.5 Twelve processes: who predicts best

![Losses](figures/stochastic/s10_losses.png)

*Figure 17.4 — excess predictive loss of fourteen learners on twelve processes.* Left: mean over 20 data
sets in millinats per observation. Right: loss of EM minus loss of Gibbs, paired by data set, with 95 % t
intervals; filled marks: EM with counts + 1, open marks: EM as maximum likelihood.

<!-- BEGIN:st_losses -->
| Process | loss of the truth (nat) | Gibbs, HDP | Gibbs, sticky HDP | EM + BIC | EM + BIC, counts + 1 | EM + BIC − HDP | EM + BIC, counts + 1 − HDP |
|---|---|---|---|---|---|---|---|
| persistent | 1.656 | 8.3 ± 1.9 | 7.4 ± 1.7 | 11.5 ± 2.9 | 6.9 ± 1.8 | +3.2 ± 1.7 | −1.3 ± 1.3 |
| fast switching | 2.557 | 6.6 ± 1.2 | 6.8 ± 1.2 | 14.4 ± 1.8 | 13.6 ± 2.0 | +7.8 ± 1.8 | +7.0 ± 1.9 |
| cyclic, two states alike | 1.512 | 5.4 ± 1.1 | 5.8 ± 1.1 | 7.1 ± 1.7 | 5.6 ± 1.1 | +1.7 ± 0.9 | +0.2 ± 0.4 |
| rare state | 1.611 | 5.8 ± 2.0 | 5.0 ± 1.7 | 10.8 ± 4.1 | 9.0 ± 4.3 | +5.0 ± 3.1 | +3.3 ± 3.1 |
| overlapping states | 1.552 | 4.0 ± 1.0 | 4.0 ± 1.1 | 4.7 ± 1.2 | 3.4 ± 0.9 | +0.7 ± 0.6 | −0.6 ± 0.4 |
| eight states | 1.975 | 20.0 ± 2.5 | 18.1 ± 2.1 | 49.1 ± 15.2 | 31.8 ± 8.8 | +29.2 ± 13.8 | +11.8 ± 8.4 |
| left to right | 1.555 | 5.8 ± 1.4 | 5.8 ± 1.4 | 4.8 ± 1.6 | 15.2 ± 2.0 | −1.0 ± 1.2 | +9.4 ± 1.3 |
| drifting transitions | 1.813 | 29.3 ± 2.0 | 26.8 ± 2.0 | 30.5 ± 2.2 | 29.6 ± 2.1 | +1.3 ± 1.1 | +0.4 ± 0.8 |
| semi-Markov dwell times | 1.562 | 49.0 ± 1.4 | 45.9 ± 2.0 | 49.3 ± 1.7 | 48.2 ± 1.3 | +0.3 ± 0.9 | −0.8 ± 0.6 |
| heavy-tailed noise | 1.630 | 18.0 ± 1.3 | 17.4 ± 1.7 | 44.2 ± 5.8 | 39.1 ± 4.8 | +26.3 ± 5.6 | +21.1 ± 4.5 |
| autocorrelated noise | 1.195 | 76.6 ± 5.2 | 72.2 ± 3.8 | 150.1 ± 12.3 | 134.6 ± 9.7 | +73.5 ± 9.2 | +58.0 ± 7.9 |
| drawn from the HDP | 2.269 | 16.5 ± 3.5 | 16.5 ± 3.4 | 34.6 ± 6.9 | 31.3 ± 6.5 | +18.2 ± 4.0 | +14.9 ± 4.0 |
<!-- END:st_losses -->

* **Textbook EM loses against the HDP sampler on 11 of the 12 processes** and on 193 of the 240 data sets,
  by 0.3 to 73 mnat.
* **One pseudo-count removes the small differences and leaves the large ones.** With counts + 1, EM + BIC is
  within 1.4 mnat of the HDP sampler on the persistent, cyclic, overlapping, drifting and semi-Markov
  processes, ahead on three of them. The sampler keeps its lead where the number of states is the problem:
  fast switching (+7.0 mnat), a rare state (+3.3), eight states (+11.8), heavy tails (+21), autocorrelated
  noise (+58) and data from the HDP itself (+15).
* **There BIC stops too early.** It finds 3.1 of the 4 states of the switching process and 2.4 of the 3 with
  a rare one. Outside the model class states are building material: the HDP sampler spends 7.2 Gaussians on
  the heavy tails and 13.6 on the autocorrelated noise, BIC 4.3 and 7.0.

<!-- BEGIN:st_states -->
| Process | states in the data | Gibbs, HDP | sticky HDP | beam | EM + BIC | hard EM + ICL | best possible error | error, Gibbs, HDP | error, EM + BIC |
|---|---|---|---|---|---|---|---|---|---|
| persistent | 4.0 | 4.7 | 4.8 | 6.7 | 4.0 | 4.0 | 0.6 % | 2.7 % | 0.7 % |
| fast switching | 4.0 | 7.9 | 7.1 | 9.8 | 3.1 | 2.2 | 10.1 % | 16.3 % | 29.3 % |
| cyclic, two states alike | 4.0 | 4.3 | 4.2 | 6.1 | 4.0 | 4.0 | 4.1 % | 4.4 % | 4.2 % |
| rare state | 3.0 | 3.0 | 2.7 | 4.2 | 2.4 | 2.3 | 1.2 % | 3.8 % | 1.4 % |
| overlapping states | 3.0 | 3.7 | 3.5 | 5.2 | 3.0 | 3.0 | 8.6 % | 10.8 % | 9.2 % |
| eight states | 8.0 | 8.5 | 8.7 | 10.2 | 7.7 | 7.5 | 2.0 % | 3.1 % | 2.9 % |
| left to right | 5.0 | 5.6 | 5.5 | 6.7 | 5.0 | 5.0 | 0.3 % | 4.1 % | 0.4 % |
| drifting transitions | 3.0 | 4.3 | 4.9 | 6.6 | 3.0 | 3.0 | 10.4 % | 15.9 % | 11.8 % |
| semi-Markov dwell times | 3.0 | 3.6 | 4.1 | 5.4 | 3.0 | 3.0 | 1.6 % | 4.7 % | 2.4 % |
| heavy-tailed noise | 3.0 | 7.2 | 7.4 | 8.9 | 4.3 | 3.6 | 1.0 % | 14.6 % | 6.1 % |
| autocorrelated noise | 3.0 | 13.6 | 14.2 | 15.6 | 7.0 | 6.0 | 0.4 % | 61.2 % | 48.6 % |
| drawn from the HDP | 13.7 | 7.8 | 7.9 | 9.1 | 4.3 | 3.4 | 19.4 % | 26.9 % | 31.1 % |
<!-- END:st_states -->

* **Too many states cost the sampler little and EM much.** With twenty states and dense rows the Gibbs average
  loses 7–128 mnat, EM 74–174. The sparse prior of the HDP brings the sampler down to 4–77 at the same
  truncation.
* **Left to right, zeros are the truth.** Maximum likelihood rules out what it has not seen and is right
  (4.8 mnat); every flat prior pays for the transitions that never happen (14.4 and 15.2). The HDP learns from
  the data that the rows are sparse and is nearly as good (5.8).
* **The sticky HDP is the best all-round choice**: the smallest loss on six of the twelve processes, and the
  smallest geometric mean over all (12.6 mnat; blocked HDP 13.1, EM + BIC with counts + 1 18.7, as maximum
  likelihood 20.3).
* **The price is paid in the segmentation.** The sampler opens small extra states, and matched one-to-one with
  the truth they count as errors: 2.7 % against 0.7 % for EM + BIC on the persistent process, 4.1 % against
  0.4 % left to right. For *one* clean segmentation of well-separated states EM + BIC is the better tool, for
  prediction the sampler.
* Drift and semi-Markov dwell times cost every learner at least 27 and 46 mnat: a bias of the model class that
  no amount of averaging removes.

## 17.6 Why: averaging, number of states, memory, cost

![Anatomy](figures/stochastic/s11_anatomy.png)

*Figure 17.5 — where the differences come from.* (a) Excess loss with the true number of states: one Gibbs
draw, the average of 100 draws, and EM in its two versions. (b) States that hold at least 1 % of the data. (c)
Error of the autocorrelation function that the learned model implies. (d) Computing time per independent
draw.

**Prior or average?** With the true number of states given to both, only the treatment of the parameters
differs:

<!-- BEGIN:st_prior -->
| Process | one Gibbs draw | average of 100 draws | EM | EM, initial counts + 1 | EM, all counts + 1 | EM, all counts + 1 − average |
|---|---|---|---|---|---|---|
| persistent | 12.6 | 6.1 ± 1.4 | 11.5 ± 2.9 | 6.8 | 6.9 ± 1.8 | +0.8 ± 0.6 |
| fast switching | 11.2 | 5.6 ± 1.2 | 7.6 ± 1.6 | 5.7 | 5.7 ± 1.2 | +0.1 ± 0.5 |
| cyclic, two states alike | 10.1 | 5.3 ± 0.9 | 7.1 ± 1.7 | 4.7 | 5.6 ± 1.1 | +0.2 ± 0.4 |
| rare state | 13.0 | 9.0 ± 5.4 | 8.7 ± 3.2 | 7.6 | 6.0 ± 3.1 | −3.0 ± 5.4 |
| overlapping states | 6.8 | 3.0 ± 0.8 | 4.7 ± 1.2 | 3.7 | 3.4 ± 0.9 | +0.4 ± 0.2 |
| eight states | 52.3 | 37.4 ± 11.9 | 38.2 ± 12.9 | 24.6 | 21.3 ± 2.3 | −16.1 ± 12.4 |
| left to right | 19.0 | 14.4 ± 1.7 | 4.8 ± 1.6 | 6.5 | 15.2 ± 2.0 | +0.8 ± 0.4 |
| drifting transitions | 32.9 | 28.8 ± 2.0 | 30.6 ± 2.3 | 29.7 | 29.6 ± 2.1 | +0.9 ± 0.4 |
| semi-Markov dwell times | 51.5 | 48.5 ± 1.3 | 49.3 ± 1.7 | 48.2 | 48.2 ± 1.3 | −0.3 ± 0.2 |
| heavy-tailed noise | 137.2 | 128.6 ± 27.5 | 124.3 ± 14.3 | 122.5 | 122.4 ± 14.1 | −6.2 ± 24.7 |
| autocorrelated noise | 321.2 | 313.2 ± 7.1 | 322.2 ± 7.7 | 317.9 | 317.8 ± 7.5 | +4.6 ± 0.8 |
| drawn from the HDP | 33.4 | 21.0 ± 4.1 | 76.7 ± 14.5 | 70.0 | 34.2 ± 3.1 | +13.2 ± 3.2 |
<!-- END:st_prior -->

* On the first five processes a single draw loses 1.4 to 2.3 times as much as the average of a hundred: it adds its own
  scatter to that of the data.
* Maximum likelihood lies between the two (11.5 mnat on the persistent process, against 12.6 and 6.1), but
  *not* because it fails to average. Four training sequences show at most four initial states, so
  nearly always one of the four possible ones gets probability zero, and a test sequence that starts there
  costs several nats.
  Adding one to the initial counts alone brings EM to 6.8.
* **With counts + 1 EM is as good as the average.** On the seven processes with three or four states inside or
  near the model class the difference is between −3.0 and +0.9 mnat. With the number of states known and two
  thousand observations, averaging over the posterior is worth less than one millinat per observation.
* On eight states EM is ahead (21.3 against 37.4): its ten restarts find the solution where a single chain
  without spare states can stay in a wrong mode (Sect. 17.3). The HDP sampler, which has them, reaches 20.0.
* Averaging pays where many parameters are weakly determined: on data from the HDP, with 13.7 states of very
  different size, the average is 13.2 mnat ahead.

So the sampler's advantage in Sect. 17.5 is the prior over the number of states and the way it searches, not
the averaging. EM gets most of the rest with one pseudo-count.

**Memory.** All learners with a sensible number of states imply nearly the same autocorrelation function (c).
The exception is the semi-Markov process, whose autocorrelation oscillates: every learner stays at least 0.16 away (r.m.s.).

**Cost.** One sweep and one EM pass cost about the same. What differs is how many are needed:

<!-- BEGIN:st_cost -->
| Learner | seconds per data set | passes | ms per pass | sweeps per independent draw | mean rank (loss) |
|---|---|---|---|---|---|
| Gibbs, true K | 0.45 | 2,000 | 0.22 | 3 | 5.0 |
| Gibbs, HDP blocked | 1.37 | 2,000 | 0.68 | 38 | 3.8 |
| Gibbs, sticky HDP | 1.36 | 2,000 | 0.68 | 34 | 3.0 |
| Gibbs, HDP single-site | 1.11 | 2,000 | 0.56 | 74 | 5.3 |
| Gibbs, direct assignment | 1.98 | 2,000 | 0.99 | 45 | 4.5 |
| Gibbs, beam | 2.70 | 2,000 | 1.35 | 89 | 5.9 |
| EM, true K | 0.10 | 442 | 0.24 | — | 6.9 |
| stochastic EM, true K | 0.47 | 2,144 | 0.22 | — | 7.6 |
| EM + BIC | 4.75 | 11,972 | 0.41 | — | 6.6 |
| hard EM + ICL | 0.13 | 866 | 0.15 | — | 8.8 |
| EM, 20 states | 7.38 | 5,464 | 1.38 | — | 11.5 |
<!-- END:st_cost -->

* EM with a known number of states is the fastest learner by far (0.10 s). Looking for the number of states
  makes it the slowest useful one: EM + BIC needs 12,000 passes and 4.8 s, the HDP sampler 2,000 sweeps and
  1.4 s.
* Draws of the HDP samplers are strongly correlated: 34–38 sweeps per independent draw when the states are
  sampled as a block, 45 and 74 one at a time (with and without the parameters integrated out), 89 for the beam
  sampler. In computing time the sticky and the
  blocked sampler lead with 20 and 24 ms per independent draw.
* Four chains of 2,000 sweeps do not agree on the number of small states (R̂ between 1.3 and 2.1), yet their
  predictions do: the excess loss varies between chains by 0.5–3.4 mnat (s.d.).

## 17.7 More data

![More data](figures/stochastic/s12_length.png)

*Figure 17.6 — the length of the data.* Excess loss (top) and number of states in use (bottom) against the number of
training observations; 20 data sets of four sequences per point, bars: 95 % t intervals. Dashed: $`p/2n`$, what
maximum likelihood with $`p`$ parameters loses when $`n`$ is large. Black line: true number of states.

<!-- BEGIN:st_length -->
| Process | learner | n = 100 | n = 200 | n = 500 | n = 1,000 | n = 2,000 | n = 5,000 | n = 10,000 |
|---|---|---|---|---|---|---|---|---|
| persistent | Gibbs, sticky HDP | 223.7 | 88.6 | 31.9 | 13.0 | 6.4 | 3.1 | 1.9 |
| persistent | Gibbs, HDP blocked | 322.0 | 88.8 | 31.6 | 13.4 | 7.0 | 3.9 | 2.5 |
| persistent | Gibbs, true K | 331.2 | 88.3 | 20.2 | 9.3 | 5.3 | 2.6 | 1.4 |
| persistent | EM, true K, counts + 1 | 791.0 | 156.4 | 28.3 | 11.0 | 6.1 | 2.8 | 1.4 |
| persistent | EM + BIC, counts + 1 | 838.9 | 242.0 | 28.3 | 11.0 | 6.1 | 2.8 | 1.4 |
| persistent | EM + BIC | 1400.7 | 444.6 | 64.0 | 18.9 | 10.1 | 9.9 | 5.9 |
| persistent | EM, 20 states | 4735.8 | 1463.1 | 414.3 | 165.4 | 89.5 | 57.5 | — |
| rare state | Gibbs, sticky HDP | 55.1 | 28.1 | 14.0 | 8.5 | 3.9 | 2.1 | 1.3 |
| rare state | Gibbs, HDP blocked | 49.2 | 28.6 | 15.0 | 8.7 | 4.3 | 2.1 | 1.4 |
| rare state | Gibbs, true K | 54.9 | 29.5 | 15.7 | 7.2 | 4.8 | 7.2 | 1.9 |
| rare state | EM, true K, counts + 1 | 177.0 | 72.3 | 23.5 | 11.1 | 5.1 | 2.3 | 1.1 |
| rare state | EM + BIC, counts + 1 | 101.4 | 41.2 | 25.0 | 16.3 | 7.6 | 2.3 | 1.1 |
| rare state | EM + BIC | 120.8 | 41.5 | 26.7 | 18.2 | 8.5 | 3.0 | 1.5 |
| rare state | EM, 20 states | 1945.2 | 1059.4 | 476.9 | 260.6 | 125.3 | 59.7 | — |
| heavy-tailed noise | Gibbs, sticky HDP | 212.9 | 131.0 | 64.4 | 36.4 | 24.3 | 10.3 | 5.7 |
| heavy-tailed noise | Gibbs, HDP blocked | 251.9 | 126.3 | 66.2 | 38.6 | 25.8 | 11.1 | 6.8 |
| heavy-tailed noise | Gibbs, true K | 302.6 | 205.1 | 135.0 | 150.6 | 192.3 | 147.3 | 154.3 |
| heavy-tailed noise | EM, true K, counts + 1 | 650.0 | 295.5 | 155.2 | 151.3 | 208.3 | 138.8 | 157.6 |
| heavy-tailed noise | EM + BIC, counts + 1 | 679.5 | 285.5 | 105.2 | 69.1 | 58.0 | 19.8 | 11.8 |
| heavy-tailed noise | EM + BIC | 826.9 | 327.5 | 122.3 | 77.6 | 63.3 | 27.3 | 16.3 |
| heavy-tailed noise | EM, 20 states | 4262.5 | 1258.0 | 546.1 | 289.9 | 214.1 | 73.6 | — |
<!-- END:st_length -->

* **With little data the prior decides.** From four sequences of 25 observations the HDP sampler loses 322 mnat on the
  persistent process, EM + BIC with counts + 1 839 and maximum likelihood 1,401.
* **With enough data and the right model class EM catches up.** On the persistent process it draws level at 500
  observations and is ahead at 10,000 (1.4 against 2.5 mnat, close to the 1.15 of $`p/2n`$). The HDP sampler keeps
  opening small extra states, 6.8 instead of 4 on average at 10,000 observations. That the posterior of a Dirichlet process does not
  settle on the true number of components is a known property (Miller and Harrison 2014); here it costs one millinat.
* **A rare state has to be seen first.** BIC reports two states up to 200 observations, 2.5 at 1,000 and all three from
  5,000 on. Until then the sampler has the smaller loss (8.7 against 16.3 mnat at 1,000).
* **Outside the model class only a growing model keeps learning.** On heavy-tailed noise every learner with three states
  stays between 135 and 210 mnat from 500 observations on, however many follow. The HDP sampler goes from 5.4 to 10.0 states and from
  252 to 6.8 mnat, EM + BIC from 2.8 to 6.6 states and to 11.8.
* **Twenty states are affordable for the sampler, not for EM**: at 5,000 observations the posterior average loses 6 to 18
  mnat, maximum likelihood 57 to 74.
* The search for the number of states gets expensive: at 10,000 observations EM + BIC takes 29 to 78 s, 2,000 sweeps of the HDP sampler 6
  to 10 s.

## 17.8 Persistence against distance

How hard a hidden Markov model is to learn depends on two things: how far the states are apart and how long
they last. Both are varied over a grid of 49 cells with three states and two sequences of 500 observations; every
cell has twelve data sets.

![Persistence against distance](figures/stochastic/s13_phase.png)

*Figure 17.7 — persistence against distance.* (a) Error of the best possible segmentation. (b, c) Number of
states found. (d, e) Excess loss. (f) Difference of the two, paired by data set.

* **One line divides the map: where BIC finds all three states.** It does so for every data set in 24 of the 49 cells.
  There EM + BIC with counts + 1 is as good as the HDP sampler or slightly better: the differences lie between −2.3 and +0.5 mnat,
  −0.6 on average. In the other 25 cells the sampler leads by 3.6 mnat on average and by up to 16.3; the difference is
  significant in 14 of them, and in none is EM ahead.
* **The lead is largest along the border where BIC goes from two states to three**: +16.3 mnat at self-transition 0.5 and
  2.5 s.d., +13.7 at 0.98 and 1.5 s.d., +9.0 at 0.8 and 1.5 s.d., +8.9 without memory at 2.5 s.d. There the third state already
  helps the prediction, but BIC finds its price too high in some or all of the data sets. The sampler averages over both
  numbers.
* Persistence replaces distance. States that last ten steps or longer are found at 1.5 s.d. in nearly every data set; without
  memory they have to be 3 s.d. apart.
* Where three states are plain, the sampler reports 3.4 to 4.5: the small extra states of Sect. 17.5, cheap for the
  prediction and a nuisance for the segmentation.
* With the true number of states given, the posterior average beats EM with counts + 1 by 1.3 mnat when the states are at
  least 2 s.d. apart, and by up to 7.1 when they overlap more: averaging pays where the parameters are uncertain.
* Maximum likelihood without the pseudo-count stays 5 to 17 mnat behind the sampler even at 4 s.d., where the segmentation
  is nearly free of errors: two sequences show at most two of the three initial states.

## 17.9 How sure? Credible against Wald intervals

Both algorithms can put an error bar on a parameter. The sampler takes the central 90 % of its draws; EM takes the curvature
of the likelihood at its fixed point, the Wald interval $`\hat\theta \pm 1.645\,\big(I_{\mathrm{obs}}^{-1}\big)^{1/2}`$. On 300 data
sets per setting the true value is known, and an honest interval contains it in 90 % of them. Both learners are given the
true number of states.

EM estimates a transition that the data do not show as zero. There, at the edge of the parameter space, the likelihood has no
curvature and the information matrix no inverse. Such transitions are held fixed, as if the zeros were known; the R package
[depmixS4](https://rdrr.io/cran/depmixS4/man/vcov.html) treats them in the same way. The last column of the table and the grey crosses
in the figure say how often a fit gets by without this rule.

![Coverage](figures/stochastic/s14_coverage.png)

*Figure 17.8 — credible against Wald intervals.* (a–c) How often the 90 % interval contains the true value of the
state means, the spreads (on a log scale) and the self-transitions (on a logit scale); crosses: share of the EM fits in
which no transition is zero. (d–f) Median width.

<!-- BEGIN:st_coverage -->
| Process | n | Gibbs: means | Gibbs: spreads | Gibbs: self-transitions | EM: means | EM: spreads | EM: self-transitions | EM: no transition at zero |
|---|---|---|---|---|---|---|---|---|
| persistent | 200 | 88 % | 92 % | 48 % | 81 % | 77 % | 81 % | 0 % |
| persistent | 500 | 90 % | 90 % | 67 % | 88 % | 85 % | 90 % | 22 % |
| persistent | 2,000 | 90 % | 89 % | 83 % | 90 % | 88 % | 88 % | 99 % |
| rare state | 200 | 53 % | 84 % | 57 % | 36 % | 46 % | 43 % | 16 % |
| rare state | 500 | 68 % | 89 % | 74 % | 57 % | 61 % | 61 % | 26 % |
| rare state | 2,000 | 82 % | 87 % | 84 % | 84 % | 77 % | 87 % | 87 % |
| overlapping states | 200 | 88 % | 81 % | 45 % | 44 % | 44 % | 46 % | 10 % |
| overlapping states | 500 | 91 % | 85 % | 64 % | 75 % | 75 % | 77 % | 28 % |
| overlapping states | 2,000 | 91 % | 90 % | 83 % | 89 % | 89 % | 90 % | 99 % |
<!-- END:st_coverage -->

* **With 2,000 observations both are honest** where the states are well represented: 88 to 91 % on the persistent and the
  overlapping process, except for the sampler's self-transitions (83 %).
* **With little data EM sits on the edge.** At 200 observations none of the 300 persistent fits is free of transitions at
  zero, and 10 to 16 % of the others are; at 500 observations it is 22 to 28 %.
* **Holding the zeros fixed is enough where the states are well apart, but not where they overlap.** At 200 observations the
  Wald intervals contain the truth in 77 to 81 % of the persistent data sets, and in 44 to 46 % when the states overlap; at 500 in
  85 to 90 % and in 75 to 77 %. The curvature describes one maximum. Where the data allow another segmentation that is nearly as
  good, the sampler visits both, and its intervals for the overlapping means are two and a half times as wide (1.06 against 0.41).
* **Credible intervals of means and spreads hold from the start**: 81 to 92 % at 200 observations on the persistent and the
  overlapping process.
* **An interval is only as good as its prior.** The flat Dirichlet(1) prior of the rows expects a state to last
  $`K/(K-1)`$ steps; here it lasts twenty. With 200 observations the prior still pulls, and the self-transition is covered in 45 to
  57 % of the cases, with 2,000 in 83 to 84 %. EM, which has no prior on the transitions, does better on the persistent process: 81
  and 88 %. This is what the bias parameter of the sticky model is for.
* **A state that holds 1 % of the data has no reliable error bar from either.** With 200 observations it has emitted two of
  them, if any: its mean is covered in 28 % (Gibbs) and 17 % (EM) of the data sets, with 2,000 observations in 75 % and 70 %.

## 17.10 Conclusions

* **Near a maximum the two are one process.** The rate of EM and the autocorrelation of the sampler are the same
  eigenvalues of the same matrix, the fraction of missing information (Sect. 17.2).
* **Far from it the sampler goes on searching and EM stops.** From 400 random starts on eight states EM ends at the solution
  in 55 %, the sampler in 95 %, with four spare states in 99 % (Sect. 17.3). Ten restarts give EM the same chance.
* **The average over the posterior is not what makes the difference.** With the number of states known and 2,000
  observations, EM with one pseudo-count per transition predicts as well as a hundred draws on seven of the twelve
  processes. Averaging pays where parameters stay uncertain: states closer than 2 s.d. (up to 7 mnat), many states of very different
  size (13 mnat).
* **The number of states is.** Wherever BIC finds all states, EM + BIC with counts + 1 is as good as the HDP sampler (−0.6 mnat
  on average over 24 cells of Fig. 17.7); where it does not, the sampler leads by 3.6 mnat on average and by up to 16. Outside
  the model class, where states are building material, the lead is 21 and 58 mnat, and it grows out of the data: only a
  model that adds states keeps learning (Sect. 17.7).
* **Only the sampler knows of a second explanation.** With 200 observations of overlapping states its 90 % intervals for
  means and spreads hold in 81 to 88 % of the cases, those of EM in 44 %. Where the states are well apart, EM comes close as soon
  as unseen transitions are held at zero, and its intervals for the self-transitions are the better ones, because the
  sampler's carry the prior with them (Sect. 17.9).

| Situation | Take | Because |
|---|---|---|
| number of states known, at least 500 observations | EM with one pseudo-count and restarts, `EMHMM(K)` | as good as the posterior average, in 0.1 s |
| clearly separated states, one clean segmentation wanted | EM + BIC with one pseudo-count, `EMHMM()` | finds the exact number; no small extra states |
| states that overlap, are rare or many, number unknown | HDP sampler, `GibbsHMM()` | BIC stops too early |
| noise that is not Gaussian | HDP sampler | adds states as long as the data ask for them |
| fewer than 500 observations | HDP sampler | 0.4 to 0.7 times the loss of EM at 100 and 200 observations, and the better intervals for means and spreads |
| transitions that are impossible for sure (left to right) | HDP sampler, or EM without the pseudo-count | a flat prior pays for what never happens |

## 17.11 Bring your own learner

The twelve processes, their twenty data sets and the losses of all learners are stored as a benchmark, and any function
that returns a log density can be scored on them:

```bash
python -m dwt_hdphmm.stochastic.benchmark my_file.py:my_learner                       # all 240 data sets
python -m dwt_hdphmm.stochastic.benchmark my_file.py:my_learner --processes rare many --reps 5
```

```python
def my_learner(Y, seed):              # Y: training sequences, one per row
    ...
    return log_density                # a function: new sequences (N, T) -> N values of log p in nats
```

The learner sees the training sequences only. It is scored by the excess loss of Sect. 17.4 on the test sequences of this
chapter, so its numbers can be read beside those of the table: mean over the data sets in millinats per observation, sorted
by the geometric mean over the processes.

<!-- BEGIN:st_leaderboard -->
| Learner | geometric mean | persist. | switch. | cyclic | rare | overlap | many | trans. | drift | semi-M. | heavy | AR | hdp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GibbsHMM(), package default | 12.0 | 7.1 | 6.9 | 5.7 | 4.7 | 3.7 | 16.9 | 5.2 | 25.8 | 45.7 | 16.7 | 69.3 | 15.7 |
| Gibbs, sticky HDP | 12.6 | 7.4 | 6.8 | 5.8 | 5.0 | 4.0 | 18.1 | 5.8 | 26.8 | 45.9 | 17.4 | 72.2 | 16.5 |
| Gibbs, HDP blocked | 13.1 | 8.3 | 6.6 | 5.4 | 5.8 | 4.0 | 20.0 | 5.8 | 29.3 | 49.0 | 18.0 | 76.6 | 16.5 |
| Gibbs, direct assignment | 14.4 | 9.0 | 7.3 | 7.3 | 5.6 | 5.3 | 19.4 | 6.7 | 29.8 | 49.3 | 21.3 | 77.2 | 17.0 |
| Gibbs, HDP single-site | 15.9 | 10.2 | 7.2 | 7.7 | 7.1 | 7.0 | 20.0 | 11.0 | 30.0 | 51.1 | 20.4 | 77.2 | 17.0 |
| Gibbs, beam | 16.3 | 11.5 | 7.9 | 8.4 | 7.5 | 5.4 | 26.6 | 8.7 | 30.4 | 50.8 | 23.4 | 80.1 | 17.3 |
| EM + BIC, counts + 1 | 18.7 | 6.9 | 13.6 | 5.6 | 9.0 | 3.4 | 31.8 | 15.2 | 29.6 | 48.2 | 39.1 | 135 | 31.3 |
| EM, true K, counts + 1 | 19.3 | 6.9 | 5.7 | 5.6 | 6.0 | 3.4 | 21.3 | 15.2 | 29.6 | 48.2 | 122 | 318 | 34.2 |
| EMHMM(), package default | 19.3 | 6.9 | 13.7 | 5.6 | 9.0 | 3.4 | 38.5 | 15.2 | 29.7 | 48.2 | 41.0 | 146 | 33.4 |
| Gibbs, true K | 19.6 | 6.1 | 5.6 | 5.3 | 9.0 | 3.0 | 37.4 | 14.4 | 28.8 | 48.5 | 129 | 313 | 21.0 |
| EM + BIC | 20.3 | 11.5 | 14.4 | 7.1 | 10.8 | 4.7 | 49.1 | 4.8 | 30.5 | 49.3 | 44.2 | 150 | 34.6 |
| EM, true K | 22.9 | 11.5 | 7.6 | 7.1 | 8.7 | 4.7 | 38.2 | 4.8 | 30.6 | 49.3 | 124 | 322 | 76.7 |
| stochastic EM, true K | 24.7 | 11.5 | 8.0 | 8.1 | 11.8 | 5.5 | 49.1 | 4.7 | 30.8 | 49.5 | 128 | 323 | 74.9 |
| hard EM + ICL | 32.2 | 11.6 | 75.7 | 20.6 | 11.3 | 10.6 | 57.9 | 4.9 | 44.5 | 50.4 | 70.2 | 196 | 65.9 |
| Gibbs, 20 states | 32.6 | 21.3 | 6.9 | 27.7 | 13.9 | 29.0 | 54.1 | 62.3 | 36.4 | 56.4 | 37.5 | 128 | 26.4 |
| EM, 20 states | 131 | 101 | 145 | 114 | 133 | 158 | 119 | 74.3 | 173 | 162 | 150 | 135 | 141 |
| autoregression, order 3 | 187 | 319 | 116 | 163 | 139 | 41.9 | 648 | 247 | 101 | 149 | 332 | 197 | 341 |
<!-- END:st_leaderboard -->

`GibbsHMM()` and `EMHMM()` are the estimators of the package with their default settings: four sticky chains of 1,000
sweeps from two kinds of start, and EM with ten restarts, one pseudo-count and BIC. The autoregression of order 3 is the example
of [notebook 3](../notebooks/03_benchmark_your_own_learner.ipynb), a learner without hidden states.
[CONTRIBUTING.md](../CONTRIBUTING.md) says how a new learner gets into the table.

## References

* Baum, L. E., Petrie, T., Soules, G. and Weiss, N. (1970). A maximization technique occurring in the statistical analysis of probabilistic functions of Markov chains. *Ann. Math. Statist.* 41(1), 164–171. [doi:10.1214/aoms/1177697196](https://doi.org/10.1214/aoms/1177697196)
* Biernacki, C., Celeux, G. and Govaert, G. (2000). Assessing a mixture model for clustering with the integrated completed likelihood. *IEEE TPAMI* 22(7), 719–725. [doi:10.1109/34.865189](https://doi.org/10.1109/34.865189)
* Celeux, G. and Diebolt, J. (1992). A stochastic approximation type EM algorithm for the mixture problem. *Stochastics and Stochastics Reports* 41, 119–134. [doi:10.1080/17442509208833797](https://doi.org/10.1080/17442509208833797)
* Dempster, A. P., Laird, N. M. and Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *J. R. Stat. Soc. B* 39(1), 1–22. [doi:10.1111/j.2517-6161.1977.tb01600.x](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x)
* Louis, T. A. (1982). Finding the observed information matrix when using the EM algorithm. *J. R. Stat. Soc. B* 44(2), 226–233. [doi:10.1111/j.2517-6161.1982.tb01203.x](https://doi.org/10.1111/j.2517-6161.1982.tb01203.x)
* Miller, J. W. and Harrison, M. T. (2014). Inconsistency of Pitman–Yor process mixtures for the number of components. *JMLR* 15, 3333–3370. [arXiv:1309.0024](https://arxiv.org/abs/1309.0024)
* Nielsen, S. F. (2000). The stochastic EM algorithm: estimation and asymptotic results. *Bernoulli* 6(3), 457–489. [doi:10.2307/3318671](https://doi.org/10.2307/3318671)
* Sahu, S. K. and Roberts, G. O. (1999). On convergence of the EM algorithm and the Gibbs sampler. *Statistics and Computing* 9, 55–64. [doi:10.1023/A:1008814227332](https://doi.org/10.1023/A:1008814227332)
* Schwarz, G. (1978). Estimating the dimension of a model. *Ann. Statist.* 6(2), 461–464. [doi:10.1214/aos/1176344136](https://doi.org/10.1214/aos/1176344136)
* Scott, S. L. (2002). Bayesian methods for hidden Markov models: recursive computing in the 21st century. *JASA* 97, 337–351. [doi:10.1198/016214502753479464](https://doi.org/10.1198/016214502753479464)
* Tanner, M. A. and Wong, W. H. (1987). The calculation of posterior distributions by data augmentation. *JASA* 82, 528–540. [doi:10.1080/01621459.1987.10478458](https://doi.org/10.1080/01621459.1987.10478458)
* Yu, S.-Z. (2010). Hidden semi-Markov models. *Artificial Intelligence* 174(2), 215–243. [doi:10.1016/j.artint.2009.11.011](https://doi.org/10.1016/j.artint.2009.11.011)
