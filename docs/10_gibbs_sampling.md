# 10. Gibbs sampling: workflow, test runs and side examples

Both learning stages of the method are Gibbs samplers: the filter learner samples the states and
amplitudes of the frequency-domain wavelet coefficients (Sect. 2.7), and the inter-scale model
samples the states of the coarse-to-fine wavelet chains (Sect. 2.10). This chapter explains Gibbs
sampling on three small problems whose answer is known, lays out the workflow of the filter
learner step by step, and reports four test runs of the samplers of the method: chains started
from different initial states, the truncation level, the prior, and the budget of the inter-scale
sampler.

Every number below is measured: it comes from `results/gibbs_*.csv`, written by
[`run_gibbs_runs.py`](../python/scripts/run_gibbs_runs.py), or from the figure script
[`figures_gibbs.py`](../python/scripts/figures_gibbs.py). The diagnostics are implemented in
[`dwt_hdphmm/diagnostics.py`](../python/dwt_hdphmm/diagnostics.py), the side examples in
[`dwt_hdphmm/examples/gibbs.py`](../python/dwt_hdphmm/examples/gibbs.py).

---

## 10.1 Gibbs sampling in one paragraph

A Gibbs sampler draws from a joint distribution $`p(x_1,\dots,x_d)`$ by cycling through its
blocks and drawing each from its conditional given the current values of all others,

```math
x_i^{(s+1)} \sim p\big(x_i \,\big|\, x_1^{(s+1)},\dots,x_{i-1}^{(s+1)},\ x_{i+1}^{(s)},\dots,x_d^{(s)}\big),
\qquad i = 1,\dots,d .
```

One pass over all blocks is a *sweep*. The joint distribution is stationary under every update,
so after enough sweeps the draws are (dependent) samples of it. Two choices decide how fast it
gets there:

* **Blocking.** Variables that are strongly dependent should be drawn *together*. Drawing them one
  at a time moves each only as far as the others allow (Sect. 10.3). The HDP-HMM sampler of the
  method draws whole state sequences at once by forward filtering–backward sampling (FFBS).
* **Collapsing.** Parameters that can be integrated out analytically should be. The filter
  learner integrates out the Gaussian emission parameters when it re-seats a frequency bin
  (step ① in Sect. 10.6), so that a bin can move to an empty state — a *new cluster* — whose
  parameters have not been drawn yet.

## 10.2 Diagnostics used in this chapter

| Diagnostic | Definition | What it says |
|---|---|---|
| autocorrelation $`\rho_k`$ | correlation between draws $`k`$ sweeps apart (FFT estimator) | how fast the chain forgets |
| integrated autocorrelation time $`\tau`$ | $`\tau = 1 + 2\sum_{k=1}^{W}\rho_k`$, window $`W`$ = smallest $`W \ge 5\,\tau(W)`$ (Sokal) | sweeps per independent draw |
| effective sample size (ESS) | $`\sum_{\text{chains}} n/\tau`$ | the number of independent draws the chains are worth |
| split $`\hat R`$ | Gelman–Rubin on chain halves after rank normalisation (Vehtari et al. 2021) | ≈ 1: the chains sample the same distribution; > 1.01 flags disagreement |
| co-assignment | $`P(z_s = z_t)`$, the fraction of draws in which nodes $`s`$ and $`t`$ share a state | a summary of a clustering that does not depend on the arbitrary state labels |
| matched / purity error | Hamming error after the best one-to-one (matched) or many-to-one (purity) mapping of sampled to true states | segmentation quality when the truth is known |

---

## 10.3 Side example 1 — a correlated Gaussian: why blocking matters

The target is a standard bivariate normal with correlation $`\rho`$. Both conditionals are
normal, $`x \mid y \sim \mathcal N(\rho y,\ 1-\rho^2)`$ and $`y \mid x \sim \mathcal N(\rho x,\ 1-\rho^2)`$.
Substituting one into the other shows that the $`x`$-chain is an autoregressive process,

```math
x^{(s+1)} = \rho^2\,x^{(s)} + \varepsilon^{(s)},\qquad \varepsilon^{(s)} \sim \mathcal N\big(0,\ 1-\rho^4\big),
```

so its autocorrelation is $`\rho^{2k}`$, its integrated autocorrelation time
$`\tau = (1+\rho^2)/(1-\rho^2)`$ and its ESS per 1,000 sweeps $`1000\,(1-\rho^2)/(1+\rho^2)`$.

![Two Gibbs samplers: free steps on a round target, tiny steps along a narrow ridge](motion/gibbs_ridge.gif)

*Moving figure: $`\rho = 0.5`$ on the left, $`\rho = 0.97`$ on the right. Green: the conditional law from which the next step is drawn. At the end both coordinates are drawn at once.*

![Bivariate normal](figures/gibbs/g01_bivariate_normal.png)

* **(a, b)** Forty sweeps from $`(-2.5,\ 2.5)`$. With $`\rho = 0.5`$ the axis-parallel moves cover the
  target in a few sweeps; with $`\rho = 0.99`$ every move is confined to the narrow ridge and the
  chain crawls along it.
* **(c)** 600 sweeps: the $`\rho = 0.99`$ trace wanders slowly.
* **(d)** The empirical autocorrelation (40,000 sweeps) follows $`\rho^{2k}`$ for
  $`\rho = 0.5,\ 0.9,\ 0.99`$.
* **(e)** The ESS per 1,000 sweeps of single-site Gibbs follows $`1000\,(1-\rho^2)/(1+\rho^2)`$ and
  falls to about 10 at $`\rho = 0.99`$; drawing $`(x, y)`$ jointly — the blocked sampler — keeps it near
  1,000 at every $`\rho`$.
* **(f)** At $`\rho = 0.99`$, 300 sweeps give a bimodal histogram that has nothing to do with the
  target; 20,000 sweeps recover $`\mathcal N(0, 1)`$.

The lesson carries over to the HMMs of the method: neighbouring states of a Markov chain are
strongly dependent, which is why the inter-scale sampler draws whole sequences (Sect. 10.5) and
the filter learner draws whole node blocks (Sect. 10.6).

## 10.4 Side example 2 — a mixture: label switching

A finite Gaussian mixture is sampled with the standard data-augmentation Gibbs sampler (labels,
then weights, then means and variances; [`gmm_gibbs`](../python/dwt_hdphmm/examples/gibbs.py)).
The likelihood does not change when two component labels are exchanged, so the posterior has
$`K!`$ symmetric copies of every mode.

![Label switching](figures/gibbs/g02_mixture_label_switching.png)

* **(a, b)** Well-separated components (means ±2, s.d. 0.8, 400 draws): each chain stays in the
  labelling it started in. Two chains started with opposite labellings give $`\hat R(\mu_1) = 1.8`$
  although both are correct; the label-invariant summary $`\min(\mu_1, \mu_2)`$ gives
  $`\hat R = 1.002`$.
* **(c)** Overlapping components (means ±0.7, s.d. 0.6, 200 draws): the labels switch 150 times in
  3,000 sweeps.
* **(d)** The raw marginal of $`\mu_1`$ is bimodal and meaningless; the sorted means are the
  label-invariant summaries.

The filter learner faces the same symmetry: state labels of the HDP-HMM are arbitrary. Its
outputs are therefore label-invariant — the amplitude of every frequency bin,
$`\mu(z_t)`$, and the co-assignment of bins — and these are the quantities whose $`\hat R`$ and ESS
are reported in Sect. 10.7.

## 10.5 Side example 3 — an HMM: blocked (FFBS) against single-site state updates

Ten sequences of 300 steps are simulated from a four-state HMM with persistent states
(self-transition 0.97, means −4.5, −1.5, 1.5, 4.5, s.d. 0.9). The HDP-HMM of the method
(weak limit $`K = 12`$) is run with two state updates, four chains each, all started with every
node in one state:

* **FFBS (blocked)** — the update of the method ([`HDPHMM.sweep`](../python/dwt_hdphmm/hdphmm.py)):
  forward filtering computes $`p(z_t \mid y_{1:t})`$ for all $`t`$; backward sampling draws
  $`z_T`$, then $`z_{T-1}\mid z_T`$, …, so the whole sequence is one draw from
  $`p(z_{1:T}\mid y, \theta)`$.
* **single-site** — each $`z_t`$ is drawn from
  $`p(z_t \mid z_{t-1}, z_{t+1}, y_t) \propto \pi_{z_{t-1},k}\,\pi_{k,z_{t+1}}\,\mathcal N(y_t;\mu_k,\sigma^2_k)`$
  with its neighbours fixed ([`single_site_sweep`](../python/dwt_hdphmm/examples/gibbs.py)); all
  other steps of the sweep are identical.

![FFBS vs single-site](figures/gibbs/g03_hmm_ffbs_vs_single_site.png)

| Update (4 chains, 400 sweeps) | purity error, last 50 sweeps | sweeps until purity error < 5 % | occupied states, last 50 sweeps | ms per sweep |
|---|---|---|---|---|
| FFBS (blocked) | 0.50 % – 1.24 % | 60, 88, 223, 352 | 4.1 – 7.2 | 7.4 – 9.4 |
| single-site | 17.9 % – 49.7 % | never within 400 sweeps | 2.0 – 4.6 | 7.9 – 11.7 |

* All four FFBS chains find the true segmentation (purity error ≤ 1.24 %); no single-site chain
  does. A single-site move can change one node only if both neighbours agree, so a run of
  persistent states can only grow or shrink at its ends — the HMM version of Fig. g01(b).
* The FFBS chains reach the right answer at very different sweeps (60 to 352): each jump in
  (b) and (c) is a split or merge of whole segments. With these late jumps the log-likelihood
  traces of the four chains do not yet agree after 400 sweeps (split $`\hat R`$ 1.48 for FFBS, 1.69
  for single-site), which is what $`\hat R`$ is for.
* FFBS keeps 4.1 to 7.2 occupied states: the non-sticky HDP-HMM splits true states into several
  sampled ones (the matched error, 0.6 % – 21 %, counts these splits; the purity error does not).
  Fox et al. (2011) add a self-transition bias (the *sticky* HDP-HMM) for exactly this.
* One sweep costs the same with both updates (7–12 ms for 3,000 nodes and 12 states).

---

## 10.6 The workflow of the filter learner

![Gibbs workflow](diagrams/gibbs_workflow.png)

**Data.** Each of the $`J`$ LR–HR pairs is reduced to the normalised amplitudes of its own
highest-PSNR filter at the seven free frequency bins, $`a_{jt}`$ for $`t = 1,\dots,7`$
($`\omega_t = \pi t / 8`$; the DC bin is fixed, Sect. 2.4), and to the Laplace variance $`v_{jt}`$
of that fit. The variance becomes a precision weight $`w_{jt} = \operatorname{median}(v)/v_{jt}`$,
so a pair that says little about a frequency bin counts little there.

**Model.** One hidden chain $`z_1,\dots,z_7`$ runs along the frequency axis and is shared by all
pairs: the observation $`a_{jt}`$ of pair $`j`$ at bin $`t`$ is
$`\mathcal N\big(\mu_{z_t},\ \sigma^2_{z_t}/w_{jt}\big)`$. Bins in the same state share their
amplitude — the *tying* of Sect. 2-A of the article. Transitions follow the weak-limit HDP-HMM,
$`\beta \sim \mathrm{Dir}(\gamma/K,\dots,\gamma/K)`$, $`\pi_j \sim \mathrm{Dir}(\alpha\beta)`$, with
$`K = 12`$ and a Normal-Inverse-Gamma base measure
$`\mathrm{NIG}(m_0 = 0.5,\ \kappa_0 = 10^{-3},\ a_0 = 2,\ b_0 = 4\cdot10^{-4})`$.

**One sweep** ([`HDPHMM.sweep_shared_collapsed`](../python/dwt_hdphmm/hdphmm.py)):

1. **Bins re-seated (collapsed).** For $`t = 1,\dots,7`$ in turn, the block of $`J`$ observations
   of bin $`t`$ is removed from its state and re-assigned with the emissions integrated out,

   ```math
   P(z_t = k \mid z_{-t}, a) \;\propto\; \pi_{z_{t-1},k}\;\pi_{k,z_{t+1}}\;
   \frac{Z\big(S_k \cup \{a_{\cdot t}\}\big)}{Z\big(S_k\big)},
   ```

   where $`S_k`$ holds the observations of all other bins currently in state $`k`$ and $`Z`$ is the
   weighted NIG evidence. For an empty state the ratio is the prior predictive: the bin opens a
   new cluster. This is the conditional of Eqs. (4)–(10) of the article, applied to whole bins.
2. **Counts.** $`n_{0k}`$ (first bin in state $`k`$) and $`n_{jk}`$ (transitions $`j \to k`$ along the path).
3. **Tables.** The number of tables $`m_{jk}`$ that the $`n_{jk}`$ customers of restaurant $`j`$
   occupy with dish $`k`$ is drawn from the Chinese restaurant table distribution,
   $`m_{jk} = \sum_{i=0}^{n_{jk}-1} b_i`$, $`b_i \sim \mathrm{Bernoulli}\big(\alpha\beta_k / (\alpha\beta_k + i)\big)`$
   (Sect. 11.7).
4. **Global weights.** $`\beta \sim \mathrm{Dir}\big(\gamma/K + m_{\cdot 1},\ \dots,\ \gamma/K + m_{\cdot K}\big)`$.
5. **Transition rows.** $`\pi_0 \sim \mathrm{Dir}(\alpha\beta + n_0)`$ and
   $`\pi_j \sim \mathrm{Dir}(\alpha\beta + n_{j\cdot})`$ for every state $`j`$.
6. **Emissions.** $`(\mu_k, \sigma^2_k)`$ from the weighted NIG posterior,
   $`\kappa_n = \kappa_0 + \sum w`$, $`m_n = (\kappa_0 m_0 + \sum w a)/\kappa_n`$,
   $`a_n = a_0 + n/2`$, $`b_n = b_0 + \tfrac12\big(\kappa_0 m_0^2 + \sum w a^2 - \kappa_n m_n^2\big)`$;
   $`\sigma^2_k = b_n/\mathrm{Gamma}(a_n)`$, $`\mu_k \sim \mathcal N(m_n, \sigma^2_k/\kappa_n)`$.
7. **Concentrations.** $`\alpha`$ and $`\gamma`$ by the auxiliary-variable updates of Teh et al.
   (2006), with $`\mathrm{Gamma}(1, 1)`$ priors.

**Output.** After burn-in (the first half of every cycle) the posterior amplitude of bin $`t`$ is
the mean of $`\mu_{z_t}`$ over the kept sweeps; the symmetrising step turns the seven amplitudes
into the 16-tap filter (Sect. 2.1). During training the sweeps run sequentially — 100 sweeps after
each new pair, 1,000 in the last cycle (the article: 10,000; Sect. 6.8 shows that 10 to 10,000
sweeps change the mean PSNR by 0.0005 dB).

---

The state update in motion, with the exact conditional probabilities: [one sweep of the sampler](20_motion_figures.md#one-sweep-of-the-sampler).

## 10.7 Test run 1 — four chains from four initial states

The posterior of the last cycle — all 30 pairs of the fold-A gallery present — is sampled
directly by four chains of 3,000 sweeps, started from

* the two-state seed of the method (bins 1–4 blue, 5–7 red, Sect. 2.2),
* one state for all seven bins,
* seven different states,
* a random path,

with the first 1,000 sweeps of each discarded (8,000 kept draws).

![Filter sampler traces](figures/gibbs/g04_filter_sampler_traces.png)

**Burn-in.** Whatever the initial state, the amplitudes reach their posterior range in the first
sweep (a–c; sweep 0 is the initial state, the axis is linear up to 10 and logarithmic beyond),
and all chains settle on six occupied states after one sweep (d). The collapsed re-seating of
step ① can move a bin to any state, occupied or empty, in a single update; there is no
slow phase like the single-site HMM of Sect. 10.5.

![Filter sampler diagnostics](figures/gibbs/g05_filter_sampler_diagnostics.png)

| Quantity | posterior mean | s.d. | 90 % interval | split $`\hat R`$ | ESS (of 8,000) |
|---|---|---|---|---|---|
| $`a_1`$ (bin π/8) | 1.0081 | 0.0011 | 1.0063 – 1.0099 | 1.000 | 7,982 |
| $`a_2`$ (bin 2π/8) | 1.0574 | 0.0034 | 1.0519 – 1.0630 | 1.000 | 7,582 |
| $`a_3`$ (bin 3π/8) | 1.2895 | 0.0119 | 1.2701 – 1.3091 | 1.000 | 8,274 |
| $`a_4`$ (bin 4π/8) | 0.8753 | 0.0198 | 0.8427 – 0.9080 | 1.000 | 8,058 |
| $`a_5`$ (bin 5π/8) | 0.1271 | 0.0105 | 0.1096 – 0.1444 | 1.000 | 8,408 |
| $`a_6`$ (bin 6π/8) | 0.0029 | 0.0015 | 0.0008 – 0.0048 | 1.000 | 2,794 |
| $`a_7`$ (bin 7π/8) | 0.0031 | 0.0011 | 0.0013 – 0.0049 | 1.000 | 7,139 |
| occupied states | 6.04 | 0.19 | 6 – 6 | 1.001 | 1,386 |
| $`\alpha`$ | 0.96 | 0.95 | 0.05 – 2.84 | 1.003 | 1,119 |
| $`\gamma`$ | 3.09 | 1.48 | 1.20 – 5.92 | 1.000 | 4,504 |
| log-likelihood | 462.7 | 2.5 | 458.2 – 466.2 | 1.000 | 7,192 |

* **Mixing.** Every quantity has $`\hat R \le 1.003`$. The amplitudes of bins 1–5 have an ESS
  close to the number of draws (their autocorrelation is gone after one sweep, panel c); the
  concentrations and the number of states mix more slowly (ESS 1,100–4,500), and so does
  $`a_6`$, which changes only when bins 6 and 7 split or merge.
* **Uncertainty.** The posterior is narrow: the widest 90 % interval of an amplitude is
  ±0.033 (bin 4π/8). The concentration $`\alpha`$, in contrast, is barely identified (0.05–2.84)
  — seven bins say little about it — and does not need to be: the filter is a function of the
  amplitudes only.

![Co-assignment](figures/gibbs/g06_filter_coassignment.png)

**Tying.** The co-assignment matrix (a) is the label-invariant picture of the clustering: bins
6π/8 and 7π/8 share a state in 96.4 % of the draws, every other pair of bins never does. The
posterior therefore uses six states for seven bins: one per passband/transition bin and one for
the stopband. The four chains give the same means and intervals (b), and the sampled paths are
the same after relabelling (c). This is the nonparametric answer to the question of the two-state
model — how many amplitude levels does the filter need? — and why two states cost 0.99 dB
(ablation A4, Sect. 6.4).

## 10.8 Test run 2 — the truncation level $`K`$

The weak-limit approximation replaces the infinite state space by $`K`$ states (Sect. 11.8).
One chain of 2,000 sweeps (burn-in 1,000) per truncation level, PSNR of wavelet zero padding with
the posterior filter on the four fold-A test images:

![Truncation](figures/gibbs/g07_truncation.png)

| $`K`$ | 2 | 3 | 4 | 6 | 8 | 12 (default) | 20 | 30 |
|---|---|---|---|---|---|---|---|---|
| mean occupied states | 2.00 | 3.00 | 4.00 | 6.00 | 6.01 | 6.03 | 6.03 | 6.09 |
| PSNR, fold A (dB) | 32.656 | 32.553 | 33.351 | 33.7386 | 33.7385 | 33.7385 | 33.7388 | 33.7395 |
| ms per sweep | 0.50 | 0.63 | 0.85 | 1.26 | 1.87 | 1.91 | 3.86 | 7.42 |

* Below six states the sampler uses every state it has, and the filter is a staircase of tied
  bins (c): with $`K = 2`$ bins 1–4 share one amplitude and bins 5–7 another — the two-state model.
  Fewer than six states cost between 0.39 dB ($`K = 4`$) and 1.19 dB ($`K = 3`$).
* From $`K = 6`$ on, the posterior uses six states whatever $`K`$ allows, and the PSNR is the same
  to 0.001 dB. $`K = 12`$, the default, leaves twice the room the posterior needs at 1.9 ms per
  sweep.

## 10.9 Test run 3 — prior sensitivity

The NIG prior and the concentration updates were varied one at a time (2,000 sweeps,
burn-in 1,000):

| Setting | occupied states | $`a_3`$ | $`a_4`$ | $`a_5`$ | PSNR, fold A (dB) |
|---|---|---|---|---|---|
| default ($`\kappa_0 = 10^{-3}`$, $`b_0 = 4\cdot10^{-4}`$) | 6.03 | 1.2894 | 0.8754 | 0.1270 | 33.7385 |
| $`\kappa_0 = 10^{-4}`$ | 6.01 | 1.2890 | 0.8739 | 0.1275 | 33.7388 |
| $`\kappa_0 = 10^{-2}`$ | 6.01 | 1.2890 | 0.8753 | 0.1277 | 33.7386 |
| $`\kappa_0 = 10^{-1}`$ | 6.00 | 1.2846 | 0.8694 | 0.1291 | 33.7380 |
| $`b_0 = 10^{-4}`$ | 6.01 | 1.2894 | 0.8750 | 0.1268 | 33.7382 |
| $`b_0 = 1.6\cdot10^{-3}`$ | 6.01 | 1.2889 | 0.8738 | 0.1275 | 33.7387 |
| $`b_0 = 6.4\cdot10^{-3}`$ | 6.00 | 1.2894 | 0.8741 | 0.1269 | 33.7385 |
| $`\alpha = \gamma = 1`$ fixed | 6.00 | 1.2896 | 0.8750 | 0.1272 | 33.7385 |

Over a factor of 1,000 in $`\kappa_0`$ and 64 in $`b_0`$ the amplitudes move by at most 0.006 and the
PSNR by less than 0.001 dB. Thirty pairs, each weighted by its own precision, dominate the prior.

## 10.10 Test run 4 — the inter-scale sampler

The inter-scale HDP-HMM (Sect. 2.10) samples 15,360 chains per orientation of fold A (levels
3 → 2 → 1 with a regression emission at level 0) with FFBS. It was trained with the default budget
(150 sweeps, burn-in 75, every 15th sweep kept) and with a four times longer run:

![Inter-scale traces](figures/gibbs/g08_interscale_sampler_traces.png)

| Sweeps (burn-in, thinning) | PSNR, fold A (dB) | median $`\lvert G\rvert`$ | 99th percentile $`\lvert G\rvert`$ | training time (s) |
|---|---|---|---|---|
| 150 (75, 15) | 33.7393 | 0.0087 | 0.0254 | 14.9 |
| 600 (300, 60) | 33.7390 | 0.0098 | 0.0236 | 65.9 |

The complete-data log-likelihood is still rising slowly after 150 sweeps — by this criterion the
default run has not converged — and all twelve states stay occupied. The output does not
depend on it: the four times longer run changes the PSNR by 0.0003 dB, because the sampled gains
$`G`$ that multiply the trans-band shapes are close to zero in both runs (median 0.009–0.010). Why
the gains are near zero — the sign of a critically sampled detail coefficient depends on where the
edge falls relative to the sampling grid — is analysed in Sect. 6.5.

---

## 10.11 What the runs establish

1. **The filter learner mixes fast.** From four different initial states it reaches the posterior range
   of every amplitude in one sweep; $`\hat R \le 1.003`$ for every quantity, and the ESS of six of the seven
   amplitudes that define the filter is 7,100–8,400 of 8,000 (2,800 for $`a_6`$). The reason is the design of step ①: collapsed,
   block-wise re-seating of whole frequency bins. [Section 16.4](16_gibbs_as_a_stochastic_process.md#164-the-filter-learners-sampler-written-down)
   measures the distance to the exact posterior sweep by sweep.
2. **The number of states is learned, not set.** The posterior uses six states for seven bins
   (bins 6π/8 and 7π/8 tied with probability 0.964), at every truncation $`K \ge 6`$.
3. **The posterior filter is insensitive to the prior** (≤ 0.006 in amplitude, < 0.001 dB) and to
   the sampling budget (0.0005 dB from 10 to 10,000 sweeps, Sect. 6.8).
4. **The inter-scale sampler is not converged by the log-likelihood criterion at the default
   budget, and it does not matter** for the output, because the quantity it estimates is close to
   zero.
5. **Blocked state updates are essential for HMMs** (Sect. 10.5): with single-site updates no
   chain found the true segmentation of a persistent four-state HMM in 400 sweeps.

The alternatives to this sampler — the exact posterior over the 877 partitions of the seven bins,
five further MCMC samplers, EM, hard EM, small-variance asymptotics and three variational methods —
are implemented in [chapter 14](14_inference_engines.md) and compared with it on synthetic and pilot
data in [chapter 15](15_inference_comparison.md). [Chapter 16](16_gibbs_as_a_stochastic_process.md) continues
where this one ends: Gibbs samplers as Markov chains whose spectrum, mixing times and error bars are computed
exactly, and [chapter 17](17_gibbs_against_em.md) compares them with EM on twelve synthetic processes.

## 10.12 Reproduction

```bash
python python/scripts/run_gibbs_runs.py all     # results/gibbs_*.csv, results/gibbs/*.npz (about 20 min)
python python/scripts/figures_gibbs.py          # docs/figures/gibbs/*.png
```

MATLAB: [`demo_gibbs_side_examples.m`](../matlab/demos/demo_gibbs_side_examples.m) runs the side
examples of Sects. 10.3–10.5 with the same random streams, and
[`dh_mcmc_diagnostics.m`](../matlab/core/dh_mcmc_diagnostics.m) implements the diagnostics.

## References

* S. Geman, D. Geman, "Stochastic relaxation, Gibbs distributions, and the Bayesian restoration of images", *IEEE Trans. PAMI* 6 (1984) — the Gibbs sampler.
* C. K. Carter, R. Kohn, "On Gibbs sampling for state space models", *Biometrika* 81 (1994); S. Frühwirth-Schnatter, "Data augmentation and dynamic linear models", *J. Time Ser. Anal.* 15 (1994) — forward filtering–backward sampling.
* J. S. Liu, W. H. Wong, A. Kong, "Covariance structure of the Gibbs sampler with applications to the comparisons of estimators and augmentation schemes", *Biometrika* 81 (1994) — blocking and collapsing.
* M. Stephens, "Dealing with label switching in mixture models", *JRSS B* 62 (2000).
* A. D. Sokal, "Monte Carlo methods in statistical mechanics: foundations and new algorithms" (1997) — automatic windowing of the integrated autocorrelation time.
* A. Vehtari, A. Gelman, D. Simpson, B. Carpenter, P.-C. Bürkner, "Rank-normalization, folding, and localization: an improved R̂ for assessing convergence of MCMC", *Bayesian Analysis* 16 (2021).
* Y. W. Teh, M. I. Jordan, M. J. Beal, D. M. Blei, "Hierarchical Dirichlet processes", *JASA* 101 (2006).
* E. B. Fox, E. B. Sudderth, M. I. Jordan, A. S. Willsky, "A sticky HDP-HMM with application to speaker diarization", *Ann. Appl. Stat.* 5 (2011).
