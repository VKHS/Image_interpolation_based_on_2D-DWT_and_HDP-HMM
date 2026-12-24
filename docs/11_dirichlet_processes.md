# 11. Dirichlet processes and the hierarchical Dirichlet process

The filter learner has to decide how many amplitude levels — states — the frequency-domain
wavelet coefficients need, and the inter-scale model how many kinds of coarse-to-fine behaviour
the wavelet chains show. Neither number is fixed in advance: both come from a hierarchical
Dirichlet process (HDP). This chapter builds the HDP-HMM of the method from the bottom up, one
idea at a time, each with a small numerical example, and ends with the map from every idea to the
code. The examples are in [`dwt_hdphmm/examples/dp.py`](../python/dwt_hdphmm/examples/dp.py), the
figures are drawn by [`figures_dp.py`](../python/scripts/figures_dp.py); every random draw comes
from the portable generator, so the MATLAB demo
[`demo_dirichlet_processes.m`](../matlab/demos/demo_dirichlet_processes.m) reproduces the numbers
of the stick-breaking, CRP, CRT and weak-limit examples.

![From the Dirichlet distribution to the HDP-HMM](diagrams/dp_hierarchy.png)

---

## 11.1 The Dirichlet distribution

A probability vector $`\pi = (\pi_1,\dots,\pi_K)`$, $`\pi_k \ge 0`$, $`\sum_k \pi_k = 1`$, has the
Dirichlet distribution $`\mathrm{Dir}(\alpha_1,\dots,\alpha_K)`$ if

```math
p(\pi) = \frac{\Gamma\!\big(\sum_k \alpha_k\big)}{\prod_k \Gamma(\alpha_k)}\ \prod_{k=1}^{K} \pi_k^{\alpha_k-1},
\qquad
\mathbb E[\pi_k] = \frac{\alpha_k}{\sum_l \alpha_l}.
```

It is the conjugate prior of the categorical distribution: after observing $`n_k`$ outcomes of
category $`k`$, the posterior is $`\mathrm{Dir}(\alpha_1 + n_1,\dots,\alpha_K + n_K)`$. Steps ④ and
⑤ of every Gibbs sweep (Sect. 10.6) are exactly such posterior draws.

![Dirichlet distribution](figures/dp/d01_dirichlet_simplex.png)

The total $`\sum_k \alpha_k`$ sets how concentrated the draws are, the ratios set the mean:
with all $`\alpha_k = 0.1`$ almost all mass falls on one or two categories (a); $`\alpha_k = 1`$ is
uniform on the simplex (b); $`\alpha_k = 10`$ concentrates the draws around the centre (c); unequal
parameters move the mean (d). Small parameters — *sparse* draws — are what lets the weak-limit
HDP use only a few of its $`K`$ states (Sect. 11.8).

## 11.2 The Dirichlet process: stick breaking

A Dirichlet process $`G \sim \mathrm{DP}(\alpha, H)`$ is a random probability measure whose masses
on every finite partition $`(A_1,\dots,A_r)`$ of the space are Dirichlet distributed,
$`\big(G(A_1),\dots,G(A_r)\big) \sim \mathrm{Dir}\big(\alpha H(A_1),\dots,\alpha H(A_r)\big)`$ — the
Dirichlet distribution with infinitely many categories. Sethuraman's construction gives it
explicitly:

```math
G = \sum_{k=1}^{\infty} w_k\,\delta_{\theta_k},\qquad
\theta_k \sim H,\qquad
w_k = v_k \prod_{l<k} (1 - v_l),\qquad v_k \sim \mathrm{Beta}(1, \alpha).
```

The weights are written $`w \sim \mathrm{GEM}(\alpha)`$: break a fraction $`v_1`$ off a unit stick,
then a fraction $`v_2`$ of the rest, and so on.

![Stick breaking](figures/dp/d02_stick_breaking.png)

* (a) With $`\alpha = 1`$ a few pieces take almost the whole stick; with $`\alpha = 20`$ it is broken
  into many small pieces.
* (b) The expected weights decay geometrically,
  $`\mathbb E[w_k] = \frac{1}{1+\alpha}\big(\frac{\alpha}{1+\alpha}\big)^{k-1}`$ (300 draws per
  $`\alpha`$, lines: formula).
* (c) The number of pieces needed for 99 % of the stick grows almost linearly with $`\alpha`$:
  5.5, 24.1 and 93.2 pieces on average for $`\alpha = 1`$, 5 and 20 (200 draws each); the dashed
  line is where the expected remaining mass $`(\alpha/(1+\alpha))^k`$ reaches 1 %.

![DP draws](figures/dp/d03_dp_draws.png)

A draw of a DP is **discrete** — a countable set of atoms $`\theta_k`$ drawn from the base measure,
each with a weight — even when $`H`$ is continuous. As $`\alpha`$ grows, the atoms become many and
light and the cumulative distribution of $`G`$ approaches that of $`H`$ (d–f). Discreteness is the
property the method needs: two observations can share an atom exactly, which is what *being in
the same state* means.

## 11.3 The Chinese restaurant process

Integrating $`G`$ out of $`\theta_1,\dots,\theta_n \sim G`$ leaves the partition of the observations into
groups that share an atom. Its sequential description is the Chinese restaurant process (CRP):
customer $`n+1`$ joins an occupied table $`k`$ with $`n_k`$ customers or opens a new one with

```math
P(z_{n+1} = k \mid z_{1:n}) = \frac{n_k}{n + \alpha},\qquad
P(z_{n+1} = \text{new} \mid z_{1:n}) = \frac{\alpha}{n + \alpha}.
```

![Guests join tables in proportion to the guests already there, or open a new one](motion/restaurant.gif)

*Moving figure: eighteen guests, $`\alpha = 1`$, with the probabilities of every table.*

![Chinese restaurant process](figures/dp/d04_chinese_restaurant_process.png)

* (a) Rich get richer: 500 customers with $`\alpha = 5`$ occupy 30 tables, a few large and many small.
* (b) The number of occupied tables grows logarithmically,
  $`\mathbb E[K_n] = \sum_{i=1}^{n} \frac{\alpha}{\alpha + i - 1} \approx \alpha \log(1 + n/\alpha)`$
  (23.6 for the run of panel a; thin lines: 15 simulated runs per $`\alpha`$).
* (c) The exact distribution of $`K_n`$ is
  $`P(K_n = k) = |s(n,k)|\,\alpha^k\,\Gamma(\alpha)/\Gamma(\alpha + n)`$ with the unsigned Stirling
  numbers of the first kind $`|s(n,k)|`$; for $`n = 200`$, $`\alpha = 2`$ it has mean 9.77 and mode 9,
  and 600 simulated restaurants follow it (mean 9.69).

The CRP is the seating rule of Eqs. (7)–(10) of the article, with which the first LR–HR pair is
seated bin by bin before the Gibbs cycles start (Sect. 2.6).

## 11.4 The DP mixture: an unknown number of clusters

Placing a likelihood under the atoms gives the DP mixture (Eq. 1 of the article):
$`G \sim \mathrm{DP}(\alpha, H)`$, $`\theta_i \sim G`$, $`y_i \sim F(\theta_i)`$. With a conjugate
base measure the atoms can be integrated out and the labels sampled one at a time (Neal 2000,
Algorithm 3):

```math
P(z_i = k \mid z_{-i}, y) \propto n_{k,-i}\; p\big(y_i \mid \{y_l : z_l = k,\ l \ne i\}\big),\qquad
P(z_i = \text{new} \mid z_{-i}, y) \propto \alpha\; p(y_i),
```

where the predictive densities are Student-t for the Normal-Inverse-Gamma base measure. The
concentration is resampled with the auxiliary variable of Escobar and West (1995):
$`\eta \sim \mathrm{Beta}(\alpha + 1, n)`$, then $`\alpha`$ from a two-component Gamma mixture whose
shape depends on the number of clusters.

**Side example.** 300 draws from a four-component Gaussian mixture (weights 0.3, 0.2, 0.3, 0.2,
means −4, −1, 1.5, 5); NIG base measure $`(m_0, \kappa_0, a_0, b_0) = (0, 0.05, 2, 1)`$,
$`\alpha \sim \mathrm{Ga}(1, 1)`$; three chains of 600 sweeps, each started with all points in
one cluster, the first 200 sweeps discarded.

![DP mixture](figures/dp/d05_dp_mixture_collapsed_gibbs.png)

* (a) The posterior predictive density recovers the four components.
* (b, c) The number of occupied clusters is *not* four: 8.3 on average, because the sampler keeps
  opening clusters of one to a few points in the tails. Counting only clusters that hold at least
  3 % of the data gives 5.2 on average, and exactly four in 34 % of the draws. With $`\alpha`$ fixed
  at 0.5 instead of resampled, the numbers are 5.9, 4.7 and 45 %.
* (d) The posterior similarity matrix $`P(z_i = z_j)`$ shows the four groups as four blocks.

This is a known property: the posterior of the number of clusters of a DP mixture does not
concentrate on the true number even when the data come from a finite mixture (Miller and
Harrison 2013). What the posterior does get right is the density and the co-clustering. The
method uses the DP in exactly this role — the amplitudes and the tying of frequency bins are its
outputs, not the number of states — and the co-assignment matrix of Sect. 10.7 is the
counterpart of panel (d).

## 11.5 The hierarchical DP: groups that share atoms

Several groups of data — for the method: the transition rows of an HMM, one per current state —
each need their own DP, yet they must share atoms, or a state reached from state 1 could never be
the same state as one reached from state 2. Independent DPs with a continuous base measure share
no atom with probability one. The HDP (Teh et al. 2006) makes the base measure itself discrete:

```math
G_0 \sim \mathrm{DP}(\gamma, H),\qquad G_j \mid G_0 \sim \mathrm{DP}(\alpha, G_0),\quad j = 1,\dots,J,
```

so every $`G_j`$ puts its mass on the atoms of $`G_0`$. In weights:
$`\beta \sim \mathrm{GEM}(\gamma)`$ and $`\pi_j \sim \mathrm{DP}(\alpha, \beta)`$ on the same atoms
(Eq. 3 and Fig. 6 of the article, with groups "blue" and "red").

![HDP shared atoms](figures/dp/d06_hdp_shared_atoms.png)

(a) Three groups drawn from an HDP ($`\gamma = 5`$, $`\alpha = 8`$) place their spikes on the atoms of
$`G_0`$ (grey), each with its own weights. (b) Three independent DPs with the same $`\alpha`$ and a
continuous base measure: every group has its own atoms.

## 11.6 The Chinese restaurant franchise

Integrating out $`G_0`$ and the $`G_j`$ gives the Chinese restaurant franchise: each group is a
restaurant; a customer joins table $`t`$ of restaurant $`j`$ with probability $`\propto n_{jt}`$ or
opens a new table $`\propto \alpha`$; a new table orders dish $`k`$ from the franchise-wide menu
with probability $`\propto m_{\cdot k}`$, the number of tables in all restaurants serving it, or a
new dish $`\propto \gamma`$.

![Chinese restaurant franchise](figures/dp/d07_chinese_restaurant_franchise.png)

Three restaurants of 40, 30 and 50 customers ($`\alpha = 2`$, $`\gamma = 3`$) share eight dishes;
dish 3 is served at five tables, dishes 4, 7 and 8 at one. Two counts matter for inference:
$`n_{jk}`$, the customers of restaurant $`j`$ eating dish $`k`$, and $`m_{jk}`$, the tables of
restaurant $`j`$ serving it. The global weights depend on the data only through the table counts.

## 11.7 The Chinese restaurant table distribution — step ③ of the sampler

The blocked sampler of the method stores the dish of every customer (the state of every node)
but not the tables. The table counts are drawn afresh in every sweep: given that $`n`$ customers
of a restaurant eat a dish whose concentration is $`a = \alpha\beta_k`$, the number of tables they
occupy has the Chinese restaurant table (CRT) distribution

```math
P(m \mid n, a) = \frac{\Gamma(a)}{\Gamma(a + n)}\,|s(n, m)|\,a^{m},
\qquad
m = \sum_{i=0}^{n-1} b_i,\quad b_i \sim \mathrm{Bernoulli}\!\Big(\frac{a}{a + i}\Big),
```

the second form being how [`HDPHMM.sample_tables`](../python/dwt_hdphmm/hdphmm.py) draws it (one
uniform per customer, in a fixed order shared with MATLAB).

![CRT distribution](figures/dp/d09_crt_distribution.png)

3,000 draws by the Bernoulli sum against the exact pmf (computed with Stirling numbers in
[`crt_pmf`](../python/dwt_hdphmm/examples/dp.py)) for $`(n, a) = (10, 1)`$, $`(50, 1)`$ and
$`(50, 10)`$; the means are $`\sum_i a/(a+i)`$ = 2.93, 4.50 and 18.34. The table counts then
update the global weights: $`\beta \sim \mathrm{Dir}(\gamma/K + m_{\cdot 1},\dots,\gamma/K + m_{\cdot K})`$
(step ④).

## 11.8 The weak-limit approximation

An infinite state space cannot be stored. The weak-limit approximation (Ishwaran and Zarepour
2002; Fox et al. 2011) truncates it to $`K`$ states with

```math
\beta \sim \mathrm{Dir}(\gamma/K,\ \dots,\ \gamma/K),\qquad \pi_j \sim \mathrm{Dir}(\alpha\beta),
```

which converges to the HDP as $`K \to \infty`$. It turns every update of the sampler into a
finite Dirichlet or categorical draw and makes FFBS possible.

![Weak limit](figures/dp/d08_weak_limit.png)

With $`\gamma = 3`$, the sorted prior weights of $`\mathrm{Dir}(\gamma/K)`$ approach those of
$`\mathrm{GEM}(\gamma)`$ as $`K`$ grows (a), and the number of weights above 1 % rises from 4.5
($`K = 5`$) to 6.8 ($`K = 12`$), 7.6 ($`K = 20`$) and 8.6 ($`K = 50`$), against 9.4 for the
untruncated process (b). The truncation only has to be larger than the number of states the
*posterior* uses: six for the filter learner, reached at every $`K \ge 6`$ (Sect. 10.8).

## 11.9 The HDP-HMM

An HMM with an HDP prior on its transitions uses one group per current state (Teh et al. 2006;
Fox et al. 2011):

```math
\beta \sim \mathrm{GEM}(\gamma),\qquad
\pi_j \sim \mathrm{DP}(\alpha, \beta),\qquad
z_t \mid z_{t-1} \sim \pi_{z_{t-1}},\qquad
y_t \mid z_t \sim F(\theta_{z_t}),\qquad \theta_k \sim H.
```

All transition rows put their mass on the same states — the HDP's shared atoms — so the number
of states is unbounded but common to all rows.

![A guest walks from restaurant to restaurant: the dish is the next state, and all restaurants order from one menu](motion/franchise.gif)

*Moving figure: one draw from this prior by the seating rule of Sect. 11.6, $`\alpha = \gamma = 1`$. Restaurant $`j`$ holds the transitions out of state $`j`$. The dish of
the guest is the next state, and with it the next restaurant.*

![HDP-HMM prior](figures/dp/d10_hdp_hmm_prior.png)

Prior draws with $`K = 12`$: $`\gamma`$ sets how many states are popular (top row: $`\gamma = 1`$
concentrates $`\beta`$ on three to four states, $`\gamma = 20`$ spreads it), and $`\alpha`$ sets how
closely each row follows $`\beta`$ (bottom row: with $`\alpha = 1`$ every row picks its own few
destinations, with $`\alpha = 20`$ every row is close to $`\beta`$). The sampler learns both:
the filter learner settles at $`\alpha \approx 1`$ and $`\gamma \approx 3`$ (Sect. 10.7).

---

## 11.10 Where each idea appears in the method

| Idea | In the method | Code |
|---|---|---|
| Dirichlet posterior draw | $`\beta`$, $`\pi_0`$, $`\pi_j`$ in every sweep (steps ④, ⑤) | `HDPHMM.sweep`, `PortableRNG.dirichlet` |
| CRP / DP mixture | seating of the first pair (Eqs. 7–10); collapsed re-seating of whole bins (step ①), with a new state opened from the prior predictive | `HDPHMM.crp_seat`, `HDPHMM.sweep_shared_collapsed` |
| HDP: shared atoms | blue, red and any further state are shared by all transition rows | `HDPHMMConfig(alpha, gamma)` |
| Chinese restaurant franchise / CRT | table counts $`m_{jk}`$ (step ③) | `HDPHMM.sample_tables` |
| concentration updates | $`\alpha`$, $`\gamma`$ resampled every sweep (step ⑦) | `HDPHMM.sample_hyper` |
| weak limit | $`K = 12`$ states, Dirichlet($`\gamma/K`$) | `HDPHMMConfig.K` |
| HDP-HMM | chain over frequency bins (filter); chains over scales 3 → 2 → 1 → 0 (inter-scale model) | `filter_learning.learn_filter`, `interscale.train_interscale` |

MATLAB counterparts: the class `DhHdpHmm`, the side-example function
[`dh_dp.m`](../matlab/core/dh_dp.m) (`'stick_breaking'`, `'crp'`, `'crt_sample'`, `'crt_pmf'`,
`'weak_limit_weights'`, `'hdp_hmm_prior'`) and the demo
[`demo_dirichlet_processes.m`](../matlab/demos/demo_dirichlet_processes.m).

## 11.11 Reproduction

```bash
python python/scripts/figures_dp.py        # docs/figures/dp/*.png (about 3 min)
```

**A note on seeding.** The portable generator is a multiplicative congruential generator
(MINSTD): its first uniform after seeding with $`s`$ is $`48271\,s/(2^{31}-1)`$. Consecutive seeds
therefore give almost equal first draws, and small seeds give a first draw close to zero.
Replicated simulations in this chapter draw from **one stream** (one seed for all replicates);
independent chains use different seeds but run long enough for this to vanish. One visible
consequence elsewhere: with the gallery seeds 7, 11 and 13 the first patch of every training
gallery is cut from the top rows of its image.

## References

* T. S. Ferguson, "A Bayesian analysis of some nonparametric problems", *Ann. Statist.* 1 (1973) — the Dirichlet process.
* J. Sethuraman, "A constructive definition of Dirichlet priors", *Statistica Sinica* 4 (1994) — stick breaking.
* D. J. Aldous, "Exchangeability and related topics", *École d'été de probabilités de Saint-Flour XIII* (1985) — the Chinese restaurant process.
* C. E. Antoniak, "Mixtures of Dirichlet processes with applications to Bayesian nonparametric problems", *Ann. Statist.* 2 (1974) — the distribution of the number of tables.
* M. D. Escobar, M. West, "Bayesian density estimation and inference using mixtures", *JASA* 90 (1995) — DP mixtures, update of the concentration.
* R. M. Neal, "Markov chain sampling methods for Dirichlet process mixture models", *J. Comput. Graph. Stat.* 9 (2000).
* H. Ishwaran, M. Zarepour, "Exact and approximate sum representations for the Dirichlet process", *Canad. J. Statist.* 30 (2002) — the finite Dirichlet approximation.
* Y. W. Teh, M. I. Jordan, M. J. Beal, D. M. Blei, "Hierarchical Dirichlet processes", *JASA* 101 (2006) — HDP, Chinese restaurant franchise, HDP-HMM.
* E. B. Fox, E. B. Sudderth, M. I. Jordan, A. S. Willsky, "A sticky HDP-HMM with application to speaker diarization", *Ann. Appl. Stat.* 5 (2011) — weak-limit blocked sampler.
* J. W. Miller, M. T. Harrison, "A simple example of Dirichlet process mixture inconsistency for the number of components", *NeurIPS* (2013).
