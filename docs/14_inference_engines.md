# 14. Inference engines for the filter learner

The filter learner of the method infers one hidden chain over the seven free frequency bins of
the wavelet filter from the highest-PSNR filters of the LR–HR pairs (Sect. 2.7, Sect. 10.6). The
repository does this with a Gibbs sampler. This chapter puts fifteen inference engines side by side
for exactly the same model and data:

* an **exact** posterior by enumeration, which is possible because the chain has only seven nodes
  (Sect. 14.2), and which serves as the reference for everything else;
* six **Markov chain Monte Carlo** samplers, the repository's own among them (Sect. 14.4);
* five **point estimates**: EM with the number of states chosen by BIC, EM with a fixed K = 12,
  hard EM (Viterbi training) and two solvers of the small-variance-asymptotics objective
  (Sect. 14.5);
* three **variational** methods: mean-field VB, stochastic VI and memoized VB with birth, merge and
  delete moves (Sect. 14.6).

All of them live in [`python/dwt_hdphmm/inference/`](../python/dwt_hdphmm/inference/), return the
same summary of their posterior (Sect. 14.3), write checkpoints (Sect. 14.7) and can replace the
sampler inside the learner (`FilterLearningConfig(engine=...)`, `--engine` on the command line,
Sect. 14.8). The comparison on synthetic and pilot data is in
[15_inference_comparison.md](15_inference_comparison.md).

![engine map](figures/inference/i01_engine_map.png)

*Figure 14.1 — what each engine does with every variable of the model.*

---

## 14.1 The inference problem

Every LR–HR pair $`j = 1..J`$ of the gallery gets its highest-PSNR half filter by
Levenberg–Marquardt from the Daub-8 start. Its normalised amplitude samples at the bins
$`\omega_t = \pi t / 8,\ t = 1..7`$ are the observations $`y_{jt}`$, and the Gauss–Newton (Laplace)
variances $`V_{jt}`$ of the fit give the precision weights $`w_{jt} = \operatorname{median}(V)/V_{jt}`$
(Sect. 10.6). One chain $`z_1..z_7`$ runs along the frequency axis and is **shared by all pairs**:

```math
\begin{aligned}
\beta &\sim \operatorname{Dir}(\gamma/K,\dots,\gamma/K) \quad\text{(weak limit, } K = 12\text{)} \qquad\text{or}\qquad \beta \sim \operatorname{GEM}(\gamma) \quad\text{(HDP)},\\
\pi_0,\ \pi_k \mid \beta &\sim \operatorname{Dir}(\alpha\beta), \qquad z_1 \sim \pi_0, \qquad z_t \mid z_{t-1} = k \sim \pi_k,\\
(\mu_k, \sigma_k^2) &\sim \operatorname{NIG}(m_0, \kappa_0, a_0, b_0), \qquad y_{jt} \mid z_t = k \sim \mathcal N(\mu_k,\ \sigma_k^2 / w_{jt}),\\
\alpha &\sim \operatorname{Gamma}(1, 1), \qquad \gamma \sim \operatorname{Gamma}(1, 1),
\end{aligned}
```

with the learner's prior $`m_0 = 0.5,\ \kappa_0 = 10^{-3},\ a_0 = 2,\ b_0 = 4\cdot10^{-4}`$. Bins that share a
state share their amplitude, so a path is only meaningful up to the labels of its states: what
the data decide is a **partition of the seven bins**. There are Bell(7) = 877 partitions.

Three posteriors are used as references:

| Name | Prior of the global weights | Concentrations | Who targets it |
|---|---|---|---|
| `exact` | weak limit, K = 12 (the repository's model) | α, γ ~ Gamma(1, 1), integrated | `gibbs-repo`, `gibbs-ffbs`, `pgibbs`; also the common reference for the point estimates |
| `exact-hdp` | exact HDP, β ~ GEM(γ) | α, γ ~ Gamma(1, 1), integrated | `gibbs-da`, `beam`, `split-merge` |
| `exact-hdp-fixed` | exact HDP | α = γ = 1 (the prior means) | `vb`, `svi`, `memo-vb` |

## 14.2 The exact posterior

### 14.2.1 The collapsed density of a partition

Given a partition $`\mathcal P`$ of the bins, the emission parameters of every block integrate out
against the NIG prior with the weighted evidence of the repository
(`nig_log_evidence_w`, Sect. 10.6):

```math
Z(B) = \frac{\Gamma(a_n)}{\Gamma(a_0)}\,\frac{b_0^{a_0}}{b_n^{a_n}}\,\sqrt{\frac{\kappa_0}{\kappa_n}}\,
(2\pi)^{-n/2}\prod_{(j,t) \in B} w_{jt}^{1/2},
\qquad
\begin{aligned}
\kappa_n &= \kappa_0 + \textstyle\sum w, & m_n &= (\kappa_0 m_0 + \textstyle\sum w y)/\kappa_n,\\
a_n &= a_0 + n/2, & b_n &= b_0 + \tfrac12\big(\kappa_0 m_0^2 + \textstyle\sum w y^2 - \kappa_n m_n^2\big).
\end{aligned}
```

The transition rows integrate out against their Dirichlet priors, which gives for a labelled path
the Pólya-urn product of Teh et al. (2006) over the "restaurants" $`r`$ (the initial distribution and
one row per state) and the "dishes" $`k`$ (the states):

```math
p(z \mid \alpha, \beta) = \prod_r \frac{\Gamma(\alpha)}{\Gamma(\alpha + n_{r\cdot})}\prod_k \frac{\Gamma(\alpha\beta_k + n_{rk})}{\Gamma(\alpha\beta_k)},
\qquad
\frac{\Gamma(x + n)}{\Gamma(x)} = \sum_{m=1}^{n} s(n, m)\, x^m ,
```

where $`n_{rk}`$ counts the transitions from $`r`$ into state $`k`$ and $`s(n,m)`$ are the unsigned
Stirling numbers of the first kind (the table counts of the Chinese restaurant franchise). The
expansion turns the dependence on $`\beta`$ into monomials $`\beta_k^{m_{\cdot k}}`$, whose expectation
is closed-form under both priors of $`\beta`$:

```math
p(\mathcal P \mid \alpha,\gamma) = \sum_{m}\ \prod_r \frac{\Gamma(\alpha)}{\Gamma(\alpha+n_{r\cdot})}\ \prod_{r,k} s(n_{rk}, m_{rk})\,\alpha^{m_{rk}}
\times
\begin{cases}
\dfrac{K!}{(K-k)!}\ \dfrac{\Gamma(\gamma)}{\Gamma(\gamma + m_{\cdot\cdot})}\ \displaystyle\prod_{k} \frac{\Gamma(\gamma/K + m_{\cdot k})}{\Gamma(\gamma/K)} & \text{weak limit},\\[3ex]
\gamma^{k}\ \dfrac{\Gamma(\gamma)}{\Gamma(\gamma + m_{\cdot\cdot})}\ \displaystyle\prod_{k} \Gamma(m_{\cdot k}) & \text{exact HDP (Ewens EPPF of the tables)}.
\end{cases}
```

$`k`$ is the number of blocks, $`m_{rk} \in \{1..n_{rk}\}`$ the number of tables, and the factor
$`K!/(K-k)!`$ counts the labellings of a partition in the truncated model. A path over seven nodes
has seven customers, so the sum over table configurations has at most a few dozen terms.
`franchise_terms` enumerates them once per partition and `log_prior_partition` evaluates the
prior vectorised over $`(\alpha, \gamma)`$ ([`core.py`](../python/dwt_hdphmm/inference/core.py)).
The tests check that it sums to one over the 877 partitions, that the weak-limit version matches a
Monte Carlo integration over $`\beta`$ of the labelled-path probability (K = 3, T = 3), and that it
converges to the HDP version as K grows.

### 14.2.2 Concentrations and summaries

The posterior over partitions and concentrations is

```math
p(\mathcal P, \alpha, \gamma \mid Y) \propto p(\mathcal P \mid \alpha,\gamma)\ p(\alpha)\,p(\gamma)\ \prod_{B \in \mathcal P} Z(B).
```

$`\alpha`$ and $`\gamma`$ are integrated on an 81 × 81 grid, logarithmic between $`10^{-4}`$ and 50, with
trapezoid weights in $`\log\alpha, \log\gamma`$. The prior part does not depend on the data, so it is
computed once per model and cached (the first exact posterior of a process takes 1.6 s for the weak
limit, 1.1 s for the HDP); one exact posterior then takes 0.06–0.4 s. Against a 301-point
grid, the 81-point grid changes the partition law by a total variation of at most 8·10⁻⁸ and the
log evidence by at most 2.2·10⁻⁷ on the two problems we checked (fold A, and S3 with J = 5).

Given a partition, every block amplitude has the Student-t posterior of its NIG factor, so the
posterior moments of the seven amplitudes are exact mixtures:

```math
\mathbb E[a_t \mid Y] = \sum_{\mathcal P} p(\mathcal P \mid Y)\, m_n(B_t), \qquad
\operatorname{Var}[a_t \mid Y] = \sum_{\mathcal P} p(\mathcal P \mid Y)\Big(\frac{b_n}{(a_n - 1)\kappa_n} + m_n^2\Big) - \mathbb E[a_t\mid Y]^2 ,
```

with $`B_t`$ the block of bin $`t`$. On fold A the exact posterior reproduces the repository sampler of
Sect. 10.6: means 1.0081, 1.0574, 1.2895, 0.8751, 0.1271, 0.0029, 0.0031 and P(bins 6 and 7 tied) = 0.963
(the sampler: 1.0081 … 0.0031 and 0.964).

![exact posterior](figures/inference/i02_exact_posterior.png)

*Figure 14.2 — the exact posterior of fold A: data and amplitudes (a), the most probable
partitions under the three priors (b), the joint posterior of the concentrations (c), their
marginals against the Gamma(1, 1) prior (d), the co-assignment matrix (e) and the probability of
the one undecided tie on every fold (f).*

Two observations from the figure. The posterior of α equals its prior: in the dominant partitions
every restaurant has a single customer, and $`\Gamma(\alpha)\alpha/\Gamma(\alpha+1) = 1`$, so one chain
over seven bins carries no information about α. γ is pulled up (posterior mean 3.28) because six
distinct dishes are served. Among the folds, A, B and S tie bins 6 and 7 with probability
0.96–0.99, C leaves them apart with 0.79 and D with 0.99 (Fig. 14.2 f).

## 14.3 One currency for all engines

Every engine returns a `Posterior`
([`core.py`](../python/dwt_hdphmm/inference/core.py)): a law over partitions, the mean and
standard deviation of the seven amplitudes, the co-assignment matrix $`P(z_s = z_t \mid Y)`$, the law
of the number of states, posterior summaries of α and γ, the log evidence or the variational
objective, the run time and per-iteration traces.

* **Samplers** report the empirical law of the canonical partitions of their kept sweeps; amplitude
  moments are Rao–Blackwellised with the block posteriors of Sect. 14.2.2.
* **EM and VB** produce a chain posterior $`q(z) \propto \pi_0(z_1)\prod_t A(z_{t-1}, z_t)\prod_t L_t(z_t)`$
  (with true or expected log parameters). Its partition law is computed exactly by
  `hmm.partition_law`: states whose smoothed marginal never exceeds $`10^{-10}`$ are dropped and the
  remaining $`K_\text{eff}^7`$ paths are enumerated and mapped to their partitions; the co-assignment
  matrix comes from the posterior transition kernels $`P(z_{t+1} \mid z_t, Y) = \xi_t / r_t`$.
* **Single-path engines** (hard EM, SVA) report a point mass.

Engines are compared with their exact target by the total-variation distance between the partition
laws, the largest co-assignment error, the amplitude error and the ratio of posterior standard
deviations (`compare`).

![Exact probabilities of ten groupings; Gibbs sampling approaches them, EM and variational Bayes choose one](motion/engines.gif)

*Moving figure: the first pair of fold A alone, a problem that leaves many partitions open. Black: exact probabilities of the eight likeliest partitions and of the
two that EM and variational Bayes choose. The colours: `gibbs-repo` after 1 to 6,000 sweeps, `em`, `vb`. The distance is the total variation over all 877.*

## 14.4 Markov chain Monte Carlo

All samplers draw from the portable generator of the repository (MINSTD, Box–Muller,
Marsaglia–Tsang; Sect. 4.5), record per sweep the canonical partition, the number of states, α, γ and a
log density, and discard the first sweeps as burn-in (3000 sweeps, 1000 burn-in on the pilot data;
2000 / 500 on the synthetic data). All start from the two-state seed of the learner (Daub-8 amplitude
≥ 0.5 → state 1, otherwise state 2) unless stated otherwise.

### 14.4.1 `gibbs-repo` — the repository sampler

`HDPHMM.sweep_shared_collapsed`, unchanged (Sect. 10.6): every node block is re-seated with the
emissions integrated out and $`(\pi_0, \pi, \beta)`$ held fixed; then tables, $`\beta`$, $`\pi`$, emission
parameters and the concentrations are drawn, the concentrations last, both with Teh's
auxiliary-variable updates. Two details matter for the target. The update of γ by the
auxiliary-variable method uses the conditional of the exact HDP, while the model is the weak limit;
and α, γ are drawn after $`\beta`$ and $`\pi`$ from conditionals that integrate $`\beta`$ and $`\pi`$ out, so
the $`\pi`$ used in the next sweep was drawn under the previous α. The measured distance to the
weak-limit target is small (total variation 0.002–0.032 on the five pilot folds, Sect. 15.3).

### 14.4.2 `gibbs-ffbs` — weak-limit blocked Gibbs (Fox et al. 2011)

The whole path is drawn by forward filtering, backward sampling given $`(\pi_0, \pi, \mu, \sigma^2)`$.
The order of one sweep keeps every step an exact conditional of the weak-limit model:

1. $`z \mid \pi, \theta, Y`$ — FFBS (one uniform per node);
2. table counts $`m_{rk} \mid z, \alpha, \beta`$ — Chinese restaurant table (CRT) draws;
3. $`\alpha \mid z, m`$ — Teh's auxiliary variables, $`p(\alpha \mid z, m) \propto p(\alpha)\,\alpha^{m_{\cdot\cdot}}\prod_r \Gamma(\alpha)/\Gamma(\alpha + n_{r\cdot})`$;
4. $`\gamma \mid m`$ — slice sampling (Neal 2003) of $`\log\gamma`$ under the weak-limit conditional
   $`p(\gamma)\,\Gamma(\gamma)/\Gamma(\gamma+m_{\cdot\cdot})\prod_k \Gamma(\gamma/K + m_{\cdot k})/\Gamma(\gamma/K)`$;
5. $`\beta \mid m, \gamma \sim \operatorname{Dir}(\gamma/K + m_{\cdot k})`$, then $`\pi_r \mid z, \alpha, \beta \sim \operatorname{Dir}(\alpha\beta + n_{r\cdot})`$;
6. $`(\mu_k, \sigma_k^2) \mid z, Y`$ — conjugate NIG draws; empty states draw from the prior.

$`(\alpha, \gamma, \beta, \pi)`$ given the tables factorises into $`p(\alpha \mid z, m)\ p(\gamma \mid m)\ p(\beta \mid m, \gamma)\ p(\pi \mid z, \alpha, \beta)`$,
so steps 3–5 are one exact block update.

### 14.4.3 `pgibbs` — particle Gibbs with ancestor sampling (Andrieu et al. 2010; Lindsten et al. 2014)

Step 1 of `gibbs-ffbs` is replaced by one conditional SMC sweep with ten particles, the locally
optimal proposal $`q(z_t \mid z_{t-1}) \propto \pi_{z_{t-1}}(z_t)\,L_t(z_t)`$ (incremental weight
$`\sum_k \pi_{z_{t-1}}(k)L_t(k)`$), and ancestor sampling of the reference trajectory with weights
$`w_{t-1}^{(i)}\,\pi_{z^{(i)}_{t-1}}(z^\ast_t)`$. Steps 2–6 are unchanged. On a chain of seven nodes FFBS is exact
and cheaper; the particle sampler is included because it is the generic alternative when exact
message passing is not available.

### 14.4.4 `gibbs-da` — direct assignment (Teh et al. 2006; Fox et al. 2011)

Transition rows and emissions are integrated out; only the global weights
$`(\beta_1..\beta_k, \beta_\text{rest})`$, α and γ are explicit. Each bin is re-assigned with the
HMM version of the franchise conditional,

```math
P(z_t = k \mid z_{-t}, \beta, Y) \propto (\alpha\beta_k + n_{z_{t-1}k})\,
\frac{\alpha\beta_{z_{t+1}} + n_{k z_{t+1}} + \mathbb 1[z_{t-1} = k = z_{t+1}]}{\alpha + n_{k\cdot} + \mathbb 1[z_{t-1} = k]}\;
\frac{Z(B_k \cup \{t\})}{Z(B_k)},
\qquad
P(z_t = \text{new}) \propto \alpha\beta_\text{rest}\,\beta_{z_{t+1}}\, Z(\{t\}),
```

with counts that exclude the two transitions touching $`t`$. A new state splits $`\beta_\text{rest}`$ by a
Beta(1, γ) stick; an emptied state returns its weight. Then come CRT tables, α and γ by Teh's
auxiliary variables (exact-HDP conditionals) and $`\beta \sim \operatorname{Dir}(m_{\cdot 1},\dots,m_{\cdot k},\gamma)`$.

### 14.4.5 `beam` — beam sampler (Van Gael et al. 2008)

Slice variables $`u_t \sim U(0, \pi_{z_{t-1}z_t})`$ make the set of reachable transitions finite.
Represented states are added by stick breaking — new $`\beta`$ from Beta(1, γ), every row's remaining
mass split by Beta(αβ_new, αβ_rest), a new row from Dir(αβ) and new emission parameters from the
prior — until every row's remaining mass is below $`\min_t u_t`$ (at most 200 states). The path is then
drawn by FFBS restricted to transitions with $`\pi \gt u_t`$, unused states are dropped and the parameters
follow the order of `gibbs-ffbs` with the exact-HDP conditionals.

### 14.4.6 `split-merge` — collapsed partition sampler (Jain & Neal 2004)

The state of the chain is the partition itself plus (α, γ); the target is the exact collapsed
density of Sect. 14.2.1, evaluated with the cached franchise terms and the log evidence of all
$`2^7 - 1`$ bin subsets. One sweep is a single-site Gibbs scan (each bin to any existing block or a new
one), three Jain–Neal split–merge proposals with restricted-Gibbs launch states (three intermediate
scans) accepted by Metropolis–Hastings, and slice-sampling updates of $`\log\alpha`$ and $`\log\gamma`$. It
runs on the exact HDP by default (`model="weak-limit"` gives the other target).

## 14.5 Point estimates

### 14.5.1 `em`, `em-k12` — Baum–Welch EM (Dempster et al. 1977; Rabiner 1989)

For a fixed number of states K, EM maximises

```math
\log p(Y \mid \pi_0, A, \mu, \sigma^2) + \sum_k \log \operatorname{NIG}(\mu_k, \sigma_k^2)
```

— maximum likelihood for the initial and transition probabilities and the posterior mode for the
emissions. The E-step is forward–backward on the shared chain; the M-step sets
$`\pi_0 = r_1`$, $`A_{jk} \propto \sum_t \xi_t(j,k)`$, $`\mu_k = m_n`$ and $`\sigma_k^2 = b_n/(a_n + 3/2)`$ (the joint
NIG mode) from the responsibility-weighted statistics. Means start at the weighted means of K
randomly chosen bins; six restarts per K keep the best objective. `em` chooses K in 1..7 by
BIC $`= -2\log p(Y\mid\hat\Theta) + p_K \log(JT)`$ with $`p_K = (K-1) + K(K-1) + 2K`$ (Schwarz 1978);
`em-k12` keeps K = 12, the truncation of the Bayesian model. The reported posterior is the plug-in
chain posterior $`p(z \mid Y, \hat\Theta)`$. The EM objective is monotone (tested).

### 14.5.2 `hard-em` — Viterbi training

The E-step is replaced by the Viterbi path and the M-step uses its hard counts
(segmental k-means). K is chosen by the complete-data criterion
$`-2\log p(Y, \hat z \mid \hat\Theta) + p_K\log(JT)`$ (ICL-BIC, Biernacki et al. 2000). The result is a
single path.

### 14.5.3 `sva`, `sva-exact` — small-variance asymptotics (Roychowdhury et al. 2013)

Letting the emission variance go to zero while scaling the transition log-probabilities by λ and
the concentrations as $`\alpha = e^{-\lambda_1\beta}`$, $`\gamma = e^{-\lambda_2\beta}`$ ($`\beta = 1/2\sigma^2`$) turns the
HDP-HMM into the penalised k-means problem of the asymp-iHMM,

```math
\min_{K, z, \mu, T}\ \sum_{t}\sum_j w_{jt}\,(y_{jt} - \mu_{z_t})^2 + \lambda\sum_{t\ge 2} -\log T_{z_{t-1}z_t} + \lambda_1\sum_k (s_k - 1) + \lambda_2 (K - 1),
```

with $`T`$ the empirical transition frequencies, $`s_k`$ the number of distinct successors of state k
(summed over states with outgoing transitions) and $`K`$ the number of states. The weights $`w_{jt}`$
enter because the observation variance is $`\sigma^2/w_{jt}`$. Defaults: $`\lambda = 2s^2`$ (the weight of
the transition term in the HMM itself), $`\lambda_1 = \lambda_2 = s^2\log(JT)`$ with $`s^2`$ the pooled
within-bin variance — a BIC-like price per state that is our choice; the paper chose its
penalties by a grid search.

`sva` follows the algorithm of the paper: start from one state, update the path by dynamic
programming over the existing states plus a fresh state per node (unused transitions and new states
are charged in the step costs), give the nodes reached by one transition $`i \to j`$ a dedicated new
state when that lowers the objective, re-estimate means and transitions, and keep every proposal
only if the objective decreases. `sva-exact` minimises the same objective by enumerating the 877
partitions. The difference between the two isolates the optimiser from the objective: the paper's
moves create states but never merge them.

## 14.6 Variational Bayes

All three variational engines use the direct-assignment truncation of the HDP-HMM (Liang et al.
2007; Johnson & Willsky 2014): $`q(z)`$ is a chain on K active states, the initial row and every
active row have a Dirichlet factor over the K active states plus the aggregate rest of the infinite
state space, the emissions have NIG factors, and α = γ = 1. The optimal $`q(z)`$ is forward–backward
with the expected log potentials

```math
\tilde\pi_{rk} = \exp\{\psi(\theta_{rk}) - \psi(\textstyle\sum_l\theta_{rl})\},
\qquad
\log\tilde L_t(k) = -\tfrac{n_t}{2}\big(\log 2\pi + \log b_k - \psi(a_k)\big) + \tfrac12\sum_j\log w_{jt}
- \tfrac12\Big[\tfrac{a_k}{b_k}\sum_j w_{jt}(y_{jt} - m_k)^2 + \tfrac{1}{\kappa_k}\sum_j w_{jt}\Big],
```

and the global factors are $`\theta_r = M_r + \alpha\,\mathbb E[\beta]`$ (expected transition counts $`M`$) and
the NIG posterior of the responsibility-weighted statistics. The objective is evaluated after each
local step as

```math
\mathcal L = \log Z_\text{fb} - \sum_k \mathrm{KL}\big(q(\mu_k,\sigma_k^2)\,\|\,p\big)
+ \sum_{r}\Big[\mathbb E\,c_D(\alpha\beta) - c_D(\theta_r) + \sum_l (\alpha\,\mathbb E\beta_l - \theta_{rl})\,\mathbb E\log\pi_{rl}\Big]
+ \mathcal L_\beta ,
```

with $`c_D`$ the Dirichlet log normaliser and $`\log Z_\text{fb}`$ the normaliser of the forward pass.

| Engine | Global weights β | Objective | Other |
|---|---|---|---|
| `vb` | point estimate of the stick fractions $`u`$ (L-BFGS on the objective) | pseudo-bound: with a point mass on β it no longer bounds log p(Y) (Hughes et al. 2015) | K = 12, every bin starts in its own state; coordinate ascent to $`\lvert\Delta\mathcal L\rvert \le 10^{-9}\lvert\mathcal L\rvert`$, at most 500 iterations |
| `svi` | the same | the same, evaluated on all pairs every ten steps | minibatches of $`\max(1, J/5)`$ pairs; the chain is shared, so the minibatch likelihood is scaled by $`J/\lvert B\rvert`$ in the local step and in the emission statistics, while the transition counts are not; natural-gradient steps $`\rho_t = (1 + t)^{-0.6}`$ on the NIG natural parameters $`(\kappa, \kappa m, 2b + \kappa m^2, a)`$ and on θ; 400 steps |
| `memo-vb` | $`q(u_k) = \operatorname{Beta}(\rho_k\omega_k, (1-\rho_k)\omega_k)`$, optimised numerically | proper lower bound through $`c_D(\alpha\beta) \ge K\log\alpha + \sum_l\log\beta_l`$ (Hughes et al. 2015); the tests check $`\mathcal L \le \log p(Y)`$ | starts from one state; every lap proposes a birth (a random interval of 1–3 bins cut into two blocks, each given a new state, best cut kept), greedy merges of state pairs and deletes of states with less than one bin of mass, each kept only if $`\mathcal L`$ increases |

Memoized VB caches the sufficient statistics of batches of sequences and visits one batch per step
(Hughes et al. 2015). Here every pair observes the same chain, so a lap over batches of pairs
gives the same statistics as a full pass; the engine runs full passes and keeps the part of the
method that matters for this model — the proper bound and the moves that change the number of states.

## 14.7 Checkpoints and reproducibility

Iterative engines (samplers, VB, SVI, memoized VB) write a checkpoint every 500 iterations and at the
end: one `.npz` with the engine state (`s_*`), the per-iteration records so far (`r_*`), the iteration
counter, the elapsed time and the complete state of the portable generator (`rng_state`, `rng_buf`,
`rng_pos`, `rng_n`). `fit(..., checkpoint=path, resume=True)` continues an interrupted run, and the
continuation is bit-identical to an uninterrupted run (tested for `gibbs-ffbs`, `split-merge` and
`svi`). Deterministic engines (exact enumeration, EM, hard EM, SVA) write their final state. The
checkpoints of the comparison are kept in `results/inference/checkpoints/`: `fold_*/<engine>.npz` for
the pilot folds, `synthetic_folds/fold_*/` for the synthetic image galleries and
`synthetic/<scenario>_J<J>_r<rep>/` for the first replicate of every simulated scenario and size
(chapter 15).

## 14.8 Using the engines

```python
from dwt_hdphmm.inference import ENGINES, REFERENCE, compare, run
from dwt_hdphmm.inference.pilot import fold_problem
from dwt_hdphmm.rng import PortableRNG

problem = fold_problem("A")                       # gallery of fold A: 30 pairs, bins 1..7
exact = run("exact", problem)                     # 877 partitions, alpha and gamma integrated
post = run("gibbs-ffbs", problem, rng=PortableRNG(1), iters=3000, burn=1000,
           checkpoint="ck/gibbs-ffbs.npz")         # resume=True continues an interrupted run
print(post.top(3), post.amp_mean, post.amp_sd)
print(compare(post, run(REFERENCE["gibbs-ffbs"], problem)))   # TV, co-assignment, amplitude errors
```

Inside the learner:

```python
from dwt_hdphmm import Config, train
cfg = Config()
cfg.filter.engine = "exact"                       # or "vb", "em", "split-merge", ...
cfg.filter.engine_options = {}                    # keyword arguments of the engine
model = train(pairs, cfg)
```

or `python -m dwt_hdphmm train --images ... --engine exact --out model.npz`. With an engine other than
`gibbs`, every pair is fitted from the Daub-8 start and the engine runs once on all pairs; the
default `gibbs` keeps the sequential learner of Sect. 2.7 unchanged.

## 14.9 Tests

[`tests/test_inference.py`](../python/tests/test_inference.py) (24 tests):

* Bell numbers 1..877 and Stirling numbers; the partition prior sums to one (weak limit and HDP);
  the weak-limit prior matches a Monte Carlo integration over β; the weak limit converges to the HDP;
* the exact posterior equals a direct sum over partitions; amplitude moments and co-assignments are
  consistent;
* the exact partition law and pairwise co-assignment of a chain posterior match 20,000 FFBS draws;
* every sampler reaches its exact target (total variation < 0.15 after 4000 sweeps, from seven
  states, on a three-level problem with a posterior spread over many partitions; the test prior is
  centred on the data, so that the test measures correctness rather than mixing speed);
* checkpoint / resume is bit-identical (`gibbs-ffbs`, `split-merge`, `svi`);
* the EM and VB objectives are monotone, the memoized bound stays below the exact log evidence, the
  surrogate Dirichlet bound holds, SVA decreases its objective and never undercuts the global minimum;
* the learner runs with an engine (`engine="exact"`).

## References

* Andrieu, C., Doucet, A. and Holenstein, R. (2010). Particle Markov chain Monte Carlo methods.
  *J. R. Stat. Soc. B* 72(3), 269–342. [doi:10.1111/j.1467-9868.2009.00736.x](https://doi.org/10.1111/j.1467-9868.2009.00736.x)
* Biernacki, C., Celeux, G. and Govaert, G. (2000). Assessing a mixture model for clustering with the
  integrated completed likelihood. *IEEE TPAMI* 22(7), 719–725. [doi:10.1109/34.865189](https://doi.org/10.1109/34.865189)
* Dempster, A. P., Laird, N. M. and Rubin, D. B. (1977). Maximum likelihood from incomplete data via
  the EM algorithm. *J. R. Stat. Soc. B* 39(1), 1–22. [doi:10.1111/j.2517-6161.1977.tb01600.x](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x)
* Fox, E. B., Sudderth, E. B., Jordan, M. I. and Willsky, A. S. (2011). A sticky HDP-HMM with
  application to speaker diarization. *Ann. Appl. Stat.* 5(2A), 1020–1056. [doi:10.1214/10-AOAS395](https://doi.org/10.1214/10-AOAS395)
* Hoffman, M. D., Blei, D. M., Wang, C. and Paisley, J. (2013). Stochastic variational inference.
  *JMLR* 14, 1303–1347. [arXiv:1206.7051](https://arxiv.org/abs/1206.7051)
* Hughes, M. C., Stephenson, W. and Sudderth, E. B. (2015). Scalable adaptation of state complexity
  for nonparametric hidden Markov models. *NeurIPS 28*. [proceedings](https://proceedings.neurips.cc/paper_files/paper/2015/file/2e65f2f2fdaf6c699b223c61b1b5ab89-Paper.pdf)
* Jain, S. and Neal, R. M. (2004). A split-merge Markov chain Monte Carlo procedure for the Dirichlet
  process mixture model. *J. Comput. Graph. Stat.* 13(1), 158–182. [doi:10.1198/1061860043001](https://doi.org/10.1198/1061860043001)
* Johnson, M. J. and Willsky, A. S. (2014). Stochastic variational inference for Bayesian time series
  models. *ICML*, PMLR 32. [proceedings](http://proceedings.mlr.press/v32/johnson14.pdf)
* Liang, P., Petrov, S., Jordan, M. I. and Klein, D. (2007). The infinite PCFG using hierarchical
  Dirichlet processes. *EMNLP-CoNLL*, 688–697. [ACL Anthology D07-1072](https://aclanthology.org/D07-1072/)
* Lindsten, F., Jordan, M. I. and Schön, T. B. (2014). Particle Gibbs with ancestor sampling.
  *JMLR* 15, 2145–2184. [jmlr.org](https://jmlr.org/papers/v15/lindsten14a.html)
* Neal, R. M. (2003). Slice sampling. *Ann. Statist.* 31(3), 705–767. [doi:10.1214/aos/1056562461](https://doi.org/10.1214/aos/1056562461)
* Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech
  recognition. *Proc. IEEE* 77(2), 257–286. [doi:10.1109/5.18626](https://doi.org/10.1109/5.18626)
* Roychowdhury, A., Jiang, K. and Kulis, B. (2013). Small-variance asymptotics for hidden Markov
  models. *NeurIPS 26*. [proceedings](https://proceedings.neurips.cc/paper_files/paper/2013/file/a0e2a2c563d57df27213ede1ac4ac780-Paper.pdf)
* Schwarz, G. (1978). Estimating the dimension of a model. *Ann. Statist.* 6(2), 461–464.
  [doi:10.1214/aos/1176344136](https://doi.org/10.1214/aos/1176344136)
* Teh, Y. W., Jordan, M. I., Beal, M. J. and Blei, D. M. (2006). Hierarchical Dirichlet processes.
  *J. Am. Stat. Assoc.* 101(476), 1566–1581. [doi:10.1198/016214506000000302](https://doi.org/10.1198/016214506000000302)
* Van Gael, J., Saatci, Y., Teh, Y. W. and Ghahramani, Z. (2008). Beam sampling for the infinite
  hidden Markov model. *ICML*, 1088–1095. [doi:10.1145/1390156.1390293](https://doi.org/10.1145/1390156.1390293)
