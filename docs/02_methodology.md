# 2. Methodology

This chapter states the mathematics of every stage exactly as it is implemented. Equation,
figure and section numbers in parentheses — (Eq. 3), (Fig. 8), (Sect. 2-E) — refer to the
article; the code that implements each block is named at the end of its section.

**Notation.** LR image $`X \in \mathbb{R}^{n_r \times n_c}`$, HR image
$`Y \in \mathbb{R}^{2n_r \times 2n_c}`$. Scaling (lowpass) filter $`h`$ of even length
$`L = 2M`$ with $`M = 8`$; wavelet (highpass) filter $`g`$. Gallery of $`J`$ LR–HR pairs
$`(X_j, Y_j)`$. HMM states are indexed by $`k = 0,\dots,K-1`$.

---

## 2.1 The symmetric filter bank and its frequency-domain coefficients

The scaling filter is symmetric with even length (type-II linear phase). It is fully described
by its *half filter* $`c = (c_0,\dots,c_{M-1})`$, listed from the centre outwards:

```math
h = \big[\,c_{M-1},\ \dots,\ c_1,\ c_0,\ c_0,\ c_1,\ \dots,\ c_{M-1}\,\big].
```

Its frequency response is a pure delay times a real amplitude,

```math
H(e^{j\omega}) = \sum_{n=0}^{L-1} h[n]\,e^{-j\omega n}
= e^{-j\omega\frac{L-1}{2}}\,A(\omega),
\qquad
A(\omega) = 2\sum_{m=0}^{M-1} c_m \cos\!\big(\omega\,(m+\tfrac12)\big).
```

The **frequency-domain wavelet coefficients** of the article are the samples
$`A_k = A(\pi k/M)`$, $`k = 0,\dots,M-1`$:

```math
\mathbf{A} = D\,\mathbf{c},
\qquad
D_{km} = 2\cos\!\Big(\frac{\pi k\,(m+\tfrac12)}{M}\Big),
```

a scaled DCT-II, which is invertible: $`\mathbf{c}`$ and $`\mathbf{A}`$ carry the same
information, and a filter can be designed by choosing its $`M`$ amplitude samples.

![Seven sliders set the strength of seven frequencies; each changes the interpolated image in its own way](motion/equalizer.gif)

*Moving figure: the amplitudes as sliders of an equalizer. First each is moved alone, then all go to their learned positions.*

Two properties follow from the symmetry:

* $`A(\pi) = 0`$ for every half filter (type-II filters vanish at Nyquist), and $`A(-\omega) = A(\omega)`$.
  The article's 16-point grid $`\omega_q = 2\pi(q-1-M)/(2M)`$, $`q = 1,\dots,16`$, with DC at
  position 9 (the inset of Fig. 3) is therefore reproduced exactly by the 8 samples, their mirror
  images and the zero at $`-\pi`$.
* $`A_0 = \sum_n h[n]`$. The DC sample is held at $`A_0 = \sqrt{2}`$ — the normalised
  scaling filter — so that the LR image is a valid LL sub-band, $`LL_0 = 2X`$, and the HR estimate
  keeps the brightness of the LR image. The learnable quantities are the 7 normalised
  amplitudes

```math
a_k = A_k/\sqrt{2}, \qquad k = 1,\dots,7, \qquad a_0 \equiv 1 .
```

The highpass filter is the quadrature mirror of $`h`$ ("by the mother function the scaling
function is obtained", Sect. 2-B),

```math
g[n] = (-1)^n\,h[L-1-n], \qquad |G(e^{j\omega})| = |H(e^{j(\pi-\omega)})|,
```

antisymmetric when $`h`$ is symmetric. Every stage of the method therefore operates on the 8
numbers $`\mathbf{c}`$ (or $`\mathbf{a}`$).

*Code:* `filters.dct_design_matrix`, `half_to_amplitude`, `amplitude_to_half`, `half_to_full`,
`qmf`, `paper_grid_amplitude` · MATLAB `dh_filters`.

## 2.2 The Daub-8 start and the two-state seed

"It takes the normalized wavelet coefficients of Daub-8 in the frequency domain as the starting
point" (Sect. 2-D). The magnitude of the Daubechies scaling filter with $`N`$ vanishing moments
($`2N`$ taps) has the closed form

```math
|H_N(\omega)|^2 = 2\cos^{2N}\!\big(\tfrac{\omega}{2}\big)\sum_{k=0}^{N-1}\binom{N-1+k}{k}\sin^{2k}\!\big(\tfrac{\omega}{2}\big),
\qquad N = 8 \ \ (16 \text{ taps}).
```

The start imposes these magnitudes on the symmetric filter: $`A_k = |H_8(\pi k/8)|`$,
$`\mathbf{c}_{\text{start}} = D^{-1}\mathbf{A}`$. The result has exactly the Daub-8 magnitude at the
8 grid frequencies and linear phase — the symmetrised counterpart of Daub-8 (Fig. 2c of this
repository). Its normalised amplitudes are

| bin $`k`$ | 0 (DC) | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| $`\omega`$ | 0 | π/8 | 2π/8 | 3π/8 | 4π/8 | 5π/8 | 6π/8 | 7π/8 |
| $`a_k`$ (Daub-8 start) | 1 | 1.0000 | 0.9997 | 0.9703 | 0.7071 | 0.2419 | 0.0227 | 0.0001 |
| state of the seed | — | blue | blue | blue | blue | red | red | red |

and $`(|H(\omega)|^2 + |H(\omega+\pi)|^2)/2`$ stays within $`2\cdot10^{-3}`$ of 1 (Fig. 2d). The
original (extremal-phase) Daub-8 cannot be used as it is: its non-linear phase shifts the
reconstruction by a frequency-dependent delay, which costs 13.9 dB in the ablation study (A1,
Sect. 6.4). This is the "symmetricizing operation" that the article attaches to every sampling
step.

The **two-state seed** (Figs. 4–5) splits the 7 free coefficients at half the passband level:
$`a_k \ge 0.5`$ → blue state (central, large), otherwise red state (marginal, small). On the
16-point grid of the article the blue state covers positions 5–13 and the red state positions
1–4 and 14–16. The emission parameters of the two states are initialised from this split (blue
$`\mu = 0.92,\ \sigma = 0.10`$; red $`\mu = 0.09,\ \sigma = 0.09`$; Fig. 2b), which is the
two-state model of Eq. (2),

```math
f_W(w) = P(S_{\text{red}})\,f_{W|S}(w \mid S_{\text{red}}) + P(S_{\text{blue}})\,f_{W|S}(w \mid S_{\text{blue}}),
\qquad P(S_{\text{red}}) + P(S_{\text{blue}}) = 1 .
```

*Code:* `filters.daubechies_magnitude`, `daub8_start`, `hdphmm.two_state_assignment`,
`HDPHMM.init_params_from_assignment`.

![Daub-8 start](figures/fig02_daub8_two_state_start.png)

## 2.3 The 2D-DWT as matrices

One analysis stage of a length-$`n`$ signal with filter $`f`$ is

```math
y[k] = \sum_{t=0}^{L-1} f[t]\;\tilde{x}\big[2k + t - (\tfrac{L}{2}-1)\big],
\qquad k = 0,\dots,\tfrac{n}{2}-1,
```

so the window of output $`k`$ is centred at $`2k+\tfrac12`$ — the pixel-centre alignment of
bicubic and box down-sampling. $`\tilde{x}`$ is the half-sample symmetric extension
($`x[-1] = x[0]`$, $`x[n] = x[n-1]`$); the non-symmetric Daubechies baseline uses the periodic
extension. Collecting the coefficients in an $`\tfrac{n}{2}\times n`$ matrix $`A_f`$:

```math
LL = A_h X A_h^{\mathsf T},\quad
LH = A_g X A_h^{\mathsf T},\quad
HL = A_h X A_g^{\mathsf T},\quad
HH = A_g X A_g^{\mathsf T}.
```

Left multiplication filters the columns (vertical direction), right multiplication filters the
rows (horizontal direction). $`LH`$ is therefore lowpass row-wise and highpass column-wise, as in
the article: it responds to horizontal edges, which appear as "continuous row-wise peaks with
two-sided slopes toward top and bottom" (Fig. 7a). Synthesis is the transpose,

```math
\hat X = A_h^{\mathsf T} LL\, A_h + A_g^{\mathsf T} LH\, A_h + A_h^{\mathsf T} HL\, A_g + A_g^{\mathsf T} HH\, A_g .
```

With Haar, or any orthonormal filter in periodic mode, the pair is a perfect-reconstruction
transform (verified by the tests). With a learned symmetric filter the synthesis operator is
what the training optimises. **Wavelet zero padding**, the LL path alone, is

```math
\mathrm{WZP}(X; h) = A_h^{\mathsf T}\,(2X)\,A_h .
```

The three-level decomposition of the LR image (Fig. 1) applies the stage to $`LL`$ three times
and gives $`LL_3`$ and $`(LH_\ell, HL_\ell, HH_\ell)`$, $`\ell = 1,2,3`$.

*Code:* `dwt.analysis_matrix`, `dwt2`, `idwt2`, `wavedec2`, `waverec2`, `wzp` · MATLAB
`dh_analysis_matrix`, `dh_dwt2`, `dh_idwt2`, `dh_wavedec2`, `dh_wzp`.

![Analysis, trans-band computation and synthesis](diagrams/filter_bank.png)

## 2.4 The highest-PSNR filter of one LR–HR pair

"The purpose of the training process is to get the highest PSNR value of the original and
interpolated HR image for each sample" (Sect. 2-D). For pair $`j`$ the reconstruction

```math
\hat Y_j(\mathbf c) = A_{h(\mathbf c)}^{\mathsf T}\,(2X_j)\,A_{h(\mathbf c)}
```

is bilinear in $`\mathbf c`$ because every $`A_{h}`$ is linear in the taps. Its Jacobian is exact:

```math
\frac{\partial \hat Y_j}{\partial c_m} = B_m^{\mathsf T}(2X_j)A + A^{\mathsf T}(2X_j)B_m,
\qquad B_m = A_{h(\mathbf e_m)} .
```

Maximising the PSNR is minimising $`\lVert Y_j - \hat Y_j \rVert_F^2`$. The search runs over the
free amplitudes, $`\mathbf c = D^{-1}[\sqrt2, A_1,\dots,A_7]^{\mathsf T}`$, with
Levenberg–Marquardt (Marquardt scaling $`\mathrm{diag}(J^{\mathsf T}J)`$, $`\lambda_0 = 10^{-3}`$,
×4 after a rejected step, ÷3 after an accepted one, 8 iterations), started from the current
posterior filter (the Daub-8 start for the first pair). The Gauss–Newton (Laplace)
approximation of the likelihood gives the reliability of each estimate:

```math
\Sigma_j = \hat\sigma_j^2\,(J^{\mathsf T}J)^{-1},\qquad
\hat\sigma_j^2 = \frac{\mathrm{SSE}_j}{N_{\text{pix}} - 7},\qquad
v_{jk} = \mathrm{Var}(a_{jk}) = \tfrac12\,[\Sigma_j]_{kk}.
```

A nearly flat patch says little about the high-frequency bins; its $`v_{jk}`$ is large there.

![Three steps of Levenberg-Marquardt lead to the top of the PSNR landscape; every image pair has its own top](motion/landscape.gif)

*Moving figure: Levenberg–Marquardt on the PSNR landscape of one pair, seen over two of the seven amplitudes, then the optima of all
thirty pairs.*

*Code:* `filter_learning.wzp_and_jacobian`, `lm_fit` · MATLAB `dh_wzp_and_jacobian`, `dh_lm_fit`.

## 2.5 The HDP-HMM

**Dirichlet process mixture (Eq. 1).** $`G \sim \mathrm{DP}(\alpha, G_0)`$,
$`\theta_i \mid G \sim G`$, $`x_i \mid \theta_i \sim F(\theta_i)`$: an infinite mixture whose
number of occupied components is inferred.

**Hierarchical DP (Eq. 3).** Several groups share one discrete base measure:

```math
G_0 \sim \mathrm{DP}(\gamma, H),\qquad
G_{\text{Red}} \mid G_0 \sim \mathrm{DP}(\alpha, G_0),\qquad
G_{\text{Blue}} \mid G_0 \sim \mathrm{DP}(\alpha, G_0),\ \dots
```

In the hidden Markov form the groups are the transition distributions out of each state
(Fig. 6: $`G_{\text{Blue}}`$, $`G_{\text{Red}}`$ and any further state the data open). Sharing
$`G_0`$ means that every row of the transition matrix places its mass on the same atoms — the
same emission parameters:

```math
\beta \sim \mathrm{GEM}(\gamma),\quad
\pi_j \sim \mathrm{DP}(\alpha, \beta),\quad
z_1 \sim \pi_0,\quad
z_t \mid z_{t-1} \sim \pi_{z_{t-1}},\quad
y_t \mid z_t \sim \mathcal N\big(\mu_{z_t}, \sigma^2_{z_t}\big),\quad
(\mu_k, \sigma^2_k) \sim H .
```

The base measure is Normal–inverse-gamma, $`\sigma^2 \sim \mathrm{IG}(a_0, b_0)`$,
$`\mu \mid \sigma^2 \sim \mathcal N(m_0, \sigma^2/k_0)`$, and the concentrations have Gamma
hyper-priors $`\alpha, \gamma \sim \mathrm{Ga}(1, 1)`$. The sampler uses the weak-limit
truncation with $`K = 12`$ states,

```math
\beta \sim \mathrm{Dir}(\gamma/K,\dots,\gamma/K),\qquad \pi_j \sim \mathrm{Dir}(\alpha\beta),
```

which converges to the HDP as $`K \to \infty`$; with $`K = 12`$ the filter learner occupies 6–7
states. The two-state model of Eq. (2) is the case $`K = 2`$.

![HDP-HMM as implemented](diagrams/hdp_hmm_graphical_model.png)

## 2.6 Chinese-restaurant seating (Eqs. 4–10)

A new observation $`x_i`$ joins an existing cluster (table) with probability proportional to its
size and its predictive likelihood, or opens a new one with probability proportional to
$`\alpha`$ (Eqs. 7–8):

```math
P(z_i = k \mid z_{-i}, \mathbf x) \propto
\begin{cases}
\dfrac{n_k}{n+\alpha}\displaystyle\int P(x_i \mid \theta)\,P(\theta \mid G, \mathbf x_k)\,d\theta, & \text{existing cluster},\\[2ex]
\dfrac{\alpha}{n+\alpha}\displaystyle\int P(x_i \mid \theta)\,P(\theta \mid G)\,d\theta, & \text{new cluster}.
\end{cases}
```

With the conjugate base measure the integrals are Gaussian (Eqs. 9–10):

```math
\int P(x_i\mid\theta)P(\theta\mid G,\mathbf x_k)\,d\theta = \mathcal N\big(x_i;\ m_k,\ \sigma_k^2(1 + 1/\kappa_k)\big),
\quad m_k = \frac{k_0 m_0 + n_k \bar x_k}{\kappa_k},\quad \kappa_k = k_0 + n_k ,
```

```math
\int P(x_i\mid\theta)P(\theta\mid G)\,d\theta = \mathcal N\big(x_i;\ m_0,\ \tfrac{b_0}{a_0-1}(1 + 1/k_0)\big).
```

Eq. (9)–(10) of the article, $`\tfrac{n_k}{n+\alpha}\mathcal N(X, \tfrac{n\bar x}{n+1}, 1)`$ and
$`\alpha\,\mathcal N(X, 0, 1)`$, are the special case $`m_0 = 0`$, $`k_0 = 1`$ with unit
variances. The frequency coefficients of the first LR–HR pair are seated one at a time against
the two-state seed with these conditionals; this is the random initial assignment that the
blocked Gibbs sampler then corrects ("by updating $`z_i`$ and incrementally changing all the
assignments ... they correct themselves").

![Guests join tables in proportion to the guests already there, or open a new one](motion/restaurant.gif)

*Moving figure: the seating rule without the likelihood, $`\alpha = 1`$. The bars are the probabilities $`n_k/(n+\alpha)`$ and
$`\alpha/(n+\alpha)`$ for the next guest.*

*Code:* `HDPHMM.crp_seat` · MATLAB `DhHdpHmm.crp_seat`.

## 2.7 Filter learning: the blocked Gibbs cycle over the frequency bins

After $`j`$ pairs the data are the frequency-coefficient sequences
$`y_{it} = a_{it}`$, $`i = 1..j`$, $`t = 1..7`$ (bins $`\pi/8 \dots 7\pi/8`$). The chain runs
along the frequency index, so the transition matrix holds the blue→blue, blue→red, red→blue,
red→red probabilities of Fig. 5 and those of any further state. All pairs observe the **same**
filter, so one hidden path $`z_1..z_7`$ is shared by all rows — the "tying" of coefficients to
clusters: bins in one state share one mean amplitude. Each pair enters with the precision of its
own likelihood,

```math
y_{it} \mid z_t = k \ \sim\ \mathcal N\big(\mu_k,\ \sigma_k^2 / w_{it}\big),
\qquad w_{it} = \frac{\operatorname{median}_{i',t'} v_{i't'}}{v_{it}} .
```

One sweep (one "full cycle"; Fig. 3, learning box, steps 3 → 2 → 1):

1. **Posterior of the clusters (state update).** Each node block — the $`j`$ observations of
   bin $`t`$ — is re-seated with the collapsed conditional of Eqs. (4)–(6), the emission
   parameters integrated out:

```math
P(z_t = k \mid z_{-t}, Y) \propto \pi_{z_{t-1},k}\;\pi_{k,z_{t+1}}\;
\frac{Z\big(\mathcal S_k \cup \{y_{\cdot t}\}\big)}{Z\big(\mathcal S_k\big)},
```

   where $`\mathcal S_k`$ are the other blocks currently in state $`k`$ and $`Z`$ is the weighted
   Normal–inverse-gamma evidence; an empty state gives the prior predictive — a new cluster. For
   $`n`$ observations with weights $`w_i`$:

```math
\log Z = \tfrac12\sum_i \log w_i - \tfrac n2\log 2\pi + \tfrac12\log\tfrac{k_0}{k_n}
+ a_0\log b_0 - a_n\log b_n + \log\Gamma(a_n) - \log\Gamma(a_0),
```
```math
k_n = k_0 + \textstyle\sum_i w_i,\quad
m_n = \dfrac{k_0 m_0 + \sum_i w_i y_i}{k_n},\quad
a_n = a_0 + \tfrac n2,\quad
b_n = b_0 + \tfrac12\Big(k_0 m_0^2 + \textstyle\sum_i w_i y_i^2 - k_n m_n^2\Big).
```

2. **Transition counts** $`n_{0k}`$ (first node) and $`n_{jk}`$ (transitions $`j \to k`$).
3. **Table counts** of the Chinese restaurant franchise (CRT distribution):
   $`m_{jk} = \sum_{i=1}^{n_{jk}} \mathrm{Bernoulli}\big(\tfrac{\alpha\beta_k}{\alpha\beta_k + i - 1}\big)`$.
4. **Global weights** $`\beta \sim \mathrm{Dir}(\gamma/K + \sum_j m_{jk})`$.
5. **Group weights** (G-Blue, G-Red, ...) $`\pi_0 \sim \mathrm{Dir}(\alpha\beta + n_0)`$,
   $`\pi_j \sim \mathrm{Dir}(\alpha\beta + n_j)`$.
6. **Mixture parameters** $`\sigma_k^2 \sim \mathrm{IG}(a_n, b_n)`$,
   $`\mu_k \sim \mathcal N(m_n, \sigma_k^2/k_n)`$ with the weighted statistics above.
7. **Hyper-parameters** $`(\alpha, G)`$ by the auxiliary-variable method of Teh et al. (2006):
   for every restaurant $`r`$ with $`n_r`$ customers $`w_r \sim \mathrm{Beta}(\alpha+1, n_r)`$,
   $`s_r \sim \mathrm{Bernoulli}\big(\tfrac{n_r}{n_r+\alpha}\big)`$ and
   $`\alpha \sim \mathrm{Ga}\big(1 + m_{\cdot\cdot} - \sum_r s_r,\ 1 - \sum_r \log w_r\big)`$;
   $`\eta \sim \mathrm{Beta}(\gamma+1, m_{\cdot\cdot})`$ and $`\gamma`$ from the two-component
   Gamma mixture with shapes $`1 + \bar K`$ and $`\bar K`$, rate $`1 - \log\eta`$ and odds
   $`\bar K / (m_{\cdot\cdot}(1-\log\eta))`$, $`\bar K`$ being the number of occupied dishes.

After a burn-in of half the sweeps the sampled amplitude $`\mu_{z_t}`$ of every bin is averaged:
the posterior mean $`\hat a_t`$, with its posterior standard deviation. The **symmetrising step**
maps it back to a filter,

```math
\hat{\mathbf c} = D^{-1}\,\sqrt2\,[1, \hat a_1, \dots, \hat a_7]^{\mathsf T},\qquad
\hat h = [\hat c_7,\dots,\hat c_0,\hat c_0,\dots,\hat c_7],\qquad
\hat g[n] = (-1)^n\hat h[15-n].
```

*Code:* `HDPHMM.sweep_shared_collapsed`, `nig_log_evidence_w`, `sample_tables`,
`sample_emissions`, `sample_hyper`, `filter_learning.learn_filter` · MATLAB `DhHdpHmm`,
`dh_nig_log_evidence_w`, `dh_learn_filter`.

![One blocked Gibbs sweep](diagrams/blocked_gibbs_cycle.png)

![One frequency after the other is taken out of its group and seated again; the counts approach the exact probabilities](motion/gibbs_cycle.gif)

*Moving figure: the state update on the first pair of fold A, with all parameters integrated out. Left: the exact conditional probability of every
group for the bin in turn. Right: share of the sweeps in which two bins sit together (lower half) against the exact probability (upper half).*

## 2.8 Sequential learning

"The algorithm takes the output as initial distribution for the next LR–HR set of dataset"
(Sect. 2-D). For $`j = 1,\dots,J`$:

1. LM fit of pair $`j`$ from the current posterior filter → $`\mathbf a_j`$, $`\mathbf v_j`$;
2. $`j = 1`$: Chinese-restaurant seating of $`\mathbf a_1`$ against the two-state seed;
   $`j \gt 1`$: the current path is kept;
3. Gibbs cycle over all $`j`$ sequences seen so far: 100 sweeps, 1,000 after the last pair
   (the article samples 10,000 times per cycle; `Config.paper()` reproduces that budget,
   Sect. 6.8 measures its effect);
4. posterior filter → starting filter of pair $`j+1`$.

![Sequential learning](diagrams/sequential_learning.png)

![The learned filter after 0 to 30 image pairs, and what it makes of an unseen image](media/filter_learning.gif)

*Moving figure: the posterior filter after every pair of the gallery of fold B, and the test image `text` interpolated with it.*

## 2.9 Trans-band computation (Sect. 2-E)

The three level-1 detail sub-bands of the LR image ($`n_r/2 \times n_c/2`$) are carried to
level 0 ($`n_r \times n_c`$, the detail sub-bands of the HR image) by a direction-aware 2×
expansion that follows the patterns of Fig. 7.

**Geometry.** With the half-sample symmetric filter bank, level-1 coefficient $`k`$ is centred
between level-0 samples $`2k`$ and $`2k+1`$. Level-0 sample $`p`$ therefore sits at level-1
coordinate

```math
u_p = \frac p2 - \frac14 ,
```

so every level-0 sample is a new position at a quarter offset from its parent (Fig. 7a of this
repository). The literal grid-aligned reading of Fig. 8 of the article (parents copied to the
even positions, $`u_p = p/2`$) is kept as an ablation variant (A10).

**Cubic spline** (not-a-knot) evaluated at $`u_p`$: a fixed $`2n \times n`$ matrix $`S`$.

**Curvature-preserving curve fitting (CPCF).** "A curve-fitting algorithm aimed at maintaining
the curvature of the hillsides ... the convexity of the changes is the determining factor in
filling blank pixels". On the gap $`[i, i+1]`$ the fill is the quadratic through the two end
samples whose second derivative is the minmod of the neighbouring second differences:

```math
d_i = v_{i-1} - 2v_i + v_{i+1},\qquad
\kappa_i = \operatorname{minmod}(d_i, d_{i+1}),\qquad
q_i(s) = v_i + s\,(v_{i+1}-v_i) + \tfrac{\kappa_i}{2}\,s\,(s-1),
```

with $`\operatorname{minmod}(a,b) = \operatorname{sign}(a)\min(|a|,|b|)`$ if $`ab \gt 0`$ and 0
otherwise. Sample $`p = 2k+1`$ is $`q_k(\tfrac14)`$, sample $`p = 2k`$ is $`q_{k-1}(\tfrac34)`$;
the signal is padded half-sample symmetrically by two samples. Where a hill is consistently
concave (its top) or convex (its tails) the curvature is kept; across an inflection — the steep
flank — $`\kappa = 0`$ and the fill is linear, so no overshoot and no ringing are created
(Fig. 7b–c). Linear and quadratic data are reproduced exactly.

**Orientation rules.**

| Band | Along the edge | Across the edge | Operator |
|---|---|---|---|
| $`LH`$ (horizontal edges) | cubic spline row-wise | CPCF column-wise | $`T_{LH} = \mathrm{CPCF}_{\text{col}}(LH_1\,S^{\mathsf T})`$ |
| $`HL`$ (vertical edges) | cubic spline column-wise | CPCF row-wise | $`T_{HL} = \mathrm{CPCF}_{\text{row}}(S\,HL_1)`$ |
| $`HH`$ | cubic spline in both directions | — | $`T_{HH} = S\,HH_1\,S^{\mathsf T}`$ |

*Code:* `transband.eval_positions`, `spline_matrix`, `minmod`, `cpcf_expand`, `transband` ·
MATLAB `dh_spline_matrix`, `dh_cpcf_expand`, `dh_transband`.

![Trans-band geometry](figures/fig07_transband_geometry.png)

![New values are placed between old ones: a smooth line along an edge, a curve that keeps its curvature across it](motion/transband.gif)

*Moving figure: the spline along an edge, the curvature-preserving fit across it (red: the spline there), then both on the LH band of `camera`.*

## 2.10 Inter-scale dependency model (Sect. 2-C)

"Hidden states of the HMM correspond to the finer scale of DWT, and observed states correspond
to the coarse scale, and HDP-HMM models statistical dependencies across wavelet scales." For
every level-1 coefficient $`(r, c)`$ of the LR image and every orientation the quad-tree path is a
chain of four nodes:

| Node | Level | Observation |
|---|---|---|
| $`z_3`$ | 3 | $`y_3 = \text{std.}\ \log_2(1 + \lvert W_3(\lfloor r/4\rfloor, \lfloor c/4\rfloor)\rvert)`$ |
| $`z_2`$ | 2 | $`y_2 = \text{std.}\ \log_2(1 + \lvert W_2(\lfloor r/2\rfloor, \lfloor c/2\rfloor)\rvert)`$ |
| $`z_1`$ | 1 | $`y_1 = \text{std.}\ \log_2(1 + \lvert W_1(r, c)\rvert)`$ |
| $`z_0`$ | 0 | hidden at test time; in training the 4 children $`(w_c, t_c)`$ |

"std." is standardisation with the training mean and standard deviation of the orientation.
$`t_c`$ is the trans-band shape at child $`c`$ and $`w_c`$ the true level-0 coefficient: the
detail sub-band of the residual $`R = Y - \mathrm{WZP}(X)`$ that the LL path leaves. The finest
state selects a regression gain,

```math
w_c \mid z_0 = k \ \sim\ \mathcal N\big(a_k\,t_c,\ s_k^2\big),\qquad
s_k^2 \sim \mathrm{IG}(2, 1),\quad a_k \mid s_k^2 \sim \mathcal N(0, s_k^2),
```

so the HDP decides how many gain regimes exist and the transition matrix carries the
dependency from the coarse states to the finest one. Training draws 512 chains per pair and
orientation (15,360 chains for $`J = 30`$) and runs the blocked sampler of Sect. 2.7 with forward
filtering–backward sampling of all chains in place of the collapsed node update (150 sweeps,
burn-in 75, every 15th sweep kept → 5 posterior samples). The initial assignment is the
two-state split at the standardised value 0, the finest node starting in its parent's state.

**Prediction** is Bayesian model averaging over the kept samples $`s`$: forward filtering over
levels 3, 2, 1 and one transition to level 0,

```math
P(z_0 = k \mid y_3, y_2, y_1) = \sum_j \alpha_1(j)\,\Pi_{jk},\qquad
G(r,c) = \frac1S\sum_{s=1}^{S}\sum_k P^{(s)}(z_0 = k \mid \cdot)\,a^{(s)}_k,
```

```math
\widehat{LH}_0 = (G_{LH}\!\uparrow 2)\odot T_{LH},\quad
\widehat{HL}_0 = (G_{HL}\!\uparrow 2)\odot T_{HL},\quad
\widehat{HH}_0 = (G_{HH}\!\uparrow 2)\odot T_{HH},
```

where $`\uparrow 2`$ copies a level-1 value to its 2×2 children.

![From three scales of a small image hidden states predict the size of the lost details; the sign stays unknown](motion/coarse_to_fine.gif)

*Moving figure: the size $`(\mathbb E\, s_{z_0}^2)^{1/2}`$ that the chains expect for the lost LH details of `camera` after they have seen level 3, levels 3–2 and levels
3–1, against the true size. The rank correlation is taken over the whole band.*

The HR estimate is the inverse
2D-DWT with the LR image as the LL sub-band (Figs. 2 and 9):

```math
\hat Y = A_h^{\mathsf T}(2X)A_h + A_g^{\mathsf T}\widehat{LH}_0A_h + A_h^{\mathsf T}\widehat{HL}_0A_g + A_g^{\mathsf T}\widehat{HH}_0A_g .
```

*Code:* `interscale.chain_observations`, `children`, `residual_details`, `train_interscale`,
`forward_gain`, `predict_details`, `model.Model.interpolate` · MATLAB `dh_chain_observations`,
`dh_train_interscale`, `dh_forward_gain`, `dh_predict_details`, `dh_interpolate`.

## 2.11 Complexity

| Stage | Cost | Measured (Python, one thread, $`J = 30`$) |
|---|---|---|
| LM fit of one pair (128 × 128 HR) | $`O(N_{\text{pix}}\,M)`$ per iteration for the Jacobian | — |
| one filter Gibbs sweep | $`O(TK)`$ evidences + $`(K+2)`$ Dirichlet draws of size $`K`$ | 3,900 sweeps + 30 LM fits: 10 s |
| inter-scale training | FFBS $`O(N\,T\,K^2)`$ per sweep, $`N = 15{,}360`$, $`T = 4`$ | 150 sweeps × 3 orientations: 19 s |
| interpolation of one image | 3-level DWT $`O(N_{\text{pix}}L)`$, trans-band $`O(N_{\text{pix}})`$, forward filtering $`O(N_{\text{pix}}K^2 S)`$ | 47–225 ms (mean 153 ms) for 0.07–0.27 MP |

## References

* Y. W. Teh, M. I. Jordan, M. J. Beal, D. M. Blei, "Hierarchical Dirichlet processes", *JASA* 101 (2006) — HDP, Chinese restaurant franchise, auxiliary-variable concentration updates.
* E. B. Fox, E. B. Sudderth, M. I. Jordan, A. S. Willsky, "A sticky HDP-HMM with application to speaker diarization", *Ann. Appl. Stat.* 5 (2011) — weak-limit blocked Gibbs sampler for the HDP-HMM.
* M. S. Crouse, R. D. Nowak, R. G. Baraniuk, "Wavelet-based statistical signal processing using hidden Markov models", *IEEE Trans. Signal Process.* 46 (1998) — two-state wavelet model and tying.
* I. Daubechies, "Orthonormal bases of compactly supported wavelets", *Comm. Pure Appl. Math.* 41 (1988) — Daubechies filters.
* S. Mallat, "A theory for multiresolution signal decomposition: the wavelet representation", *IEEE Trans. PAMI* 11 (1989) — dyadic MRA.
