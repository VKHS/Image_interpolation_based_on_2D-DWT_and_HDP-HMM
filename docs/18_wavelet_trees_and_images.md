# 18. Wavelet trees, photographs and small galleries

The last stages of the study take the two families of learners to the coefficients of images. The
inter-scale model of the method follows every level-1 coefficient from its level-3 ancestor down to the
missing level 0 and treats the paths as independent Markov chains. The paths share their coarse nodes,
so the process behind them is a Markov chain indexed by a *tree*. Both versions are trained by Gibbs
sampling and by EM and compared on synthetic images drawn from a known tree, on 42 test images, and
inside the complete interpolation. The chapter ends with the case in which the choice of the learner
matters most for the method: a filter learned from a handful of pairs.

[Chapter 16](16_gibbs_as_a_stochastic_process.md) introduced the model and the samplers,
[chapter 17](17_gibbs_against_em.md) the learners and their scores. Numbers: `results/stochastic/*.csv`;
code: [`wavelet_tree.py`](../python/dwt_hdphmm/stochastic/wavelet_tree.py),
[`run_stochastic_images.py`](../python/scripts/run_stochastic_images.py),
[`figures_stochastic.py`](../python/scripts/figures_stochastic.py).

---

## 18.1 The process behind the chains

![The wavelet forest](diagrams/wavelet_forest.png)

A coefficient at level 3 has four children at level 2 and sixteen descendants at level 1. In the
**tree** each of them is one node: its state is drawn from the row of its parent, and it emits the
standardised log-magnitude of its coefficient,

```math
y = \frac{\log_2(1 + |W|) - m_\ell}{s_\ell}, \qquad y \mid z = k \sim \mathcal N(\mu_k, \sigma_k^2).
```

A level-1 node carries a leaf, the state of the four missing level-0 coefficients below it. The leaf emits
the regression pairs of the method, $`w = a_k\, t + s_k\, \varepsilon`$, where $`t`$ is the value that the
trans-band expansion of [Sect. 2.9](02_methodology.md#29-trans-band-computation-sect-2-e) gives and $`a_k`$ the gain that decides how much
of it is used. This is the hidden Markov tree of Crouse, Nowak and Baraniuk (1998), who trained it by EM;
an HDP on trees of wavelet coefficients was proposed by Kivinen, Sudderth and Jordan (2007).

The **chains** of the repository repeat the coarse nodes: one path $`3 \to 2 \to 1 \to 0`$ for every level-1
coefficient. A level-3 coefficient then speaks sixteen times, each time with a state of its own.

![On chains a large coefficient changes one line, on a tree the whole family](motion/news_in_the_tree.gif)

*Moving figure: probability of the state "large" at every node, exact for a model with two states, while the coefficients become known one after the other. Two children per node
instead of four.*

Both forests run through the same code; only the array of parents differs. What they learn is a law for
the leaves given the coarse coefficients. Three quantities are read from it:

* the **gain map** $`\mathbb E[a_z \mid \mathrm{LR}]`$, which multiplies the trans-band value and gives the
  estimated level-0 band;
* the **error map** $`\big(\mathbb E[a_z^2]\,t^2 + \mathbb E[s_z^2]\big)^{1/2}`$, the predicted root mean square
  of every missing coefficient;
* the **detail loss** $`-\log p(\text{level 0} \mid \text{levels 1–3})`$ per coefficient in nats, the proper
  score of the whole prediction. It is averaged over the posterior draws for the samplers and uses the one
  fitted parameter set for EM.

| Learner | States | Training |
|---|---|---|
| Gibbs | HDP, at most 12 | 600 sweeps, 300 burn-in, every tenth kept: 30 parameter sets |
| EM + BIC | 1, 2, … chosen by BIC | five restarts per value (two on the photographs) |
| EM two states | 2, the model of Crouse et al. | the same |

## 18.2 Synthetic trees with known states and gains

The synthetic process has three states. Its transition matrix, means and spreads are those of a tree
fitted to photographs, rounded; gains and noise are set by hand so that there is something to find:

<!-- BEGIN:st_tree_truth -->
| State | from it to 1 / 2 / 3 | log-magnitude (mean, s.d.) | gain | noise |
|---|---|---|---|---|
| 1 | 0.97 / 0.03 / 0 | -0.9, 0.4 | 0 | 0.8 |
| 2 | 0.08 / 0.9 / 0.02 | 0.1, 0.6 | 0.6 | 4 |
| 3 | 0 / 0.16 / 0.84 | 1.1, 0.6 | 1.2 | 10 |
<!-- END:st_tree_truth -->

An image is built from the top: a smooth random base band, three levels of coefficients drawn down the
quad-tree with random signs, the low-resolution image as their inverse transform, and the level-0 bands as
gain × trans-band value + noise. With the orthonormal Daubechies-8 filter and periodic extension the
transform of the low-resolution image returns exactly the drawn coefficients, so the learners see data from
their own model class. Ten sets of nested galleries with J = 1, 2, 4, 8, 16 pairs (64 × 64 → 128 × 128)
train them; two images of 256 × 256 per set test them.

![An image drawn from a known tree](figures/stochastic/s15_tree_example.png)

*Figure 18.1 — one synthetic image and what the learners recover from it (orientation LH, trained on four
pairs).* (a–e) The low-resolution image, the true states at three levels and the level-1 coefficients, the
finest thing that a learner sees. (f–j) The gain of every missing level-0 block of 2 × 2 coefficients: true, estimated
with the true parameters, and learned. (k–o) A detail of the high-resolution image and what is left of the error
when the details are omitted, scaled by one constant, scaled by the learned gains, and scaled by the true ones.

<!-- BEGIN:st_trees -->
| Learner | J = 1 | J = 4 | J = 16 | r.m.s. error of the gains, J = 4 | states, J = 4 |
|---|---|---|---|---|---|
| no details | −4.242 ± 0.044 | −4.242 ± 0.044 | −4.242 ± 0.044 | 0.672 | — |
| constant gain | −0.369 ± 0.012 | −0.360 ± 0.010 | −0.358 ± 0.010 | 0.665 | — |
| chains, EM two states | −0.207 ± 0.012 | −0.193 ± 0.009 | −0.195 ± 0.009 | 0.319 | 2.0 |
| tree, EM two states | −0.195 ± 0.016 | −0.201 ± 0.010 | −0.203 ± 0.010 | 0.316 | 2.0 |
| chains, Gibbs | −0.087 ± 0.037 | −0.050 ± 0.004 | −0.047 ± 0.004 | 0.243 | 8.4 |
| chains, Gibbs, tree prediction | −0.050 ± 0.047 | −0.011 ± 0.004 | −0.007 ± 0.002 | 0.224 | 8.4 |
| tree, Gibbs | −0.017 ± 0.006 | −0.006 ± 0.003 | −0.003 ± 0.002 | 0.223 | 7.9 |
| chains, EM + BIC | −0.056 ± 0.006 | −0.049 ± 0.004 | −0.047 ± 0.004 | 0.242 | 3.8 |
| tree, EM + BIC | −0.007 ± 0.003 | −0.003 ± 0.001 | −0.002 ± 0.001 | 0.222 | 4.7 |
| tree, EM true K | −0.007 ± 0.003 | −0.002 ± 0.001 | −0.000 ± 0.001 | 0.221 | 3.0 |
| true parameters, chains | −0.044 ± 0.004 | −0.044 ± 0.004 | −0.044 ± 0.004 | 0.240 | — |
| true parameters, tree | 0 | 0 | 0 | 0.220 | — |
| true states | +0.442 ± 0.011 | +0.442 ± 0.011 | +0.442 ± 0.011 | 0.000 | — |
<!-- END:st_trees -->

*PSNR relative to the Bayes estimate, in dB, mean over ten data sets with two test images each. The Bayes estimate
knows the parameters of the tree but not the states; it reaches 34.47 dB.*

![Learning curves on synthetic trees](figures/stochastic/s16_tree_learning.png)

*Figure 18.2 — learning the tree from J pairs.* Loss against the Bayes estimate in PSNR (a) and in the
predicted distribution of the missing coefficients (b), and the error of the gains (c). Mean and 95 % interval over
ten data sets.

**The process matters more than the learner.** With the true parameters, reading the coefficients as chains instead of
a tree costs 0.044 dB and 14 mnat per missing coefficient, because a coarse coefficient is counted once for every path that
runs through it. More data do not repair that: both learners of chains settle on the dotted line. The parameters are not to blame. If
those that Gibbs learned from the chains are used for a prediction on the tree, the loss falls from 0.050 to 0.011 dB at
J = 4 and from 0.047 to 0.007 dB at J = 16. So the cheapest improvement of a chain model is to leave the
training as it is and to predict with the tree.

**The number of states matters more than how it is found.** Two states, the usual choice for hidden Markov trees, cannot carry three
gains: 0.20 dB and at least 127 mnat are lost at every size of the gallery. EM + BIC and the HDP both find enough states and
come within 0.02 dB of the Bayes estimate from a single pair of images.

**Here EM + BIC is slightly ahead.** By 0.010 ± 0.007 dB and 2.2 ± 1.0 mnat at J = 1; at J = 8 the difference is no longer
resolved (0.001 ± 0.001 dB, 0.5 ± 0.8 mnat). One pair of 64 × 64 and 128 × 128 pixels already gives a tree of 1,344 nodes and
4,096 observed pairs per orientation, so this experiment starts where the sequences of
[Sect. 17.7](17_gibbs_against_em.md#177-more-data) end: with many data the best single estimate has nothing left to lose. The sampler
spreads the three states over seven to ten, copies with the same gains, and pays 0.5 to 2 mnat for them. In time it is the
other way round: EM with five restarts at every number of states takes four to seven times as long as the sampler.

**What the states are worth.** The details bring 4.24 dB on these images, and one constant gain per orientation already collects
3.88 of them. The states add 0.36 dB, and knowing them exactly would add another 0.44. That is the
ceiling of the inter-scale model on data that follow it to the letter, and the measure for the next section.

## 18.3 Photographs: what a hidden state is good for

In a photograph nobody knows the states. The models are trained on the 30 pairs of every fold and asked for the missing
level-0 coefficients of 42 test images: the 14 photographs of folds A–D, the 12 images of fold S (two charts and the extended set of
[chapter 13](13_effect_gallery.md)) and 16 images of the five synthetic folds of
[Sect. 15.13](15_inference_comparison.md#1513-synthetic-image-galleries).

![What the states know about a photograph](figures/stochastic/s17_photographs.png)

*Figure 18.3 — what hidden states know about the missing details.* (a, b) A test image and the size of its level-0
coefficients, which the low-resolution image does not contain. (c, d) Their root mean square as predicted from the low-resolution image
by the tree and by the chains. (e) The coefficients of every photograph sorted by predicted size into ten classes: predicted against observed
size, medians over 14 photographs and three orientations. (f) Gain in log-likelihood over one Gaussian; every mark is an image.

<!-- BEGIN:st_images -->
| Model | states | photographs (14) | extended set and charts (12) | synthetic folds (16) | rank correlation with \|W₀\| | largest \|gain\|: median, maximum over the bands |
|---|---|---|---|---|---|---|
| one state | 1.0 | 0 | 0 | 0 | 0.401 | 0.01, 0.03 |
| chains, EM two states | 2.0 | 0.79 | 2.05 | 1.93 | 0.401 | 0.01, 0.03 |
| tree, EM two states | 2.0 | 0.80 | 2.06 | 1.99 | 0.417 | 0.00, 0.03 |
| chains, EM + BIC | 10.9 | 1.03 | 3.64 | 2.82 | 0.400 | 0.04, 0.29 |
| tree, EM + BIC | 11.5 | 1.13 | 3.87 | 2.91 | 0.424 | 0.03, 9.44 |
| chains, Gibbs | 11.7 | 1.03 | 3.66 | 2.83 | 0.389 | 0.04, 0.49 |
| tree, Gibbs | 11.7 | 1.13 | 3.85 | 2.96 | 0.411 | 0.04, 0.27 |
| tree, Gibbs, 24 states | 20.7 | 1.14 | 3.91 | 2.97 | 0.422 | 0.05, 1.03 |
<!-- END:st_images -->

*Columns 3 to 5: gain in log-likelihood over one Gaussian per orientation, in nats per missing coefficient, median over the images.*

* **The states know where the lost details are and how large.** From the first to the last class the tree predicts sizes from 1 to
  22 grey levels and is right within 25 % in each. Two states saturate at 15.5 and are up to 1.9 times too large; one Gaussian says 12 everywhere.
  It is the size that they add. In the *order* of the sizes even one Gaussian with a gain is as good (rank correlation 0.40 against 0.39–0.42), because the
  trans-band value already ranks the coefficients.
* **They do not know the sign.** The gain, the part of the trans-band value that should be added, stays near zero: at most
  0.04 in half of the bands. This is the finding of [Sect. 6.5](06_experiments_and_ablation.md) again, now with better models of the coefficients.
* **The tree beats the chains whoever learns it**: on 41 of 42 images, by 0.13 ± 0.04 nat per coefficient with Gibbs sampling and by
  0.21 ± 0.11 with EM + BIC.
* **Gibbs and EM + BIC are equally good.** On photographs both gain 1.13 nat; over all images the sampler is ahead by
  0.05 ± 0.07. Both use the states they are given, 11.7 and 11.5 of at most 12, and 24 states bring another 0.025 ± 0.019. A photograph has no true
  number of states. As with the heavy tails of [Sect. 17.5](17_gibbs_against_em.md#175-twelve-processes-who-predicts-best), they are building material for a law that is not Gaussian.
* **Maximum likelihood is fragile where a state is nearly empty.** On the fold of charts EM + BIC learns a gain of 9.4 from a few coefficients.
  With twelve states the posterior mean never goes beyond 0.5.

## 18.4 The complete method

![Inside the complete method](figures/stochastic/s19_complete.png)

*Figure 18.4 — the same models inside the interpolation.* (a) Change of PSNR when the predicted details are added to the
learned filter, in thousandths of a dB; every mark is one of 42 images, line and number: mean. (b) Gain of the learned filters over bicubic
interpolation, image by image.

<!-- BEGIN:st_methods -->
| Method | PSNR, 16 test images | PSNR, 26 further images | SSIM | FSIM | EPSNR |
|---|---|---|---|---|---|
| bicubic | 29.647 | 27.308 | 0.8597 | 0.9416 | 23.77 |
| filter by Gibbs | 30.854 | 28.573 | 0.8832 | 0.9533 | 24.99 |
| filter by EM + BIC | 30.854 | 28.542 | 0.8832 | 0.9534 | 24.99 |
| filter and chains by Gibbs (the method) | 30.857 | 28.578 | 0.8832 | 0.9534 | 24.99 |
| filter and tree by Gibbs | 30.856 | 28.581 | 0.8832 | 0.9533 | 25.00 |
| filter by Gibbs, tree by EM, two states | 30.854 | 28.573 | 0.8832 | 0.9534 | 24.98 |
| filter and tree by EM + BIC | 30.856 | 28.554 | 0.8832 | 0.9534 | 25.00 |
<!-- END:st_methods -->

*PSNR before rounding to whole grey levels, so that thousandths of a dB are visible.*

* **The interpolated image does not notice the states.** The details of the tree change PSNR by 0.005 ± 0.007 dB, those of the chains by
  0.004 ± 0.005 dB, and by less than 0.01 dB on 36 of the 42 images. The exceptions are two images of soft blobs, whose edges look alike on
  every scale: +0.07 and +0.10 dB with Gibbs sampling, +0.10 and +0.16 dB with EM + BIC. Knowing the size of a detail but not its sign is of no use to an
  interpolation that adds the detail; it is of use where an error map is wanted.
* **The filter does all the work, and with 30 pairs both algorithms learn the same one.** Gibbs sampling and EM + BIC gain 1.24 and 1.22 dB over
  bicubic interpolation on the 42 images and agree to a thousandth of a dB on average over the 16 test images. Only on the mixed synthetic fold does BIC put
  bins 1 and 4 on one level (bin 4 gets 1.007 instead of 0.903), which costs 0.05 to 0.22 dB on six of its eight images. EM learns a filter in about a
  tenth of the time, 1 s against 10 s for 30 pairs.

## 18.5 A hundred small galleries

The method learns its filter from 30 pairs. How far does it get with one, two or four? Every fold gives ten galleries of
sixteen pairs, and five engines of [chapter 14](14_inference_engines.md) learn the seven amplitudes of the filter from the first 1, 2, … 16
pairs of each: 800 problems. The reference is the filter of the exact posterior given all 160 pairs of the fold.

![A hundred small galleries](figures/stochastic/s18_galleries.png)

*Figure 18.5 — a filter from a few pairs.* (a, b) PSNR lost on the test images of the fold against the reference filter,
mean and 95 % interval over 50 galleries. (c) Distinct amplitude levels among the seven frequency bins. (d) Every gallery of
four pairs. (e) Distance of the amplitudes to those of the reference.

<!-- BEGIN:st_galleries -->
| Engine | J = 1 | J = 2 | J = 4 | J = 8 | J = 16 | worst gallery, J = 4 | states, J = 4 |
|---|---|---|---|---|---|---|---|
| exact posterior | 0.582 ± 0.247 | 0.216 ± 0.086 | 0.093 ± 0.046 | 0.008 ± 0.003 | 0.001 ± 0.001 | 1.38 | 5.5 |
| Gibbs (repository) | 0.593 ± 0.247 | 0.216 ± 0.086 | 0.096 ± 0.047 | 0.008 ± 0.003 | 0.001 ± 0.001 | 1.40 | 5.4 |
| EM, 12 states | 0.501 ± 0.249 | 0.124 ± 0.073 | 0.005 ± 0.003 | 0.005 ± 0.002 | 0.001 ± 0.001 | 0.06 | 6.6 |
| EM + BIC | 1.099 ± 0.141 | 0.825 ± 0.117 | 0.473 ± 0.081 | 0.252 ± 0.051 | 0.050 ± 0.016 | 1.53 | 2.9 |
| hard EM + ICL | 1.066 ± 0.111 | 0.795 ± 0.118 | 0.464 ± 0.084 | 0.247 ± 0.050 | 0.050 ± 0.015 | 1.51 | 3.0 |
<!-- END:st_galleries -->

* **BIC is too strict for a small gallery, and it costs up to a decibel.** EM + BIC loses 1.10 dB with one pair, 0.47 dB
  with four and still 0.05 dB with sixteen. Its favourite answer up to three pairs is one level for the passband and one for the stopband.
  The filter needs more than that: an overshoot of 1.29 in bin 3, 0.9 in bin 4 and 0.13 in bin 5. Hard EM with ICL makes the same mistake.
* **The sampler is as good as the exact posterior**, within 0.012 dB at one pair and 0.003 dB from two pairs on. It loses
  0.59 dB with one pair, 0.10 dB with four and less than 0.01 dB from eight on, which is 0.4 to 0.6 dB less than EM + BIC on
  galleries of up to four pairs. It is ahead on 91 to 98 of the 100 galleries there, and on all of them at six and eight pairs.
* **Best of all is the engine that hardly groups at all.** EM with twelve states for seven bins and no penalty on their
  number gives nearly every bin a level of its own (6.4 to 6.9). It loses 0.12 dB with two pairs and no more than 0.01 dB from three pairs
  on. The HDP prior expects bins to share their levels. While the data are few the posterior half believes it (4.5 to 5.5 levels) and
  pays 0.09 to 0.15 dB. Two or three pairs determine seven amplitudes well enough; there is little left that sharing could add.

So the comparison of Gibbs and EM turns on one question here, and it is not the algorithm: how much a learner charges
for a level. BIC charges too much, the HDP a little too much on small galleries, and with sixteen pairs or more everybody but BIC agrees. For galleries of
fewer than eight pairs the engine to choose is `FilterLearningConfig(engine="em-k12")`.

## 18.6 Conclusions of the study

| Question | Answer | Where |
|---|---|---|
| Does the sampler draw from the right law? | yes, for all samplers tested; the beam sampler needs ten times the patience | 16.3 |
| When is it slow? | where two explanations are equally good; more data make it slower, split–merge moves do not notice | 16.5, 16.8 |
| Is EM faster? | not near a maximum, where both have the rate of the missing information; far from it EM stops at the nearest one | 17.2, 17.3 |
| Who predicts better? | nobody, once the number of states is right and EM has one pseudo-count; the HDP sampler, where that number is hard to find, the data are few or the noise is not Gaussian | 17.5–17.8 |
| Who knows what it does not know? | the sampler, where states overlap; there Wald intervals need about 2,000 observations, with states well apart 500 | 17.9 |
| Chains or trees for wavelet coefficients? | trees: 0.04 dB on data that follow them, 0.13 nat per coefficient on images, whoever learns them | 18.2, 18.3 |
| Does the image get better? | no: the states predict the size of the lost details, not their sign | 18.3, 18.4 |
| Which learner for the filter? | with 30 pairs any; with fewer than eight, the one that charges least for a level | 18.4, 18.5 |

Three lessons run through all stages.

**The model matters more than the algorithm.** Tree or chain, two states or enough of them, one pseudo-count or none: in most experiments each of
these choices moved the results more than the choice between Gibbs sampling and EM did with the model held fixed.

**The price of a state decides most of the comparisons that do not end in a draw.** BIC charges by the logarithm of the sample size and is
right when the states are plain and numerous observations support each. The HDP charges less and pays for that with small extra states. Rare states,
heavy tails, small galleries: wherever one more state would have helped, the cheaper price won.

**A sampler is worth its time for three things**: it leaves wrong maxima, it says how sure it is, and it does not have to
be told how many states there are. If none of the three is needed, EM with one pseudo-count and ten restarts gives the same prediction sooner.

## 18.7 Reproduction

```bash
python python/scripts/run_stochastic.py all              # every stage, about seven hours on two cores
python python/scripts/run_stochastic.py all --quick      # smoke test, a few minutes, writes results/stochastic/quick
python python/scripts/run_stochastic.py chain rates      # single stages
python python/scripts/run_stochastic.py images --resume  # continue an interrupted stage
python python/scripts/figures_stochastic.py              # figures of chapters 16-18
python python/scripts/make_tables.py                     # tables of the chapters
python -m pytest python/tests/test_stochastic.py         # 35 tests, with exact laws as reference
```

The run time of every stage stands in [Sect. 19.5](19_reproducibility.md#195-everything-from-scratch).

In MATLAB, [`demo_stochastic.m`](../matlab/demos/demo_stochastic.m) runs the samplers, EM and the partition
chain on small problems, and [`test_stochastic_golden.m`](../matlab/tests/test_stochastic_golden.m) checks
them against the Python results.

## References

* Crouse, M. S., Nowak, R. D. and Baraniuk, R. G. (1998). Wavelet-based statistical signal processing using hidden Markov models. *IEEE Trans. Signal Process.* 46(4), 886–902. [doi:10.1109/78.668544](https://doi.org/10.1109/78.668544)
* Kivinen, J. J., Sudderth, E. B. and Jordan, M. I. (2007). Learning multiscale representations of natural scenes using Dirichlet processes. *ICCV*. [doi:10.1109/ICCV.2007.4408870](https://doi.org/10.1109/ICCV.2007.4408870)
* Kivinen, J. J., Sudderth, E. B. and Jordan, M. I. (2007). Image denoising with nonparametric hidden Markov trees. *ICIP*. [doi:10.1109/ICIP.2007.4379261](https://doi.org/10.1109/ICIP.2007.4379261)
* Ronen, O., Rohlicek, J. R. and Ostendorf, M. (1995). Parameter estimation of dependence tree models using the EM algorithm. *IEEE Signal Process. Lett.* 2(8), 157–159. [doi:10.1109/97.404132](https://doi.org/10.1109/97.404132)
