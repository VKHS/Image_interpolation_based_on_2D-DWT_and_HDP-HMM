# 3. Algorithm walkthrough

The algorithm is followed here from the test images to the HR output, with the model of fold A
(trained on 30 LR–HR pairs drawn from folds B, C and D; Sect. 6.1) and its test image `camera`
as the running example. Every figure is produced by
[`python/scripts/make_figures.py`](../python/scripts/make_figures.py) from the cached models and
results; the numbers quoted are those of `results/*.csv`.

| Stage | `camera`, PSNR (dB) |
|---|---|
| bicubic interpolation (reference point) | 29.90 |
| Daub-8 start, wavelet zero padding (steps 2–3) | 30.40 |
| learned filter bank, wavelet zero padding (steps 4–5) | 30.71 |
| + trans-band computation and inter-scale gains (steps 6–8) | 30.71 |
| the same with the true level-0 sub-bands (oracle, upper bound of the detail path) | 32.94 |

![The method in five steps: learn a filter, split the small image, spread its details, weigh them, join](motion/whole_method.gif)

*Moving figure: the steps of this chapter on `camera`. More of them in [chapter 20](20_motion_figures.md).*

## Step 0 — test images and protocol

![Test images](figures/fig01_test_images.png)

Sixteen images (sizes H × W in the figure) cover the regimes that stress an interpolator:
smooth shading (`retina`), periodic texture (`brick`), stochastic texture (`grass`, `gravel`),
point sources (`hubble`), thin dark strokes (`text`), a binary silhouette with pure step edges
(`horse`), and two synthetic charts with frequencies up to the Nyquist limit (`zoneplate`,
`siemens`). The photographs are split into four folds; a test image is never part of its own
training gallery ([data/README.md](../data/README.md)).

## Step 1 — the gallery of LR–HR pairs

A gallery holds $`J = 30`$ pairs: 128 × 128 HR patches from the training images and their LR
versions (64 × 64) obtained with MATLAB-compatible `imresize(HR, 0.5, 'bicubic')` and 8-bit
rounding. The article calls them binary sets and shows that 10–50 of them suffice (Tables 5–6).

## Step 2 — Daub-8 in the frequency domain and the two-state seed

![Daub-8 start](figures/fig02_daub8_two_state_start.png)

(a) The Daub-8 magnitude on the article's 16-point grid (DC at position 9, the inset of Fig. 3 of
the article): central passband samples are large (blue state), marginal stopband samples are
small (red state). (b) The two Gaussian components of Eq. (2) initialised from this split.
(c) Daub-8 is extremal-phase; the start keeps its magnitude at the grid frequencies and makes the
filter symmetric — the symmetrising step. (d) The symmetrised start is power-complementary to
within $`2\cdot 10^{-3}`$, so it is a valid wavelet filter bank before any learning.

## Step 3 — three-level 2D-DWT of the LR image (Fig. 1 of the article)

![Three-level decomposition](figures/fig03_three_level_decomposition.png)

The LR image is decomposed three times. The orange frames mark the levels; LH (top right of
each level) responds to horizontal structures, HL (bottom left) to vertical ones, HH to
diagonals. The quad-tree relation between the levels — one level-3 coefficient covers 2 × 2
level-2 and 4 × 4 level-1 coefficients — is what the inter-scale model of step 7 uses.

![Sub-band patterns and the two-state model](figures/fig04_subband_patterns_two_state.png)

Top: the detail sub-bands of an HR image (`chelsea`) reproduce the general patterns of Fig. 7
of the article — row-wise peaks in LH, column-wise peaks in HL, diagonal structure in HH.
Bottom: at every level the coefficient histogram is the two-state mixture of Eq. (2): a narrow
red component (small coefficients of smooth regions) and a wide blue component (large
coefficients at edges), fitted here by EM for illustration. The heavy tails on the logarithmic
axis are the reason a single Gaussian does not describe wavelet coefficients.

## Step 4 — learning the filter bank with the HDP-HMM

![Filter learning](figures/fig05_filter_learning.png)

(a) Grey: the highest-PSNR fit of each of the 30 pairs (Levenberg–Marquardt, Sect. 2.4) in the
frequency domain; orange: the Daub-8 start; blue: the posterior mean of the HDP-HMM with ±2
posterior standard deviations. The pairs agree on a clear deviation from Daub-8: bins
$`2\pi/8`$ and $`3\pi/8`$ are raised to 1.06 and 1.29, bin $`4\pi/8`$ to 0.87, bin $`5\pi/8`$ is
lowered to 0.13. (b) The tied states of the last sample: six occupied states; bins $`6\pi/8`$
and $`7\pi/8`$ share state s6 (amplitude 0.003) — two coefficients tied to one cluster.
(c) The number of occupied states is not fixed: it moves between 2 and 7 while the first pairs
enter and settles at 6. (d) The concentration parameters $`\alpha`$ and $`\gamma`$ are
resampled in every sweep (step 7 of the cycle). (e) The learned 16-tap scaling filter next to
the start: same support and symmetry, larger side lobes. (f) The amplitude response: the
learned filter boosts the band around $`0.39\pi`$ to $`|H|/\sqrt2 \approx 1.3`$ and cuts sharper
above $`0.6\pi`$. The grey curve is the response of the bicubic kernel that produced the LR
images: the learned synthesis filter partly inverts its attenuation of the mid band while
keeping the stopband that suppresses imaging (the spectral copies created by up-sampling).

## Step 5 — sequential learning

![Sequential posterior](figures/fig06_sequential_posterior.png)

Each panel is one free frequency bin. Grey dots: the estimate of each pair on its own; blue line:
the posterior mean after pair $`j`$, which is the starting distribution of pair $`j+1`$. The
posterior moves quickly during the first five pairs and is stable after about ten — the
behaviour behind Table 5 of the article, where the PSNR gain from Ga.3 (30 pairs) to Ga.5
(50 pairs) is 0.02 dB. Outlying pairs (for example the low values of bin $`4\pi/8`$ at pairs 14
and 24) move the posterior little: every pair enters with the precision of its own likelihood
(Sect. 2.7).

## Step 6 — trans-band computation

![Trans-band geometry](figures/fig07_transband_geometry.png)

(a) The quad-tree of Fig. 8 of the article in HR pixel units: with the symmetric filter bank a
level-1 coefficient sits at HR position $`4k + 1.5`$ and its two children at level-1 coordinates
$`k \mp \tfrac14`$, so every level-0 value is a new sample. (b) Across a hill — the detail
response across an edge — the cubic spline overshoots at the top and undershoots at the tails;
the curvature-preserving fit follows the curvature of the hillside. (c) On a step the spline
rings on both sides; the curvature-preserving fit has no overshoot. This is why the article uses
the spline along an edge (smooth direction) and curve fitting across it.

![Trans-band on an image](figures/fig08_transband_on_image.png)

The three level-1 sub-bands of the LR `camera` image (left), their trans-band expansions (second
column), the inter-scale gain maps (middle), the predicted level-0 bands $`G\cdot T`$ (fourth
column, each on its own scale) and the true level-0 bands of the HR residual (right). The shapes
$`|T|`$ find where the lost details are: the correlation between $`|T|`$ and $`|W_0|`$ is 0.47
(LH), 0.50 (HL) and 0.42 (HH). The signed correlation between $`T`$ and $`W_0`$ is 0.006, 0.025
and 0.003: the shapes do not predict the sign of the lost details, and the learned gains are
close to zero (medians +0.015, +0.027, −0.005). Sect. 6.5 explains why.

## Step 7 — the inter-scale HDP-HMM

![Inter-scale model](figures/fig09_interscale_states.png)

(a) Emission densities of the occupied states on the standardised log-magnitude axis (levels 3,
2 and 1 share them). (b) The transition matrix: each row concentrates its mass on one or two
successor states, so the state at a coarser level predicts the state at the next finer level —
the inter-scale persistence of wavelet magnitudes. (c) The regression gain $`a_k`$ of each state
at the hidden level-0 node, with its share of the training chains: the states that hold 95 % of
the chains have gains between −0.06 and +0.05; two rare states (5 %) reach 0.10 and 0.21. (d) The level-1/level-2 chains of `camera` coloured by the predicted gain;
(e) the resulting LH gain map; (f) the probability that the trans-band shape and the true
level-0 coefficient have the same sign, by decile of $`|T|`$: 0.5 at every decile and in every
orientation, so a larger shape magnitude does not give a more reliable sign.

## Step 8 — inverse 2D-DWT and the HR image

![Zoom: text](figures/fig10_zoom_text.png)

The LR image is used as $`LL_0 = 2X`$ and the three level-0 bands are added by the inverse
2D-DWT (Fig. 9 of the article). On `text` the learned filter bank gives 34.65 dB against 32.72 dB
for bicubic interpolation and 33.55 dB for Lanczos-3: the strokes are darker and narrower, closer
to the HR reference. The right panel maps $`|e_{\text{proposed}}| - |e_{\text{bicubic}}|`$: blue
where the proposed estimate is closer to the HR image.

![Zoom: horse](figures/fig10_zoom_horse.png)

On the binary `horse` the PSNR rises from 24.48 dB (bicubic) to 25.53 dB: the transition of the
edge is closer (blue core of the difference map). The red fringes beside the edge are the side
lobes of the learned filter — a faint ripple on the flat black and white regions next to an
edge — which is why the SSIM of `horse` is lower than with bicubic interpolation (0.939 against
0.957; Sect. 6.3).

![Edge profile](figures/fig11_edge_profile.png)

A row through the Siemens star: the learned filter bank has steeper transitions than bicubic
interpolation and the Daub-8 start and recovers more of the contrast of the narrow spokes on the
right. Its side lobes overshoot the two spoke levels (20 and 235) by up to about 20 grey levels
(clipped at 0 and 255) and add a small ripple on the wide flat spoke on the left.

More zooms: [camera](figures/fig10_zoom_camera.png) · [coffee](figures/fig10_zoom_coffee.png) ·
[chelsea](figures/fig10_zoom_chelsea.png) · [siemens](figures/fig10_zoom_siemens.png).
