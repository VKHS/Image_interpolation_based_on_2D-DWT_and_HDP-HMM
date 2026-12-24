# 20. The design in motion

Twenty-three moving figures follow the design from the small image to the check of the results. Each runs for 10 to 40 seconds and
then starts again. Nothing in them is drawn by hand: every curve, map and count is computed with the code and the seeds of the
experiments or read from the stored results. [The last section](#209-drawing-them) says how to draw them.

| Part of the design | Moving figures |
|---|---|
| [The whole method](#201-the-whole-method) | [five steps](#201-the-whole-method) |
| [Wavelet transform and filter](#202-the-wavelet-transform-and-its-filter) | [what a small image loses](#what-a-small-image-loses) · [seven sliders](#a-filter-with-seven-sliders) · [from 16 numbers to a wavelet](#sixteen-numbers-grow-into-a-wavelet) |
| [Learning the filter](#203-learning-the-filter) | [the hill of one image pair](#climbing-to-the-best-filter-of-one-image-pair) · [the Chinese restaurant](#the-chinese-restaurant) · [states that share a menu](#hidden-states-that-share-one-menu) · [one sweep of the sampler](#one-sweep-of-the-sampler) · [thirty pairs](#thirty-image-pairs-one-after-the-other) |
| [The missing details](#204-the-missing-details) | [where they must be](#where-the-lost-details-must-be) · [how large they are](#coarse-details-announce-fine-ones) · [a tree of hidden states](#news-travels-through-a-tree) |
| [The result](#205-the-result) | [blink test](#blink-test) · [how fine a line can be](#how-fine-can-a-line-be) |
| [Gibbs sampling as a process](#206-gibbs-sampling-as-a-process) | [along the axes](#gibbs-sampling-walks-along-the-axes) · [three kinds of answers](#one-question-three-kinds-of-answers) · [a flow of probability](#the-sampler-as-a-flow-of-probability) · [two valleys](#two-explanations-of-equal-weight) |
| [Gibbs sampling against EM](#207-gibbs-sampling-against-em) | [one pass up, three ways down](#one-pass-up-three-ways-down) · [twelve processes](#twelve-processes-whose-truth-is-known) · [400 random starts](#the-same-400-random-starts) · [the same bad start](#the-same-bad-start) |
| [The check](#208-the-check) | [same seed, same path](#208-the-check) |

---

## 20.1 The whole method

![The method in five steps: learn a filter, split the small image, spread its details, weigh them, join](motion/whole_method.gif)

The filter is learned once, from thirty pairs of small and large images. Then every small image passes through four steps. It is split
into its own details; the finest of them are spread to twice their size, which shows where the missing details of the large image must
be; a hidden Markov model weighs them; and the inverse wavelet transform joins everything. The photograph was not among the training
images. In step 4 the details nearly vanish: their places can be predicted, their signs cannot. The gain of 0.81 dB over bicubic
interpolation is the work of the filter. [Chapter 3](03_algorithm_walkthrough.md) goes through the same steps with all numbers.

## 20.2 The wavelet transform and its filter

### What a small image loses

![An image is split into a small copy and three kinds of details; the small image holds only the copy](motion/wavelet_split.gif)

A filter of 16 numbers slides over the rows and then over the columns. As a low-pass filter it averages, as a high-pass filter it takes
differences, and every second value is kept. This gives four small images: a copy (LL) and three kinds of details (LH, HL, HH). A small
image is LL and nothing else. Going back without the other three gives a blurred image: 30.40 dB with the classic filter, 30.71 dB with the
learned one. ([Sect. 1.1](01_problem_and_overview.md#11-image-interpolation-as-sub-band-estimation), [Sect. 2.3](02_methodology.md#23-the-2d-dwt-as-matrices))

### A filter with seven sliders

![Seven sliders set the strength of seven frequencies; each changes the interpolated image in its own way](motion/equalizer.gif)

A symmetric filter with 16 taps has eight free numbers, and the brightness of the image fixes one. The other seven say how strongly seven
frequencies pass, like the sliders of an equalizer. Each is moved here on its own: the low ones change broad edges, the middle ones
sharpness, the high ones leave the grid of the small pixels in the picture. At the end the sliders move to where thirty image pairs put them:
up in the middle, to undo a part of what the shrinking has weakened, and down above it.
([Sect. 2.1](02_methodology.md#21-the-symmetric-filter-bank-and-its-frequency-domain-coefficients), [Sect. 12.7](12_wavelets_and_filter_design.md#127-from-eight-amplitude-values-to-a-filter-bank))

### Sixteen numbers grow into a wavelet

![Repeated filtering turns 16 taps into a smooth scaling function and a wavelet](motion/cascade.gif)

Put a zero between every two values, filter again, and repeat. After eight rounds the 16 taps have become a smooth curve, the scaling function;
the wavelet comes from the same rounds with the high-pass filter in the first of them. Then the family of Daubechies: with every two taps
more the wavelet is blind to polynomials of one degree more. Smooth parts of an image therefore leave no details, and only edges do.
([Sects. 12.1 and 12.2](12_wavelets_and_filter_design.md#121-scaling-function-and-wavelet-the-cascade-algorithm))

## 20.3 Learning the filter

### Climbing to the best filter of one image pair

![Three steps of Levenberg-Marquardt lead to the top of the PSNR landscape; every image pair has its own top](motion/landscape.gif)

For one small and one large image the quality of the result is a hill over the seven sliders. The map shows two of them. Slope and curvature
of the hill give the next step, and three steps take this pair from 33.46 to 34.41 dB. The dots at the end are the tops of all thirty pairs.
They lie close together, but not on one point. Which part of the difference is noise, and which sliders belong together? That is the question
for the statistics. ([Sect. 2.4](02_methodology.md#24-the-highest-psnr-filter-of-one-lrhr-pair), [Sect. 12.9](12_wavelets_and_filter_design.md#129-the-psnr-landscape-of-the-design))

### The Chinese restaurant

![Guests join tables in proportion to the guests already there, or open a new one](motion/restaurant.gif)

How can one form groups without saying how many? A guest joins a table with a probability proportional to the number of guests already
there, and opens a new table with a fixed small weight. Large tables grow faster, new ones stay possible for ever, and the number of tables
rises like a logarithm. In the method the guests are the seven frequencies, and a table is a group of frequencies that share one value.
([Sect. 2.6](02_methodology.md#26-chinese-restaurant-seating-eqs-410), [Sect. 11.3](11_dirichlet_processes.md#113-the-chinese-restaurant-process))

### Hidden states that share one menu

![A guest walks from restaurant to restaurant: the dish is the next state, and all restaurants order from one menu](motion/franchise.gif)

The same idea for a chain of hidden states. Every state has a restaurant of its own, and the dish at the guest's table is the next state, so the guest
walks on to that restaurant. If every restaurant invented its own dishes, no state would ever come back. Therefore a new table orders from a menu
that all restaurants share, and a dish is chosen the more often, the more tables already serve it. This is the hierarchical Dirichlet process
hidden Markov model, HDP-HMM for short, seen as a walk. The stripe at the bottom is the sequence of states.
([Sect. 11.6](11_dirichlet_processes.md#116-the-chinese-restaurant-franchise), [Sect. 11.9](11_dirichlet_processes.md#119-the-hdp-hmm))

### One sweep of the sampler

![One frequency after the other is taken out of its group and seated again; the counts approach the exact probabilities](motion/gibbs_cycle.gif)

The best filter of one image pair, seven values. The sampler takes one frequency out of its group, works out how well it fits every group or a
group of its own, and draws. The percentages are the exact conditional probabilities. The square on the right counts how often two frequencies
sit together. Its upper half is the exact answer, summed over all 877 groupings; the lower half fills with the counts of the sampler until
the square is symmetric. ([Sect. 2.7](02_methodology.md#27-filter-learning-the-blocked-gibbs-cycle-over-the-frequency-bins), [Sect. 10.6](10_gibbs_sampling.md#106-the-workflow-of-the-filter-learner))

### Thirty image pairs, one after the other

![The learned filter after 0 to 30 image pairs, and what it makes of an unseen image](media/filter_learning.gif)

Every pair (grey) adds its own best filter, and the sampler updates the common one (blue). The first pair brings most of the gain, and after about ten the filter
hardly moves any more. The image on the right is not in the training set: bicubic interpolation reaches 32.72 dB on it, the classic wavelet 33.82, the learned
filter 34.65. ([Sect. 2.8](02_methodology.md#28-sequential-learning))

## 20.4 The missing details

### Where the lost details must be

![New values are placed between old ones: a smooth line along an edge, a curve that keeps its curvature across it](motion/transband.gif)

The large image needs twice as many details in each direction as the small one has. Along an edge they change slowly, and a cubic spline draws them. Across an edge they form
a hill, and there a spline dips below zero beside it: a second, false edge. A curve that keeps the curvature of the hill does not. Applied
to a photograph, first along the edges and then across them, this shows where the lost details must be.
([Sect. 2.9](02_methodology.md#29-trans-band-computation-sect-2-e))

### Coarse details announce fine ones

![From three scales of a small image hidden states predict the size of the lost details; the sign stays unknown](motion/coarse_to_fine.gif)

Where a coarse detail is large, the finer ones below it tend to be large too. A chain of hidden states over the scales learns how reliable this is, and
its expectation sharpens with every scale that it sees. Compared with the large image, places and sizes are right. The last picture shows what
remains unknown: whether a detail goes up or down. ([Sect. 2.10](02_methodology.md#210-inter-scale-dependency-model-sect-2-c), [Sect. 18.3](18_wavelet_trees_and_images.md#183-photographs-what-a-hidden-state-is-good-for))

### News travels through a tree

![On chains a large coefficient changes one line, on a tree the whole family](motion/news_in_the_tree.gif)

Four fine coefficients share two parents and one grandparent (in an image every parent has four children; two keep the picture small). The method follows each of them on a line of its own, a chain, and repeats the shared ones. On a
tree they exist once. When a large coefficient is seen at the lower left, the chains keep the news on one line; on the tree it climbs up and comes
down on the other side, so that relatives help where a coefficient itself says little. The numbers are exact for a model with two states.
([Sect. 18.1](18_wavelet_trees_and_images.md#181-the-process-behind-the-chains))

## 20.5 The result

### Blink test

![Bicubic interpolation and the learned filter in turn, with the error beside them](motion/blink_test.gif)

The same place in two versions, in turn. The eye sees a change much better than a difference between two pictures side by side. Neither the text nor
the photograph was used in training. ([Sect. 6.3](06_experiments_and_ablation.md#63-main-results), [chapter 13](13_effect_gallery.md))

### How fine can a line be?

![Stripes get finer; bicubic interpolation turns grey earlier than the learned filter](motion/gratings.gif)

Stripes are shrunk to half their size and brought back. The finer they are, the greyer they return. At 0.18 line pairs per pixel bicubic
interpolation keeps 63 % of the contrast, and the learned filter all of it. Beyond a quarter the small image has too few pixels for the stripes, and both
show others that were never there. ([Sect. 13.4](13_effect_gallery.md#134-frequency-response-gratings-and-radial-spectra))

## 20.6 Gibbs sampling as a process

### Gibbs sampling walks along the axes

![Two Gibbs samplers: free steps on a round target, tiny steps along a narrow ridge](motion/gibbs_ridge.gif)

Gibbs sampling holds one unknown and draws the other, in turn. When the two are strongly linked, each leaves the other little room, and the sampler
creeps along a ridge: 100 sweeps are worth 60 independent draws on the left and three on the right. Drawing both at once removes the problem. For the same
reason the method draws a whole path of hidden states at once. ([Sect. 10.3](10_gibbs_sampling.md#103-side-example-1--a-correlated-gaussian-why-blocking-matters))

### One question, three kinds of answers

![Exact probabilities of ten groupings; Gibbs sampling approaches them, EM and variational Bayes choose one](motion/engines.gif)

Which of the seven frequencies share a value? With a single image pair the data leave this open, and the black frames show how open: the exact probabilities of
the likeliest groupings. The Gibbs sampler visits each of them as often as it deserves. EM returns one grouping, and variational Bayes another, both
without a doubt. With thirty pairs little doubt is left, and the filters of all three give the same image to 0.02 dB.
([Sect. 14.2](14_inference_engines.md#142-the-exact-posterior), [Sect. 15.3](15_inference_comparison.md#153-pilot-data-the-posteriors))

### The sampler as a flow of probability

![The probability of 877 groupings flows from any start to the exact posterior](motion/partition_flow.gif)

There are 877 ways to group seven frequencies, one square each. A sampler that starts in one of them is, after every step, in many of them with some
probability, and the matrix of the sampler says exactly how much. Whatever the start, after a few sweeps the picture is the exact posterior.
([Sect. 16.4](16_gibbs_as_a_stochastic_process.md#164-the-filter-learners-sampler-written-down))

### Two explanations of equal weight

![One frequency at a time the sampler stays in a valley for hundreds of sweeps; split and merge moves jump over the ridge](motion/two_valleys.gif)

Here a sampler gets stuck. One level for all seven frequencies or two levels explain the data equally well, and everything in between is improbable. A sampler that
moves one frequency at a time has to cross this ridge and remembers its start for 676 sweeps. Moves that split or merge whole groups need
8. More data do not help; they make the ridge higher. ([Sect. 16.5](16_gibbs_as_a_stochastic_process.md#165-where-the-sampler-is-slow-two-explanations-of-equal-weight))

## 20.7 Gibbs sampling against EM

### One pass up, three ways down

![Messages climb a small tree; then Gibbs sampling draws, EM averages and hard EM decides](motion/up_and_down.gif)

All algorithms of the study share the way up: every node tells its parent what the numbers below it say. On the way down they part. Gibbs sampling draws a state,
EM keeps the shares, hard EM takes the best configuration of the whole tree. Averaged over many draws Gibbs sampling says what EM says; but a single draw can leave a
wrong solution, and an average cannot. ([Sect. 17.1](17_gibbs_against_em.md#171-one-upward-pass-four-ways-down))

### Twelve processes whose truth is known

![Twelve synthetic processes draw noisy numbers; then the hidden states behind them appear](motion/twelve_processes.gif)

Each process jumps between hidden states and shows a noisy number at every step. The learners see the grey dots only. Because the colours are known, and with them
the exact likelihood, every learner can be compared with the best that is possible. ([Sect. 17.4](17_gibbs_against_em.md#174-twelve-processes))

### The same 400 random starts

![400 random starts for EM and for the Gibbs sampler; EM solves 55 %, the sampler all of them](motion/random_starts.gif)

Eight hidden states, 400 random starts, the same for both. For ten passes over the data they climb alike, to 45 % (EM) and 49 % (sampler).
Then EM comes to rest at the nearest maximum, which is the right one in 55 % of the cases. The sampler goes on and finds the solution from every
start; at its last sweep 99 % of the runs are there.
([Sect. 17.3](17_gibbs_against_em.md#173-far-from-the-solution-the-start-decides))

### The same bad start

![From the same bad start EM stays at a wrong maximum, the Gibbs sampler finds all four states](media/gibbs_against_em.gif)

One of these starts in detail, on a sequence with four hidden states. Two states share one group of numbers, and one state covers two groups. EM settles there. The sampler
keeps drawing, opens a spare state, and sorts the groups. ([Sect. 17.3](17_gibbs_against_em.md#173-far-from-the-solution-the-start-decides))

## 20.8 The check

![A stored run and the same run computed again coincide; another seed takes another path with the same distribution](motion/same_seed.gif)

The grey line is a stored result of chapter 17. Computed again with the same seed, the sampler takes the same path to the last bit. With another seed it takes another path, but
in the long run it visits the same values equally often. The first makes the numbers of this repository checkable, the second makes them
meaningful. ([Chapter 19](19_reproducibility.md))

## 20.9 Drawing them

```bash
python python/scripts/make_animations.py                       # all in docs/motion/, about three minutes
python python/scripts/make_animations.py restaurant gratings   # some of them, by the name of the file
python python/scripts/make_media.py learning escape            # the two in docs/media/
```

[`make_animations.py`](../python/scripts/make_animations.py) has one function per figure. It draws frames with Matplotlib and writes them with Pillow, with one
palette for all frames of a figure and unchanged pixels left transparent. This keeps most files below 250 kB.
