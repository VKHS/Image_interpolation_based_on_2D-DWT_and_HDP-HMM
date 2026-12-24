# Texts for the repository page

Ready to paste into the settings of the repository, a release and an announcement.

## 1. The About box

On the front page of the repository, press the gear next to "About".

Description:

```text
Double the size of images with a wavelet filter bank learned by Gibbs sampling (HDP-HMM). Plus six HDP-HMM samplers and EM compared on problems with known answers, a benchmark for your own learner, notebooks, Python + MATLAB, every number reproducible.
```

Website:

```text
https://doi.org/10.1007/s10044-022-01057-4
```

Topics (20, the most that GitHub allows):

```text
image-interpolation super-resolution image-processing wavelet dwt wavelet-transform filter-bank hidden-markov-model hdp-hmm gibbs-sampling mcmc expectation-maximization bayesian-nonparametrics dirichlet-process bayesian-inference benchmark reproducible-research python matlab machine-learning
```

## 2. Release v1.2.0

[Open the prepared release](https://github.com/VKHS/Image_interpolation_based_on_2D-DWT_and_HDP-HMM/releases/new?tag=v1.2.0&target=main&title=v1.2.0&body=Gibbs%20sampling%20against%20EM%20on%20problems%20with%20a%20known%20answer%2C%20a%20package%20for%20your%20own%20images%20and%20sequences%2C%20moving%20figures%20of%20every%20step%2C%20and%20one%20command%20that%20checks%20every%20stored%20result.%0A%0A%21%5BFrom%20the%20same%20bad%20start%20EM%20stays%20at%20a%20wrong%20maximum%2C%20the%20Gibbs%20sampler%20finds%20all%20four%20states%5D%28https%3A%2F%2Fraw.githubusercontent.com%2FVKHS%2FImage_interpolation_based_on_2D-DWT_and_HDP-HMM%2Fv1.2.0%2Fdocs%2Fmedia%2Fgibbs_against_em.gif%29%0A%0A%2A%2AFindings%2A%2A%0A%0A%2A%20From%20400%20common%20random%20starts%20EM%20reaches%20an%20eight-state%20solution%20in%2055%20%25%20of%20the%20cases%2C%20the%20HDP%20sampler%20in%2099%20%25.%0A%2A%20Where%20BIC%20finds%20the%20number%20of%20states%2C%20EM%20with%20one%20pseudo-count%20per%20transition%20predicts%20as%20well%20as%20the%20sampler%20and%20is%20faster%20when%20that%20number%20is%20known.%20Where%20states%20overlap%2C%20are%20rare%20or%20many%2C%20or%20the%20noise%20is%20not%20Gaussian%2C%20the%20sampler%20predicts%20better.%0A%2A%20The%20sampler%20of%20the%20filter%20learner%2C%20written%20as%20an%20877%20%C3%97%20877%20matrix%2C%20gets%20stuck%20between%20two%20explanations%20of%20equal%20weight%2C%20and%20longer%20with%20more%20data%3A%20171%20sweeps%20with%203%20training%20pairs%2C%205%2C854%20with%20500.%20Split%E2%80%93merge%20moves%20pass%20in%20nine.%0A%2A%20On%2041%20of%2042%20images%20a%20tree%20of%20hidden%20states%20predicts%20the%20lost%20wavelet%20details%20better%20than%20chains%20do.%0A%2A%20The%20filters%20learned%20by%20both%20algorithms%20gain%201.2%20dB%20over%20bicubic%20interpolation%20with%2030%20training%20pairs.%20With%20four%20pairs%20EM%20%2B%20BIC%20loses%200.47%20dB%2C%20the%20sampler%200.10%20dB.%0A%0A%2A%2AThe%20design%20in%20motion%2A%2A%0A%0A%2A%20%5BTwenty-three%20moving%20figures%5D%28https%3A%2F%2Fgithub.com%2FVKHS%2FImage_interpolation_based_on_2D-DWT_and_HDP-HMM%2Fblob%2Fmain%2Fdocs%2F20_motion_figures.md%29%2C%20from%20the%20wavelet%20transform%20to%20the%20sampler%20and%20the%20check%20of%20the%20results%2C%20all%20computed%20with%20the%20code%20of%20the%20experiments%0A%0A%2A%2ANew%20for%20your%20own%20data%2A%2A%0A%0A%2A%20%60upscale%28%22photo.jpg%22%2C%20%22photo_x2.png%22%29%60%20after%20one%20%60pip%20install%60%0A%2A%20%60GibbsHMM%60%20and%20%60EMHMM%60%20with%20%60fit%60%2C%20%60predict%60%2C%20%60score%60%20and%20%60sample%60%0A%2A%20a%20benchmark%20with%20twelve%20synthetic%20processes%20and%20exact%20likelihoods%20for%20any%20learner%0A%2A%20three%20notebooks%20that%20run%20in%20the%20browser%0A%0A%2A%2AReproducibility%2A%2A%0A%0A%2A%20%60python%20python%2Fscripts%2Freproduce.py%60%20recomputes%20a%20random%20sample%20of%20every%20stored%20table%20and%20compares%20it%3B%20GitHub%20does%20so%20after%20every%20push%2C%20on%20an%20x86%20and%20an%20ARM%20machine%0A%2A%20identical%20values%20on%20Intel%20Xeon%20and%20on%20AMD%20EPYC%20with%20Zen%203%2C%20Zen%204%20and%20Zen%205%0A%2A%20locked%20package%20versions%2C%20a%20Dockerfile%2C%20and%20a%20manifest%20with%20the%20command%2C%20the%20seeds%2C%20the%20run%20time%20and%20the%20checksum%20of%20every%20stored%20file%0A%0AEverything%20is%20described%20in%20chapters%2016%20to%2020%20of%20the%20%5Bdocumentation%5D%28https%3A%2F%2Fgithub.com%2FVKHS%2FImage_interpolation_based_on_2D-DWT_and_HDP-HMM%23documentation%29%2C%20all%20changes%20are%20in%20the%20%5Bchangelog%5D%28https%3A%2F%2Fgithub.com%2FVKHS%2FImage_interpolation_based_on_2D-DWT_and_HDP-HMM%2Fblob%2Fmain%2FCHANGELOG.md%29.). Tag, title and text are filled in. Look it over and press "Publish release".

## 3. The picture for shared links

Settings, General, Social preview: upload `docs/media/social_preview.png` from the repository.

## 4. Announcement

For LinkedIn, X, Reddit (r/MachineLearning, r/statistics) or ResearchGate:

```text
Does it matter whether you fit a hidden Markov model with EM or with Gibbs sampling?

I put both on problems with a known answer: 400 common random starts, twelve synthetic processes with exact likelihood, wavelet trees, and the filter bank of our image interpolation method (Pattern Analysis and Applications, 2022).

What came out:
- From 400 random starts EM reaches an eight-state solution in 55 % of the cases, the sampler in 99 %.
- Where the number of states is found, EM with one pseudo-count per transition predicts as well as the sampler, in a fraction of the time.
- Where states overlap, are rare or many, or the noise is not Gaussian, the HDP sampler predicts better.
- The learned 16-tap filter bank gains 1.2 dB over bicubic interpolation, with thirty training pairs and half a minute on a laptop. Both algorithms find the same one.

Python and MATLAB, twenty-three moving figures that show every step, three notebooks that run in the browser, a benchmark for your own learner, and one command that recomputes a random sample of every stored number.

https://github.com/VKHS/Image_interpolation_based_on_2D-DWT_and_HDP-HMM
```
