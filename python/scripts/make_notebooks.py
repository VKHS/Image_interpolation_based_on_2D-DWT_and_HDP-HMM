"""Writes and executes the notebooks in notebooks/ (needs nbformat, nbclient, ipykernel, matplotlib).

    python python/scripts/make_notebooks.py            # all three, with their output
    python python/scripts/make_notebooks.py 02         # one of them

The text and the code of the notebooks live here, so that they can be reviewed and tested like the rest of the code.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[2]
REPO = "VKHS/Image_interpolation_based_on_2D-DWT_and_HDP-HMM"
SETUP = f'''# In Colab this fetches the repository; in a local clone it only finds it.
import os, sys
if "google.colab" in sys.modules and not os.path.exists("repo"):
    !git clone -q --depth 1 https://github.com/{REPO} repo
REPO = "repo" if os.path.exists("repo") else ".."
sys.path.insert(0, f"{{REPO}}/python")

import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({{"figure.dpi": 90, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False}})'''


def badge(name: str) -> str:
    return f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{name}.ipynb)"


# ======================================================================================================== 01
N01 = [
    ("md", """# Double the size of an image with a learned wavelet filter bank

{badge}

The method treats a low-resolution image as the low-pass band of the image we want and **learns the wavelet filter** that
belongs to it from a few pairs of images. There is no neural network: the filter has seven free numbers. This notebook

1. interpolates a test image and compares it with bicubic interpolation,
2. enlarges an image of yours,
3. learns the filter from ten image pairs and shows what it has learned."""),
    ("code", SETUP),
    ("md", "## 1. A test image\n\nThe image is down-sampled to half its size, enlarged again, and compared with the original. The model has never seen it."),
    ("code", """from dwt_hdphmm import BASELINES, Model, degrade, load_gray, psnr, to_uint8_range

hr = load_gray(f"{REPO}/data/test_images/camera.png")
lr = degrade(hr)                                                   # half the size
model = Model.load(f"{REPO}/models/dwt_hdphmm_bicubic_x2_foldA.npz")   # trained without this image
bicubic = to_uint8_range(BASELINES["bicubic"](lr))
ours = model(lr)
print(f"bicubic {psnr(hr, bicubic):.2f} dB   learned filter bank {psnr(hr, ours):.2f} dB")"""),
    ("code", """crop = (slice(55, 185), slice(170, 330))
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
for a, im, t in zip(ax, (hr, bicubic, ours), ("original", "bicubic", "learned filter bank")):
    a.imshow(im[crop], cmap="gray", vmin=0, vmax=255); a.set_title(t); a.axis("off")
gain = np.abs(bicubic - hr) - np.abs(ours - hr)
ax[3].imshow(gain[crop], cmap="RdBu", vmin=-25, vmax=25); ax[3].set_title("blue: closer to the original than bicubic"); ax[3].axis("off")
plt.tight_layout()"""),
    ("md", """## 2. Your own image

`upscale` takes a file or an array, grey or colour, of any size. In Colab, upload a picture with the folder icon on the
left and put its name here."""),
    ("code", """from dwt_hdphmm import upscale

path = f"{REPO}/data/test_images/color/coffee.png"                 # <- your file
big = upscale(path, "enlarged.png")
print("written enlarged.png,", big.shape)"""),
    ("md", """## 3. Learn the filter yourself

Every pair of a low-resolution and a high-resolution image gives one estimate of the best filter. A hierarchical Dirichlet
process hidden Markov model combines the estimates: frequency bins that need the same amplitude share a state."""),
    ("code", """from dwt_hdphmm import PortableRNG
from dwt_hdphmm.datasets import gallery, training_images_for
from dwt_hdphmm.filter_learning import FilterLearningConfig, learn_filter
from dwt_hdphmm.filters import daub8_start, half_to_amplitude

pairs, _ = gallery(training_images_for("A"), 10)                   # ten patches of 128 x 128 from other images
res = learn_filter(pairs, FilterLearningConfig(), PortableRNG(2022))

x = np.arange(8) / 8
plt.figure(figsize=(7, 3.6))
plt.plot(x, res.pair_amplitudes.T, color="0.8", lw=1)
plt.plot(x, half_to_amplitude(daub8_start(8)) / np.sqrt(2), "--", color="tab:orange", label="Daubechies-8, the start")
plt.plot(x, res.posterior_amplitude[-1], "o-", color="tab:blue", label="learned")
plt.xlabel("frequency / π"); plt.ylabel("amplitude"); plt.legend()
plt.title("Above 1 where the down-sampling has attenuated the image");"""),
    ("md", """**Where to go next:** the [methodology](https://github.com/{repo}/blob/main/docs/02_methodology.md) with every equation, the
[walkthrough](https://github.com/{repo}/blob/main/docs/03_algorithm_walkthrough.md) with every figure, or the next notebook, in which the
sampler behind the filter meets EM."""),
]

# ======================================================================================================== 02
N02 = [
    ("md", """# How many hidden states? Gibbs sampling against EM

{badge}

A hidden Markov model switches between states that you do not see. Two families of algorithms learn it: **EM** averages over
the hidden states, **Gibbs sampling** draws them. This notebook

1. learns a sequence with both and compares what they predict,
2. watches a Gibbs sampler find four states, one after another,
3. starts both from the same bad guess,
4. is ready for your own data."""),
    ("code", SETUP),
    ("md", "## 1. Learn a sequence without knowing the number of states"),
    ("code", """from dwt_hdphmm.stochastic import EMHMM, GibbsHMM, KernelRNG, make, plot_states

process = make("persistent")                    # four states, 3 s.d. apart, that change every twenty steps on average
train, test = process.sample(KernelRNG(1)), process.sample(KernelRNG(2))
print("training data:", train.Y.shape[0], "sequences of", train.Y.shape[1])

gibbs = GibbsHMM(seed=1).fit(train.Y)           # sticky HDP-HMM: the number of states is learned
gibbs"""),
    ("code", """fig, ax = plt.subplots(1, 2, figsize=(14, 3), gridspec_kw={"width_ratios": [3, 1]})
plot_states(train.Y[0], gibbs.states_[0], ax[0]); ax[0].set_title("first sequence, colour = inferred state")
k = gibbs.n_states_posterior_
ax[1].bar([str(i) for i in k], list(k.values()), color="tab:blue"); ax[1].set_xlabel("number of states"); ax[1].set_title("posterior probability")
plt.tight_layout()"""),
    ("md", """EM needs a criterion for the number of states; `EMHMM` uses BIC. The score is the log density of *new* sequences, and because
the process is known, so is the best possible score."""),
    ("code", """em = EMHMM(seed=1).fit(train.Y)
best = test.loglik.sum() / test.Y.size
for name, m in (("Gibbs, HDP", gibbs), ("EM + BIC", em)):
    print(f"{name:11s} {m.n_states_} states, loses {1000 * (best - m.score(test.Y)):.1f} thousandths of a nat per observation against the truth")"""),
    ("md", """## 2. Watch the sampler

Now all observations start in *one* state. Every column of the picture is one sweep of the sampler, every row one
observation; the colour is the mean of the state it is assigned to. The sampler splits the states one by one, and each split
waits for a lucky draw."""),
    ("code", """from dwt_hdphmm.stochastic import Observations, Prior, gibbs as run_gibbs

obs = Observations.sequences(train.Y)
run = run_gibbs(obs, "blocked", K=12, prior=Prior.scaled(obs.y), sweeps=250, rng=KernelRNG(4), init="one", z_true=train.Z.ravel())
means = np.take_along_axis(run.theta.mu, run.z[:, :400].astype(int), axis=1).T

fig, ax = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw={"width_ratios": [1.6, 1]})
im = ax[0].imshow(means, aspect="auto", cmap="RdBu_r", vmin=-5, vmax=5, interpolation="nearest")
ax[0].set_xlabel("sweep"); ax[0].set_ylabel("observation"); plt.colorbar(im, ax=ax[0], label="mean of the state")
ax[1].plot(100 * run.purity, color="tab:blue"); ax[1].set_xlabel("sweep"); ax[1].set_title("observations in a wrong state (%)")
plt.tight_layout()"""),
    ("md", """## 3. The same bad start for both

Two states sit on one group of observations, and one state has to cover two groups. EM climbs to the nearest maximum of the
likelihood and stays there. The sampler has spare states and gets out."""),
    ("code", """from dwt_hdphmm.stochastic import Theta, em_run, map_states, purity_error
from dwt_hdphmm.stochastic.samplers import initial_state

truth, prior = train.Z.ravel(), Prior.scaled(obs.y)
bad = Theta.pack(np.full(4, 0.25), 0.9 * np.eye(4) + 0.025, [-5.0, -4.0, -1.5, 3.0], np.ones(4))
theta, em_error = bad, []
for _ in range(60):
    em_error.append(purity_error(truth, map_states(obs, theta)))
    theta = em_run(obs, theta, prior, "em", 1, 0.0).theta
start = initial_state(obs, 8, prior, map_states(obs, bad))
chain = run_gibbs(obs, "blocked", 8, prior, 60, rng=KernelRNG(5), state=start, z_true=truth)

plt.figure(figsize=(8, 3.2))
plt.plot(range(1, 61), 100 * np.array(em_error), color="tab:orange", label="EM")
plt.plot(range(1, 61), 100 * chain.purity, color="tab:blue", label="Gibbs sampling")
plt.xscale("log"); plt.xlabel("passes over the data"); plt.ylabel("wrong states (%)"); plt.legend();"""),
    ("md", """In [chapter 17](https://github.com/{repo}/blob/main/docs/17_gibbs_against_em.md) this is repeated from 400 random starts and on
twelve processes. Restarting EM helps as well, and `EMHMM` does so ten times by default.

## 4. Your own data

Any real-valued sequence will do: an array `(T,)`, several sequences `(N, T)`, or a list of arrays of different length.
Missing values are `NaN`."""),
    ("code", """# y = np.loadtxt("my_data.csv", delimiter=",", skiprows=1, usecols=1)      # one column of a CSV file
rng = np.random.default_rng(0)
y = np.concatenate([rng.normal(m, s, n) for m, s, n in ((10, 1, 120), (14, 2, 80), (10, 1, 60), (5, 0.5, 90), (14, 2, 70))])
y[200:210] = np.nan

model = GibbsHMM(seed=0).fit(y)
print(model)
plot_states(y, model.states_);"""),
]

# ======================================================================================================== 03
N03 = [
    ("md", """# Benchmark your own sequence learner

{badge}

Twelve synthetic processes, twenty data sets each, exact likelihood: `dwt_hdphmm.stochastic.benchmark` scores **any** learner of
real-valued sequences by the log density that it loses against the process that generated the data. Fourteen learners of
[chapter 17](https://github.com/{repo}/blob/main/docs/17_gibbs_against_em.md) are stored for comparison.

A learner is a function `learner(Y, seed)`. It gets the training sequences and returns a function that gives the log density of
new sequences. That can be a hidden Markov model, a Gaussian process, a recurrent network or anything else."""),
    ("code", SETUP),
    ("md", "## A learner from scratch\n\nAs an example, a linear autoregression with Gaussian noise, which knows nothing about hidden states:"),
    ("code", """from dwt_hdphmm.stochastic import benchmark

def autoregression(Y, seed, order=3):
    lags = lambda Z: np.stack([Z[:, order - k - 1:-k - 1].ravel() for k in range(order)] + [np.ones(Z[:, order:].size)], axis=1)
    w, *_ = np.linalg.lstsq(lags(Y), Y[:, order:].ravel(), rcond=None)
    s = np.std(Y[:, order:].ravel() - lags(Y) @ w)
    m0, s0 = Y.mean(), Y.std()
    normal = lambda r, s: -0.5 * np.log(2 * np.pi * s ** 2) - 0.5 * (r / s) ** 2

    def log_density(Z):
        r = Z[:, order:].ravel() - lags(Z) @ w
        return normal(Z[:, :order] - m0, s0).sum(axis=1) + normal(r, s).reshape(len(Z), -1).sum(axis=1)
    return log_density

benchmark.score(autoregression, "persistent", rep=0)               # one data set: loss in thousandths of a nat per observation"""),
    ("md", "## The leaderboard\n\nThree processes and three data sets each, to keep it quick. `benchmark.evaluate(learner)` without further arguments runs all 240."),
    ("code", """from IPython.display import Markdown

keys, reps = ["persistent", "semimarkov", "arnoise"], 3
board = benchmark.reference(keys, reps)
rows = benchmark.evaluate(autoregression, keys, reps)
board["**autoregression (yours)**"] = {k: np.mean([r["excess_loss"] for r in rows if r["process"] == k]) for k in keys}
Markdown(benchmark.leaderboard(board, keys))"""),
    ("md", """From the command line the same is

```bash
python -m dwt_hdphmm.stochastic.benchmark my_file.py:my_learner
```

If your learner beats the table, open an issue or a pull request with the numbers: see
[CONTRIBUTING.md](https://github.com/{repo}/blob/main/CONTRIBUTING.md)."""),
]

NOTEBOOKS = {"01_interpolate_an_image": N01, "02_gibbs_sampling_against_em": N02, "03_benchmark_your_own_learner": N03}


def build(name: str, cells) -> None:
    fill = lambda t: t.replace("{badge}", badge(name)).replace("{repo}", REPO)
    nb = new_notebook(cells=[new_markdown_cell(fill(t)) if kind == "md" else new_code_cell(t) for kind, t in cells],
                      metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                "language_info": {"name": "python"}})
    for i, c in enumerate(nb.cells):
        c["id"] = f"cell-{i:02d}"
    out = ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(out)}}).execute()
    for c in nb.cells:                                                 # execution times change with every run
        c.metadata = {}
    nb.metadata.language_info = {"name": "python"}
    nbformat.write(nb, out / f"{name}.ipynb")
    (out / "enlarged.png").unlink(missing_ok=True)
    print(f"wrote notebooks/{name}.ipynb ({(out / f'{name}.ipynb').stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    want = sys.argv[1:]
    for n, c in NOTEBOOKS.items():
        if not want or any(n.startswith(w) for w in want):
            build(n, c)
