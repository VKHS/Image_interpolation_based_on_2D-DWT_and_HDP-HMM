"""Hidden Markov models in four lines: estimators with ``fit`` / ``predict`` / ``score`` (docs/07, Sect. 7.3).

>>> from dwt_hdphmm.stochastic import GibbsHMM
>>> model = GibbsHMM(seed=1).fit(y)       # y: one sequence (T,), several (N, T), or a list of sequences; NaN = missing
>>> model.n_states_, model.means_         # how many states the data need, and where they are
>>> z = model.predict(y)                  # state of every observation
>>> model.score(y_new)                    # log predictive density per observation, averaged over the posterior

:class:`GibbsHMM` infers the number of states with a hierarchical Dirichlet process and averages its predictions over
posterior draws.  :class:`EMHMM` fits the same model by EM with random restarts and chooses the number of states by BIC.
Both take real-valued sequences with Gaussian emissions.
"""

from __future__ import annotations

import numpy as np

from ..diagnostics import split_rhat
from .em import EMFit, criterion, em_fit
from .forest import Forest, Observations, Prior, Theta, loglik_trees, simulate_states, smooth
from .kernel import KernelRNG
from .metrics import consensus, matched_error, predictive_loss
from .samplers import gibbs


# ================================================================================================ data
def as_observations(y) -> tuple[Observations, list[int], str]:
    """Data in any of the accepted shapes -> (observations, sequence lengths, kind of the input)."""
    if isinstance(y, (list, tuple)) and len(y) and np.ndim(y[0]) == 1:
        seqs, kind = [np.asarray(s, dtype=np.float64) for s in y], "list"
    else:
        a = np.asarray(y, dtype=np.float64)
        if a.ndim not in (1, 2):
            raise ValueError("expected one sequence (T,), several sequences (N, T) or a list of sequences")
        seqs, kind = [a] if a.ndim == 1 else list(a), "one" if a.ndim == 1 else "array"
    lengths = [s.size for s in seqs]
    if min(lengths) == 0:
        raise ValueError("a sequence is empty")
    parent = np.arange(sum(lengths)) - 1
    parent[np.cumsum([0, *lengths[:-1]])] = -1
    obs = Observations(Forest(parent), np.concatenate(seqs))
    if np.count_nonzero(~np.isnan(obs.y)) < 2:
        raise ValueError("at least two observed values are needed")
    return obs, lengths, kind


def _restore(x: np.ndarray, lengths: list[int], kind: str):
    """A result per observation, back in the shape of the input."""
    if kind == "one":
        return x
    parts = np.split(x, np.cumsum(lengths)[:-1])
    return parts if kind == "list" else np.stack(parts)


# ============================================================================================ estimators
class _GaussianHMM:
    """What the two estimators share once ``theta_`` (all parameter sets) and one describing set are known."""

    def _describe(self, th: Theta, keep: np.ndarray, obs: Observations, lengths, kind):
        """Attributes of the fitted model from one parameter set and those of its states that count; sorted by their mean."""
        self._used = keep[np.argsort(th.mu[0][keep], kind="stable")]
        self._set = th
        P = th.Pi[0][np.ix_(self._used, self._used)]
        p0 = th.pi0[0][self._used]
        self.means_ = th.mu[0][self._used].copy()
        self.sds_ = np.sqrt(th.sig2[0][self._used])
        self.transition_matrix_ = P / P.sum(axis=1, keepdims=True)
        self.start_probabilities_ = p0 / p0.sum()
        z = self._marginals(obs).argmax(axis=1)
        self.weights_ = np.bincount(z, minlength=self._used.size) / z.size
        self.states_ = _restore(z, lengths, kind)
        return self

    def _marginals(self, obs: Observations) -> np.ndarray:
        G = smooth(obs, self._set)["marginals"][:, self._used]
        return G / G.sum(axis=1, keepdims=True)

    def _check(self):
        if not hasattr(self, "theta_"):
            raise RuntimeError("call fit first")

    def predict(self, y):
        """Most probable state of every observation, numbered by increasing mean (0, 1, ...)."""
        self._check()
        obs, lengths, kind = as_observations(y)
        return _restore(self._marginals(obs).argmax(axis=1), lengths, kind)

    def predict_proba(self, y):
        """Posterior probability of every state for every observation (last axis)."""
        self._check()
        obs, lengths, kind = as_observations(y)
        return _restore(self._marginals(obs), lengths, kind)

    def log_density(self, y) -> np.ndarray:
        """log p(sequence | training data) of every sequence, averaged over the parameter sets."""
        from scipy.special import logsumexp
        self._check()
        ll = loglik_trees(as_observations(y)[0], self.theta_)
        return logsumexp(ll, axis=0) - np.log(len(self.theta_))

    def score(self, y) -> float:
        """Log predictive density per observation in nats; larger is better."""
        self._check()
        return -predictive_loss(as_observations(y)[0], self.theta_)

    def sample(self, T: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """A new sequence of length T and its states, drawn from the describing parameter set."""
        self._check()
        rng = KernelRNG(seed, 1)
        z = simulate_states(Forest.sequences(1, T), self.start_probabilities_, self.transition_matrix_, rng)
        return self.means_[z] + self.sds_[z] * rng.normal(T), z

    def __repr__(self):
        head = f"{type(self).__name__}({', '.join(f'{k}={v!r}' for k, v in self._args.items())})"
        if not hasattr(self, "theta_"):
            return head
        rows = [f"  state {k}: mean {m:.4g}, s.d. {s:.4g}, {100 * w:.1f} % of the data, stays with probability {p:.3f}"
                for k, (m, s, w, p) in enumerate(zip(self.means_, self.sds_, self.weights_, np.diag(self.transition_matrix_)))]
        return "\n".join([head, *rows])


class GibbsHMM(_GaussianHMM):
    """HDP hidden Markov model learned by Gibbs sampling; the number of states is inferred from the data.

    sampler     "sticky" (states persist), "blocked", "single-site", "beam", "direct", or "finite" (fixed number of states)
    max_states  truncation of the HDP; the number of states of "finite"
    chains      independent chains from two kinds of start: k-means clusters (first, third, ... chain) and all observations in one
                state (second, fourth, ...), from which states are added as the data ask for them
    sweeps      sweeps per chain; the first ``burn`` are discarded, then every ``thin``-th draw is kept
    prior       emission and concentration prior (:class:`Prior`); by default scaled to the data

    After ``fit``:  ``n_states_`` (states that hold at least 1 % of the data, posterior mode), ``n_states_posterior_``,
    ``states_``, ``means_``, ``sds_``, ``weights_``, ``transition_matrix_``, ``start_probabilities_`` (of one posterior draw with
    ``n_states_`` states, the one closest to the consensus segmentation), ``theta_`` (all kept draws, over which ``score``
    averages), ``runs_`` (the traces of the chains), ``stuck_`` (chains left out because the best likelihood they reach stays
    below the worst one of the best chain), ``rhat_`` (split R-hat of the likelihood of the others; near 1 when they agree).
    """

    def __init__(self, sampler: str = "sticky", max_states: int = 20, chains: int = 4, sweeps: int = 1000, burn: int | None = None,
                 thin: int = 10, seed: int = 0, prior: Prior | None = None):
        burn = sweeps // 2 if burn is None else burn
        if not 0 <= burn < sweeps:
            raise ValueError("burn must be smaller than sweeps")
        self._args = dict(sampler=sampler, max_states=max_states, chains=chains, sweeps=sweeps, burn=burn, thin=thin, seed=seed)
        self.prior = prior

    def fit(self, y) -> "GibbsHMM":
        a = self._args
        obs, lengths, kind = as_observations(y)
        prior = self.prior or Prior.scaled(obs.y)
        starts = ("clusters", "clusters" if a["sampler"] == "finite" else "one")
        self.runs_ = [gibbs(obs, a["sampler"], a["max_states"], prior, a["sweeps"], a["burn"], a["thin"], KernelRNG(a["seed"], c),
                            init=starts[c % 2]) for c in range(a["chains"])]
        level = [loglik_trees(obs, r.theta).sum(axis=1) for r in self.runs_]              # log p(data | draw) along every chain
        best = int(np.argmax([v.mean() for v in level]))
        self.stuck_ = [c for c, v in enumerate(level) if v.max() < level[best].min()]
        used = [c for c in range(a["chains"]) if c not in self.stuck_]
        self.rhat_ = float(split_rhat(np.array([level[c] for c in used])))
        self.theta_ = Theta(self.runs_[0].theta.K, np.vstack([self.runs_[c].theta.flat for c in used]))
        Z = np.vstack([self.runs_[c].z for c in used])
        size = np.array([np.bincount(d, minlength=self.theta_.K) for d in Z])
        large = size >= 0.01 * obs.n
        k, n = np.unique(large.sum(axis=1), return_counts=True)
        self.n_states_posterior_ = {int(i): float(c / n.sum()) for i, c in zip(k, n)}
        self.n_states_ = int(k[np.argmax(n)])
        # the draw that stands for the posterior: this many states, segmentation closest to the consensus of all draws
        cand = np.flatnonzero(large.sum(axis=1) == self.n_states_)
        z = consensus(Z[cand])
        best = int(cand[np.argmin([matched_error(z, Z[i]) for i in cand])])
        return self._describe(self.theta_[best], np.flatnonzero(large[best]), obs, lengths, kind)


class EMHMM(_GaussianHMM):
    """Gaussian hidden Markov model fitted by EM with random restarts.

    n_states      a number, or "bic": 1, 2, ... until BIC has not improved for three values
    pseudo_count  added to every expected transition count (0 = maximum likelihood, which rules out every transition that
                  the data do not show; see docs/17, Sect. 17.6)
    """

    def __init__(self, n_states: int | str = "bic", max_states: int = 16, restarts: int = 10, pseudo_count: float = 1.0,
                 max_iter: int = 2000, tol: float = 1e-7, seed: int = 0, prior: Prior | None = None):
        self._args = dict(n_states=n_states, max_states=max_states, restarts=restarts, pseudo_count=pseudo_count, max_iter=max_iter,
                          tol=tol, seed=seed)
        self.prior = prior

    def fit(self, y) -> "EMHMM":
        a = self._args
        obs, lengths, kind = as_observations(y)
        prior, rng = self.prior or Prior.scaled(obs.y), KernelRNG(a["seed"])
        one = lambda K: em_fit(obs, K, prior, rng, restarts=a["restarts"], max_iter=a["max_iter"], tol=a["tol"], c_dir=1.0 + a["pseudo_count"])
        if a["n_states"] == "bic":
            self.bic_: dict[int, float] = {}
            best: EMFit | None = None
            for K in range(1, a["max_states"] + 1):
                f = one(K)
                self.bic_[K] = criterion(f, obs)
                if best is None or self.bic_[K] < self.bic_[best.K]:
                    best = f
                elif K - best.K >= 3:
                    break
        else:
            best = one(int(a["n_states"]))
        th = best.theta
        n0 = smooth(obs, th)["marginals"][obs.forest.parent < 0].sum(axis=0) + a["pseudo_count"]
        self.fit_, self.theta_ = best, Theta.pack(n0 / n0.sum(), th.Pi[0], th.mu[0], th.sig2[0])
        self.n_states_ = best.K
        return self._describe(self.theta_, np.arange(best.K), obs, lengths, kind)


# ================================================================================================ plot
def plot_states(y, z, ax=None, colors=None, s: float = 9):
    """One sequence with every observation in the colour of its state (matplotlib)."""
    import matplotlib.pyplot as plt
    colors = colors or ["#2380de", "#f3722c", "#00b295", "#6f4ce6", "#f2a600", "#ef7fae", "#0a8a0a", "#ef4444", "#5f8f86", "#8a5a00"]
    y, z = np.ravel(y), np.ravel(z)
    ax = ax or plt.subplots(figsize=(9, 2.4))[1]
    ax.plot(y, color="#b9b9b9", lw=0.6, zorder=1)
    ax.scatter(np.arange(y.size), y, s=s, c=[colors[k % len(colors)] for k in z], zorder=2, linewidths=0)
    ax.set_xlabel("time")
    ax.margins(x=0.01)
    return ax
