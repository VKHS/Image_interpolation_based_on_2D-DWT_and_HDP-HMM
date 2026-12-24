"""Scores of a learned model against the process that generated the data.

Segmentation   error of the sampled or decoded states after the best one-to-one (``matched_error``) or
               many-to-one (``purity_error``) relabelling, and the consensus of many sampled configurations.
Prediction     loss = -log p(new sequence | training data) per observation; its excess over the loss of the true
               process estimates the Kullback-Leibler divergence rate between the two processes.
Process        autocorrelation and marginal law of the observed process that the model implies.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from scipy.stats import norm

from .forest import Observations, Theta, loglik_trees, smooth
from .processes import model_acf, stationary


# ==================================================================================== segmentation
def contingency(a, b) -> np.ndarray:
    a, b = np.ravel(a).astype(np.int64), np.ravel(b).astype(np.int64)
    ka, kb = int(a.max()) + 1, int(b.max()) + 1
    return np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb)


def matched_error(z_true, z) -> float:
    C = contingency(z_true, z)
    i, j = linear_sum_assignment(-C)
    return 1.0 - C[i, j].sum() / C.sum()


def purity_error(z_true, z) -> float:
    C = contingency(z_true, z)
    return 1.0 - C.max(axis=0).sum() / C.sum()


def relabel(z, ref, K: int) -> np.ndarray:
    """Labels of ``z`` permuted to overlap ``ref`` as much as possible (labels 0..K-1)."""
    C = np.zeros((K, K))
    c = contingency(z, ref)
    C[:c.shape[0], :c.shape[1]] = c
    i, j = linear_sum_assignment(-C)
    perm = np.empty(K, dtype=np.int64)
    perm[i] = j
    return perm[z]


def consensus(Z: np.ndarray, start: int = -1, rounds: int = 2) -> np.ndarray:
    """Most frequent state of every node over sampled configurations (S, n), labels matched to one draw."""
    Z = np.asarray(Z, dtype=np.int64)
    K = int(Z.max()) + 1
    ref = Z[start]
    for _ in range(rounds):
        votes = np.zeros((Z.shape[1], K), dtype=np.int32)
        for z in Z:
            votes[np.arange(z.size), relabel(z, ref, K)] += 1
        ref = votes.argmax(axis=1)
    return ref


def map_states(obs: Observations, th: Theta) -> np.ndarray:
    """States of maximal posterior marginal under one parameter set (minimises the expected error)."""
    return smooth(obs, th[0])["marginals"].argmax(axis=1)


# ====================================================================================== prediction
def predictive_losses(obs: Observations, th: Theta) -> tuple[float, float]:
    """-log density per observation of (the mixture of all parameter sets, one set on its own - averaged over the sets).

    Each sequence is predicted as a whole: p(y | data) = mean over the sets of p(y | set).
    """
    ll = loglik_trees(obs, th)
    return (float(-np.sum(logsumexp(ll, axis=0) - np.log(len(th))) / obs.n_observed),
            float(-ll.mean(axis=0).sum() / obs.n_observed))


def predictive_loss(obs: Observations, th: Theta) -> float:
    return predictive_losses(obs, th)[0]


# ================================================================================ process-level fit
def acf_error(th: Theta, target: np.ndarray) -> float:
    """Root-mean-square difference of the implied (averaged over the sets) and the true autocorrelation, lags 1..L."""
    a = model_acf(th, target.size - 1).mean(axis=0)
    return float(np.sqrt(np.mean((a[1:] - target[1:]) ** 2)))


def marginal_cdf(th: Theta, x: np.ndarray) -> np.ndarray:
    """Distribution function of the stationary marginal, averaged over the sets."""
    out = np.zeros_like(x)
    for s in range(len(th)):
        nu = stationary(th.Pi[s])
        out += norm.cdf((x[:, None] - th.mu[s]) / np.sqrt(th.sig2[s])) @ nu
    return out / len(th)


def match_states(th: Theta, truth: Theta) -> np.ndarray:
    """Permutation of the states of every set that brings its means closest to the true ones (equal K)."""
    out = np.empty((len(th), truth.K), dtype=np.int64)
    for s in range(len(th)):
        i, j = linear_sum_assignment((truth.mu[0][:, None] - th.mu[s][None, :]) ** 2)
        out[s, i] = j
    return out
