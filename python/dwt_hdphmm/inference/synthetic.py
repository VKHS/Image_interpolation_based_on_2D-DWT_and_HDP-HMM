"""Synthetic problems with a known partition of the frequency bins (docs/15, Sect. 15.2).

Every scenario fixes (or draws) the true partition of the T = 7 bins, the amplitude mu_k and
the noise variance sigma2_k of each block, and simulates J LR-HR "pairs":

    y_jt = mu_{z_t} + sqrt(sigma2_{z_t} / w_jt) * e_jt,      e_jt ~ N(0, 1),

with precision weights w_jt taken from the real fold-A gallery (each synthetic pair
borrows the weight row of a randomly chosen real pair), so that the heteroscedasticity of
the pilot data is preserved.

S1  filter-like   the six-level profile of the learned fold-A filter, bins 6 and 7 tied
S2  two-level     the blue / red picture of the paper: bins 1-4 pass, 5-7 stop
S3  ambiguous     three nearby levels (0.90, 0.92, 0.94) whose separation is ~2 standard errors at J = 10
S4  prior draws   partition, (alpha, gamma) and (mu, sigma2) drawn from the weak-limit model itself
"""

from __future__ import annotations

import math

import numpy as np

from ..hdphmm import HDPHMMConfig
from ..rng import PortableRNG, categorical
from .core import Problem, canonical

FILTER_PRIOR = HDPHMMConfig(K=12, alpha=1.0, gamma=1.0, m0=0.5, k0=1e-3, a0=2.0, b0=4e-4)

SCENARIOS = {
    "S1": {"label": "filter-like", "partition": [0, 1, 2, 3, 4, 5, 5],
           "mu": [1.008, 1.057, 1.290, 0.875, 0.127, 0.003], "sd": [0.006, 0.019, 0.065, 0.11, 0.06, 0.004]},
    "S2": {"label": "two-level", "partition": [0, 0, 0, 0, 1, 1, 1], "mu": [1.0, 0.0], "sd": [0.02, 0.02]},
    "S3": {"label": "ambiguous", "partition": [0, 0, 1, 1, 2, 2, 2], "mu": [0.90, 0.92, 0.94],
           "sd": [0.03, 0.03, 0.03]},
    "S4": {"label": "prior draws"},
}


def draw_from_prior(T: int, prior: HDPHMMConfig, rng: PortableRNG):
    """One draw of (alpha, gamma, partition, mu, sigma2) from the weak-limit HDP-HMM prior."""
    K = prior.K
    alpha = rng.gamma(prior.a_alpha) / prior.b_alpha
    gamma = rng.gamma(prior.a_gamma) / prior.b_gamma
    beta = rng.dirichlet(np.full(K, gamma / K))
    pi0 = rng.dirichlet(alpha * beta)
    Pi = np.vstack([rng.dirichlet(alpha * beta) for _ in range(K)])
    z = np.empty(T, dtype=np.int64)
    z[0] = int(categorical(pi0[None, :], rng.uniform(1))[0])
    for t in range(1, T):
        z[t] = int(categorical(Pi[z[t - 1]][None, :], rng.uniform(1))[0])
    lab = np.array(canonical(z))
    k = int(lab.max()) + 1
    s2 = np.array([prior.b0 / rng.gamma(prior.a0) for _ in range(k)])
    mu = np.array([prior.m0 + math.sqrt(s2[c] / prior.k0) * rng.normal1() for c in range(k)])
    return {"alpha": alpha, "gamma": gamma, "partition": lab, "mu": mu, "sd": np.sqrt(s2)}


def simulate(scenario: str, J: int, rng: PortableRNG, W_template: np.ndarray,
             prior: HDPHMMConfig = FILTER_PRIOR, T: int = 7):
    """Simulate one problem; returns (Problem, truth dict)."""
    if scenario == "S4":
        truth = draw_from_prior(T, prior, rng)
    else:
        sc = SCENARIOS[scenario]
        truth = {"partition": np.array(sc["partition"]), "mu": np.array(sc["mu"], dtype=float),
                 "sd": np.array(sc["sd"], dtype=float), "alpha": np.nan, "gamma": np.nan}
    lab = truth["partition"]
    rows = np.minimum((rng.uniform(J) * W_template.shape[0]).astype(np.int64), W_template.shape[0] - 1)
    W = W_template[rows].copy()
    e = rng.normal(J * T).reshape(J, T)
    Y = truth["mu"][lab][None, :] + truth["sd"][lab][None, :] / np.sqrt(W) * e
    truth["amplitude"] = truth["mu"][lab]
    return Problem(Y, W, prior, name=f"{scenario}-J{J}"), truth
