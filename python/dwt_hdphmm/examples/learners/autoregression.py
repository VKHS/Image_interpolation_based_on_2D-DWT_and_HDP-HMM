"""A linear autoregression with Gaussian noise, the example of notebook 3: it knows nothing about hidden states.

    python -m dwt_hdphmm.stochastic.benchmark dwt_hdphmm.examples.learners.autoregression:autoregression
"""

import numpy as np


def autoregression(Y, seed, order=3):
    """Least squares on the last ``order`` values; the first ones are independent draws from one normal law."""
    lags = lambda Z: np.stack([Z[:, order - k - 1:-k - 1].ravel() for k in range(order)] + [np.ones(Z[:, order:].size)], axis=1)
    w, *_ = np.linalg.lstsq(lags(Y), Y[:, order:].ravel(), rcond=None)
    s = np.std(Y[:, order:].ravel() - lags(Y) @ w)
    m0, s0 = Y.mean(), Y.std()
    normal = lambda r, s: -0.5 * np.log(2 * np.pi * s ** 2) - 0.5 * (r / s) ** 2

    def log_density(Z):
        r = Z[:, order:].ravel() - lags(Z) @ w
        return normal(Z[:, :order] - m0, s0).sum(axis=1) + normal(r, s).reshape(len(Z), -1).sum(axis=1)
    return log_density
