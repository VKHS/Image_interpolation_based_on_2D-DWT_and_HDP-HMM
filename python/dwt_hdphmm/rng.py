"""Portable, bit-reproducible pseudo-random number generator.

The blocked Gibbs sampler of the HDP-HMM consumes random numbers.  To make the
Python and the MATLAB implementations produce *identical* sample paths, both use
this generator instead of the language's native RNG:

* Uniform stream: MINSTD (Park-Miller) linear congruential generator
  ``x_{n+1} = 48271 * x_n mod (2^31 - 1)``, ``u_n = x_n / (2^31 - 1)`` in (0, 1).
  Blocks are produced with the jump-ahead identity
  ``x_{n+k} = (48271^k mod m) * x_n mod m`` (exact in 64-bit integers).
* Normal variates: Box-Muller, one normal per *pair* of uniforms
  ``z = sqrt(-2 ln u1) cos(2 pi u2)`` (the sine branch is discarded).
* Gamma variates: Marsaglia-Tsang (2000) for shape >= 1, and the boost
  ``G(a) = G(a + 1) * U^(1/a)`` for shape < 1, computed in log space so that
  tiny shapes (weak-limit Dirichlet parameters) never underflow.
* Dirichlet / Beta variates: normalised Gamma variates (log space).

The consumption order of every routine is documented and mirrored line by line
in ``matlab/core/DhRng.m``.
"""

from __future__ import annotations

import math

import numpy as np

MINSTD_M = 2147483647  # 2^31 - 1
MINSTD_A = 48271
_BLOCK = 4096


def _power_table(n: int) -> np.ndarray:
    """``A^(i+1) mod M`` for i = 0..n-1 as int64."""
    out = np.empty(n, dtype=np.int64)
    x = 1
    for i in range(n):
        x = (x * MINSTD_A) % MINSTD_M
        out[i] = x
    return out


_POW = _power_table(_BLOCK)


class PortableRNG:
    """MINSTD-based generator with uniform, normal, gamma, beta and Dirichlet draws."""

    def __init__(self, seed: int = 2022):
        s = int(seed) % MINSTD_M
        if s == 0:
            s = 1
        self.state = s
        self._buf = np.empty(0)
        self._pos = 0
        self.n_drawn = 0  # number of uniforms handed out (diagnostics / parity tests)

    # ------------------------------------------------------------------ uniforms
    def _generate(self, n: int) -> np.ndarray:
        out = np.empty(n, dtype=np.float64)
        done = 0
        while done < n:
            b = min(_BLOCK, n - done)
            blk = (_POW[:b] * np.int64(self.state)) % MINSTD_M
            self.state = int(blk[-1])
            out[done:done + b] = blk / MINSTD_M
            done += b
        return out

    def uniform(self, n: int = 1) -> np.ndarray:
        """Return ``n`` uniforms in (0, 1) continuing the stream."""
        n = int(n)
        if n <= 0:
            return np.empty(0)
        avail = self._buf.size - self._pos
        if avail < n:
            fresh = self._generate(max(n - avail, _BLOCK))
            self._buf = np.concatenate([self._buf[self._pos:], fresh])
            self._pos = 0
        out = self._buf[self._pos:self._pos + n].copy()
        self._pos += n
        self.n_drawn += n
        return out

    def uniform1(self) -> float:
        return float(self.uniform(1)[0])

    # ------------------------------------------------------------------- normals
    def normal(self, n: int = 1) -> np.ndarray:
        """Box-Muller: uses uniforms (u1, u2) in consecutive pairs."""
        u = self.uniform(2 * int(n))
        u1 = u[0::2]
        u2 = u[1::2]
        return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)

    def normal1(self) -> float:
        return float(self.normal(1)[0])

    # --------------------------------------------------------------------- gamma
    def log_gamma(self, a: float) -> float:
        """Logarithm of one Gamma(a, 1) variate (Marsaglia-Tsang with boost)."""
        a = float(a)
        if a <= 0.0:
            raise ValueError("gamma shape must be positive")
        if a < 1.0:
            lg = self.log_gamma(a + 1.0)
            u = self.uniform1()
            return lg + math.log(u) / a
        d = a - 1.0 / 3.0
        c = 1.0 / math.sqrt(9.0 * d)
        while True:
            x = self.normal1()
            v = 1.0 + c * x
            if v <= 0.0:
                continue
            v = v * v * v
            u = self.uniform1()
            if math.log(u) < 0.5 * x * x + d - d * v + d * math.log(v):
                return math.log(d * v)

    def gamma(self, a: float) -> float:
        return math.exp(self.log_gamma(a))

    def beta(self, a: float, b: float) -> float:
        """Beta(a, b) = Ga / (Ga + Gb); Ga is drawn first."""
        la = self.log_gamma(a)
        lb = self.log_gamma(b)
        return 1.0 / (1.0 + math.exp(lb - la))

    def dirichlet(self, alpha) -> np.ndarray:
        """Dirichlet(alpha); components drawn in index order, normalised in log space."""
        alpha = np.maximum(np.asarray(alpha, dtype=np.float64), 1e-10)
        lg = np.array([self.log_gamma(a) for a in alpha])
        lg -= lg.max()
        w = np.exp(lg)
        return w / w.sum()


def categorical(P: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Inverse-CDF sampling of one category per row of ``P`` (rows need not sum to 1).

    Returns 0-based indices.  The comparison ``cdf < u * total`` is evaluated
    left to right, exactly as in ``matlab/core/dh_categorical.m``.
    """
    P = np.atleast_2d(P)
    cdf = np.cumsum(P, axis=1)
    thr = u[:, None] * cdf[:, -1:]
    idx = np.sum(cdf < thr, axis=1)
    return np.minimum(idx, P.shape[1] - 1)
