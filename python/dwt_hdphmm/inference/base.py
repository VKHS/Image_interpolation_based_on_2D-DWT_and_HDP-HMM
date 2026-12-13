"""Engine interface, checkpoints and the random-variate helpers shared by the samplers.

Every engine turns a :class:`~dwt_hdphmm.inference.core.Problem` into a
:class:`~dwt_hdphmm.inference.core.Posterior`.  Iterative engines (samplers, EM, variational
methods, small-variance asymptotics) run ``init_state`` once and ``step`` once per
iteration; the loop, the burn-in, the per-iteration records and the checkpoints live here:

* a checkpoint is one ``.npz`` file holding the engine state (``s_*``), the records so far
  (``r_*``), the iteration counter, the elapsed time and the complete state of the portable
  generator (``rng_*``: MINSTD state, buffered uniforms, read position, draw count);
* ``fit(..., checkpoint=path, resume=True)`` continues an interrupted run, and the result is
  bit-identical to an uninterrupted run (tested in ``tests/test_inference.py``).
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from ..rng import PortableRNG, categorical
from .core import Posterior, Problem


# ================================================================================= RNG state
def rng_state(rng: PortableRNG) -> dict:
    return {"rng_state": np.int64(rng.state), "rng_buf": np.asarray(rng._buf, dtype=np.float64),
            "rng_pos": np.int64(rng._pos), "rng_n": np.int64(rng.n_drawn)}


def set_rng_state(rng: PortableRNG, d) -> None:
    rng.state = int(d["rng_state"])
    rng._buf = np.asarray(d["rng_buf"], dtype=np.float64).copy()
    rng._pos = int(d["rng_pos"])
    rng.n_drawn = int(d["rng_n"])


# ================================================================================ engines
class Engine:
    """Base class: ``fit(problem) -> Posterior``."""

    name = "engine"
    family = ""          # exact | mcmc | point | variational | asymptotic
    target = ""          # the posterior the engine approximates (see docs/14)

    def fit(self, problem: Problem, rng: PortableRNG | None = None, checkpoint=None,
            resume: bool = False) -> Posterior:
        raise NotImplementedError

    def options(self) -> dict:
        return {k: v for k, v in vars(self).items() if not k.startswith("_")}


class IterativeEngine(Engine):
    """Loop, records, burn-in and checkpoints of an iterative engine."""

    iters = 1000
    burn = 0
    seed = 2022
    checkpoint_every = 500

    def init_state(self, problem: Problem, rng: PortableRNG) -> dict:
        raise NotImplementedError

    def step(self, problem: Problem, st: dict, rng: PortableRNG, it: int) -> dict:
        raise NotImplementedError

    def summarize(self, problem: Problem, st: dict, rec: dict) -> Posterior:
        raise NotImplementedError

    def converged(self, rec: dict) -> bool:
        return False

    # ------------------------------------------------------------------ checkpoints
    @staticmethod
    def save_checkpoint(path, st: dict, rec: dict, it: int, seconds: float, rng: PortableRNG,
                        meta: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        out = {f"s_{k}": np.asarray(v) for k, v in st.items()}
        out.update({f"r_{k}": np.asarray(v) for k, v in rec.items()})
        out.update(rng_state(rng))
        out["it"] = np.int64(it)
        out["seconds"] = np.float64(seconds)
        for k, v in (meta or {}).items():
            out[f"m_{k}"] = np.asarray(v)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, **out)
        tmp.replace(path)

    @staticmethod
    def load_checkpoint(path):
        with np.load(path, allow_pickle=False) as z:
            st, rec = {}, {}
            for k in z.files:
                if k.startswith("s_"):
                    v = z[k]
                    st[k[2:]] = v.item() if v.ndim == 0 else v.copy()
                elif k.startswith("r_"):
                    rec[k[2:]] = [row for row in z[k]]
            return st, rec, int(z["it"]), float(z["seconds"]), {k: z[k] for k in
                                                               ("rng_state", "rng_buf", "rng_pos", "rng_n")}

    # ------------------------------------------------------------------------- loop
    def fit(self, problem: Problem, rng: PortableRNG | None = None, checkpoint=None,
            resume: bool = False, stop_after: int | None = None) -> Posterior:
        """Run the engine.  ``stop_after`` interrupts the run (tests of the checkpoints)."""
        rng = rng if rng is not None else PortableRNG(self.seed)
        prev = 0.0
        if resume and checkpoint is not None and Path(checkpoint).exists():
            st, recl, it0, prev, rs = self.load_checkpoint(checkpoint)
            set_rng_state(rng, rs)
        else:
            st = self.init_state(problem, rng)
            recl, it0 = {}, 0
        t0 = time.perf_counter()
        it = it0
        done = False
        while it < self.iters and not done:
            r = self.step(problem, st, rng, it)
            for k, v in r.items():
                recl.setdefault(k, []).append(v)
            it += 1
            if checkpoint is not None and it % self.checkpoint_every == 0:
                self.save_checkpoint(checkpoint, st, recl, it, prev + time.perf_counter() - t0, rng)
            done = self.converged(recl)
            if stop_after is not None and it >= stop_after:
                self.save_checkpoint(checkpoint, st, recl, it, prev + time.perf_counter() - t0, rng)
                return None
        seconds = prev + time.perf_counter() - t0
        if checkpoint is not None:
            self.save_checkpoint(checkpoint, st, recl, it, seconds, rng)
        rec = {k: np.array(v) for k, v in recl.items()}
        post = self.summarize(problem, st, rec)
        post.seconds = seconds
        post.iterations = it
        post.trace = rec
        return post


# ===================================================================== random variates
def cat1(rng: PortableRNG, w) -> int:
    """One categorical draw (one uniform) from non-negative weights ``w``."""
    w = np.asarray(w, dtype=np.float64)
    return int(categorical(w[None, :], rng.uniform(1))[0])


def cat_log(rng: PortableRNG, lw) -> int:
    lw = np.asarray(lw, dtype=np.float64)
    return cat1(rng, np.exp(lw - lw.max()))


def crt(counts: np.ndarray, conc: np.ndarray, rng: PortableRNG) -> np.ndarray:
    """Chinese-restaurant-table counts: m_rk = sum_i Bernoulli(c_rk / (c_rk + i)), i < n_rk."""
    counts = np.asarray(counts, dtype=np.int64)
    conc = np.broadcast_to(np.asarray(conc, dtype=np.float64), counts.shape)
    reps = counts.ravel()
    total = int(reps.sum())
    if total == 0:
        return np.zeros(counts.shape)
    cvec = np.repeat(conc.ravel(), reps)
    starts = np.repeat(np.cumsum(reps) - reps, reps)
    ivec = np.arange(total) - starts
    u = rng.uniform(total)
    owner = np.repeat(np.arange(reps.size), reps)
    m = np.bincount(owner, weights=(u < cvec / (cvec + ivec)).astype(np.float64), minlength=reps.size)
    return m.reshape(counts.shape)


def teh_alpha(alpha: float, n_rest, m_total: float, a: float, b: float, rng: PortableRNG) -> float:
    """Auxiliary-variable update of the group concentration (Teh et al. 2006, App. A)."""
    sum_logw, sum_s = 0.0, 0.0
    for nr in np.asarray(n_rest, dtype=np.float64):
        if nr > 0:
            w = rng.beta(alpha + 1.0, nr)
            sum_logw += math.log(max(w, 1e-300))
            sum_s += 1.0 if rng.uniform1() < nr / (nr + alpha) else 0.0
    return rng.gamma(a + m_total - sum_s) / (b - sum_logw)


def teh_gamma(gamma: float, k_used: int, m_total: float, a: float, b: float, rng: PortableRNG) -> float:
    """Auxiliary-variable update of the top-level concentration of the exact HDP (Escobar-West)."""
    if m_total <= 0:
        return rng.gamma(a) / b
    eta = rng.beta(gamma + 1.0, m_total)
    rate = b - math.log(max(eta, 1e-300))
    odds = (a + k_used - 1.0) / (m_total * rate)
    shape = a + k_used - (0.0 if rng.uniform1() < odds / (1.0 + odds) else 1.0)
    return rng.gamma(max(shape, 1e-3)) / rate


def slice_sample(logf, x0: float, rng: PortableRNG, w: float = 1.0, max_steps: int = 32) -> float:
    """Univariate slice sampler with stepping out and shrinkage (Neal 2003)."""
    f0 = logf(x0)
    y = f0 + math.log(rng.uniform1())
    left = x0 - w * rng.uniform1()
    right = left + w
    j = int(max_steps * rng.uniform1())
    k = max_steps - 1 - j
    while j > 0 and logf(left) > y:
        left -= w
        j -= 1
    while k > 0 and logf(right) > y:
        right += w
        k -= 1
    while True:
        x1 = left + rng.uniform1() * (right - left)
        if logf(x1) > y:
            return x1
        if x1 < x0:
            left = x1
        else:
            right = x1


def beta_draw(rng: PortableRNG, a: float, b: float) -> float:
    """Beta(a, b) = Ga / (Ga + Gb) with the consumption order of ``PortableRNG.beta``, overflow-safe
    for the tiny shapes that stick breaking produces."""
    la = rng.log_gamma(max(a, 1e-300))                 # Ga first, as in PortableRNG.beta
    lb = rng.log_gamma(max(b, 1e-300))
    d = lb - la
    return 1.0 / (1.0 + math.exp(d)) if d < 700.0 else math.exp(-d)


def nig_draw(post, rng: PortableRNG):
    """(mu, sigma2) from NIG(m, k, a, b): sigma2 = b / Gamma(a), then mu ~ N(m, sigma2 / k)."""
    m, k, a, b = post
    s2 = b / rng.gamma(a)
    return m + math.sqrt(s2 / k) * rng.normal1(), s2
