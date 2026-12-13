"""Inference engines for the HDP-HMM filter learner and their comparison (docs/14, docs/15).

>>> from dwt_hdphmm.inference import ENGINES, run
>>> from dwt_hdphmm.inference.pilot import fold_problem
>>> problem = fold_problem("A")                 # 30 LR-HR pairs, bins 1..7
>>> exact = run("exact", problem)              # Bell(7) = 877 partitions, alpha/gamma integrated
>>> post = run("vb", problem)                  # any engine of ENGINES
>>> compare(post, run(REFERENCE["vb"], problem))

Every engine returns a :class:`~dwt_hdphmm.inference.core.Posterior` (posterior law over the
partitions of the bins, amplitude mean / s.d., co-assignment matrix, number-of-states law,
alpha / gamma summaries, run time and per-iteration traces).
"""

from __future__ import annotations

from .core import Posterior, Problem, adjusted_rand_index, compare, set_partitions, tv_distance
from .exact import ExactEnumeration
from .optim import EM, SVA, HardEM
from .samplers import Beam, GibbsDA, GibbsFFBS, GibbsRepo, ParticleGibbs, SplitMerge
from .variational import SVI, VB, MemoVB

ENGINES = {
    # exact references
    "exact": lambda **kw: ExactEnumeration("weak-limit", "integrate", **kw),
    "exact-hdp": lambda **kw: ExactEnumeration("hdp", "integrate", **kw),
    "exact-hdp-fixed": lambda **kw: ExactEnumeration("hdp", "fixed", **kw),
    # Markov chain Monte Carlo
    "gibbs-repo": GibbsRepo,
    "gibbs-ffbs": GibbsFFBS,
    "pgibbs": ParticleGibbs,
    "gibbs-da": GibbsDA,
    "beam": Beam,
    "split-merge": SplitMerge,
    # point estimates
    "em": EM,
    "em-k12": lambda **kw: EM(fixed_K=12, **kw),
    "hard-em": HardEM,
    "sva": SVA,
    "sva-exact": lambda **kw: SVA(solver="exact", **kw),
    # variational
    "vb": VB,
    "svi": SVI,
    "memo-vb": MemoVB,
}

# exact posterior each engine is compared with (its own target)
REFERENCE = {
    "exact": "exact", "exact-hdp": "exact-hdp", "exact-hdp-fixed": "exact-hdp-fixed",
    "gibbs-repo": "exact", "gibbs-ffbs": "exact", "pgibbs": "exact",
    "gibbs-da": "exact-hdp", "beam": "exact-hdp", "split-merge": "exact-hdp",
    "vb": "exact-hdp-fixed", "svi": "exact-hdp-fixed", "memo-vb": "exact-hdp-fixed",
    "em": "exact", "em-k12": "exact", "hard-em": "exact", "sva": "exact", "sva-exact": "exact",
}

FAMILY = {"exact": "exact", "exact-hdp": "exact", "exact-hdp-fixed": "exact",
          "gibbs-repo": "MCMC", "gibbs-ffbs": "MCMC", "pgibbs": "MCMC", "gibbs-da": "MCMC", "beam": "MCMC",
          "split-merge": "MCMC", "em": "point estimate", "em-k12": "point estimate", "hard-em": "point estimate", "sva": "point estimate", "sva-exact": "point estimate",
          "vb": "variational", "svi": "variational", "memo-vb": "variational"}

APPROXIMATE = [k for k in ENGINES if not k.startswith("exact")]


def make_engine(name: str, **kw):
    return ENGINES[name](**kw)


def run(name: str, problem: Problem, rng=None, checkpoint=None, resume: bool = False, **kw) -> Posterior:
    """Run engine ``name`` on ``problem`` and label the result with the registry name."""
    eng = make_engine(name, **kw)
    post = eng.fit(problem, rng=rng, checkpoint=checkpoint, resume=resume)
    post.engine = name
    return post


__all__ = ["APPROXIMATE", "ENGINES", "FAMILY", "Posterior", "Problem", "REFERENCE", "adjusted_rand_index",
           "compare", "make_engine", "run", "set_partitions", "tv_distance"]
