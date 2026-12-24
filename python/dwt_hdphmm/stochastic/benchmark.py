"""Bring your own learner: the twelve-process benchmark of chapter 17.

    python -m dwt_hdphmm.stochastic.benchmark                              # the leaderboard of the stored learners
    python -m dwt_hdphmm.stochastic.benchmark my_file.py:my_learner        # yours beside them, on the same data sets
    python -m dwt_hdphmm.stochastic.benchmark my_file.py:my_learner --reps 5 --processes persistent heavytail
    python -m dwt_hdphmm.stochastic.benchmark my_file.py:my_learner --name "My method" --save results/benchmark/my_method.csv

A learner is a function ``learner(Y, seed)``.  It receives the training sequences, an array (N, T), and returns either

* a function ``log_density(Y_new)`` that gives log p(sequence) in nats for every row of an array of new sequences, or
* anything with a method ``log_density`` that does so (for example a fitted :class:`GibbsHMM` or :class:`EMHMM`).

It is scored by its excess predictive loss: the log density that it loses against the process that generated the data, in
millinats per observation (0 = as good as the truth).  Training and test sequences are those of chapter 17, so the numbers
can be compared directly with the stored ones.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

from .processes import PROCESSES, make
from .kernel import KernelRNG

REFERENCE = Path(__file__).with_name("benchmark_reference.csv")
KEYS = list(PROCESSES)
REPLICATES = 20


def data_set(process: str, rep: int):
    """Training sample, test sample of data set ``rep`` (0 ... 19) of a process; ``.Y`` sequences, ``.Z`` states, ``.loglik``."""
    rng = KernelRNG(7, 1000 * KEYS.index(process) + rep)
    p = make(process, rng)
    return p.sample(rng), p.sample(rng, N=2 * p.N)


def score(learner, process: str, rep: int = 0) -> dict:
    """Train on one data set and predict its test sequences -> {"excess_loss" (mnat per observation), "seconds", ...}."""
    train, test = data_set(process, rep)
    t0 = time.perf_counter()
    model = learner(train.Y.copy(), rep)
    seconds = time.perf_counter() - t0
    ll = np.asarray((getattr(model, "log_density", None) or model)(test.Y.copy()), dtype=np.float64)
    if ll.shape != (test.Y.shape[0],):
        raise ValueError(f"log_density must return one number per sequence, got an array of shape {ll.shape}")
    return {"process": process, "rep": rep, "excess_loss": float(1000.0 * (test.loglik.sum() - ll.sum()) / test.Y.size), "seconds": seconds}


def evaluate(learner, processes=None, reps: int = REPLICATES, verbose: bool = False) -> list[dict]:
    """:func:`score` on the first ``reps`` data sets of every process (default: all twelve, all twenty)."""
    rows = []
    for k in processes or KEYS:
        rows += [score(learner, k, r) for r in range(reps)]
        if verbose:
            x = [r["excess_loss"] for r in rows if r["process"] == k]
            print(f"   {k:12s} {np.mean(x):8.1f} mnat", flush=True)
    return rows


def reference(processes=None, reps: int = REPLICATES) -> dict:
    """Stored results: {learner: {process: mean excess loss of the first ``reps`` data sets}}."""
    out: dict = {}
    keys = set(processes or KEYS)
    with open(REFERENCE, encoding="utf-8") as f:
        head = f.readline().rstrip("\n").split("|")
        for line in f:
            row = dict(zip(head, line.rstrip("\n").split("|")))
            if row["process"] in keys:
                out.setdefault(row["learner"], {})[row["process"]] = float(np.mean([float(v) for v in row["excess_loss"].split()][:reps]))
    return out


def leaderboard(results: dict, processes=None) -> str:
    """Markdown table {learner: {process: loss}} with the geometric mean over the processes, best first."""
    keys = [k for k in KEYS if k in (processes or KEYS)]
    gm = {a: float(np.exp(np.mean([np.log(max(v[k], 0.1)) for k in keys]))) for a, v in results.items()}
    fmt = lambda v: f"{v:.1f}" if v < 99.95 else f"{v:.0f}"
    lines = ["| Learner | geometric mean | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    lines += [f"| {a} | {fmt(gm[a])} | " + " | ".join(fmt(results[a][k]) for k in keys) + " |" for a in sorted(gm, key=gm.get)]
    return "\n".join(lines)


# ================================================================================ examples of a learner
def one_gaussian(Y, seed):
    """The simplest learner: independent draws from one normal law."""
    m, s = Y.mean(), Y.std()
    return lambda Z: np.sum(-0.5 * np.log(2 * np.pi * s * s) - 0.5 * ((Z - m) / s) ** 2, axis=1)


def sticky_hdp(Y, seed):
    """The sticky HDP-HMM of this package."""
    from .estimators import GibbsHMM
    return GibbsHMM(sampler="sticky", seed=seed).fit(Y)


def em_bic(Y, seed):
    """EM with one pseudo-count per transition, number of states by BIC."""
    from .estimators import EMHMM
    return EMHMM(seed=seed).fit(Y)


# ================================================================================================ command
def load(spec: str):
    """``path/to/file.py:function`` or ``package.module:function``."""
    where, _, name = spec.rpartition(":")
    if not where:
        raise SystemExit("name the learner as file.py:function or module:function")
    if where.endswith(".py"):
        s = importlib.util.spec_from_file_location(Path(where).stem, where)
        module = importlib.util.module_from_spec(s)
        s.loader.exec_module(module)
    else:
        sys.path.insert(0, "")
        module = importlib.import_module(where)
    return getattr(module, name)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m dwt_hdphmm.stochastic.benchmark", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("learner", nargs="?", help="file.py:function or module:function; without it the stored results are shown")
    ap.add_argument("--processes", nargs="+", choices=KEYS, default=KEYS)
    ap.add_argument("--reps", type=int, default=REPLICATES, help="data sets per process, at most 20")
    ap.add_argument("--name", help="name in the table (default: the name of the function)")
    ap.add_argument("--save", metavar="FILE.csv", help="write one row per data set, the form in which results/benchmark/ keeps contributed learners")
    a = ap.parse_args(argv)
    if not 1 <= a.reps <= REPLICATES:
        ap.error("--reps must lie between 1 and 20")
    res = reference(a.processes, a.reps)
    if a.learner:
        rows = evaluate(load(a.learner), a.processes, a.reps, verbose=True)
        name = a.name or a.learner.rpartition(":")[2]
        if a.save:
            Path(a.save).parent.mkdir(parents=True, exist_ok=True)
            with open(a.save, "w", encoding="utf-8") as f:
                f.write("learner|process|rep|excess_loss|seconds\n" + "".join(
                    f"{name}|{r['process']}|{r['rep']}|{r['excess_loss']:.7g}|{r['seconds']:.3g}\n" for r in rows))
        name = f"**{name}** (yours)"
        res[name] = {k: float(np.mean([r["excess_loss"] for r in rows if r["process"] == k])) for k in a.processes}
        print(f"   {np.median([r['seconds'] for r in rows]):.2f} s per data set (median)\n")
    print(leaderboard(res, a.processes))


if __name__ == "__main__":
    main()
