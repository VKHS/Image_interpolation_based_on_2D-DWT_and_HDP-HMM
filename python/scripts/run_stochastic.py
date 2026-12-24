"""Gibbs sampling and EM as stochastic processes: the staged study of chapters 16-18.

    python python/scripts/run_stochastic.py all                 # every stage, in order (about 7 h on two cores)
    python python/scripts/run_stochastic.py chain rates          # single stages
    python python/scripts/run_stochastic.py all --quick          # small replicate counts (smoke test, minutes)

stage 0  validate    every sampler against the exact law on small forests; simulation-based calibration
stage 1  chain       the sampler of the filter learner as a Markov chain on 877 partitions: spectrum, mixing, hitting
                     times, the central limit theorem, temperature, the coexistence map of a two-level design
         chaintv     the repository's own sampler against the exact chain: distance to the posterior sweep by sweep
         anneal      exact chance to find the best partition: annealing, sampling, coordinate ascent with restarts
stage 2  rates       EM rate matrix against the autocorrelation matrix of the Gibbs sampler (24 problems)
         ladder      EM, hard EM, stochastic EM and Gibbs from the same starting points: passes to the solution
         noise       the same with the transition rows or the emissions drawn: which noise leaves a wrong maximum
         escape      escape of six samplers and of parallel tempering from a one-state start
stage 3  processes   twelve synthetic processes, 20 replicates, twelve learners
         smoothing   EM with one pseudo-count per transition on the same data: prior or average?
stage 4  length      excess loss against the length of the data, 50 ... 10,000 observations
         phase       persistence x separation of the states
         coverage    credible intervals of the Gibbs sampler against Wald intervals of EM
stage 5  trees       synthetic wavelet trees with known states and gains
stage 6  images      wavelet trees of the photographs and of the synthetic images; the complete method
         galleries   filter learning from many small galleries

Every stage writes results/stochastic/<name>.csv, one row per run, and results/stochastic/*.npz with the traces that
the figures draw.  All random numbers come from KernelRNG(seed, stream) with one stream per data set and per chain,
so a stage can be repeated alone and gives the same numbers.
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _environment  # noqa: E402,F401  (before NumPy: runs repeat bit for bit)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from dwt_hdphmm.diagnostics import integrated_autocorr_time, split_rhat  # noqa: E402
from dwt_hdphmm.inference.core import Problem, partition_label  # noqa: E402
from dwt_hdphmm.stochastic import chain as C  # noqa: E402
from dwt_hdphmm.stochastic import dynamics as D  # noqa: E402
from dwt_hdphmm.stochastic import metrics as M  # noqa: E402
from dwt_hdphmm.stochastic import processes as P  # noqa: E402
from dwt_hdphmm.stochastic.em import criterion, em_fit, em_run, random_start  # noqa: E402
from dwt_hdphmm.stochastic.exact import empirical_partition_law, exact_partition_law  # noqa: E402
from dwt_hdphmm.stochastic.forest import (Forest, Observations, Prior, Theta, loglik_trees,  # noqa: E402
                                          simulate_states, smooth, viterbi)
from dwt_hdphmm.stochastic.kernel import KernelRNG  # noqa: E402
from dwt_hdphmm.stochastic.samplers import SAMPLERS, gibbs, initial_state, parallel_tempering  # noqa: E402

RES = ROOT / "results" / "stochastic"
QUICK = False
RESUME = False
JOBS = 2


# ------------------------------------------------------------------------------------------ helpers
def stream(*ids) -> int:
    """One integer per tuple of small non-negative integers (each below 1000)."""
    s = 0
    for i in ids:
        s = 1000 * s + int(i)
    return s


def pmap(fn, tasks, chunk: int = 1):
    """Results of ``fn`` in the order of the tasks.  Each one is also appended to results/stochastic/.partial/, so that a
    stage that was interrupted continues where it stopped (--resume); the file goes away when the last task is done."""
    tasks = list(tasks)
    part = RES / ".partial" / f"{fn.__name__}.pkl"
    part.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if RESUME and part.exists():
        with open(part, "rb") as f:
            while True:
                try:
                    i, r = pickle.load(f)
                except (EOFError, pickle.UnpicklingError):
                    break
                done[i] = r
    todo = [i for i in range(len(tasks)) if i not in done]
    with open(part, "wb") as f, Pool(JOBS) as pool:
        for i, r in done.items():
            pickle.dump((i, r), f)
        new = pool.imap(fn, [tasks[i] for i in todo], chunksize=chunk) if JOBS > 1 else map(fn, [tasks[i] for i in todo])
        for i in range(len(tasks)):
            if i in done:
                yield done[i]
                continue
            r = next(new)
            pickle.dump((i, r), f)
            f.flush()
            yield r
    part.unlink()


def save(rows, name: str, digits: int = 7) -> pd.DataFrame:
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    df.to_csv(RES / f"{name}.csv", index=False, float_format=f"%.{digits}g")
    print(f"   {name}.csv: {len(df)} rows", flush=True)
    return df


# ====================================================================================== stage 0
SMALL_FORESTS = {"one sequence of 7": [-1, 0, 1, 2, 3, 4, 5], "two sequences, 4 + 3": [-1, 0, 1, 2, -1, 4, 5],
                 "quad-tree, 1 + 2 + 4": [-1, 0, 0, 1, 1, 2, 2]}
SMALL_Y = np.array([-1.1, -0.7, 0.9, 1.2, -0.8, 0.3, 1.0])
SMALL_PRIOR = Prior(m0=0.0, k0=0.3, a0=2.0, b0=0.5)
STICKY_HYPER = (1.5, 0.4, 2.0)


def _validate_exact(task):
    fi, name, sampler, sweeps = task
    obs = Observations(Forest(np.array(SMALL_FORESTS[name])), SMALL_Y)
    hyper = STICKY_HYPER if sampler == "sticky" else None
    parts, law, logz = exact_partition_law(obs, SMALL_PRIOR, None if sampler in ("direct", "beam") else 12, hyper=hyper)
    k = parts.max(axis=1) + 1
    freq, mean, var, sec, n = np.zeros(law.size), [], 0.0, 0.0, 0
    for c in range(4):
        run = gibbs(obs, sampler, 12, SMALL_PRIOR, sweeps, 0, 1, KernelRNG(1, stream(fi, c, SAMPLERS.index(sampler))), keep_theta=False,
                    **({"hyper": hyper, "fix_hyper": True} if hyper else {}))
        x = run.n_states[500:].astype(float)
        freq += empirical_partition_law(run.z[500:], parts) / 4
        tau = integrated_autocorr_time(x)
        mean.append(x.mean())
        var += x.var() * tau / x.size / 16
        sec += run.seconds
        n += x.size
    floor = 0.5 * np.abs(np.random.default_rng(0).multinomial(n, law) / n - law).sum()
    return {"forest": name, "sampler": sampler, "target": "exact HDP" if sampler in ("direct", "beam") else
            ("sticky weak limit, fixed concentrations" if hyper else "weak limit"), "draws": n,
            "tv_to_exact": 0.5 * np.abs(freq - law).sum(), "tv_of_iid_draws": floor, "states_mean": np.mean(mean),
            "states_exact": float(law @ k), "z_score": (np.mean(mean) - float(law @ k)) / np.sqrt(var),
            "iat_states": tau, "log_evidence": logz, "microseconds_per_sweep": 1e6 * sec / (4 * sweeps)}


# Calibration runs: burn-in, sweeps between two kept draws, and which of the kept draws are ranked, by (draws, sweeps between them)
SBC_RUNS = {"normal": (200, 20, 99, {(99, 20): slice(None), (19, 100): slice(4, 95, 5)}),
            "long": (1000, 1000, 19, {(19, 1000): slice(None)})}       # for the beam sampler, the one with the longest memory


def _prior_draw(rng: KernelRNG, prior: Prior, forest: Forest, sampler: str, K: int = 12):
    """Everything from the prior: concentrations, weights, rows, emissions, states and data."""
    S = rng.gamma(prior.a_S)[0] / prior.b_S
    g = rng.gamma(prior.a_g)[0] / prior.b_g
    rho = rng.beta(prior.a_rho, prior.b_rho)[0] if sampler == "sticky" else 0.0
    if sampler in ("direct", "beam"):                                  # GEM(gamma) broken 60 times, the rest in one piece
        v = rng.beta(1.0, g, 60)
        beta = np.concatenate([v * np.concatenate([[1.0], np.cumprod(1.0 - v)[:-1]]), [np.prod(1.0 - v)]])
    else:
        beta = rng.dirichlet(np.full(K, g / K))[0]
    L = beta.size
    pi0 = rng.dirichlet(S * beta)[0]
    Pi = np.vstack([rng.dirichlet(S * ((1.0 - rho) * beta + rho * (np.arange(L) == j)))[0] for j in range(L)])
    sig2 = prior.b0 / rng.gamma(prior.a0, L)
    mu = prior.m0 + np.sqrt(sig2 / prior.k0) * rng.normal(L)
    z = simulate_states(forest, pi0, Pi, rng)
    y = mu[z] + np.sqrt(sig2[z]) * rng.normal(forest.n)
    return {"S": S, "gamma": g, "rho": rho, "mu": mu, "sig2": sig2, "z": z, "y": y}


def _sbc(task):
    """Simulation-based calibration: rank of every true value among the posterior draws, in 20 classes.

    A normal run keeps 99 draws, 20 sweeps apart.  Correlated draws make the ranks of a correct sampler pile up at both ends, so
    the ranks are also counted among every fifth draw: 19 draws, 100 sweeps apart, with exactly 20 possible ranks."""
    sampler, fi, reps, kind = task
    burn, thin, keep, designs = SBC_RUNS[kind]
    f = Forest.sequences(2, 15) if fi == 0 else quad_trees(2)
    prior = Prior(m0=0.0, k0=0.2, a0=3.0, b0=1.0)
    names = ["S", "gamma", "states", "tied"] + (["rho"] if sampler == "sticky" else [])
    ranks = {(d, q): np.zeros(20, dtype=int) for d in designs for q in names}
    for r in range(reps[0], reps[1]):
        rng = KernelRNG(2, stream(SAMPLERS.index(sampler), fi, r // 1000, r % 1000))
        t = _prior_draw(rng, prior, f, sampler)
        run = gibbs(Observations(f, t["y"]), sampler, 12, prior, burn + thin * keep, burn, thin, rng, keep_theta=False)
        h, z = run.hyper[burn::thin], run.z
        q = {"S": (h[:, 0], t["S"]), "gamma": (h[:, 2], t["gamma"]),
             "states": (run.n_states[burn::thin], np.unique(t["z"]).size),
             "tied": (np.mean(z[:, 1:] == z[:, :-1], axis=1), np.mean(t["z"][1:] == t["z"][:-1]))}
        if sampler == "sticky":
            q["rho"] = (h[:, 1], t["rho"])
        for d, pick in designs.items():
            for k, (draws, truth) in q.items():                        # ties are broken at random
                x = draws[pick]
                lt, eq = int(np.sum(x < truth - 1e-12)), int(np.sum(np.abs(x - truth) <= 1e-12))
                ranks[(d, k)][(lt + int(rng.integers(eq + 1)[0])) * 20 // (x.size + 1)] += 1
    return sampler, fi, ranks


def quad_trees(roots: int) -> Forest:
    """Quad-trees of depth 3 (1 + 4 + 16 nodes each)."""
    par = [-1] * roots + [i for i in range(roots) for _ in range(4)]
    par += [i for i in range(roots, 5 * roots) for _ in range(4)]
    return Forest(np.array(par))


def validate():
    sw = 20000 if QUICK else 1000000
    tasks = [(i, f, s, sw // 4) for i, f in enumerate(SMALL_FORESTS)
             for s in ("blocked", "single-site", "sticky", "direct", "beam") if not (s == "direct" and "tree" in f)]
    save(list(pmap(_validate_exact, tasks)), "validation_exact")
    calibrate()
    validate_long()


def _validate_long(task):
    """One long run on the sequence of seven nodes: mean number of states, share of neighbours in the same state."""
    sampler, c, sweeps = task
    obs = Observations(Forest(np.array(SMALL_FORESTS["one sequence of 7"])), SMALL_Y)
    run = gibbs(obs, sampler, 12, SMALL_PRIOR, sweeps, 0, 1, KernelRNG(98, 1000 * c + SAMPLERS.index(sampler)), keep_theta=False)
    z = run.z[2000:]
    return run.n_states[2000:].mean(), np.mean(z[:, 1:] == z[:, :-1])


def validate_long():
    """The two samplers of the exact HDP with forty million sweeps each: an error of 0.3 % would show."""
    C_, n = (4, 20000) if QUICK else (40, 1000000)
    parts, law, _ = exact_partition_law(Observations(Forest(np.array(SMALL_FORESTS["one sequence of 7"])), SMALL_Y), SMALL_PRIOR, None)
    exact = (law @ (parts.max(axis=1) + 1.0), law @ np.mean(parts[:, 1:] == parts[:, :-1], axis=1))
    x = np.array(list(pmap(_validate_long, [(s, c, n) for s in ("direct", "beam") for c in range(C_)]))).reshape(2, C_, 2)
    save([{"sampler": s, "quantity": q, "chains": C_, "sweeps": n, "sampled": x[i, :, j].mean(), "exact": exact[j],
           "standard_error": x[i, :, j].std(ddof=1) / C_ ** 0.5, "z_score": (x[i, :, j].mean() - exact[j]) / (x[i, :, j].std(ddof=1) / C_ ** 0.5)}
          for i, s in enumerate(("direct", "beam")) for j, q in enumerate(("states", "tied"))], "validation_long")


SBC_CELLS = [(s, fi, "normal") for s in ("blocked", "single-site", "sticky", "direct", "beam") for fi in (0, 1) if not (s == "direct" and fi == 1)] + \
            [("beam", fi, "long") for fi in (0, 1)]                    # sampler, forest, kind of run


def calibrate(cells=SBC_CELLS):
    R, step = (100, 50) if QUICK else (2000, 250)
    acc: dict = {}
    replicates = {"normal": (R, step), "long": (R // 2, step // 5)}
    tasks = [(s, fi, (a, a + replicates[kind][1]), kind) for s, fi, kind in cells for a in range(0, *replicates[kind])]
    for s, fi, ranks in pmap(_sbc, tasks):
        for (d, q), h in ranks.items():
            acc[(d, s, fi, q)] = acc.get((d, s, fi, q), 0) + h
    from scipy.stats import chi2
    rows = []
    for (d, s, fi, q), h in sorted(acc.items(), key=lambda kv: -kv[0][0][1]):
        x2 = float(np.sum((h - h.sum() / 20) ** 2 / (h.sum() / 20)))
        rows.append({"sampler": s, "forest": "2 sequences of 15" if fi == 0 else "2 quad-trees of 21 nodes", "quantity": q, "draws": d[0], "sweeps_apart": d[1],
                     "replicates": int(h.sum()), "chi2_19": x2, "p_value": float(chi2.sf(x2, 19)),
                     **{f"bin{b:02d}": int(v) for b, v in enumerate(h)}})
    save(rows, "validation_sbc")


# ====================================================================================== stage 1
def two_level(J: int, delta: float, sd: float = 0.03, base: float = 0.9) -> Problem:
    """Bins 1-4 at ``base``, bins 5-7 at ``base + delta``; residuals with exactly zero mean and s.d. ``sd`` in every bin,
    so that the posterior depends on (J, delta) alone and not on a noise realisation."""
    from dwt_hdphmm.inference.synthetic import FILTER_PRIOR
    e = np.linspace(-1.0, 1.0, J)
    e = (e - e.mean()) / e.std()
    Y = base + delta * np.array([0, 0, 0, 0, 1, 1, 1.0])[None, :] + sd * e[:, None]
    return Problem(Y, np.ones_like(Y), FILTER_PRIOR, f"two-level J={J} delta={delta:.4f}")


def chain_problems():
    """Pilot folds, nested fold-A galleries and the simulated problems of chapter 15 (results/inference/*.npz)."""
    from dwt_hdphmm.inference.synthetic import FILTER_PRIOR
    pilot = np.load(ROOT / "results" / "inference" / "pilot_problems.npz")
    out = []
    for f in "ABCDS":
        out.append(("pilot", f"fold {f}", 30, 0, Problem(pilot[f"Y_{f}_J30"], pilot[f"W_{f}_J30"], FILTER_PRIOR)))
    A = out[0][4]
    for J in (1, 2, 3, 4, 6, 8, 12, 16, 24):
        out.append(("nested fold A", "fold A", J, 0, A.rows(np.arange(J))))
    z = np.load(ROOT / "results" / "inference" / "synthetic_problems.npz")
    for key in sorted(k[:-2] for k in z.files if k.endswith("|Y") and not k.startswith("S4")):
        s, j, r = key.split("|")
        out.append(("synthetic " + s, s, int(j[1:]), int(r[1:]), Problem(z[key + "|Y"], z[key + "|W"], FILTER_PRIOR)))
    return out


def _chain_row(task):
    group, name, J, rep, pb = task
    ch = C.PartitionChain(C.log_target(pb))
    K = ch.kernel()
    _, S = C.split_merge(ch)
    ev = ch.random_scan_eigenvalues()
    l2, l2s = ch.second_systematic(), ch.second_systematic(S, 3)
    top = int(np.argmax(ch.pi))
    hit = C.hitting_times(K, np.arange(ch.size) == top)
    starts = [ch.index(x) for x in ([0, 0, 0, 0, 1, 1, 1], [0] * 7, range(7))]
    end = C.coordinate_ascent(ch)
    worst = np.empty(4)
    A = np.eye(ch.size)
    for s in range(1, 11):
        A = A @ K
        if s in (1, 3, 10):
            worst[{1: 0, 3: 1, 10: 2}[s]] = 0.5 * np.abs(A - ch.pi).sum(axis=1).max()
    nblock = ch.parts.max(axis=1) + 1.0
    v = float(C.asymptotic_variance(K, ch.pi, nblock)[0])
    var = float(ch.pi @ (nblock - ch.pi @ nblock) ** 2)
    ent = float(-np.sum(ch.pi * np.log(np.maximum(ch.pi, 1e-300))))
    return {"group": group, "problem": name, "J": J, "rep": rep, "map_partition": partition_label(ch.parts[top]),
            "p_map": ch.pi[top], "effective_partitions": np.exp(ent), "states_mean": ch.pi @ nblock,
            "stationarity_error": np.abs(ch.pi @ K - ch.pi).max(), "lambda2_one_random_update": ev[1],
            "lambda2_random_sweep": ev[1] ** 7, "lambda2_systematic": l2, "lambda2_with_split_merge": l2s,
            "t_relax_random": 1 / (1 - ev[1] ** 7), "t_relax_systematic": 1 / (1 - l2), "t_relax_split_merge": 1 / (1 - l2s),
            "t_mix_quarter": ch.mixing_time(0.25), "t_mix_1pct": ch.mixing_time(0.01), "worst_tv_1": worst[0],
            "worst_tv_3": worst[1], "worst_tv_10": worst[2], "hit_map_from_seed": hit[starts[0]],
            "hit_map_from_one_state": hit[starts[1]], "hit_map_from_seven": hit[starts[2]], "hit_map_worst": hit.max(),
            "iat_states": v / var if var > 1e-14 else 1.0, "irreversible_flux": C.irreversible_flux(K, ch.pi),
            "local_maxima": np.unique(end).size, "ascent_reaches_map": float(np.mean(end == top)),
            "seed_ascends_to_map": bool(end[starts[0]] == top)}


def _coexistence(task):
    J, deltas = task
    rows = []
    one, two = None, None
    for d in deltas:
        ch = C.PartitionChain(C.log_target(two_level(J, d)))
        one = one if one is not None else ch.index([0] * 7)
        two = two if two is not None else ch.index([0, 0, 0, 0, 1, 1, 1])
        _, S = C.split_merge(ch)
        a, b = ch.second_systematic(), ch.second_systematic(S, 3)
        rows.append({"J": J, "delta": d, "delta_in_sd": d / 0.03, "p_one_block": ch.pi[one], "p_two_blocks": ch.pi[two],
                     "t_relax_systematic": 1 / (1 - a), "t_relax_split_merge": 1 / (1 - b)})
    return rows


def _ridge(J):
    """Separation at which one block and two blocks are equally probable, and the relaxation time there."""
    f = lambda d: (lambda ch: ch.log_pi[ch.index([0] * 7)] - ch.log_pi[ch.index([0, 0, 0, 0, 1, 1, 1])])(
        C.PartitionChain(C.log_target(two_level(J, d))))
    lo, hi = 0.0, 0.4
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    ch = C.PartitionChain(C.log_target(two_level(J, lo)))
    _, S = C.split_merge(ch)
    a, b = ch.second_systematic(), ch.second_systematic(S, 3)
    one, two = ch.index([0] * 7), ch.index([0, 0, 0, 0, 1, 1, 1])
    K = ch.kernel()
    h12 = C.hitting_times(K, np.arange(ch.size) == two)[one]
    h21 = C.hitting_times(K, np.arange(ch.size) == one)[two]
    # the barrier: least probable state on the most probable single-move path between the two partitions
    paths = [ch.index([0, 0, 0, 0] + x) for x in ([0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 0])] + \
            [ch.index(x + [1, 1, 1]) for x in ([0, 0, 0, 1], [0, 0, 1, 1])]
    return {"J": J, "delta": lo, "delta_in_sd": lo / 0.03, "p_one_block": ch.pi[one], "p_two_blocks": ch.pi[two],
            "t_relax_systematic": 1 / (1 - a), "t_relax_split_merge": 1 / (1 - b), "hit_two_from_one": h12,
            "hit_one_from_two": h21, "largest_intermediate_probability": float(ch.pi[paths].max())}


def chain():
    probs = chain_problems()
    if QUICK:
        probs = probs[:2] + probs[5:8] + probs[14:18]
    save(list(pmap(_chain_row, probs)), "chain_spectrum")
    Js = [2, 3, 4, 6, 8, 10, 14, 20, 30, 45, 70, 100, 150, 220, 320]
    deltas = np.round(np.linspace(0.0, 4.0, 81) * 0.03, 6)
    if QUICK:
        Js, deltas = [4, 30], deltas[::20]
    save([r for rows in pmap(_coexistence, [(J, deltas) for J in Js]) for r in rows], "chain_coexistence")
    save(list(pmap(_ridge, [4, 30] if QUICK else [3, 4, 6, 8, 10, 14, 20, 30, 45, 70, 100, 150, 220, 320, 500])), "chain_ridge")

    s3 = next(p for p in probs if p[0] == "synthetic S3" and p[2] == 2)[4] if not QUICK else probs[-1][4]
    central_limit(s3)
    temperature(s3, next(p for p in probs if p[0] == "nested fold A" and p[2] == 4)[4] if not QUICK else probs[3][4])


def central_limit(pb: Problem):
    """The central limit theorem and the error bars of a single run, on an ambiguous problem (S3, J = 2)."""
    ch = C.PartitionChain(C.log_target(pb))
    K = ch.kernel()
    f = np.stack([ch.parts.max(axis=1) + 1.0, (ch.parts[:, 2] == ch.parts[:, 3]).astype(float)], axis=1)
    names = ["number of states", "bins 3 and 4 tied"]
    mean, v = ch.pi @ f, C.asymptotic_variance(K, ch.pi, f)
    var = ch.pi @ (f - mean) ** 2
    n, R = (500, 200) if QUICK else (2000, 4000)
    x = simulate_partition_chain(K, ch.pi, n, R, KernelRNG(3, 1))
    rows = []
    for j, q in enumerate(names):
        t = (f[x, j].mean(axis=1) - mean[j]) * np.sqrt(n / v[j])
        taus = np.array([integrated_autocorr_time(f[x[i], j]) for i in range(R)])
        covered = np.abs(f[x, j].mean(axis=1) - mean[j]) <= 1.96 * np.sqrt(f[x, j].var(axis=1) * taus / n)
        from scipy.stats import kstest
        rows.append({"quantity": q, "chains": R, "sweeps": n, "mean_exact": mean[j], "variance_exact": var[j],
                     "clt_variance_exact": v[j], "iat_exact": v[j] / var[j], "standardised_mean_sd": t.std(),
                     "ks_p_value": kstest(t, "norm").pvalue, "iat_estimate_median": np.median(taus),
                     "iat_estimate_q05": np.quantile(taus, 0.05), "iat_estimate_q95": np.quantile(taus, 0.95),
                     "coverage_95": covered.mean()})
        np.savez_compressed(RES / f"chain_clt_{j}.npz", t=t.astype(np.float32), tau=taus.astype(np.float32),
                            acf_exact=C.autocorrelation(K, ch.pi, f[:, j], 30))
    save(rows, "chain_clt")


def temperature(s3: Problem, fold_a: Problem):
    """From the prior (power 0) to coordinate ascent (power -> infinity)."""
    powers = [0.25, 1, 4] if QUICK else np.round(2.0 ** np.arange(-6, 6.01, 0.25), 6)
    save([temperature_row(n, pb, b) for n, pb in (("S3, J = 2", s3), ("fold A, J = 4", fold_a)) for b in powers], "chain_temperature")


def temperature_row(label: str, pb: Problem, b: float) -> dict:
    """The chain whose target is the prior times the likelihood to the power b."""
    ch = C.PartitionChain(C.log_target(pb, power=b))
    end = C.coordinate_ascent(ch)
    ent = float(-np.sum(ch.pi * np.log(np.maximum(ch.pi, 1e-300))))
    l2 = ch.second_systematic()
    return {"problem": label, "power": b, "effective_partitions": np.exp(ent), "p_max": ch.pi.max(),
            "states_mean": ch.pi @ (ch.parts.max(axis=1) + 1.0), "lambda2_systematic": l2,
            "t_relax": 1 / (1 - l2) if 1 - l2 > 1e-8 else np.inf,      # beyond the resolution of double precision
            "local_maxima": np.unique(end).size,
            "ascent_reaches_max": float(np.mean(end == np.argmax(ch.pi)))}


ANNEAL_N = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000]


def _anneal(task):
    """Exact probability of finding the most probable partition with n sweeps, from a uniformly random partition:
    annealing (last state), the sampler at temperature 1 (visited at least once), coordinate ascent with restarts."""
    name, lp, ns = task
    ch = C.PartitionChain(lp)
    top, uni = int(np.argmax(ch.pi)), np.full(ch.size, 1.0 / ch.size)
    end, cost = C.coordinate_ascent(ch, count=True)
    p, c = float(np.mean(end == top)), float(cost.mean())
    K = ch.kernel()
    K[:, top] = 0.0                                                    # killed when it arrives
    alive, mu = np.empty(max(ns) + 1), uni.copy()
    mu[top] = 0.0
    for s in range(max(ns) + 1):
        alive[s] = mu.sum()
        mu = mu @ K
    return [{"problem": name, "sweeps": n, "p_map": ch.pi[top], "local_maxima": np.unique(end).size, "ascent_success": p, "ascent_sweeps": c,
             "annealing": C.annealing_law(ch.log_pi, 0.1 * 200.0 ** (np.arange(n) / max(n - 1, 1)) if n > 1 else np.array([20.0]), uni)[top],
             "sampler": 1.0 - alive[n], "restarts": 1.0 - (1.0 - p) ** (n / c)} for n in ns]


def anneal():
    probs = chain_problems()
    pick = lambda g, J, r=0: next(p for p in probs if p[0] == g and p[2] == J and p[3] == r)[4]
    cases = [("S3, J = 2", C.log_target(pick("synthetic S3", 2))), ("two levels, 0.9 s.d. apart, J = 30", C.log_target(two_level(30, 0.027))),
             ("fold A, J = 4", C.log_target(pick("nested fold A", 4)))]
    ns = ANNEAL_N[:6] if QUICK else ANNEAL_N
    save([r for rows in pmap(_anneal, [(n, lp, ns) for n, lp in cases]) for r in rows], "chain_annealing")


def simulate_partition_chain(K: np.ndarray, pi: np.ndarray, n: int, R: int, rng: KernelRNG) -> np.ndarray:
    """R stationary paths of length n of the chain with transition matrix K -> state indices (R, n)."""
    cum = np.cumsum(K, axis=1)
    x = np.empty((R, n), dtype=np.int16)
    s = np.minimum(np.searchsorted(np.cumsum(pi), rng.uniform(R)), pi.size - 1)
    for t in range(n):
        x[:, t] = s
        s = np.minimum((cum[s] < rng.uniform(R)[:, None]).sum(axis=1), pi.size - 1)
    return x


def _repo_paths(task):
    """Many short runs of the repository's sampler: canonical partition after every sweep."""
    from dwt_hdphmm.inference.samplers import GibbsRepo
    from dwt_hdphmm.rng import PortableRNG
    pid, (Y, W), start_name, first, n, sweeps = task
    from dwt_hdphmm.inference.synthetic import FILTER_PRIOR
    pb = Problem(Y, W, FILTER_PRIOR)
    out = np.empty((n, sweeps, 7), dtype=np.int8)
    for i in range(n):
        eng = GibbsRepo(iters=sweeps, burn=0, init=start_name)
        # seeds far apart in the period of the generator
        rng = PortableRNG((48271 * (1 + pid) * 1009 + 7919 * (first + i) * 104729 + 17) % 2147483647)
        st = eng.init_state(pb, rng)
        for s in range(sweeps):
            out[i, s] = eng.step(pb, st, rng, s)["path"]
    return pid, start_name, out


def chaintv():
    probs = chain_problems()
    pick = lambda g, J, r=0: next(p for p in probs if p[0] == g and p[2] == J and p[3] == r)[4]
    cases = [("fold C, J = 30", next(p for p in probs if p[1] == "fold C")[4]), ("fold A, J = 4", pick("nested fold A", 4)),
             ("S3, J = 2", pick("synthetic S3", 2))]
    sweeps, n, step = (6, 60, 30) if QUICK else (15, 4000, 200)
    starts = {"two-state seed": [0, 0, 0, 0, 1, 1, 1], "all distinct": range(7)}
    tasks = [(i, (pb.Y, pb.W), s, a, step, sweeps) for i, (_, pb) in enumerate(cases) for s in starts for a in range(0, n, step)]
    paths: dict = {}
    for pid, s, out in pmap(_repo_paths, tasks):
        paths.setdefault((pid, s), []).append(out)
    rows = []
    for i, (label, pb) in enumerate(cases):
        ch = C.PartitionChain(C.log_target(pb))
        Q, _ = C.split_merge(ch)
        for s, lab in starts.items():
            x = ch.index(lab)
            ex, sm = ch.tv_profile([x], sweeps)[0], ch.tv_profile([x], sweeps, Q, 3)[0]
            z = np.concatenate(paths[(i, s)])
            floor = np.mean([0.5 * np.abs(np.random.default_rng(q).multinomial(n, ch.pi) / n - ch.pi).sum() for q in range(20)])
            for t in range(sweeps + 1):
                emp = 0.5 * np.abs(empirical_partition_law(z[:, t - 1], ch.parts) - ch.pi).sum() if t else ex[0]
                rows.append({"problem": label, "start": s, "sweep": t, "tv_collapsed": ex[t], "tv_with_split_merge": sm[t],
                             "tv_repository": emp, "runs": n, "tv_of_iid_draws": floor})
    save(rows, "chain_tv")


# ====================================================================================== stage 2
RATE_STAY = [0.5, 0.9, 0.98]
RATE_SEP = [0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]


def _rates(task):
    i, j = task
    stay, sep = RATE_STAY[i], RATE_SEP[j]
    N, T, sweeps = (4, 250, 4000) if QUICK else (20, 500, 60000)
    p = P.hmm_process("two", "", "", [0.5, 0.5], P.sticky_matrix(2, stay), [-sep / 2, sep / 2], [1.0, 1.0])
    rng = KernelRNG(4, stream(i, j))
    s = p.sample(rng, N, T)
    obs = Observations.sequences(s.Y)
    prior = Prior.scaled(obs.y)
    f = em_run(obs, p.theta, prior, "em", 50000, 1e-14)
    pi0 = np.array([0.5, 0.5])
    v = D.to_vector(f.theta)[0]
    for _ in range(4000):
        w = D.em_map(obs, v, 2, prior, pi0)
        if np.abs(w - v).max() < 1e-12:
            break
        v = w
    J = D.em_rate_matrix(obs, v, 2, prior, pi0)
    ev = D.spectrum(J)
    ev[ev < 1e-8] = 0.0                                                # below the resolution of the finite differences
    info = np.linalg.eigvalsh(D.observed_information(obs, v, 2, prior, pi0))
    run = gibbs(obs, "finite", 2, prior, sweeps, min(2000, sweeps // 4), 1, rng, state=initial_state(obs, 2, prior, s.Z.ravel()),
                keep_z=False)
    X = D.to_vector(run.theta)
    ew = D.spectrum(D.var1_matrix(X))
    half = [D.spectrum(D.var1_matrix(h))[0] for h in np.array_split(X, 4)]
    tau = max(integrated_autocorr_time(X[:, c]) for c in range(X.shape[1]))
    # iterations that EM needs for one more digit (none where the information is singular: rate 1), and the
    # autocorrelation time that a chain with this rate would have
    regular = ev[0] < 1 - 1e-6
    return {"stay": stay, "separation": sep, "n": obs.n, "bayes_error": float(np.mean(s.marginals.argmax(-1) != s.Z)),
            **{f"em_{k + 1}": ev[k] for k in range(6)}, **{f"gibbs_{k + 1}": ew[k] for k in range(6)},
            "gibbs_1_se": np.std(half, ddof=1) / 2, "em_iterations_per_digit": np.log(10) / -np.log(ev[0]) if regular else np.inf,
            "gibbs_iat_slowest_parameter": tau, "iat_from_em_rate": (1 + ev[0]) / (1 - ev[0]) if regular else np.inf,
            "smallest_information": info[0], "sweeps": run.theta.flat.shape[0], "gibbs_seconds": run.seconds}


def rates():
    tasks = [(i, j) for i in range(len(RATE_STAY)) for j in range(len(RATE_SEP))]
    save(list(pmap(_rates, tasks[::4] if QUICK else tasks)), "em_gibbs_rates")


def ladder_problems():
    """The four-state sequences of Sect. 10.5 and one draw of the eight-state process."""
    d = np.load(ROOT / "results" / "gibbs" / "hmm_runs.npz")
    a = Observations.sequences(d["Y"])
    rng = KernelRNG(4242, 1)
    p = P.make("many", rng)
    s = p.sample(rng, 4, 500)
    b = Observations.sequences(s.Y)
    bayes = M.purity_error(s.Z, s.marginals.argmax(-1))
    return {"four states": (a, d["z_true"].ravel().astype(np.int32), Prior(m0=0.0, k0=0.01, a0=2.0, b0=1.0), 4, 0.05),
            "eight states": (b, s.Z.ravel().astype(np.int32), Prior.scaled(b.y), 8, 1.5 * bayes + 0.01)}


_LADDER = None


def _ladder(task):
    """Four algorithms from one starting point: segmentation error after every upward pass."""
    global _LADDER
    _LADDER = _LADDER or ladder_problems()
    name, rep, cap = task
    obs, zt, prior, K, thr = _LADDER[name]
    pi = list(_LADDER).index(name)
    th0 = random_start(obs, K, prior, KernelRNG(5, stream(pi, 0, rep)))
    z0 = M.map_states(obs, th0)
    rows, tr = [], {}

    def record(alg, err, passes, final, conv):
        hit = np.flatnonzero(np.asarray(err) < thr)
        rows.append({"problem": name, "start": rep, "algorithm": alg, "solved": bool(hit.size), "first_solved": int(hit[0]) + 1
                     if hit.size else -1, "solved_at_end": bool(err[-1] < thr), "passes": passes, "converged": conv,
                     "final_error": float(err[-1]), "final_loglik": final})
        tr[alg] = np.asarray(err, dtype=np.float32)
    # EM, one pass at a time
    th, err, prev, conv = th0, [], None, False
    for it in range(cap):
        f = em_run(obs, th, prior, "em", 1, 0.0)
        err.append(M.purity_error(zt, M.map_states(obs, th)))
        conv = prev is not None and abs(f.trace[0] - prev) <= 1e-7 * (1 + abs(f.trace[0]))
        if conv:
            break
        prev, th = f.trace[0], f.theta
    record("EM", err, len(err), float(loglik_trees(obs, th).sum()), conv)
    # hard EM
    th, err, zo = th0, [], None
    for it in range(cap):
        f = em_run(obs, th, prior, "hard", 1, 0.0)
        z = viterbi(obs, th)[0]
        err.append(M.purity_error(zt, z))
        if zo is not None and np.array_equal(z, zo):
            break
        zo, th = z, f.theta
    record("hard EM", err, len(err), float(loglik_trees(obs, th).sum()), True)
    # stochastic EM: one draw of the states, then the mode of the parameters given the drawn states
    rng, th, err = KernelRNG(5, stream(pi, 1, rep)), th0, []
    for it in range(min(cap, 500)):
        th, z = sem_step(obs, th, prior, rng)
        err.append(M.purity_error(zt, z))
    record("stochastic EM", err, len(err), float(loglik_trees(obs, th).sum()), False)
    # Gibbs with the same K, and with the HDP prior and four spare states
    st = initial_state(obs, K, prior, z0)
    st.pi0[:], st.Pi[:], st.mu[:], st.sig2[:] = th0.pi0[0], th0.Pi[0], th0.mu[0], th0.sig2[0]
    for alg, samp, k, s0 in (("Gibbs, same K", "finite", K, st), ("Gibbs, HDP", "blocked", K + 4, initial_state(obs, K + 4, prior, z0))):
        run = gibbs(obs, samp, k, prior, min(cap, 2000), 0, 1, KernelRNG(5, stream(pi, 2 + (samp == "blocked"), rep)), state=s0,
                    z_true=zt, keep_z=False, keep_theta=False)
        record(alg, run.purity, run.sweeps, float(run.loglik[-1]), False)
    return rows, (name, rep, tr)


def sem_step(obs, th, prior, rng, rows="mode", emissions="mode"):
    """One iteration of stochastic EM, returning the parameters and the sampled states.

    ``rows`` and ``emissions`` say how the parameters follow from the sampled states: "mode" (stochastic EM) or "draw"
    (as the Gibbs sampler with Dirichlet(1) rows); rows also "mean", the posterior mean (counts plus one).
    """
    K, par = th.K, obs.forest.parent
    s = initial_state(obs, K, prior, np.zeros(obs.n, dtype=np.int32))
    s.pi0[:], s.Pi[:], s.mu[:], s.sig2[:] = th.pi0[0], th.Pi[0], th.mu[0], th.sig2[0]
    s = gibbs(obs, "finite", K, prior, 1, rng=rng, state=s, keep_z=False, keep_theta=False).state       # z | theta, y; theta | z, y
    z = s.z
    n = np.bincount(z, minlength=K).astype(float)
    sy, syy = np.bincount(z, weights=obs.y, minlength=K), np.bincount(z, weights=obs.y ** 2, minlength=K)
    kn = prior.k0 + n
    m = (prior.k0 * prior.m0 + sy) / kn
    b = prior.b0 + 0.5 * np.maximum(prior.k0 * prior.m0 ** 2 + syy - kn * m * m, 0.0)
    ch = par >= 0
    n0 = np.bincount(z[~ch], minlength=K).astype(float)
    nn = np.bincount(z[par[ch]] * K + z[ch], minlength=K * K).reshape(K, K).astype(float)
    tot = nn.sum(axis=1, keepdims=True)
    pi0, Pi = {"mode": lambda: (n0 / n0.sum(), np.where(tot > 0, nn / np.maximum(tot, 1.0), 1.0 / K)),
               "mean": lambda: ((n0 + 1) / (n0.sum() + K), (nn + 1) / (tot + K)), "draw": lambda: (s.pi0, s.Pi)}[rows]()
    mu, sig2 = (m, b / (prior.a0 + 0.5 * n + 1.5)) if emissions == "mode" else (s.mu, s.sig2)
    return Theta.pack(pi0, Pi, mu, sig2), z


def ladder():
    R, cap = (6, 200) if QUICK else (400, 2000)
    rows, traces = [], {}
    for r, (name, rep, tr) in pmap(_ladder, [(n, i, cap) for n in ("four states", "eight states") for i in range(R)], 2):
        rows += r
        for a, e in tr.items():
            traces.setdefault((name, a), []).append(e)
    save(rows, "ladder")
    out = {}
    for (name, a), es in traces.items():                               # share of solved runs after every pass (EM stops: last value)
        L = max(e.size for e in es)
        E = np.array([np.concatenate([e, np.full(L - e.size, e[-1])]) for e in es])
        out[f"{name}|{a}|median_error"] = np.median(E, axis=0).astype(np.float32)
        out[f"{name}|{a}|errors"] = np.round(E[:40, :400], 4).astype(np.float32)
    np.savez_compressed(RES / "ladder_traces.npz", **out)


NOISE = [("mode", "mode"), ("mode", "draw"), ("mean", "mode"), ("draw", "mode"), ("draw", "draw")]      # rows, emissions


def _noise(task):
    """The eight-state problem from the starts of the ladder, with the parameters drawn or set to a point given the states."""
    global _LADDER
    _LADDER = _LADDER or ladder_problems()
    v, rep, cap = task
    obs, zt, prior, K, thr = _LADDER["eight states"]
    th, rng = random_start(obs, K, prior, KernelRNG(5, stream(1, 0, rep))), KernelRNG(5, stream(1, 10 + v, rep))
    first, err = -1, 1.0
    for it in range(cap):
        th, z = sem_step(obs, th, prior, rng, *NOISE[v])
        err = M.purity_error(zt, z)
        if first < 0 and err < thr:
            first = it + 1
    return {"rows": NOISE[v][0], "emissions": NOISE[v][1], "start": rep, "first_solved": first, "solved_at_end": bool(err < thr),
            "final_error": err, "zero_transitions": int((th.Pi[0] == 0).sum())}


def noise():
    R, cap = (4, 60) if QUICK else (400, 500)
    save(list(pmap(_noise, [(v, r, cap) for v in range(len(NOISE)) for r in range(R)], 4)), "ladder_noise")


# ------------------------------------------------------------------------------- escape from one state
ESCAPE = {"blocked": 5000, "sticky": 5000, "direct": 8000, "single-site": 12000, "beam": 12000, "annealed": 5000}


def _escape(task):
    global _LADDER
    _LADDER = _LADDER or ladder_problems()
    alg, c, cap = task
    obs, zt, prior, _, thr = _LADDER["four states"]
    i = list(ESCAPE).index(alg)
    temps = np.minimum(1.0, 0.02 * 1.03 ** np.arange(cap)) if alg == "annealed" else None
    run = gibbs(obs, "blocked" if alg == "annealed" else alg, 12, prior, cap, 0, 1, KernelRNG(6, stream(i, c // 1000, c % 1000)),
                init="one", z_true=zt, stop_error=thr, keep_z=False, keep_theta=False, temps=temps)
    # jump process on the merge patterns of the four true states: (pattern, first sweep, sweeps spent)
    m = run.merges
    cut = np.flatnonzero(np.r_[True, m[1:] != m[:-1]])
    jumps = [(alg, c, k, int(m[a]), int(a), int(b - a)) for k, (a, b) in enumerate(zip(cut, np.r_[cut[1:], m.size]))]
    ok = bool(run.purity[-1] < thr)
    return {"sampler": alg, "chain": c, "solved": ok, "sweeps": run.sweeps, "seconds": run.seconds,
            "final_pattern": f"{int(m[-1]):04d}", "states_at_end": int(run.n_states[-1])}, jumps


def _tempering(task):
    global _LADDER
    _LADDER = _LADDER or ladder_problems()
    c, temps, cap = task
    obs, zt, prior, _, thr = _LADDER["four states"]
    r = parallel_tempering(obs, temps, "blocked", 12, prior, cap, KernelRNG(6, stream(90, len(temps), c)), init="one", z_true=zt,
                           stop_error=thr)
    return {"sampler": f"tempering, {len(temps)} replicas", "chain": c, "solved": bool(r.cold.purity[-1] < thr),
            "sweeps": r.cold.sweeps, "seconds": r.seconds, "final_pattern": f"{int(r.cold.merges[-1]):04d}",
            "states_at_end": int(r.cold.n_states[-1]), "swap_rate_min": float(r.swap_rate.min())}


def escape():
    R = {"blocked": 1000, "sticky": 1000, "direct": 400, "single-site": 300, "beam": 300, "annealed": 400}
    if QUICK:
        R = {k: 6 for k in R}
    rows, jumps = [], []
    for r, j in pmap(_escape, [(a, c, ESCAPE[a]) for a in ESCAPE for c in range(R[a])], 4):
        rows.append(r)
        jumps += j
    temps = [np.round(0.5 ** np.arange(4), 4), np.round(0.6 ** np.arange(7), 4)]
    rows += list(pmap(_tempering, [(c, t, 2000) for t in temps for c in range(4 if QUICK else 200)], 2))
    save(rows, "escape")
    j = pd.DataFrame(jumps, columns=["sampler", "chain", "step", "pattern", "first_sweep", "sweeps"])
    j = j[j.sampler.isin(["blocked", "sticky"])]
    j["pattern"] = j.pattern.map("{:04d}".format)
    save(j, "escape_jumps")


# ====================================================================================== stage 3
KEYS = list(P.PROCESSES)
TRUNC = 20
GIBBS = [("Gibbs, true K", "finite", None), ("Gibbs, HDP blocked", "blocked", TRUNC), ("Gibbs, HDP single-site", "single-site", TRUNC),
         ("Gibbs, sticky HDP", "sticky", TRUNC), ("Gibbs, direct assignment", "direct", TRUNC), ("Gibbs, beam", "beam", TRUNC),
         ("Gibbs, 20 states", "finite", TRUNC)]
EMS = ["EM, true K", "stochastic EM, true K", "EM + BIC", "EM, 20 states", "hard EM + ICL"]
LAGS = 40


def em_path(obs, prior, rng, mode="em", kmax=16, patience=3, **kw):
    """Number of states by BIC / ICL: K is raised until the criterion has not improved for ``patience`` values."""
    best, score, rows = None, np.inf, []
    for K in range(1, kmax + 1):
        f = em_fit(obs, K, prior, rng, mode, **kw)
        c = criterion(f, obs)
        rows.append((K, c, f.loglik, f.seconds, f.iterations))
        if c < score:
            best, score = f, c
        elif K - best.K >= patience:
            break
    return best, np.array(rows)


def true_acf(p: P.Process, key: str) -> np.ndarray | None:
    """Autocorrelation of the observed process at lags 0..LAGS (None when it is not stationary)."""
    if key in ("transient", "drift"):
        return None
    if p.theta is not None:
        return P.model_acf(p.theta, LAGS)[0]
    if key == "semimarkov":                                            # long simulation
        s = p.draw(200 if not QUICK else 20, 5000, KernelRNG(70, 0))[0]
        return P.sample_acf(s, LAGS)
    mu, K = np.array([-3.0, 0.0, 3.0]), 3
    stay, var, phi = (0.95, 0.49 * 3.0, 0.0) if key == "heavytail" else (0.98, 1.0, 0.7)
    A = P.sticky_matrix(K, stay)
    v, c = mu.copy(), np.empty(LAGS + 1)
    for h in range(LAGS + 1):
        c[h] = mu @ v / K + var * phi ** h if h else mu @ mu / K + var
        v = A @ v
    return c / c[0]


def _process(task):
    key, rep = task
    i = KEYS.index(key)
    rng = KernelRNG(7, stream(i, rep))
    p = P.make(key, rng)
    tr = p.sample(rng)
    te = p.sample(rng, N=2 * p.N)
    obs, obt = Observations.sequences(tr.Y), Observations.sequences(te.Y)
    n, prior = obs.n, Prior.scaled(obs.y)
    zt = np.unique(tr.Z, return_inverse=True)[1].ravel().astype(np.int32)
    Kt = int(zt.max()) + 1 if key == "hdp" else p.K
    base = -te.loglik.sum() / obt.n
    acf = true_acf(p, key)
    truth = {"process": key, "rep": rep, "n": n, "n_test": obt.n, "states_in_data": int(zt.max()) + 1, "true_loss": base,
             "bayes_error": float(np.mean(tr.marginals.argmax(-1) != tr.Z)), "true_train_loglik": tr.loglik.sum()}
    if p.theta is not None:
        truth.update(relaxation_time=P.relaxation_time(p.theta.Pi[0]) if key != "transient" else np.nan,
                     entropy_rate=P.entropy_rate(p.theta.Pi[0]) if key != "transient" else np.nan)
    rows, tra = [], {}

    def add(name, family, th, z, states, passes, seconds, extra=None):
        mix, one = M.predictive_losses(obt, th)
        rows.append({"process": key, "rep": rep, "learner": name, "family": family, "states": states,
                     "excess_loss": 1000.0 * (mix - base), "excess_loss_one_set": 1000.0 * (one - base),
                     "matched_error": M.matched_error(zt, z),
                     "purity_error": M.purity_error(zt, z), "acf_rmse": M.acf_error(th, acf) if acf is not None else np.nan,
                     "train_loglik": float(np.mean(loglik_trees(obs, th).sum(axis=1))), "passes": passes, "seconds": seconds,
                     **(extra or {})})
    for j, (name, samp, K) in enumerate(GIBBS):
        runs = [gibbs(obs, samp, K or Kt, prior, 2000, 1000, 10, KernelRNG(8, stream(i, rep, j, c)))
                for c in range(4 if name == "Gibbs, HDP blocked" and not QUICK else 1)]
        r = runs[0]
        ex = {"iat_cloglik": integrated_autocorr_time(r.cloglik[1000:])}
        if len(runs) > 1:
            L = np.array([q.loglik[1000:] for q in runs])
            ex |= {"rhat_loglik": split_rhat(L), "rhat_states": split_rhat(np.array([q.n_states_1pct[1000:] for q in runs], float)),
                   "excess_loss_chain_sd": np.std([1000.0 * (M.predictive_loss(obt, q.theta) - base) for q in runs], ddof=1)}
        add(name, "Gibbs", r.theta, M.consensus(r.z), float(r.n_states_1pct[1000:].mean()), r.sweeps, r.seconds, ex)
        if rep == 0:
            tra[f"{key}|{name}|states"] = r.n_states_1pct.astype(np.int16)
            tra[f"{key}|{name}|cloglik"] = r.cloglik.astype(np.float32)
    used = lambda z: int((np.bincount(z) >= 0.01 * n).sum())
    for j, name in enumerate(EMS):
        g = KernelRNG(9, stream(i, rep, j))
        kw = dict(restarts=3 if QUICK else 10, max_iter=2000, tol=1e-7)
        if name == "EM, true K":
            f = em_fit(obs, Kt, prior, g, **kw)
        elif name == "stochastic EM, true K":
            f = em_fit(obs, Kt, prior, g, mode="stochastic", **kw)
        elif name == "EM, 20 states":
            f = em_fit(obs, TRUNC, prior, g, **kw)
        else:
            f, tab = em_path(obs, prior, g, "em" if name == "EM + BIC" else "hard", **kw)
            f.seconds, f.iterations = float(tab[:, 3].sum()), int(tab[:, 4].sum())
        z = viterbi(obs, f.theta)[0] if name.startswith("hard") else M.map_states(obs, f.theta)
        good = np.nan if f.restarts is None else float(np.mean(f.restarts > f.restarts.max() - 1.0))
        add(name, "EM", f.theta, z, used(z), f.iterations, f.seconds, {"K_selected": f.K, "restarts_at_best": good})
    if rep == 0:
        tra.update({f"{key}|Y": tr.Y.astype(np.float32), f"{key}|Z": tr.Z.astype(np.int8)})
        if acf is not None:
            tra[f"{key}|acf"] = acf
    return truth, rows, tra


def processes():
    R = 1 if QUICK else 20
    truth, rows, tra = [], [], {}
    t0 = time.time()
    for a, b, c in pmap(_process, [(k, r) for r in range(R) for k in (KEYS[:3] if QUICK else KEYS)]):
        truth.append(a)
        rows += b
        tra.update(c)
        if len(truth) % 12 == 0:
            print(f"   {len(truth)} data sets, {time.time() - t0:.0f} s", flush=True)
    order = {k: i for i, k in enumerate(KEYS)}
    save(sorted(truth, key=lambda r: (order[r["process"]], r["rep"])), "process_truth")
    save(sorted(rows, key=lambda r: (order[r["process"]], r["rep"])), "processes")
    np.savez_compressed(RES / "process_traces.npz", **tra)


def plus_one(obs, th, prior):
    """The same fit with one pseudo-count: EM continues from ``th`` with 1 added to every expected transition count, and
    the initial probabilities are the expected initial counts plus one.  Counts plus one are the posterior mean under the
    Dirichlet(1) rows of the sampler with the true number of states."""
    f = em_run(obs, th, prior, "em", 2000, 1e-7, None, 2.0).theta
    n0 = smooth(obs, f)["marginals"][obs.forest.parent < 0].sum(axis=0)
    return Theta.pack((n0 + 1.0) / (n0.sum() + f.K), f.Pi[0], f.mu[0], f.sig2[0])


def _smoothing(task):
    """Prior or average?  EM with one pseudo-count per transition and initial state, on the data sets of stage 3."""
    key, rep = task
    i = KEYS.index(key)
    rng = KernelRNG(7, stream(i, rep))
    p = P.make(key, rng)
    tr, te = p.sample(rng), p.sample(rng, N=2 * p.N)
    obs, obt = Observations.sequences(tr.Y), Observations.sequences(te.Y)
    prior, base, first = Prior.scaled(obs.y), -te.loglik.sum() / obt.n, obs.forest.parent < 0
    Kt = np.unique(tr.Z).size if key == "hdp" else p.K
    kw = dict(restarts=3 if QUICK else 10, max_iter=2000, tol=1e-7)
    a = em_fit(obs, Kt, prior, KernelRNG(9, stream(i, rep, 0)), **kw).theta              # the fits of stage 3 once more
    b = em_path(obs, prior, KernelRNG(9, stream(i, rep, 2)), **kw)[0].theta
    n0 = smooth(obs, a)["marginals"][first].sum(axis=0)
    fits = {"EM, true K": a, "EM, true K, initial counts + 1": Theta.pack((n0 + 1) / (n0.sum() + a.K), a.Pi[0], a.mu[0], a.sig2[0]),
            "EM, true K, counts + 1": plus_one(obs, a, prior), "EM + BIC": b, "EM + BIC, counts + 1": plus_one(obs, b, prior)}
    return [{"process": key, "rep": rep, "learner": n, "states": th.K, "excess_loss": 1000.0 * (M.predictive_loss(obt, th) - base)}
            for n, th in fits.items()]


def smoothing():
    R = 1 if QUICK else 20
    rows = [r for x in pmap(_smoothing, [(k, r) for k in (KEYS[:3] if QUICK else KEYS) for r in range(R)]) for r in x]
    save(rows, "processes_smoothing")


# ====================================================================================== stage 4
LENGTHS = [100, 200, 500, 1000, 2000, 5000, 10000]
LENGTH_KEYS = ["persistent", "rare", "heavytail"]


def _length(task):
    key, L, rep = task
    i, l = LENGTH_KEYS.index(key), LENGTHS.index(L)
    rng = KernelRNG(10, stream(i, l, rep))
    p = P.make(key, rng)
    tr = p.sample(rng, 4, L // 4)
    te = p.sample(rng, 40, 500)
    obs, obt = Observations.sequences(tr.Y), Observations.sequences(te.Y)
    prior, base = Prior.scaled(obs.y), -te.loglik.sum() / obt.n
    zt = tr.Z.ravel()
    rows = []

    def add(name, th, z, states, sec):
        rows.append({"process": key, "n": L, "rep": rep, "learner": name, "states": states,
                     "excess_loss": 1000.0 * (M.predictive_loss(obt, th) - base), "purity_error": M.purity_error(zt, z),
                     "matched_error": M.matched_error(zt, z), "seconds": sec})
    for j, (name, samp, K) in enumerate((("Gibbs, true K", "finite", p.K), ("Gibbs, HDP blocked", "blocked", TRUNC),
                                         ("Gibbs, sticky HDP", "sticky", TRUNC), ("Gibbs, 20 states", "finite", TRUNC))):
        r = gibbs(obs, samp, K, prior, 2000, 1000, 10, KernelRNG(11, stream(i, l, rep, j)))
        add(name, r.theta, M.consensus(r.z), float(r.n_states_1pct[1000:].mean()), r.seconds)
    kw = dict(restarts=10, max_iter=2000, tol=1e-7)
    g = KernelRNG(12, stream(i, l, rep))
    f = em_fit(obs, p.K, prior, g, **kw)
    add("EM, true K", f.theta, M.map_states(obs, f.theta), f.K, f.seconds)
    th = plus_one(obs, f.theta, prior)
    add("EM, true K, counts + 1", th, M.map_states(obs, th), f.K, f.seconds)
    f, tab = em_path(obs, prior, g, **kw)
    add("EM + BIC", f.theta, M.map_states(obs, f.theta), f.K, float(tab[:, 3].sum()))
    th = plus_one(obs, f.theta, prior)
    add("EM + BIC, counts + 1", th, M.map_states(obs, th), f.K, float(tab[:, 3].sum()))
    if L <= 5000:
        f = em_fit(obs, TRUNC, prior, g, restarts=3, max_iter=1000, tol=1e-6)
        add("EM, 20 states", f.theta, M.map_states(obs, f.theta), f.K, f.seconds)
    return rows


def length():
    R = 1 if QUICK else 20
    Ls = LENGTHS[:3] if QUICK else LENGTHS
    save([r for rows in pmap(_length, [(k, L, r) for L in Ls[::-1] for k in LENGTH_KEYS for r in range(R)]) for r in rows], "length")


PHASE_STAY = [1 / 3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98]
PHASE_SEP = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]


def _phase(task):
    i, j, rep = task
    p = P.hmm_process("phase", "", "", np.full(3, 1 / 3), P.sticky_matrix(3, PHASE_STAY[i]),
                      PHASE_SEP[j] * np.array([-1.0, 0.0, 1.0]), np.ones(3))
    rng = KernelRNG(13, stream(i, j, rep))
    tr, te = p.sample(rng, 2, 500), p.sample(rng, 20, 500)
    obs, obt = Observations.sequences(tr.Y), Observations.sequences(te.Y)
    prior, base, zt = Prior.scaled(obs.y), -te.loglik.sum() / obt.n, tr.Z.ravel()
    head = {"stay": PHASE_STAY[i], "separation": PHASE_SEP[j], "rep": rep, "bayes_error": float(np.mean(tr.marginals.argmax(-1) != tr.Z))}
    out = []
    for name, samp, K in (("Gibbs, HDP blocked", "blocked", TRUNC), ("Gibbs, true K", "finite", 3)):
        r = gibbs(obs, samp, K, prior, 2000, 1000, 10, KernelRNG(14, stream(i, j, rep, K)))
        out.append({**head, "learner": name, "states": float(r.n_states_1pct[1000:].mean()),
                    "excess_loss": 1000.0 * (M.predictive_loss(obt, r.theta) - base), "matched_error": M.matched_error(zt, M.consensus(r.z))})
    g = KernelRNG(15, stream(i, j, rep))
    kw = dict(restarts=10, max_iter=2000, tol=1e-7)
    f, _ = em_path(obs, prior, g, **kw)
    h = em_fit(obs, 3, prior, g, **kw)
    for name, th in (("EM + BIC", f.theta), ("EM + BIC, counts + 1", plus_one(obs, f.theta, prior)), ("EM, true K", h.theta),
                     ("EM, true K, counts + 1", plus_one(obs, h.theta, prior))):
        out.append({**head, "learner": name, "states": th.K, "excess_loss": 1000.0 * (M.predictive_loss(obt, th) - base),
                    "matched_error": M.matched_error(zt, M.map_states(obs, th))})
    return out


def phase():
    R = 1 if QUICK else 12
    I, J = (range(0, 7, 3), range(0, 7, 3)) if QUICK else (range(7), range(7))
    save([r for rows in pmap(_phase, [(i, j, r) for i in I for j in J for r in range(R)], 2) for r in rows], "phase")


# ------------------------------------------------------------------- intervals: credible against Wald
def functionals(th: Theta) -> np.ndarray:
    """(means, log s.d., logit self-transition) of every parameter set -> (S, 3K); states already matched."""
    K = th.K
    d = np.clip(th.Pi[:, np.arange(K), np.arange(K)], 1e-12, 1 - 1e-12)
    return np.hstack([th.mu, 0.5 * np.log(th.sig2), np.log(d) - np.log1p(-d)])


COVER = [("persistent", 200), ("persistent", 500), ("persistent", 2000), ("rare", 200), ("rare", 500), ("rare", 2000),
         ("overlap", 200), ("overlap", 500), ("overlap", 2000)]


def _coverage(task):
    c, rep = task
    key, n = COVER[c]
    p = P.make(key)
    K = p.K
    rng = KernelRNG(16, stream(c, rep))
    s = p.sample(rng, 4, n // 4)
    obs = Observations.sequences(s.Y)
    prior = Prior.scaled(obs.y)
    truth = functionals(p.theta)[0]
    r = gibbs(obs, "finite", K, prior, 5000, 1000, 4, rng, keep_z=False)
    perm = M.match_states(r.theta, p.theta)
    F = functionals(r.theta)
    F = np.hstack([np.take_along_axis(F[:, a * K:(a + 1) * K], perm, axis=1) for a in range(3)])
    lo, hi = np.quantile(F, [0.05, 0.95], axis=0)
    rows = [{"process": key, "n": n, "rep": rep, "method": "Gibbs, credible interval", "functional": f"{a}{k + 1}", "group": a,
             "state": k + 1, "covered": bool(lo[g * K + k] <= truth[g * K + k] <= hi[g * K + k]), "width": hi[g * K + k] - lo[g * K + k],
             "error": F[:, g * K + k].mean() - truth[g * K + k]} for g, a in enumerate(("mean", "log sd", "logit stay")) for k in range(K)]
    f = em_fit(obs, K, prior, rng, restarts=10, max_iter=5000, tol=1e-10)
    pm = M.match_states(f.theta, p.theta)[0]
    v = D.to_vector(f.theta)[0]
    est = functionals(f.theta)[0]
    cov, inside = D.wald_covariance(D.observed_information(obs, v, K, prior, f.theta.pi0[0]))
    G = np.empty((3 * K, v.size))
    for j in range(v.size):
        e = np.zeros(v.size)
        e[j] = 1e-5
        G[:, j] = (functionals(D.from_vector(v + e, K, f.theta.pi0[0]))[0] - functionals(D.from_vector(v - e, K, f.theta.pi0[0]))[0]) / 2e-5
    se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", G, cov, G), 0.0))
    for g, a in enumerate(("mean", "log sd", "logit stay")):
        for k in range(K):
            q = g * K + pm[k]
            t = truth[g * K + k]
            rows.append({"process": key, "n": n, "rep": rep, "method": "EM, Wald interval", "functional": f"{a}{k + 1}", "group": a,
                         "state": k + 1, "covered": bool(abs(est[q] - t) <= 1.6448536 * se[q]), "width": 2 * 1.6448536 * se[q], "error": est[q] - t})
    return [{**r, "em_inside": inside} for r in rows]                  # no transition estimated as zero: curvature in every direction


def coverage():
    R = 4 if QUICK else 300
    rows = [r for x in pmap(_coverage, [(c, r) for c in range(len(COVER)) for r in range(R)], 4) for r in x]
    save(rows, "coverage", digits=5)


# ------------------------------------------------------------------------------------------- main
def _wavelet_stage(name):
    """A stage of run_stochastic_images.py, which uses this file as the module ``run_stochastic``: pass the switches on."""
    import run_stochastic as module
    import run_stochastic_images as I
    module.QUICK, module.RESUME, module.JOBS, module.RES = QUICK, RESUME, JOBS, RES
    return getattr(I, name)


STAGES = {"validate": validate, "chain": chain, "chaintv": chaintv, "anneal": anneal, "rates": rates, "ladder": ladder, "noise": noise, "escape": escape,
          "processes": processes, "smoothing": smoothing, "length": length, "phase": phase, "coverage": coverage,
          "trees": lambda: _wavelet_stage("trees")(), "images": lambda: _wavelet_stage("images")(),
          "galleries": lambda: _wavelet_stage("galleries")()}


def main():
    global QUICK, RESUME, JOBS, RES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", nargs="+", choices=[*STAGES, "all"])
    ap.add_argument("--quick", action="store_true", help="small replicate counts; writes to results/stochastic/quick")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--resume", action="store_true", help="continue a stage that was interrupted")
    a = ap.parse_args()
    QUICK, RESUME, JOBS = a.quick, a.resume, a.jobs
    if QUICK:
        RES = RES / "quick"
    RES.mkdir(parents=True, exist_ok=True)
    for s in (list(STAGES) if "all" in a.stage else a.stage):
        t0 = time.time()
        print(f"== {s}", flush=True)
        STAGES[s]()
        print(f"== {s} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
