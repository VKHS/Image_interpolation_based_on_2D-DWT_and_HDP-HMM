"""Gibbs sampling and EM as stochastic processes (docs/16-18).

One model class - a hidden Markov model on a forest, with sequences and wavelet quad-trees as special cases - and one
C kernel for all algorithms:

    forest        data, parameters, prior; likelihood, posterior marginals, Viterbi path of any parameter set
    samplers      six Gibbs samplers for the (sticky, infinite) HDP-HMM, annealing, parallel tempering
    em            EM, hard EM, stochastic EM; number of states by BIC / ICL
    chain         the filter learner's sampler as an exact 877 x 877 transition matrix
    dynamics      EM as a dynamical system: rate matrix, observed information, link to the Gibbs autocorrelation
    processes     twelve synthetic processes with exact likelihood and state posterior
    wavelet_tree  hidden Markov trees on wavelet coefficients, synthetic trees, interpolation
    estimators    GibbsHMM and EMHMM: fit, predict, score, sample
    benchmark     the twelve processes as a benchmark for any learner
    exact         exact posterior on small forests;  metrics  scores;  reference  the sweep in plain NumPy

>>> from dwt_hdphmm.stochastic import GibbsHMM
>>> model = GibbsHMM().fit(y)             # the number of states is learned
>>> model.n_states_, model.means_, model.predict(y)

>>> from dwt_hdphmm.stochastic import KernelRNG, Observations, em_select, gibbs, make, predictive_loss, Prior
>>> process = make("persistent")
>>> data = process.sample(KernelRNG(1))
>>> obs = Observations.sequences(data.Y)
>>> prior = Prior.scaled(obs.y)
>>> run = gibbs(obs, "blocked", K=20, prior=prior, sweeps=2000, burn=1000, thin=10, rng=KernelRNG(2))
>>> fit, table = em_select(obs, range(1, 8), prior, KernelRNG(3))
>>> new = Observations.sequences(process.sample(KernelRNG(4)).Y)
>>> predictive_loss(new, run.theta), predictive_loss(new, fit.theta)

The kernel is compiled with the system's C compiler when it is first used; the rest of the package does not need it.
"""

from .chain import PartitionChain, log_target
from .em import EMFit, em_fit, em_run, em_select
from .estimators import EMHMM, GibbsHMM, plot_states
from .forest import Forest, Observations, Prior, Theta, expected, loglik_trees, smooth, viterbi
from .kernel import KernelRNG
from .metrics import consensus, map_states, matched_error, predictive_loss, purity_error
from .processes import PROCESSES, Process, make
from .samplers import SAMPLERS, Run, State, gibbs, parallel_tempering
from .wavelet_tree import TreeProcess, chain_data, detail_loss, gain_map, image_bands, tree_data

__all__ = ["EMFit", "EMHMM", "Forest", "GibbsHMM", "KernelRNG", "Observations", "PROCESSES", "PartitionChain", "Prior", "Process", "Run", "SAMPLERS", "State", "Theta",
           "TreeProcess", "chain_data", "consensus", "detail_loss", "em_fit", "em_run", "em_select", "expected", "gain_map", "gibbs", "image_bands",
           "log_target", "loglik_trees", "make", "map_states", "matched_error", "parallel_tempering", "plot_states", "predictive_loss", "purity_error", "smooth",
           "tree_data", "viterbi"]
