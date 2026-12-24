"""Tests of the fit / predict estimators and of the benchmark (docs/07, Sect. 7.3; docs/17, Sect. 17.11)."""

import shutil

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(not any(shutil.which(c) for c in ("cc", "gcc", "clang")), reason="needs a C compiler")

from dwt_hdphmm.stochastic import EMHMM, GibbsHMM, KernelRNG, make, matched_error  # noqa: E402
from dwt_hdphmm.stochastic import benchmark as B  # noqa: E402


@pytest.fixture(scope="module")
def data():
    p = make("persistent")
    return p.sample(KernelRNG(1)), p.sample(KernelRNG(2))


@pytest.mark.parametrize("model", [GibbsHMM(sweeps=600, seed=1), EMHMM(max_states=6, restarts=4, seed=1),
                                   GibbsHMM("finite", max_states=4, chains=2, sweeps=400)], ids=["sticky HDP", "EM + BIC", "finite"])
def test_estimator_recovers_a_known_process(data, model):
    train, test = data
    model.fit(train.Y)
    assert model.n_states_ == 4 and np.allclose(model.means_, [-4.5, -1.5, 1.5, 4.5], atol=0.2)
    assert model.states_.shape == train.Y.shape and matched_error(train.Z, model.states_) < 0.02
    assert matched_error(test.Z, model.predict(test.Y)) < 0.02
    truth = test.loglik.sum() / test.Y.size
    assert truth - 0.03 < model.score(test.Y) < truth + 1e-9
    assert abs(model.log_density(test.Y).sum() / test.Y.size - model.score(test.Y)) < 1e-12
    G = model.predict_proba(test.Y)
    assert G.shape == (*test.Y.shape, 4) and np.allclose(G.sum(axis=-1), 1)
    assert np.allclose(model.transition_matrix_.sum(axis=1), 1) and abs(model.weights_.sum() - 1) < 1e-12
    assert np.all(np.diag(model.transition_matrix_) > 0.9) and "state 3: mean 4" in repr(model)


def test_stuck_chains_are_left_out():
    """Started from one state, the sampler can stay there on a process whose states show only in their order."""
    p = make("cyclic")
    m = GibbsHMM(seed=2).fit(p.sample(KernelRNG(1)).Y)
    assert m.n_states_ == 4 and m.stuck_ and set(m.stuck_) <= {1, 3} and np.allclose(m.means_, [-2, 0, 0, 2], atol=0.2)


def test_shapes_missing_values_and_seeds(data):
    Y = data[0].Y
    seqs = [Y[0][:150], np.where(np.arange(260) // 10 == 5, np.nan, Y[1][:260]), Y[2]]
    a, b = (GibbsHMM(chains=2, sweeps=300, seed=5).fit(seqs) for _ in range(2))
    assert [z.size for z in a.states_] == [150, 260, 500] and all(np.array_equal(x, y) for x, y in zip(a.states_, b.states_))
    assert [p.shape for p in a.predict_proba(seqs)] == [(150, a.means_.size), (260, a.means_.size), (500, a.means_.size)]
    assert a.log_density(seqs).shape == (3,)
    one = EMHMM(4, restarts=2).fit(Y[0])
    assert one.states_.shape == (500,) and one.predict(Y[0]).shape == (500,)
    y, z = one.sample(5000, seed=3)
    assert abs(np.bincount(z, minlength=one.means_.size) @ one.means_ / 5000 - y.mean()) < 0.1
    for bad in ([[]], np.zeros((2, 2, 2)), [np.nan, np.nan]):
        with pytest.raises(ValueError):
            GibbsHMM().fit(bad)
    with pytest.raises(RuntimeError):
        GibbsHMM().predict(Y)


def test_pseudo_count_keeps_unseen_transitions(data):
    Y = data[0].Y
    plain, smooth = EMHMM(4, pseudo_count=0, restarts=3).fit(Y), EMHMM(4, restarts=3).fit(Y)
    assert plain.start_probabilities_.min() < 1e-6 < smooth.start_probabilities_.min()
    assert smooth.score(data[1].Y) > plain.score(data[1].Y)


def test_benchmark_scores_against_the_truth(tmp_path):
    exact = lambda k: (lambda Y, seed: lambda Z: make(k, KernelRNG(7, 1000 * B.KEYS.index(k) + seed)).exact(Z)[0])
    for k in ("persistent", "many", "arnoise"):                        # the generating process itself loses nothing
        assert abs(B.score(exact(k), k, 2)["excess_loss"]) < 1e-9
    assert B.score(B.one_gaussian, "persistent", 0)["excess_loss"] > 500
    f = tmp_path / "mine.py"
    f.write_text("import numpy as np\ndef learner(Y, seed):\n    return lambda Z: np.full(len(Z), -2.0 * Z.shape[1])\n")
    r = B.evaluate(B.load(f"{f}:learner"), ["switching"], reps=2)
    assert len(r) == 2 and all(np.isfinite(q["excess_loss"]) for q in r)
    with pytest.raises(ValueError):
        B.score(lambda Y, seed: lambda Z: 0.0, "switching")


def test_stored_leaderboard_is_the_study():
    ref = B.reference()
    assert len(ref) >= 14 and all(set(v) == set(B.KEYS) for v in ref.values())
    assert {"Gibbs, sticky HDP", "Gibbs, true K", "EM + BIC", "EM + BIC, counts + 1", "EM, true K, counts + 1"} <= set(ref)
    table = B.leaderboard(ref).splitlines()
    assert len(table) == len(ref) + 2 and "| Gibbs, sticky HDP | 12.6 |" in "\n".join(table)
