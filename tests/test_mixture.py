import itertools
from typing import Any

import numpy as np
import pytest
from test_model import PB, PG, K, build

from fhmm._subsampling import Subsampling
from fhmm.convergence import RelativeDiff
from fhmm.distributions import ConditionalCategorical
from fhmm.mixture import FMM
from fhmm.model import FHMM
from fhmm.parametrizations import initial_gamma, initial_simple


def mixture(n_chain: int = 1, *, seed: int = 0, **kwargs: Any) -> FMM:
    """An FMM with the emissions of `test_model.build`."""
    base = build(n_chain, seed=seed)
    initial = ConditionalCategorical(
        (np.zeros((n_chain, 1, K)),),
        initial_simple,
        support_size=K,
        dimension=n_chain,
        dep_dim=1,
        name="pi",
    )
    return FMM(base.emissions, initial, seed=seed, **kwargs)


def truth(n_chain: int = 1) -> FMM:
    model = mixture(n_chain, seed=1)
    gen = build(n_chain, increments=1.5)
    model.emissions = gen.emissions
    pi = np.zeros((n_chain, 1, K))
    pi[:, 0] = [1.0, 0.0, -1.0]
    model.initial.param = (pi,)
    return model


def brute_force(model: FMM, data: np.ndarray) -> float:
    """Mean over rows of log sum_h prod_c pi_c(h_c) p(x | h)."""
    pi = np.asarray(model.initial.conditional_probs(None, [0]))[0, :, 0]  # (C, K)
    n = len(data)
    states = list(itertools.product(range(K), repeat=model.n_chain))
    total = np.zeros((n, len(states)))
    for s, joint in enumerate(states):
        cond = np.tile(joint, (n, 1))
        idx = np.zeros(n, dtype=int)
        binary: Any = model.emissions[0].variable
        gauss: Any = model.emissions[1].variable
        log_b = np.asarray(binary.log_density(data[:, :PB], cond, idx))
        log_g = np.asarray(gauss.log_density(data[:, PB:], cond, idx))
        prior = float(np.prod([pi[c, k] for c, k in enumerate(joint)]))
        total[:, s] = np.log(prior) + log_b.reshape(n, -1).sum(1) + log_g.reshape(n)
    return float(np.mean(np.log(np.exp(total).sum(1))))


@pytest.mark.parametrize("n_chain", [1, 2])
def test_exact_score_is_the_mixture_log_likelihood(n_chain: int) -> None:
    model = truth(n_chain)
    data, _ = model.sample(60, rng=np.random.default_rng(0))
    model.exact = True
    assert model.score(data) == pytest.approx(brute_force(model, data), abs=1e-6)


def test_sample_shapes_and_marginals() -> None:
    model = truth(2)
    data, states = model.sample(4000, rng=np.random.default_rng(0))
    assert data.shape == (4000, PB + PG)
    assert states.shape == (4000, 2)
    expected = np.asarray(model.initial.conditional_probs(None, [0]))[0, :, 0]
    for chain in range(2):
        freq = np.bincount(states[:, chain], minlength=K) / len(states)
        np.testing.assert_allclose(freq, expected[chain], atol=0.03)


def test_fit_increases_the_elbo_and_recovers_the_mixing_proportions() -> None:
    generator = truth(1)
    data, _ = generator.sample(3000, rng=np.random.default_rng(2))
    model = mixture(1, seed=3, exact=True)
    scores = [model.score(data)]
    for _ in range(3):
        model.fit(data, monitor=RelativeDiff(0.0, 4), warm_start=model.is_fitted)
        scores.append(model.score(data))
    assert np.all(np.diff(scores) > -1e-3)
    assert model.score(data) > scores[0] + 0.5
    fitted = np.asarray(model.initial.conditional_probs(None, [0]))[0, 0, 0]
    expected = np.asarray(generator.initial.conditional_probs(None, [0]))[0, 0, 0]
    np.testing.assert_allclose(np.sort(fitted), np.sort(expected), atol=0.15)


def test_covariates_change_the_mixing_proportions() -> None:
    initial = ConditionalCategorical(
        (np.ones((1, 1, 1)), np.ones((1, 1, 1)), np.zeros((1, 1, 1))),
        initial_gamma,
        support_size=K,
        dimension=1,
        dep_dim=1,
        name="pi",
        out_size=K,
    )
    model = FMM(build(1).emissions, initial, seed=0)
    covariates = np.r_[np.zeros(40), np.full(40, 5.0)].reshape(-1, 1)
    model.initial.param = (
        np.ones((1, 1, 1)),
        np.ones((1, 1, 1)),
        np.full((1, 1, 1), 2.0),
    )
    low = np.asarray(model.initial.conditional_probs(covariates[:1, :, None], [0]))
    high = np.asarray(model.initial.conditional_probs(covariates[-1:, :, None], [0]))
    assert not np.allclose(low, high)
    data, states = model.sample(80, covariates=covariates, rng=np.random.default_rng(0))
    assert np.mean(states[40:]) != np.mean(states[:40])
    before = model.score(data, covariates=covariates)
    model.fit(data, covariates=covariates, monitor=RelativeDiff(0.0, 3))
    assert model.score(data, covariates=covariates) >= before - 1e-3


def test_predict_proba_and_predict() -> None:
    model = truth(2)
    data, states = model.sample(300, rng=np.random.default_rng(4))
    probs = model.predict_proba(data)
    assert probs.shape == (300, 2, K)
    np.testing.assert_allclose(probs.sum(-1), 1.0, atol=1e-6)
    assert (probs.argmax(-1) == states).mean() > 0.5  # better than chance (1/3)
    mean = model.predict(data)
    assert mean.shape == data.shape
    exact = truth(2)
    exact.exact = True
    np.testing.assert_allclose(exact.predict_proba(data).sum(-1), 1.0, atol=1e-6)


def test_matches_a_fhmm_on_sequences_of_length_one() -> None:
    model = truth(2)
    data, _ = model.sample(50, rng=np.random.default_rng(5))
    reference = build(2, increments=1.5)
    reference.initial.param = model.initial.param
    assert model.score(data) == pytest.approx(
        reference.score(list(data[:, None, :])), abs=1e-9
    )


def test_subsampling_save_and_counts(tmp_path: Any) -> None:
    model = mixture(1, subsampling=Subsampling(batch_size=40))
    data, _ = truth(1).sample(100, rng=np.random.default_rng(6))
    model.fit(data, monitor=RelativeDiff(0.0, 3))
    model.save(tmp_path / "fmm.npz")
    other = mixture(1, seed=9)
    other.load(tmp_path / "fmm.npz")
    assert other.score(data) == pytest.approx(model.score(data), abs=1e-9)
    fhmm_count = FHMM.nb_param(model)
    assert model.nb_param() == fhmm_count - model.transition.nb_param()
    assert np.isfinite(model.bic(data))
    assert np.isfinite(model.aic(data))
    assert "FMM(" in repr(model)


def test_validation() -> None:
    model = mixture(1)
    with pytest.raises(ValueError, match=r"shape \(n, 6\)"):
        model.fit(np.zeros((5, 3)))
    with pytest.raises(ValueError, match=r"shape \(n, 6\)"):
        model.score(np.zeros(6))
    with pytest.raises(TypeError, match="no time"):
        mixture(1, horizon=2)
