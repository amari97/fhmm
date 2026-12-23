import itertools

import numpy as np
import pytest
from test_model import (
    PB,
    PG,
    K,
    build,
    covariate_model,
    two_chain_generating_model,
)

from fhmm.model import FHMM
from fhmm.prediction import Forecast, Simulation


def exact_model(n_chain: int) -> FHMM:
    return (
        two_chain_generating_model()
        if n_chain == 2
        else build(1, increments=1.5, approximation="exact", exact=True)
    )


def brute_force_filtering_and_smoothing(
    model: FHMM, seq: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Joint-state filtering and smoothing by forward-backward over all joint states."""
    n_chain = model.n_chain
    pi = np.asarray(model.initial.conditional_probs(None, [0]))[0, :, 0]
    trans = np.asarray(model.transition.conditional_probs(None, [0]))[0]
    states = list(itertools.product(range(K), repeat=n_chain))
    length = len(seq)
    emit = np.zeros((length, len(states)))
    for s_idx, st in enumerate(states):
        cond, idx = np.tile(st, (length, 1)), np.zeros(length, dtype=int)
        b = model.emissions[0].variable.log_density(seq[:, :PB], cond, idx)  # type: ignore[attr-defined]
        g = model.emissions[1].variable.log_density(seq[:, PB:], cond, idx)  # type: ignore[attr-defined]
        emit[:, s_idx] = np.asarray(b).reshape(length, -1).sum(1) + np.asarray(
            g
        ).reshape(length)
    lik = np.exp(emit)
    start = np.array([np.prod([pi[c, k] for c, k in enumerate(st)]) for st in states])
    move = np.array(
        [
            [np.prod([trans[c, a[c], b[c]] for c in range(n_chain)]) for b in states]
            for a in states
        ]
    )
    alpha = np.zeros((length, len(states)))
    alpha[0] = start * lik[0]
    alpha[0] /= alpha[0].sum()
    for t in range(1, length):
        alpha[t] = (alpha[t - 1] @ move) * lik[t]
        alpha[t] /= alpha[t].sum()
    beta = np.ones((length, len(states)))
    for t in range(length - 2, -1, -1):
        beta[t] = move @ (lik[t + 1] * beta[t + 1])
        beta[t] /= beta[t].sum()
    gamma = alpha * beta
    gamma /= gamma.sum(1, keepdims=True)

    def marg(joint: np.ndarray) -> np.ndarray:
        out = np.zeros((length, n_chain, K))
        for s_idx, st in enumerate(states):
            for c, k in enumerate(st):
                out[:, c, k] += joint[:, s_idx]
        return out

    return marg(alpha), marg(gamma)


@pytest.mark.parametrize("n_chain", [1, 2])
def test_exact_filtering_and_smoothing_match_brute_force(n_chain: int) -> None:
    model = exact_model(n_chain)
    data, _ = model.sample([5, 3, 6], rng=np.random.default_rng(0))
    inference = model.infer(data)
    assert inference.lengths == [5, 3, 6]
    for seq, filt, smooth in zip(
        data, inference.filtering(), inference.smoothing(), strict=True
    ):
        want_filt, want_smooth = brute_force_filtering_and_smoothing(model, seq)
        np.testing.assert_allclose(filt, want_filt, atol=1e-6)
        np.testing.assert_allclose(smooth, want_smooth, atol=1e-6)
    # at the last time the two coincide
    for filt, smooth in zip(inference.filtering(), inference.smoothing(), strict=True):
        np.testing.assert_allclose(filt[-1], smooth[-1], atol=1e-8)


def test_variational_posterior_is_close_for_a_single_chain() -> None:
    model = build(1, increments=1.5, approximation="exact")  # exact for one chain
    model.vi_tol = 1e-12
    model.initial.param = (np.array([[[1.5, 0.0, -1.5]]]),)
    data, _ = model.sample([6, 4], rng=np.random.default_rng(1))
    smooth = model.infer(data).smoothing()
    exact = exact_model(1)
    exact.initial.param = model.initial.param
    exact.transition.param = model.transition.param
    exact.emissions[0].variable.param = model.emissions[0].variable.param
    exact.emissions[1].variable.param = model.emissions[1].variable.param
    for got, seq in zip(smooth, data, strict=True):
        np.testing.assert_allclose(
            got, brute_force_filtering_and_smoothing(exact, seq)[1], atol=2e-3
        )


def test_reconstruction_is_the_expected_observation_under_the_posterior() -> None:
    model = exact_model(1)
    data, _ = model.sample([6, 4], rng=np.random.default_rng(2))
    inference = model.infer(data)
    for i, (rec, post) in enumerate(
        zip(inference.reconstruct(), inference.smoothing(), strict=True)
    ):
        assert rec.shape == (len(data[i]), PB + PG)
        for t in range(len(rec)):
            want = sum(
                post[t, 0, k]
                * np.concatenate(
                    [
                        e.variable.mean(np.array([[k]]), np.array([i]))[0]
                        for e in model.emissions
                    ]
                )
                for k in range(K)
            )
            np.testing.assert_allclose(rec[t], want, atol=1e-6)


@pytest.mark.parametrize("n_chain", [1, 2])
def test_forecast_propagates_the_last_filtering_distribution(n_chain: int) -> None:
    model = exact_model(n_chain)
    data, _ = model.sample([5, 4], rng=np.random.default_rng(3))
    inference = model.infer(data)
    forecast = inference.forecast(3)
    assert isinstance(forecast, Forecast)
    assert forecast.states.shape == (2, 3, n_chain, K)
    assert forecast.mean.shape == (2, 3, PB + PG)
    trans = np.asarray(model.transition.conditional_probs(None, [0]))[0]
    for i, filt in enumerate(inference.filtering()):
        p = filt[-1]
        for h in range(3):
            p = np.einsum("ci,cik->ck", p, trans)
            np.testing.assert_allclose(forecast.states[i, h], p, atol=1e-6)
    np.testing.assert_allclose(forecast.states.sum(-1), 1.0, atol=1e-6)


def test_forecast_mean_with_one_chain_is_the_mixture_of_state_means() -> None:
    model = exact_model(1)
    data, _ = model.sample([5], rng=np.random.default_rng(4))
    forecast = model.infer(data).forecast(2)
    for h in range(2):
        want = sum(
            forecast.states[0, h, 0, k]
            * np.concatenate(
                [
                    e.variable.mean(np.array([[k]]), np.array([0]))[0]
                    for e in model.emissions
                ]
            )
            for k in range(K)
        )
        np.testing.assert_allclose(forecast.mean[0, h], want, atol=1e-6)


def test_variational_forecast_uses_marginals() -> None:
    model = build(2, increments=1.0)
    data, _ = model.sample([5, 4], rng=np.random.default_rng(5))
    forecast = model.infer(data).forecast(2)
    assert forecast.states.shape == (2, 2, 2, K)
    np.testing.assert_allclose(forecast.states.sum(-1), 1.0, atol=1e-6)
    assert np.all(np.isfinite(forecast.mean))


@pytest.mark.parametrize("exact", [False, True])
def test_simulated_futures_follow_the_forecast(exact: bool) -> None:
    model = two_chain_generating_model() if exact else build(2, increments=1.2)
    model.exact = exact
    data, _ = model.sample([6, 6], rng=np.random.default_rng(6))
    inference = model.infer(data)
    sim = inference.simulate(2, n_samples=3000, rng=np.random.default_rng(0))
    assert isinstance(sim, Simulation)
    assert sim.data.shape == (2, 3000, 2, PB + PG)
    assert sim.states.shape == (2, 3000, 2, 2)
    forecast = inference.forecast(2)
    for chain in range(2):
        freq = np.stack(
            [(sim.states[:, :, 1, chain] == k).mean(axis=1) for k in range(K)], axis=-1
        )
        np.testing.assert_allclose(freq, forecast.states[:, 1, chain], atol=0.04)
    np.testing.assert_allclose(
        sim.data[:, :, 1, :PB].mean(axis=1), forecast.mean[:, 1, :PB], atol=0.04
    )


def test_covariates_for_the_future_are_used_and_validated() -> None:
    rng = np.random.default_rng(0)
    model = covariate_model()
    w_right = np.zeros((1, K, 1))
    w_right[:, :, 0] = 3.0
    model.transition.param = (
        model.transition.param[0] - 1.0,
        w_right,
        model.transition.param[2],
    )
    cov_i = rng.normal(size=(4, 1))
    cov_t = [rng.normal(size=(6, 1)) for _ in range(4)]
    data, _ = model.sample(
        [6] * 4, covariates_initial=cov_i, covariates_transition=cov_t, rng=rng
    )
    inference = model.infer(data, covariates_initial=cov_i, covariates_transition=cov_t)
    low = inference.forecast(3, [np.full((3, 1), -3.0)] * 4)
    high = inference.forecast(3, [np.full((3, 1), 3.0)] * 4)
    states = np.arange(K)
    assert np.all(
        (high.states[:, 2, 0] * states).sum(-1) > (low.states[:, 2, 0] * states).sum(-1)
    )
    sim = inference.simulate(2, 2, [np.zeros((2, 1))] * 4, rng=rng)
    assert sim.data.shape[:3] == (4, 2, 2)
    with pytest.raises(ValueError, match="covariates_future"):
        inference.forecast(3, [np.zeros((2, 1))] * 4)
    with pytest.raises(ValueError, match="covariates_future"):
        inference.forecast(3, [np.zeros((3, 1))])


def test_argument_validation() -> None:
    model = exact_model(1)
    data, _ = model.sample([4], rng=np.random.default_rng(0))
    inference = model.infer(data)
    with pytest.raises(ValueError, match="horizon"):
        inference.forecast(0)
    with pytest.raises(ValueError, match="n_samples"):
        inference.simulate(1, n_samples=0)


def test_variational_reconstruction_has_the_right_shape_and_range() -> None:
    model = build(2, increments=1.0)
    data, _ = model.sample([5, 3], rng=np.random.default_rng(7))
    reconstructed = model.infer(data).reconstruct()
    assert [r.shape for r in reconstructed] == [(5, PB + PG), (3, PB + PG)]
    assert all(np.all((r[:, :PB] > 0) & (r[:, :PB] < 1)) for r in reconstructed)
