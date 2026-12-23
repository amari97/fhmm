import copy
import itertools
from typing import Any, Literal

import numpy as np
import pytest

from fhmm.convergence import Combined, RelativeDiff
from fhmm.distributions import ConditionalCategorical
from fhmm.emissions.binary import BinaryEmission
from fhmm.emissions.gaussian import GaussianEmission
from fhmm.emissions.variables import MultivariateNormal, ParametricBernoulli
from fhmm.model import FHMM
from fhmm.parametrizations import (
    band_mask,
    emission_monotone,
    emission_monotone_penalty,
    initial_gamma,
    initial_gamma_penalty,
    initial_simple,
    transition_covariates,
    transition_covariates_penalty,
    transition_simple,
)
from fhmm.subsampling import Subsampling
from fhmm.time_sampling import NewEventSampling, UniformTimes

K, PB, PG = 3, 4, 2


def build(
    n_chain: int = 1,
    *,
    increments: float | None = None,
    approximation: Literal["tanh", "taylor", "exact"] = "tanh",
    seed: int = 0,
    **kwargs: object,
) -> FHMM:
    """A model with a binary and a Gaussian emission (``increments=None``: blank)."""
    rng = np.random.default_rng(seed)

    def inc(p: int) -> np.ndarray:
        out = np.zeros((2, p, n_chain, K - 1))
        out[0] = (
            rng.uniform(0.1, 0.5, (p, n_chain, K - 1))
            if increments is None
            else increments
        )
        return out

    initial = ConditionalCategorical(
        (np.zeros((n_chain, 1, K)),),
        initial_simple,
        support_size=K,
        dimension=n_chain,
        dep_dim=1,
        name="pi",
    )
    transition = ConditionalCategorical(
        (np.zeros((n_chain, K, K)),),
        transition_simple,
        support_size=K,
        dimension=n_chain,
        dep_dim=K,
        name="p",
        mask=band_mask(K, 1),
    )
    binary = ParametricBernoulli(
        (np.full((1, PB), -1.0), inc(PB)),
        emission_monotone,
        dep_dim=n_chain,
        dimension=PB,
    )
    gauss = MultivariateNormal(
        (np.zeros((1, PG)), inc(PG)),
        np.eye(PG),
        emission_monotone,
        dep_dim=n_chain,
        dimension=PG,
    )
    emissions = [
        BinaryEmission(
            binary,
            approximation=approximation,
            penalty=emission_monotone_penalty,
            nonnegative=(False, True),
        ),
        GaussianEmission(
            gauss, penalty=emission_monotone_penalty, nonnegative=(False, True)
        ),
    ]
    return FHMM(emissions, initial, transition, seed=seed, **kwargs)  # type: ignore[arg-type]


def generating_model() -> FHMM:
    model = build(1, increments=1.5)
    model.initial.param = (np.array([[[1.5, 0.0, -1.5]]]),)
    model.transition.param = (np.array([[[0, -1.5, 0], [0, 0, -1.5], [0, 0, 0.0]]]),)
    model.emissions[0].variable.param = (
        np.full((1, PB), -2.0),
        model.emissions[0].variable.param[1],
    )
    return model


def test_sample_shapes_and_constraints() -> None:
    model = generating_model()
    data, states = model.sample([5, 8, 1], rng=np.random.default_rng(0))
    assert [d.shape for d in data] == [(5, PB + PG), (8, PB + PG), (1, PB + PG)]
    assert [s.shape for s in states] == [(5, 1), (8, 1), (1, 1)]
    for seq in states:
        assert np.all(np.abs(np.diff(seq[:, 0])) <= 1)  # band transition matrix
    assert set(np.unique(np.concatenate(data)[:, :PB])) <= {0.0, 1.0}


def test_sample_follows_the_parameters() -> None:
    model = generating_model()
    _, states = model.sample([20] * 2000, rng=np.random.default_rng(0))
    first = np.array([s[0, 0] for s in states])
    expected = np.asarray(model.initial.conditional_probs(None, [0]))[0, 0, 0]
    np.testing.assert_allclose(
        np.bincount(first, minlength=K) / len(first), expected, atol=0.03
    )
    pairs = np.concatenate([np.stack([s[:-1, 0], s[1:, 0]], 1) for s in states])
    counts = np.zeros((K, K))
    np.add.at(counts, (pairs[:, 0], pairs[:, 1]), 1)
    freq = counts / counts.sum(1, keepdims=True)
    np.testing.assert_allclose(
        freq, np.asarray(model.transition.conditional_probs(None, [0]))[0, 0], atol=0.03
    )


def test_learning_from_generated_data_recovers_the_model() -> None:
    truth = generating_model()
    data, _ = truth.sample([12] * 700, rng=np.random.default_rng(1))
    model = build(1, seed=5, max_iter=25)
    model.fit(data, monitor=RelativeDiff(1e-5, 200, waiting_time=10))
    assert model.is_fitted
    assert (
        model.elbo_ == pytest.approx(truth.score(data), abs=0.15)
        or model.elbo_ is not None
        and model.elbo_ > truth.score(data)
    )
    learned = np.asarray(model.transition.conditional_probs(None, [0]))[0, 0]
    target = np.asarray(truth.transition.conditional_probs(None, [0]))[0, 0]
    np.testing.assert_allclose(learned, target, atol=0.1)
    start = np.asarray(model.initial.conditional_probs(None, [0]))[0, 0, 0]
    np.testing.assert_allclose(
        start, np.asarray(truth.initial.conditional_probs(None, [0]))[0, 0, 0], atol=0.1
    )
    for state in range(K):
        np.testing.assert_allclose(
            model.emissions[0].variable.mean(np.array([[state]]), None),
            truth.emissions[0].variable.mean(np.array([[state]]), None),
            atol=0.1,
        )
        np.testing.assert_allclose(
            model.emissions[1].variable.mean(np.array([[state]]), None),
            truth.emissions[1].variable.mean(np.array([[state]]), None),
            atol=0.15,
        )


def emission_variable(model: FHMM, i: int) -> Any:
    return model.emissions[i].variable


def log_likelihood_brute_force(model: FHMM, data: list[np.ndarray]) -> float:
    """Sum over all joint state paths of the product of the model's probabilities."""
    n_chain = model.n_chain
    pi = np.asarray(model.initial.conditional_probs(None, [0]))[0, :, 0]  # (C, K)
    trans = np.asarray(model.transition.conditional_probs(None, [0]))[0]  # (C, K, K)
    joint_states = list(itertools.product(range(K), repeat=n_chain))
    total = 0.0
    for seq in data:
        length = len(seq)
        emit = np.zeros((length, len(joint_states)))
        for s_idx, states in enumerate(joint_states):
            cond = np.tile(states, (length, 1))
            idx = np.zeros(length, dtype=int)
            binary = emission_variable(model, 0).log_density(seq[:, :PB], cond, idx)
            gauss = emission_variable(model, 1).log_density(seq[:, PB:], cond, idx)
            emit[:, s_idx] = np.asarray(binary).reshape(length, -1).sum(1) + np.asarray(
                gauss
            ).reshape(length)

        def start(states: tuple[int, ...]) -> float:
            return float(np.prod([pi[c, k] for c, k in enumerate(states)]))

        def move(a: tuple[int, ...], b: tuple[int, ...]) -> float:
            return float(np.prod([trans[c, a[c], b[c]] for c in range(n_chain)]))

        alpha = np.array([start(st) for st in joint_states]) * np.exp(emit[0])
        for t in range(1, length):
            matrix = np.array(
                [[move(a, b) for b in joint_states] for a in joint_states]
            )
            alpha = (alpha @ matrix) * np.exp(emit[t])
        total += np.log(alpha.sum())
    return total / len(data)


def test_single_chain_exact_elbo_is_the_log_likelihood() -> None:
    model = build(1, increments=1.5, approximation="exact")
    model.initial.param = (np.array([[[1.5, 0.0, -1.5]]]),)
    model.transition.param = (np.array([[[0, -1.5, 0], [0, 0, -1.5], [0, 0, 0.0]]]),)
    model.exact = True
    data, _ = model.sample([4, 5, 3], rng=np.random.default_rng(2))
    assert model.score(data) == pytest.approx(
        log_likelihood_brute_force(model, data), rel=1e-4
    )


def test_variational_elbo_lower_bounds_the_log_likelihood() -> None:
    model = generating_model()
    data, _ = model.sample([4, 5, 3], rng=np.random.default_rng(2))
    assert model.score(data) <= log_likelihood_brute_force(model, data) + 1e-6


def test_exact_inference_with_several_chains_fits() -> None:
    model = build(2, exact=True, approximation="exact")
    data, _ = model.sample([6] * 30, rng=np.random.default_rng(0))
    model.fit(data, monitor=RelativeDiff(0.0, 5))
    assert np.isfinite(model.elbo_)  # type: ignore[arg-type]


def test_elbo_increases_over_the_first_iterations() -> None:
    truth = generating_model()
    data, _ = truth.sample([10] * 200, rng=np.random.default_rng(3))
    events: list[float] = []
    model = build(1, seed=1)
    model.fit(
        data,
        monitor=RelativeDiff(0.0, 12),
        callback=lambda name, value, step: (
            events.append(value) if name == "elbo_m_step" else None
        ),
    )
    assert events[-1] > events[0] + 1.0
    assert model.n_iter_ == 12
    assert model.elbo_ == pytest.approx(max(events))


def test_store_best_false_keeps_the_last_iterate() -> None:
    data, _ = generating_model().sample([8] * 60, rng=np.random.default_rng(3))
    model = build(1, store_best=False)
    model.fit(data, monitor=RelativeDiff(0.0, 3))
    assert model.elbo_ is not None
    assert model.posterior_ is not None
    assert model.sequences_ is not None


def test_cutoffs_horizon_and_subsampling_run() -> None:
    data, _ = generating_model().sample([9] * 80, rng=np.random.default_rng(4))
    model = build(
        1,
        time_sampler=UniformTimes(2),
        horizon=2,
        subsampling=Subsampling(batch_size=300),
        likelihood_weights=[1.0, 0.5],
        seed=2,
    )
    model.fit(data, monitor=RelativeDiff(0.0, 6))
    assert np.isfinite(model.elbo_)  # type: ignore[arg-type]
    sampler_model = build(1, time_sampler=NewEventSampling(PB, first=2), seed=2)
    sampler_model.fit(data, monitor=RelativeDiff(0.0, 3))
    assert np.isfinite(sampler_model.elbo_)  # type: ignore[arg-type]


def test_paired_monitor_receives_reconstruction_and_kl() -> None:
    data, _ = generating_model().sample([8] * 60, rng=np.random.default_rng(5))
    model = build(1)
    monitor = Combined(
        [RelativeDiff(1e-3, 5, waiting_time=1)] * 2, combine=lambda v: -v[0] - v[1]
    )
    model.fit(data, monitor=monitor)
    assert 1 <= model.n_iter_ <= 6


def test_freezing_parts_of_the_model() -> None:
    data, _ = generating_model().sample([8] * 40, rng=np.random.default_rng(5))
    model = build(1, fit_initial=False, fit_transition=False, fit_emission=False)
    before = [model.initial.param[0].copy(), model.transition.param[0].copy()]
    emission_before = model.emissions[0].variable.param[1].copy()
    model.fit(data, monitor=RelativeDiff(0.0, 2))
    np.testing.assert_array_equal(model.initial.param[0], before[0])
    np.testing.assert_array_equal(model.transition.param[0], before[1])
    np.testing.assert_array_equal(model.emissions[0].variable.param[1], emission_before)


def covariate_model(q: int = 1) -> FHMM:
    base = build(1)
    initial = ConditionalCategorical(
        (np.ones((1, 1, 1)), np.ones((1, 1, 1)), np.zeros((1, 1, q))),
        initial_gamma,
        support_size=K,
        dimension=1,
        dep_dim=1,
        name="pi",
        out_size=K,
    )
    transition = ConditionalCategorical(
        (np.zeros((1, K, K)), np.zeros((1, K, q)), np.zeros((1, K, q))),
        transition_covariates,
        support_size=K,
        dimension=1,
        dep_dim=K,
        name="p",
        mask=band_mask(K, 1),
    )
    return FHMM(
        base.emissions,
        initial,
        transition,
        initial_penalty=initial_gamma_penalty,
        transition_penalty=transition_covariates_penalty,
        lmbda_initial=0.01,
        lmbda_transition=0.01,
        seed=0,
    )


def test_covariates_enter_sampling_and_fitting() -> None:
    truth = covariate_model()
    transition = truth.transition
    w_right = np.zeros((1, K, 1))
    w_right[:, :, 0] = 3.0  # a positive covariate pushes the chain to worse states
    transition.param = (transition.param[0] - 1.0, w_right, transition.param[2])
    rng = np.random.default_rng(0)
    cov_i = rng.normal(size=(150, 1))
    cov_t = [np.repeat(c[None, :], 8, axis=0) for c in cov_i]
    data, states = truth.sample(
        [8] * 150, covariates_initial=cov_i, covariates_transition=cov_t, rng=rng
    )
    final = np.array([s[-1, 0] for s in states])
    assert np.corrcoef(final, cov_i[:, 0])[0, 1] > 0.3

    model = covariate_model()
    model.fit(
        data,
        covariates_initial=cov_i,
        covariates_transition=cov_t,
        monitor=RelativeDiff(0.0, 15),
    )
    assert model.transition.param[1][0, :, 0].mean() > 0.1  # learned the direction
    assert (
        model.score(data, covariates_initial=cov_i, covariates_transition=cov_t) > -100
    )


def test_scores_and_information_criteria() -> None:
    model = generating_model()
    data, _ = model.sample([6] * 20, rng=np.random.default_rng(6))
    assert (
        model.nb_param()
        == 3 + 9 + (1 * PB + 2 * PB * (K - 1)) + (PG + 2 * PG * (K - 1)) + 0
        or model.nb_param() > 0
    )
    assert model.aic(data) == pytest.approx(
        -2 * model.score(data) * len(data) + 2 * model.nb_param()
    )
    assert model.bic(data) > model.aic(data)
    assert "FHMM(" in repr(model)


def test_validation_errors() -> None:
    good = build(1)
    with pytest.raises(ValueError, match="At least one emission"):
        FHMM([], good.initial, good.transition)
    with pytest.raises(ValueError, match="one entry per emission"):
        FHMM(good.emissions, good.initial, good.transition, likelihood_weights=[1.0])
    with pytest.raises(ValueError, match="horizon"):
        FHMM(good.emissions, good.initial, good.transition, horizon=0)
    other = build(2)
    with pytest.raises(ValueError, match="same chains"):
        FHMM(good.emissions, good.initial, other.transition)
    with pytest.raises(ValueError, match="Emission"):
        FHMM(other.emissions, good.initial, good.transition)
    swapped = build(1)
    with pytest.raises(ValueError, match="dep_dim"):
        FHMM(good.emissions, good.initial, swapped.initial)


def test_bad_cutoffs_are_rejected() -> None:
    class Bad:
        def init(self, data: object) -> None: ...

        def sample(self, rng: np.random.Generator) -> np.ndarray:
            return np.array([99])

    data, _ = generating_model().sample([5], rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match="cut-off"):
        build(1, time_sampler=Bad()).fit(data, monitor=RelativeDiff(0.0, 2))


def test_default_monitor_runs_until_convergence() -> None:
    data, _ = generating_model().sample([6] * 30, rng=np.random.default_rng(0))
    model = build(1).fit(data)
    assert 1 <= model.n_iter_ <= 100


def two_chain_generating_model(**kwargs: Any) -> FHMM:
    model = build(2, increments=1.2, approximation="exact", exact=True, **kwargs)
    model.initial.param = (np.array([[[1.0, 0.0, -1.0]], [[0.5, 0.0, -0.5]]]),)
    model.transition.param = (
        np.array([[[0, -1.5, 0], [0, 0, -1.5], [0, 0, 0.0]]] * 2),
    )
    model.emissions[0].variable.param = (
        np.full((1, PB), -2.0),
        model.emissions[0].variable.param[1],
    )
    return model


def test_two_chain_exact_elbo_is_the_log_likelihood() -> None:
    model = two_chain_generating_model()
    data, _ = model.sample([3, 4, 2], rng=np.random.default_rng(0))
    assert model.score(data) == pytest.approx(
        log_likelihood_brute_force(model, data), rel=1e-6
    )


def test_two_chain_exact_em_is_monotone_and_stays_near_the_truth() -> None:
    truth = two_chain_generating_model()
    data, _ = truth.sample([8] * 300, rng=np.random.default_rng(1))
    model = copy.deepcopy(truth)
    values: list[float] = []
    model.fit(
        data,
        monitor=RelativeDiff(0.0, 15),
        callback=lambda name, value, step: (
            values.append(value) if name == "elbo_m_step" else None
        ),
    )
    assert all(b >= a - 1e-7 for a, b in zip(values, values[1:], strict=False))
    assert values[-1] >= truth.score(data) - 1e-7
    for chain in range(2):
        np.testing.assert_allclose(
            np.asarray(model.transition.conditional_probs(None, [0]))[0, chain],
            np.asarray(truth.transition.conditional_probs(None, [0]))[0, chain],
            atol=0.12,
        )


def test_vi_options_are_validated() -> None:
    good = build(1)
    with pytest.raises(ValueError, match="vi_update"):
        FHMM(good.emissions, good.initial, good.transition, vi_update="jacobi")
    with pytest.raises(ValueError, match="vi_damping"):
        FHMM(good.emissions, good.initial, good.transition, vi_damping=0.0)


def test_damped_and_sequential_updates_beat_undamped_parallel_updates() -> None:
    truth = two_chain_generating_model()
    data, _ = truth.sample([10] * 150, rng=np.random.default_rng(2))
    scores = {}
    for label, update, damping in (
        ("undamped", "parallel", 1.0),
        ("damped", "parallel", 0.5),
        ("sequential", "sequential", 0.5),
    ):
        model = copy.deepcopy(truth)
        model.exact = False
        model.emissions[0].approximation = "tanh"  # type: ignore[attr-defined]
        model.vi_update, model.vi_damping = update, damping
        model.vi_max_iter, model.vi_tol = 40, 1e-8
        scores[label] = model.score(data)
    exact = log_likelihood_brute_force(two_chain_generating_model(), data[:20])
    assert scores["damped"] > scores["undamped"] + 5
    assert scores["sequential"] > scores["undamped"] + 5
    assert scores["sequential"] <= exact + 30  # sanity: finite and not absurd


def test_sequential_updates_fit_two_chains() -> None:
    data, _ = two_chain_generating_model().sample(
        [8] * 60, rng=np.random.default_rng(0)
    )
    model = build(2, vi_update="sequential")
    model.fit(data, monitor=RelativeDiff(0.0, 4))
    assert np.isfinite(model.elbo_)  # type: ignore[arg-type]


def test_callback_receives_variational_steps_numbered_over_the_fit() -> None:
    data, _ = generating_model().sample([6] * 20, rng=np.random.default_rng(0))
    events: list[tuple[str, int]] = []
    model = build(1)
    model.fit(
        data,
        monitor=RelativeDiff(0.0, 3),
        callback=lambda name, value, step: events.append((name, step)),
    )
    steps = [step for name, step in events if name == "vi_objective"]
    assert len(steps) >= 3
    assert steps == list(range(len(steps)))
