import numpy as np
import pytest

from fhmm.distributions import ConditionalCategorical
from fhmm.optimization.hidden import CategoricalMStep
from fhmm.parametrizations import band_mask, initial_simple, transition_simple
from fhmm.penalties import Penalty, l2

C, K = 2, 3


def initial_variable() -> ConditionalCategorical:
    return ConditionalCategorical(
        (np.zeros((C, 1, K)),),
        initial_simple,
        support_size=K,
        dimension=C,
        dep_dim=1,
        name="pi",
    )


def transition_variable(mask: np.ndarray | None = None) -> ConditionalCategorical:
    hyper = {} if mask is None else {"mask": mask}
    return ConditionalCategorical(
        (np.zeros((C, K, K)),),
        transition_simple,
        support_size=K,
        dimension=C,
        dep_dim=K,
        name="p",
        **hyper,
    )


def test_initial_distribution_is_the_weighted_frequency() -> None:
    rng = np.random.default_rng(0)
    states = rng.integers(0, K, size=(200, C))
    expected = np.eye(K)[states][:, :, None, :]
    weight = rng.random(200)
    step = CategoricalMStep(initial_variable(), max_iter=200, tol=1e-10)
    step.fit(expected, None, np.zeros(200, dtype=int), weight, weight.sum())
    probs = np.asarray(step.variable.conditional_probs(None, [0]))[0, :, 0]
    for c in range(C):
        freq = (
            np.array([weight[states[:, c] == k].sum() for k in range(K)]) / weight.sum()
        )
        np.testing.assert_allclose(probs[c], freq, atol=1e-4)


def test_transition_respects_the_mask_and_the_counts() -> None:
    rng = np.random.default_rng(1)
    n = 400
    mask = band_mask(K, 1)
    before = rng.integers(0, K, size=(n, C))
    shift = rng.integers(-1, 2, size=(n, C))
    after = np.clip(before + shift, 0, K - 1)
    xi = np.zeros((n, C, K, K))
    for c in range(C):
        xi[np.arange(n), c, before[:, c], after[:, c]] = 1.0
    step = CategoricalMStep(transition_variable(mask), max_iter=300, tol=1e-10)
    step.fit(xi, None, np.zeros(n, dtype=int), np.ones(n), float(n))
    probs = np.asarray(step.variable.conditional_probs(None, [0]))[0]
    assert np.all(probs[:, mask == 0] < 1e-8)
    counts = xi.sum(axis=0)
    np.testing.assert_allclose(probs, counts / counts.sum(-1, keepdims=True), atol=1e-3)


def test_objective_at_given_parameters_and_penalty() -> None:
    expected = np.full((4, C, 1, K), 1 / K)
    index = np.zeros(4, dtype=int)
    plain = CategoricalMStep(initial_variable())
    base = plain.objective(expected, None, index, np.ones(4), 4.0)
    assert base == pytest.approx(C * np.log(K), rel=1e-6)
    penalized = CategoricalMStep(
        initial_variable(),
        penalty=lambda params: Penalty(params, smooth=[l2]),
        lmbda=0.5,
    )
    theta = np.ones(C * K)
    value = penalized.objective(expected, None, index, np.ones(4), 4.0, theta=theta)
    assert value == pytest.approx(C * np.log(K) + 0.5, rel=1e-6)


def test_nonnegative_bounds_and_validation() -> None:
    step = CategoricalMStep(initial_variable(), nonnegative=[True])
    assert step.bounds is not None
    assert np.all(step.bounds.lb == 0)
    with pytest.raises(ValueError, match="lmbda"):
        CategoricalMStep(initial_variable(), lmbda=-1.0)
    with pytest.raises(ValueError, match="no observation"):
        step.fit(np.zeros((2, C, 1, K)), None, np.zeros(2, dtype=int), np.zeros(2), 1.0)


def test_mask_change_rebuilds_compiled_functions() -> None:
    variable = transition_variable(band_mask(K, 1))
    step = CategoricalMStep(variable)
    xi = np.full((3, C, K, K), 0.1)
    index = np.zeros(3, dtype=int)
    first = step.objective(xi, None, index, np.ones(3), 3.0)
    variable.hyper_param = {"mask": np.ones((K, K))}
    assert step.objective(xi, None, index, np.ones(3), 3.0) != pytest.approx(first)
