import itertools
from typing import Any

import numpy as np
import pytest

from fhmm.emissions.binary import BinaryEmission, normalize_class_weight
from fhmm.emissions.variables import ParametricBernoulli
from fhmm.parametrizations import (
    emission_monotone,
    emission_monotone_penalty,
    emission_simple,
)

rng = np.random.default_rng(1)
N, P, C, K = 24, 3, 2, 3
APPROXIMATIONS = ["tanh", "taylor", "exact"]


def make(
    n_chain: int = C,
    parametrization: Any = emission_monotone,
    intercepts: int = 1,
    **kwargs: Any,
) -> tuple[BinaryEmission, np.ndarray, np.ndarray]:
    if parametrization is emission_monotone:
        effects = rng.random((2, P, n_chain, K - 1)) * 0.8
    else:
        effects = rng.normal(size=(P, n_chain, K)) * 0.5
    param = (rng.normal(size=(intercepts, P)) * 0.3, effects)
    class_weight = kwargs.pop("class_weight", None)
    variable = ParametricBernoulli(
        param,
        parametrization,
        dep_dim=n_chain,
        dimension=P,
        class_weight=class_weight,
    )
    obs = (rng.random((N, P)) < 0.4).astype(float)
    gamma = rng.dirichlet(np.ones(K), size=(N, n_chain))
    return BinaryEmission(variable, **kwargs), obs, gamma


def brute_force_loss(
    emission: BinaryEmission,
    obs: np.ndarray,
    gamma: np.ndarray,
    index: np.ndarray | None = None,
) -> float:
    """Expected negative log-likelihood under independent chains, by enumeration."""
    total = 0.0
    n_chain = gamma.shape[1]
    for states in itertools.product(range(K), repeat=n_chain):
        prob = np.prod([gamma[:, c, s] for c, s in enumerate(states)], axis=0)
        condition = np.tile(states, (obs.shape[0], 1))
        total -= float(
            (prob * emission.variable.log_density(obs, condition, index)).sum()
        )
    return total


# ---------------------------------------------------------------- class weights


def test_normalize_class_weight() -> None:
    out = normalize_class_weight([1.0, 2.0, 4.0])
    assert out.shape == (2, 1, 3)
    np.testing.assert_array_equal(out[0, 0], [1, 2, 4])
    np.testing.assert_array_equal(out[1, 0], [1, 1, 1])
    out = normalize_class_weight([1.0, 2.0], [3.0, 1.0])
    np.testing.assert_allclose(out[1, 0], [3.0, 0.5])
    weights = np.array([2.0, 2.0])
    normalize_class_weight(weights)
    np.testing.assert_array_equal(weights, [2.0, 2.0])  # the input is not modified


def test_normalize_class_weight_validation() -> None:
    with pytest.raises(ValueError, match="same shape"):
        normalize_class_weight([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="positive"):
        normalize_class_weight([1.0, 0.0])


# ------------------------------------------------------------------ construction


def test_approximation_is_validated() -> None:
    emission, _, _ = make()
    assert emission.approximation == "tanh"
    emission.approximation = "taylor"
    assert emission.approximation == "taylor"
    with pytest.raises(ValueError, match="approximation"):
        emission.approximation = "laplace"  # type: ignore[assignment]


def test_observations_are_validated() -> None:
    emission, obs, gamma = make()
    with pytest.raises(ValueError, match="`obs` must have shape"):
        emission.objective(obs[:, :2], gamma)


# --------------------------------------------------------------------- objective


@pytest.mark.parametrize("n_chain", [1, 2, 3])
def test_exact_objective_is_the_expected_negative_loglik(n_chain: int) -> None:
    emission, obs, gamma = make(n_chain=n_chain, approximation="exact")
    expected = brute_force_loss(emission, obs, gamma) / obs.size
    assert emission.objective(obs, gamma) == pytest.approx(expected, rel=1e-4)


def test_exact_objective_with_class_weights_missing_values_and_patients() -> None:
    weight = normalize_class_weight([1.0, 2.0, 0.5], [3.0, 1.0, 1.5])
    emission, obs, gamma = make(
        approximation="exact", intercepts=4, class_weight=weight
    )
    obs[3, 1] = np.nan
    obs[5, :] = np.nan
    index = rng.integers(0, 4, size=N)
    n = np.sum(~np.isnan(obs))
    expected = brute_force_loss(emission, obs, gamma, index) / n
    assert emission.objective(obs, gamma, index=index) == pytest.approx(
        expected, rel=1e-4
    )


def test_observation_weights_multiply_the_loss() -> None:
    emission, obs, gamma = make(approximation="exact")
    weight = rng.random(N) + 0.5
    scaled = emission.objective(obs, gamma, weight=weight, n=1.0)
    per_row = [
        emission.objective(obs[i : i + 1], gamma[i : i + 1], n=1.0) for i in range(N)
    ]
    assert scaled == pytest.approx(float(np.dot(weight, per_row)), rel=1e-4)


@pytest.mark.parametrize("n_chain", [1, 2])
def test_tanh_is_a_lower_bound_on_the_loglik(n_chain: int) -> None:
    emission, obs, gamma = make(n_chain=n_chain)
    tanh = emission.objective(obs, gamma)
    emission.approximation = "exact"
    assert tanh >= emission.objective(obs, gamma)


def test_tanh_is_tight_for_known_states() -> None:
    emission, obs, _ = make()
    states = rng.integers(0, K, size=(N, C))
    gamma = np.eye(K)[states]  # (N, C, K) one-hot
    tanh = emission.objective(obs, gamma)
    emission.approximation = "exact"
    assert tanh == pytest.approx(emission.objective(obs, gamma), rel=1e-4)


def test_taylor_is_close_for_small_effects() -> None:
    emission, obs, gamma = make(approximation="taylor")
    taylor = emission.objective(obs, gamma)
    emission.approximation = "exact"
    assert taylor == pytest.approx(emission.objective(obs, gamma), rel=1e-2)


# ----------------------------------------------------------------------- E-step


def numerical_gradient(emission: BinaryEmission, obs: Any, gamma: Any) -> Any:
    out = np.zeros_like(gamma)
    eps = 1e-2
    for idx in np.ndindex(*gamma.shape):
        up, down = gamma.copy(), gamma.copy()
        up[idx] += eps
        down[idx] -= eps
        out[idx] = (
            emission.objective(obs, up, n=1.0) - emission.objective(obs, down, n=1.0)
        ) / (2 * eps)
    return out


@pytest.mark.parametrize("approximation", APPROXIMATIONS)
def test_logh_is_minus_the_gradient_of_the_loss_with_respect_to_gamma(
    approximation: str,
) -> None:
    emission, obs, gamma = make(approximation=approximation)
    obs[2, 1] = np.nan
    logh = emission.variational_logh(obs, gamma)
    assert logh.shape == (N, C, K)
    np.testing.assert_allclose(
        logh, -numerical_gradient(emission, obs, gamma), rtol=2e-2, atol=2e-3
    )


def test_exact_logh_is_the_expected_loglik_of_each_state_of_a_chain() -> None:
    emission, obs, gamma = make(approximation="exact")
    logh = emission.variational_logh(obs, gamma)
    for c, k in itertools.product(range(C), range(K)):
        expected = np.zeros(N)
        for other in range(K):  # the other chain (C = 2)
            states = (k, other) if c == 0 else (other, k)
            prob = gamma[:, 1 - c, other]
            expected += prob * emission.variable.log_density(
                obs, np.tile(states, (N, 1)), None
            )
        # equal up to a constant for each (row, chain)
        if k > 0:
            previous = np.zeros(N)
            for other in range(K):
                states = (0, other) if c == 0 else (other, 0)
                previous += gamma[:, 1 - c, other] * emission.variable.log_density(
                    obs, np.tile(states, (N, 1)), None
                )
            np.testing.assert_allclose(
                logh[:, c, k] - logh[:, c, 0], expected - previous, rtol=1e-3, atol=1e-4
            )


def test_logh_weights_and_patient_specific_intercepts() -> None:
    emission, obs, gamma = make(approximation="tanh", intercepts=3)
    index = rng.integers(0, 3, size=N)
    base = emission.variational_logh(obs, gamma, index=index)
    weight = rng.random(N) + 0.5
    weighted = emission.variational_logh(obs, gamma, index=index, weight=weight)
    np.testing.assert_allclose(weighted, base * weight[:, None, None], rtol=1e-4)


# ---------------------------------------------------------------- exact inference


def test_joint_loglik_matches_the_variable_density() -> None:
    weight = normalize_class_weight([1.0, 2.0, 0.5], [3.0, 1.0, 1.5])
    emission, obs, _ = make(intercepts=4, class_weight=weight)
    obs[3, 1] = np.nan
    index = rng.integers(0, 4, size=N)
    joint = emission.joint_loglik(obs, index=index)
    assert joint.shape == (N, K, K)
    for states in itertools.product(range(K), repeat=C):
        expected = emission.variable.log_density(obs, np.tile(states, (N, 1)), index)
        np.testing.assert_allclose(
            np.moveaxis(joint, 0, -1)[states], expected, atol=1e-5
        )
    weight_rows = rng.random(N)
    np.testing.assert_allclose(
        emission.joint_loglik(obs, index=index, weight=weight_rows),
        joint * weight_rows[:, None, None],
        atol=1e-5,
    )


def test_joint_loglik_single_chain() -> None:
    emission, obs, _ = make(n_chain=1)
    joint = emission.joint_loglik(obs)
    assert joint.shape == (N, K)


# ------------------------------------------------------------------------ M-step


@pytest.mark.parametrize("approximation", APPROXIMATIONS)
def test_fit_decreases_the_objective(approximation: str) -> None:
    emission, obs, gamma = make(
        approximation=approximation,
        penalty=emission_monotone_penalty,
        lmbda=0.05,
        nonnegative=(False, True),
    )
    previous = emission.objective(obs, gamma) + emission.group_penalty()
    for _ in range(5):
        emission.fit(obs, gamma)
        current = emission.objective(obs, gamma) + emission.group_penalty()
        assert current <= previous + 1e-5
        previous = current


def test_fit_reaches_a_stationary_point_of_the_exact_objective() -> None:
    emission, obs, gamma = make(
        n_chain=1,
        parametrization=emission_simple,
        approximation="exact",
        max_iter=400,
        tol=0.0,
    )
    before = emission.objective(obs, gamma)
    emission.fit(obs, gamma)
    assert emission.objective(obs, gamma) < before
    arrays, count = emission._prepare(obs, gamma, None, None)
    gradient = emission._functions()[1](emission._flat(), 0.0, count, *arrays)
    assert float(np.abs(gradient).max()) < 2e-3


def test_group_lasso_selects_a_direction_for_each_chain() -> None:
    emission, obs, gamma = make(
        n_chain=1,
        penalty=emission_monotone_penalty,
        lmbda=2.0,
        nonnegative=(False, True),
        max_iter=100,
        tol=0.0,
    )
    gamma = np.eye(K)[rng.integers(0, K, size=N)][:, None, :]
    # the first output increases with the state, the others carry no signal
    states = gamma[:, 0, :].argmax(axis=-1)
    obs = (rng.random((N, P)) < 0.1 + 0.4 * (states[:, None] * [1, 0, 0])).astype(float)
    emission.fit(obs, gamma)
    increase, decrease = emission.variable.param[1][:, :, 0, :]
    assert np.all(decrease[0] == 0)  # one direction per group
    assert np.all(np.minimum(np.abs(increase), np.abs(decrease)).max(axis=-1) == 0)


def test_fit_handles_missing_values_and_all_missing_rows() -> None:
    emission, obs, gamma = make()
    obs[0, :] = np.nan
    obs[4, 2] = np.nan
    nit = emission.fit(obs, gamma)
    assert nit > 0


def test_fit_updates_the_variable_version() -> None:
    emission, obs, gamma = make()
    version = emission.variable.version
    emission.fit(obs, gamma)
    assert emission.variable.version > version


def test_switching_the_approximation_changes_the_compiled_objective() -> None:
    emission, obs, gamma = make()
    tanh = emission.objective(obs, gamma)
    emission.approximation = "taylor"
    assert emission.objective(obs, gamma) != pytest.approx(tanh, rel=1e-6)


# ------------------------------------------------------- joint posterior (exact)


def correlated_joint(n_chain: int) -> np.ndarray:
    return rng.dirichlet(np.ones(K**n_chain), size=N).reshape(N, *[K] * n_chain)


@pytest.mark.parametrize("approximation", APPROXIMATIONS)
@pytest.mark.parametrize("n_chain", [1, 2, 3])
def test_joint_objective_is_the_expectation_under_the_joint_posterior(
    n_chain: int, approximation: str
) -> None:
    emission, obs, _ = make(n_chain=n_chain, approximation=approximation)
    joint = correlated_joint(n_chain)
    expected = 0.0
    for states in itertools.product(range(K), repeat=n_chain):
        condition = np.tile(states, (N, 1))
        density = emission.variable.log_density(obs, condition, None)
        expected -= float((np.moveaxis(joint, 0, -1)[states] * density).sum())
    value = emission.objective(obs, joint, joint=True)
    assert value == pytest.approx(expected / obs.size, rel=1e-4)


def test_joint_objective_reduces_to_the_marginal_one_for_independent_chains() -> None:
    emission, obs, gamma = make(approximation="exact")
    joint = np.einsum("nj,nk->njk", gamma[:, 0], gamma[:, 1])
    assert emission.objective(obs, joint, joint=True) == pytest.approx(
        emission.objective(obs, gamma), rel=1e-6
    )


def test_joint_weights_patients_and_missing_values() -> None:
    emission, obs, _ = make(intercepts=4)
    obs[2, 1] = np.nan
    index = rng.integers(0, 4, size=N)
    weight = rng.random(N) * (rng.random(N) > 0.3)
    joint = correlated_joint(C)
    expected = 0.0
    for states in itertools.product(range(K), repeat=C):
        density = emission.variable.log_density(obs, np.tile(states, (N, 1)), index)
        expected -= float((weight * np.moveaxis(joint, 0, -1)[states] * density).sum())
    n = float(np.sum(~np.isnan(obs[weight > 0])))
    value = emission.objective(obs, joint, index=index, weight=weight, joint=True, n=n)
    assert value == pytest.approx(expected / n, rel=1e-4)


def test_joint_fit_decreases_the_objective_and_checks_shapes() -> None:
    emission, obs, _ = make(nonnegative=(False, True))
    joint = correlated_joint(C)
    before = emission.objective(obs, joint, joint=True)
    emission.fit(obs, joint, joint=True)
    assert emission.objective(obs, joint, joint=True) < before
    with pytest.raises(ValueError, match="joint posterior must have shape"):
        emission.objective(obs, joint[:, :, :2], joint=True)
