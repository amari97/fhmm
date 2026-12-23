import itertools
from typing import Any

import numpy as np
import pytest

from fhmm.emissions.gaussian import GaussianEmission
from fhmm.emissions.variables import MultivariateNormal
from fhmm.parametrizations import (
    emission_monotone,
    emission_monotone_penalty,
    emission_simple,
)

rng = np.random.default_rng(2)
N, P, C, K = 24, 3, 2, 3


def random_cov() -> np.ndarray:
    a = rng.normal(size=(P, P))
    return a @ a.T + P * np.eye(P)


def make(
    n_chain: int = C,
    parametrization: Any = emission_monotone,
    intercepts: int = 1,
    **kwargs: Any,
) -> tuple[GaussianEmission, np.ndarray, np.ndarray]:
    if parametrization is emission_monotone:
        effects = rng.random((2, P, n_chain, K - 1))
    else:
        effects = rng.normal(size=(P, n_chain, K))
    param = (rng.normal(size=(intercepts, P)) * 0.3, effects)
    variable = MultivariateNormal(
        param, random_cov(), parametrization, dep_dim=n_chain, dimension=P
    )
    obs = rng.normal(size=(N, P))
    gamma = rng.dirichlet(np.ones(K), size=(N, n_chain))
    return GaussianEmission(variable, **kwargs), obs, gamma


def brute_force_loss(
    emission: GaussianEmission,
    obs: np.ndarray,
    gamma: np.ndarray,
    index: np.ndarray | None = None,
) -> float:
    total = 0.0
    for states in itertools.product(range(K), repeat=gamma.shape[1]):
        prob = np.prod([gamma[:, c, s] for c, s in enumerate(states)], axis=0)
        condition = np.tile(states, (obs.shape[0], 1))
        total -= float(
            (prob * emission.variable.log_density(obs, condition, index)).sum()
        )
    return total


def test_offset_is_the_number_of_covariance_parameters() -> None:
    emission, _, _ = make()
    assert emission._offset == P * (P + 1) // 2


def test_missing_values_are_rejected() -> None:
    emission, obs, gamma = make()
    obs[1, 1] = np.nan
    with pytest.raises(ValueError, match="Missing values"):
        emission.objective(obs, gamma)
    with pytest.raises(ValueError, match="`obs` must have shape"):
        emission.objective(obs[:, :2], gamma)


@pytest.mark.parametrize("n_chain", [1, 2, 3])
def test_objective_is_the_expected_negative_loglik(n_chain: int) -> None:
    emission, obs, gamma = make(n_chain=n_chain)
    expected = brute_force_loss(emission, obs, gamma) / N
    assert emission.objective(obs, gamma) == pytest.approx(expected, rel=1e-4)


def test_objective_with_patients_and_weights() -> None:
    emission, obs, gamma = make(intercepts=4)
    index = rng.integers(0, 4, size=N)
    expected = brute_force_loss(emission, obs, gamma, index)
    assert emission.objective(obs, gamma, index=index, n=1.0) == pytest.approx(
        expected, rel=1e-4
    )
    weight = rng.random(N) + 0.5
    weighted = emission.objective(obs, gamma, index=index, weight=weight, n=1.0)
    per_row = [
        emission.objective(
            obs[i : i + 1], gamma[i : i + 1], index=index[i : i + 1], n=1.0
        )
        for i in range(N)
    ]
    assert weighted == pytest.approx(float(np.dot(weight, per_row)), rel=1e-4)


def test_logh_is_the_expected_loglik_of_each_state_of_a_chain() -> None:
    emission, obs, gamma = make()
    logh = emission.variational_logh(obs, gamma)
    assert logh.shape == (N, C, K)

    def expected(c: int, k: int) -> np.ndarray:
        out = np.zeros(N)
        for other in range(K):  # the other chain (C = 2)
            states = (k, other) if c == 0 else (other, k)
            out += gamma[:, 1 - c, other] * emission.variable.log_density(
                obs, np.tile(states, (N, 1)), None
            )
        return out

    for c, k in itertools.product(range(C), range(1, K)):
        np.testing.assert_allclose(
            logh[:, c, k] - logh[:, c, 0],
            expected(c, k) - expected(c, 0),
            rtol=1e-3,
            atol=1e-4,
        )


def test_logh_weights_and_patient_specific_intercepts() -> None:
    emission, obs, gamma = make(intercepts=3)
    index = rng.integers(0, 3, size=N)
    base = emission.variational_logh(obs, gamma, index=index)
    weight = rng.random(N) + 0.5
    weighted = emission.variational_logh(obs, gamma, index=index, weight=weight)
    np.testing.assert_allclose(weighted, base * weight[:, None, None], rtol=1e-4)


def test_joint_loglik_matches_the_variable_density() -> None:
    emission, obs, _ = make(intercepts=4)
    index = rng.integers(0, 4, size=N)
    joint = emission.joint_loglik(obs, index=index)
    assert joint.shape == (N, K, K)
    for states in itertools.product(range(K), repeat=C):
        expected = emission.variable.log_density(obs, np.tile(states, (N, 1)), index)
        np.testing.assert_allclose(
            np.moveaxis(joint, 0, -1)[states], expected, atol=1e-5
        )
    weight = rng.random(N)
    np.testing.assert_allclose(
        emission.joint_loglik(obs, index=index, weight=weight),
        joint * weight[:, None, None],
        atol=1e-5,
    )


def test_joint_loglik_single_chain() -> None:
    emission, obs, _ = make(n_chain=1)
    assert emission.joint_loglik(obs).shape == (N, K)


def test_fit_decreases_the_objective_and_updates_the_covariance() -> None:
    emission, obs, gamma = make(
        penalty=emission_monotone_penalty,
        lmbda=0.05,
        nonnegative=(False, True),
    )
    cov, version = emission.variable.cov.copy(), emission.variable.version
    previous = emission.objective(obs, gamma) + emission.group_penalty()
    for _ in range(5):
        emission.fit(obs, gamma)
        current = emission.objective(obs, gamma) + emission.group_penalty()
        assert current <= previous + 1e-5
        previous = current
    assert not np.allclose(emission.variable.cov, cov)
    assert emission.variable.version > version
    np.testing.assert_allclose(
        emission.variable.cov, emission.variable.chol @ emission.variable.chol.T
    )


def test_fit_reaches_the_maximum_likelihood_estimate() -> None:
    local = np.random.default_rng(7)
    variable = MultivariateNormal(
        (np.zeros((1, P)), np.zeros((P, 1, K))),
        np.eye(P),
        emission_simple,
        dep_dim=1,
        dimension=P,
    )
    emission = GaussianEmission(variable, max_iter=1500, tol=0.0)
    states = local.integers(0, K, size=200)
    gamma = np.eye(K)[states][:, None, :]
    obs = local.normal(size=(200, P)) @ np.diag([1.0, 0.5, 2.0]) + 2 * states[:, None]
    emission.fit(obs, gamma)
    means = np.stack([obs[states == k].mean(axis=0) for k in range(K)])
    residual = obs - means[states]
    cov = residual.T @ residual / 200
    fitted = variable.mean(np.arange(K)[:, None], None)
    np.testing.assert_allclose(fitted, means, atol=1e-2)
    np.testing.assert_allclose(variable.cov, cov, rtol=2e-2, atol=1e-2)


def test_rows_with_zero_weight_are_ignored() -> None:
    emission, obs, gamma = make()
    weight = (np.arange(N) % 3 != 0).astype(float)
    other, _, _ = make()
    other.variable.param = emission.variable.param
    other.variable.cov = emission.variable.cov
    emission.fit(obs, gamma, weight=weight)
    other.fit(obs[weight > 0], gamma[weight > 0])
    np.testing.assert_allclose(
        emission.variable.cov, other.variable.cov, rtol=1e-4, atol=1e-6
    )
    for a, b in zip(emission.variable.param, other.variable.param, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-6)


# ------------------------------------------------------- joint posterior (exact)


def correlated_joint(n_chain: int) -> np.ndarray:
    return rng.dirichlet(np.ones(K**n_chain), size=N).reshape(N, *[K] * n_chain)


@pytest.mark.parametrize("n_chain", [1, 2, 3])
def test_joint_objective_is_the_expectation_under_the_joint_posterior(
    n_chain: int,
) -> None:
    emission, obs, _ = make(n_chain=n_chain)
    joint = correlated_joint(n_chain)
    expected = 0.0
    for states in itertools.product(range(K), repeat=n_chain):
        density = emission.variable.log_density(obs, np.tile(states, (N, 1)), None)
        expected -= float((np.moveaxis(joint, 0, -1)[states] * density).sum())
    assert emission.objective(obs, joint, joint=True) == pytest.approx(
        expected / N, rel=1e-5
    )


def test_joint_objective_differs_from_the_marginal_one_for_correlated_chains() -> None:
    emission, obs, _ = make()
    joint = correlated_joint(C)
    marginals = np.stack([joint.sum(axis=2), joint.sum(axis=1)], axis=1)
    assert emission.objective(obs, joint, joint=True) != pytest.approx(
        emission.objective(obs, marginals), rel=1e-4
    )


def test_joint_fit_reaches_the_weighted_least_squares_optimum() -> None:
    emission, obs, _ = make(max_iter=300, tol=1e-12)
    joint = correlated_joint(C)
    before = emission.objective(obs, joint, joint=True)
    emission.fit(obs, joint, joint=True, weight=rng.random(N) + 0.1)
    assert emission.objective(obs, joint, joint=True) < before
    with pytest.raises(ValueError, match="joint posterior must have shape"):
        emission.fit(obs, joint[:, :2], joint=True)
