from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fhmm.parametrizations import band_mask as package_band_mask
from fhmm.parametrizations import (
    emission_monotone,
    emission_monotone_penalty,
    emission_simple,
    initial_gamma,
    initial_gamma_penalty,
    initial_simple,
    transition_covariates,
    transition_covariates_penalty,
    transition_simple,
)
from fhmm.utils.numerics import flatten_params

rng = np.random.default_rng(0)
C, K, Q, P = 3, 4, 5, 2  # chains, states, covariates, output dimensions


def band_mask(width: int = 1) -> np.ndarray:
    """Allowed transitions: up to `width` steps worse, last state absorbing."""
    i = np.arange(K)
    mask = ((i[None, :] >= i[:, None]) & (i[None, :] - i[:, None] <= width)).astype(
        float
    )
    mask[-1] = 0
    mask[-1, -1] = 1
    return mask


# ---------------------------------------------------------------- initial distribution


def test_initial_simple_is_softmax() -> None:
    logits = rng.normal(size=(C, 1, K))
    out = initial_simple(None, None, (logits,), None)
    assert out.shape == (C, 1, K)
    np.testing.assert_allclose(out.sum(-1), 1.0, rtol=1e-6)
    np.testing.assert_allclose(
        out, np.exp(logits) / np.exp(logits).sum(-1, keepdims=True), rtol=1e-5
    )


def test_initial_gamma_matches_gamma_formula() -> None:
    alpha_0, beta = rng.random((C, 1, 1)) + 1, rng.random((C, 1, 1)) + 0.5
    w = rng.normal(size=(C, 1, Q))
    x = rng.random(Q)
    out = np.asarray(initial_gamma(x, None, (alpha_0, beta, w), None, out_size=K))
    alpha = alpha_0[:, 0, 0] + w[:, 0] @ x
    i = np.arange(1, K + 1)
    for c in range(C):
        expected = i ** (alpha[c] - 1) * np.exp(-beta[c, 0, 0] * i)
        np.testing.assert_allclose(out[c, 0], expected / expected.sum(), rtol=1e-5)


def test_initial_gamma_accepts_flat_and_column_covariates() -> None:
    param = (np.ones((C, 1, 1)), np.ones((C, 1, 1)), rng.normal(size=(C, 1, Q)))
    x = rng.random(Q)
    flat = initial_gamma(x, None, param, None, out_size=K)
    column = initial_gamma(x.reshape(-1, 1), None, param, None, out_size=K)
    assert flat.shape == (C, 1, K)
    np.testing.assert_allclose(flat, column)


def test_initial_gamma_larger_alpha_shifts_mass_to_higher_states() -> None:
    def mean_state(alpha: float) -> float:
        param = (np.full((1, 1, 1), alpha), np.ones((1, 1, 1)), np.zeros((1, 1, 1)))
        p = np.asarray(initial_gamma(np.zeros(1), None, param, None, out_size=K))
        return float((p[0, 0] * np.arange(K)).sum())

    assert mean_state(0.5) < mean_state(3.0)


def test_initial_gamma_penalty_matches_gaussian_priors() -> None:
    template = (np.ones((C, 1, 1)), np.ones((C, 1, 1)), np.zeros((C, 1, Q)))
    alpha_0, beta, w = (rng.normal(size=t.shape) for t in template)
    x = jnp.asarray(flatten_params((alpha_0, beta, w)))
    expected = np.mean((alpha_0 - 1) ** 2) + np.mean((beta - 1) ** 2) + np.mean(w**2)
    np.testing.assert_allclose(
        initial_gamma_penalty(template).smooth(x), expected, rtol=1e-5
    )


def test_initial_parametrizations_reject_wrong_number_of_blocks() -> None:
    with pytest.raises(ValueError, match="1 parameter block"):
        initial_simple(None, None, (1, 2), None)
    with pytest.raises(ValueError, match="3 parameter blocks"):
        initial_gamma(np.zeros(1), None, (1,), None, out_size=K)


# ------------------------------------------------------------------ transition matrix


def test_transition_simple_respects_mask() -> None:
    logits = rng.normal(size=(C, K, K))
    mask = band_mask()
    out = np.asarray(transition_simple(None, None, (logits,), None, mask=mask))
    np.testing.assert_allclose(out.sum(-1), 1.0, rtol=1e-6)
    assert np.all(out[:, mask == 0] == 0)
    np.testing.assert_allclose(out[:, -1, -1], 1.0)


def test_transition_covariates_without_effect_equals_simple() -> None:
    alpha = rng.normal(size=(C, K, K))
    zeros = np.zeros((C, K, Q))
    mask = band_mask(2)
    with_cov = transition_covariates(
        rng.random(Q), None, (alpha, zeros, zeros), None, mask=mask
    )
    simple = transition_simple(None, None, (alpha,), None, mask=mask)
    np.testing.assert_allclose(with_cov, simple, rtol=1e-6)


def test_transition_covariates_effect_direction() -> None:
    alpha = np.zeros((C, K, K))
    w_right = np.zeros((C, K, 1))
    w_left = np.zeros((C, K, 1))
    w_right[:, 1] = 2.0  # a positive covariate pushes state 1 towards worse states
    full = np.ones((K, K))
    base = np.asarray(
        transition_covariates(
            np.ones(1), None, (alpha, w_right * 0, w_left), None, mask=full
        )
    )
    out = np.asarray(
        transition_covariates(
            np.ones(1), None, (alpha, w_right, w_left), None, mask=full
        )
    )
    np.testing.assert_allclose(out.sum(-1), 1.0, rtol=1e-6)
    # from state 1: more mass on states 2, 3 (worse), less on 0, 1
    assert np.all(out[:, 1, 2:] > base[:, 1, 2:])
    assert np.all(out[:, 1, :2] < base[:, 1, :2])
    # other states are unaffected
    np.testing.assert_allclose(out[:, [0, 2, 3]], base[:, [0, 2, 3]])


def test_transition_covariates_penalty_targets_covariate_weights_only() -> None:
    template = (np.zeros((C, K, K)), np.zeros((C, K, Q)), np.zeros((C, K, Q)))
    alpha, w_right, w_left = (rng.normal(size=t.shape) for t in template)
    x = jnp.asarray(flatten_params((alpha, w_right, w_left)))
    expected = np.mean(w_right**2) + np.mean(w_left**2)
    np.testing.assert_allclose(
        transition_covariates_penalty(template).smooth(x), expected, rtol=1e-5
    )


# ------------------------------------------------------------------------- emission


def test_emission_simple_shapes_and_first_chain_intercept() -> None:
    intercept = rng.normal(size=(1, P))
    effects = rng.normal(size=(P, C, K))
    out = np.asarray(emission_simple((intercept, effects), None, P, C))
    assert out.shape == (1, P, C * K)
    grid = out.reshape(P, C, K)
    np.testing.assert_allclose(grid[:, 0], effects[:, 0] + intercept[0][:, None])
    np.testing.assert_allclose(grid[:, 1:], effects[:, 1:])
    no_intercept = emission_simple((intercept, effects), None, P, C, no_intercept=True)
    np.testing.assert_allclose(no_intercept, effects.reshape(P, -1))


def test_emission_monotone_is_cumulative_sum_of_increments() -> None:
    increments = rng.random((2, P, C, K - 1))
    out = np.asarray(
        emission_monotone((np.zeros((1, P)), increments), None, P, C, no_intercept=True)
    ).reshape(P, C, K)
    diff = increments[0] - increments[1]
    np.testing.assert_allclose(out[..., 0], 0.0)
    np.testing.assert_allclose(np.diff(out, axis=-1), diff, rtol=1e-5, atol=1e-7)


def test_emission_monotone_directions() -> None:
    inc = rng.random((P, C, K - 1))
    zeros = np.zeros_like(inc)
    up = np.asarray(
        emission_monotone((np.zeros(P), np.stack([inc, zeros])), None, P, C)
    ).reshape(P, C, K)
    down = np.asarray(
        emission_monotone((np.zeros(P), np.stack([zeros, inc])), None, P, C)
    ).reshape(P, C, K)
    assert np.all(np.diff(up, axis=-1) >= 0)
    assert np.all(np.diff(down, axis=-1) <= 0)


def test_emission_monotone_accepts_unsplit_increments() -> None:
    inc = rng.normal(size=(1, P, C, K - 1))
    out = emission_monotone((np.zeros((1, P)), inc), None, P, C, no_intercept=True)
    cumulative = np.cumsum(np.concatenate([np.zeros((P, C, 1)), inc[0]], -1), -1)
    np.testing.assert_allclose(out, cumulative.reshape(P, -1), rtol=1e-5)


def test_emission_monotone_intercept_on_first_chain_only() -> None:
    intercept = np.array([[1.0, -2.0]])
    inc = np.zeros((2, P, C, K - 1))
    out = np.asarray(emission_monotone((intercept, inc), None, P, C)).reshape(P, C, K)
    np.testing.assert_allclose(out[:, 0], intercept.T * np.ones((P, K)))
    np.testing.assert_allclose(out[:, 1:], 0.0)


def test_emission_parametrizations_are_differentiable() -> None:
    def loss(inc: jax.Array) -> jax.Array:
        return emission_monotone((np.zeros((1, P)), inc), None, P, C).sum()

    grad = jax.grad(loss)(jnp.ones((2, P, C, K - 1)))
    assert grad.shape == (2, P, C, K - 1)
    np.testing.assert_allclose(grad[0], -grad[1])


def test_emission_monotone_penalty_is_group_lasso_on_increments() -> None:
    template = (np.zeros((1, P)), np.zeros((2, P, C, K - 1)))
    pen = emission_monotone_penalty(template)
    assert pen.smooth(jnp.ones(P + 2 * P * C * (K - 1))) == 0
    (block,) = pen.nonsmooth
    assert block.kind == "glasso"
    assert block.axis == -1
    assert block.shape == (2, P, C, K - 1)


def test_emission_parametrizations_reject_wrong_number_of_blocks() -> None:
    with pytest.raises(ValueError, match="2 parameter blocks"):
        emission_simple((np.zeros(P),), None, P, C)
    with pytest.raises(ValueError, match="2 parameter blocks"):
        emission_monotone((np.zeros(P),), None, P, C)


def test_transition_parametrizations_reject_wrong_number_of_blocks() -> None:
    with pytest.raises(ValueError, match="1 parameter block"):
        transition_simple(None, None, (1, 2), None)
    with pytest.raises(ValueError, match="3 parameter blocks"):
        transition_covariates(np.zeros(1), None, (1,), None)


@pytest.mark.parametrize("func", [emission_simple, emission_monotone])
def test_emission_patient_specific_intercepts(func: Callable[..., jax.Array]) -> None:
    n_patients = 6
    intercepts = rng.normal(size=(n_patients, P))
    params = (
        rng.normal(size=(P, C, K))
        if func is emission_simple
        else (rng.random((2, P, C, K - 1)))
    )
    index = np.array([4, 0, 0, 5])
    out = np.asarray(func((intercepts, params), index, P, C))
    assert out.shape == (len(index), P, C * K)
    shared = [
        np.asarray(func((intercepts[i][None], params), None, P, C))[0] for i in index
    ]
    np.testing.assert_allclose(out, np.stack(shared), rtol=1e-5, atol=1e-7)
    # the effects alone do not depend on the patient
    only_effects = func((intercepts, params), index, P, C, no_intercept=True)
    assert only_effects.shape == (P, C * K)


def test_emission_patient_specific_intercept_requires_index() -> None:
    mu = (rng.normal(size=(6, P)), rng.normal(size=(P, C, K)))
    with pytest.raises(ValueError, match="index"):
        emission_simple(mu, None, P, C)


def test_package_band_mask() -> None:
    np.testing.assert_array_equal(
        package_band_mask(3, 1), [[1, 1, 0], [1, 1, 1], [0, 1, 1]]
    )
    np.testing.assert_array_equal(package_band_mask(3, 0), np.eye(3))
    with pytest.raises(ValueError, match="bandwidth"):
        package_band_mask(3, -1)


def test_emission_monotone_free_increments_with_two_outputs_are_not_split() -> None:
    # A leading axis of size 2 (here P = 2) is not an increase/decrease pair.
    inc = rng.normal(size=(P, C, K - 1))
    out = emission_monotone((np.zeros((1, P)), inc), None, P, C, no_intercept=True)
    cumulative = np.cumsum(np.concatenate([np.zeros((P, C, 1)), inc], -1), -1)
    np.testing.assert_allclose(out, cumulative.reshape(P, -1), rtol=1e-5)
    flat = emission_monotone(
        (np.zeros((1, P)), inc.reshape(-1)), None, P, C, no_intercept=True
    )
    np.testing.assert_allclose(flat, out, rtol=1e-6)


def test_emission_monotone_rejects_increments_of_the_wrong_size() -> None:
    with pytest.raises(ValueError, match="must hold p \\* C"):
        emission_monotone((np.zeros((1, P)), np.zeros(P * C + 1)), None, P, C)
