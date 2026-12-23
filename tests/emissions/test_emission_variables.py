import warnings
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fhmm.emissions.variables import (
    AdditiveMean,
    MultivariateNormal,
    ParametricBernoulli,
)
from fhmm.parametrizations import emission_monotone, emission_simple

rng = np.random.default_rng(0)
P, C, K = 3, 2, 4  # outputs, chains, states


def simple_param() -> tuple[np.ndarray, np.ndarray]:
    return rng.normal(size=(1, P)), rng.normal(size=(P, C, K))


def monotone_param() -> tuple[np.ndarray, np.ndarray]:
    return rng.normal(size=(1, P)), rng.random(size=(2, P, C, K - 1))


def additive(param: Any = None, **kwargs: Any) -> AdditiveMean:
    return AdditiveMean(
        simple_param() if param is None else param,
        emission_simple,
        dep_dim=C,
        dimension=P,
        **kwargs,
    )


# ---------------------------------------------------------------------- AdditiveMean


def test_requires_intercept_and_one_more_block() -> None:
    with pytest.raises(ValueError, match="intercept"):
        AdditiveMean(np.zeros((1, P)), emission_simple, dep_dim=C, dimension=P)


def test_linear_predictor_intercept_and_effects() -> None:
    intercept, effects = simple_param()
    var = additive((intercept, effects))
    out = var.linear_predictor(None)
    assert out.shape == (1, P, C * K)
    np.testing.assert_allclose(var.intercept, intercept)
    np.testing.assert_allclose(var.param_no_intercept, effects.reshape(P, -1))
    np.testing.assert_allclose(out, emission_simple((intercept, effects), None, P, C))


def test_mask_zeroes_effects() -> None:
    mask = np.ones((1, P, C * K))
    mask[..., :K] = 0  # chain 0 has no effect
    out = additive(mask=mask).linear_predictor(None)
    assert np.all(out[..., :K] == 0)
    assert np.any(out[..., K:] != 0)


def test_reshape_to_linear_predictor_is_differentiable() -> None:
    var = additive()
    flat = jnp.asarray(var.flatten_param())
    np.testing.assert_allclose(
        var.reshape_to_linear_predictor(flat, None),
        var.linear_predictor(None),
        rtol=1e-5,
    )
    grad = jax.grad(lambda x: var.reshape_to_linear_predictor(x, None).sum())(flat)
    assert grad.shape == flat.shape
    assert np.all(np.isfinite(grad))


def test_mean_sums_the_effects_of_the_hidden_states() -> None:
    intercept, effects = simple_param()
    var = additive((intercept, effects))
    condition = np.array([[0, 3], [2, 1], [1, 1]])
    out = var.mean(condition, None)
    expected = np.zeros((3, P))
    for i, (h0, h1) in enumerate(condition):
        expected[i] = effects[:, 0, h0] + effects[:, 1, h1] + intercept[0]
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)


def test_mean_with_patient_specific_intercepts_follows_the_index() -> None:
    intercepts = rng.normal(size=(6, P))
    effects = rng.normal(size=(P, C, K))
    var = additive((intercepts, effects))
    condition = np.array([[0, 3], [2, 1], [1, 1], [3, 3]])
    index = np.array([4, 0, 0, 5])
    out = var.mean(condition, index)
    for i, (h0, h1) in enumerate(condition):
        want = effects[:, 0, h0] + effects[:, 1, h1] + intercepts[index[i]]
        np.testing.assert_allclose(out[i], want, rtol=1e-5, atol=1e-6)


def test_link_function_is_applied() -> None:
    var = additive(link_func=np.exp)
    condition = np.zeros((2, C), dtype=int)
    np.testing.assert_allclose(
        var.mean(condition, None), np.exp(var.summed_predictor(condition, None))
    )


def test_changing_hyper_param_changes_the_parametrization() -> None:
    def scaled(
        mu: Any,
        index: Any,
        dimension: int,
        dep_dim: int,
        no_intercept: bool,
        scale: float,
    ) -> Any:
        return scale * emission_simple(mu, index, dimension, dep_dim, no_intercept)

    var = AdditiveMean(simple_param(), scaled, dep_dim=C, dimension=P, scale=1.0)
    base = var.linear_predictor(None)
    assert var.hyper_param == {"scale": 1.0}
    var.hyper_param = {"scale": 2.0}
    np.testing.assert_allclose(var.linear_predictor(None), 2 * base)


def test_hyper_param_change_bumps_both_counters() -> None:
    var = additive()
    version, hyper_version = var.version, var.hyper_version
    var.hyper_param = {}
    assert var.version == version + 1
    assert var.hyper_version == hyper_version + 1
    var.param = simple_param()  # parameters do not invalidate compiled functions
    assert var.hyper_version == hyper_version + 1


# ------------------------------------------------------------ ParametricBernoulli


def bernoulli(**kwargs: Any) -> ParametricBernoulli:
    return ParametricBernoulli(
        monotone_param(), emission_monotone, dep_dim=C, dimension=P, **kwargs
    )


def test_class_weight_defaults_and_validation() -> None:
    np.testing.assert_array_equal(bernoulli().class_weight, np.ones((2, 1, P)))
    with pytest.raises(ValueError, match="class_weight"):
        bernoulli(class_weight=np.ones((2, P)))


def test_bernoulli_mean_is_logistic_of_predictor() -> None:
    var = bernoulli()
    condition = rng.integers(0, K, size=(5, C))
    eta = var.summed_predictor(condition, None)
    np.testing.assert_allclose(
        var.mean(condition, None), 1 / (1 + np.exp(-eta)), rtol=1e-6
    )


def test_bernoulli_density_is_a_distribution() -> None:
    var = bernoulli()
    condition = rng.integers(0, K, size=(4, C))
    prob = var.mean(condition, None)
    for j in range(P):
        # marginalize the other outputs by looking at them one at a time
        single = ParametricBernoulli(
            (var.param[0][:, [j]], var.param[1][:, [j]]),
            emission_monotone,
            dep_dim=C,
            dimension=1,
        )
        p1 = single.density(np.ones((4, 1)), condition, None)
        p0 = single.density(np.zeros((4, 1)), condition, None)
        np.testing.assert_allclose(p1, prob[:, j], rtol=1e-6)
        np.testing.assert_allclose(p1 + p0, 1.0, rtol=1e-6)


def test_bernoulli_log_density_matches_manual_formula_with_weights() -> None:
    weights = np.stack(
        [rng.random((1, P)) + 0.5, rng.random((1, P)) + 0.5]
    )  # shape (2, 1, P)
    var = bernoulli(class_weight=weights)
    condition = rng.integers(0, K, size=(6, C))
    y = rng.integers(0, 2, size=(6, P)).astype(float)
    eta = var.summed_predictor(condition, None)
    p = 1 / (1 + np.exp(-eta))
    expected = (
        weights[0] * (weights[1] * y * np.log(p) + (1 - y) * np.log(1 - p))
    ).sum(axis=1)
    np.testing.assert_allclose(var.log_density(y, condition, None), expected, rtol=1e-6)


def test_bernoulli_log_density_matches_the_emission_likelihood_form() -> None:
    # The M-step uses obs * eta * a - log(1 + exp(eta)) * (1 - obs * (1 - a)).
    weights = np.stack([rng.random((1, P)) + 0.5, rng.random((1, P)) + 0.5])
    var = bernoulli(class_weight=weights)
    condition = rng.integers(0, K, size=(6, C))
    y = rng.integers(0, 2, size=(6, P)).astype(float)
    eta = var.summed_predictor(condition, None)
    a = weights[1]
    form = (y * eta * a - np.logaddexp(0, eta) * (1 - y * (1 - a))) * weights[0]
    np.testing.assert_allclose(
        var.log_density(y, condition, None), form.sum(axis=1), rtol=1e-6
    )


def test_bernoulli_missing_values_do_not_contribute() -> None:
    var = bernoulli()
    condition = rng.integers(0, K, size=(3, C))
    y = rng.integers(0, 2, size=(3, P)).astype(float)
    full = var.log_density(y, condition, None)
    y_missing = y.copy()
    y_missing[:, 0] = np.nan
    partial = var.log_density(y_missing, condition, None)
    eta0 = var.summed_predictor(condition, None)[:, 0]
    contribution = y[:, 0] * -np.logaddexp(0, -eta0) + (1 - y[:, 0]) * -np.logaddexp(
        0, eta0
    )
    np.testing.assert_allclose(full - partial, contribution, rtol=1e-6)


def test_bernoulli_log_density_is_stable_for_extreme_predictors() -> None:
    var = ParametricBernoulli(
        (np.full((1, 1), 800.0), np.zeros((1, 1, 2))),
        emission_monotone,
        dep_dim=1,
        dimension=1,
    )
    out = var.log_density(np.array([[0.0]]), np.zeros((1, 1), dtype=int), None)
    assert np.isfinite(out).all()
    assert out[0] == pytest.approx(-800.0)


def test_bernoulli_sample_matches_mean() -> None:
    var = bernoulli()
    condition = np.tile(rng.integers(0, K, size=(1, C)), (40_000, 1))
    draws = var.sample(np.random.default_rng(1), condition, None)
    assert draws.shape == (40_000, P)
    assert set(np.unique(draws)) <= {0, 1}
    np.testing.assert_allclose(
        draws.mean(axis=0), var.mean(condition[:1], None)[0], atol=0.01
    )


# ---------------------------------------------------------------- MultivariateNormal


def random_cov(p: int = P) -> np.ndarray:
    a = rng.normal(size=(p, p))
    return a @ a.T + p * np.eye(p)


def gaussian(cov: Any = None, **kwargs: Any) -> MultivariateNormal:
    return MultivariateNormal(
        monotone_param(),
        random_cov() if cov is None else cov,
        emission_monotone,
        dep_dim=C,
        dimension=P,
        **kwargs,
    )


def test_covariance_derived_quantities() -> None:
    cov = random_cov()
    var = gaussian(cov)
    np.testing.assert_allclose(var.cov, cov)
    np.testing.assert_allclose(var.chol @ var.chol.T, cov)
    np.testing.assert_allclose(var.inv_cov, np.linalg.inv(cov), rtol=1e-8)
    np.testing.assert_allclose(var.log_det, np.linalg.slogdet(cov)[1])
    np.testing.assert_allclose(var.det, np.linalg.det(cov))


def test_changing_the_covariance_bumps_the_version() -> None:
    var = gaussian()
    version = var.version
    var.cov = 2 * np.eye(P)
    assert var.version > version


def test_non_positive_definite_covariance_is_projected_with_a_warning() -> None:
    bad = np.array([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    with pytest.warns(UserWarning, match="positive definite"):
        var = gaussian(bad, epsilon=1e-3)
    assert np.linalg.eigvalsh(var.cov).min() >= 1e-3 - 1e-9


def test_valid_covariance_does_not_warn() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gaussian()


@pytest.mark.parametrize("use_jnp", [True, False])
def test_flatten_reshape_round_trip(use_jnp: bool) -> None:
    var = gaussian()
    flat = var.flatten_param()
    assert flat.shape == (var.nb_param(),)
    assert var.nb_param() == P * (P + 1) // 2 + P + 2 * P * C * (K - 1)
    chol, mu = var.reshape_param(
        jnp.asarray(flat) if use_jnp else flat, use_jnp=use_jnp
    )
    np.testing.assert_allclose(chol, var.chol, rtol=1e-5, atol=1e-7)
    for got, want in zip(mu, var.param, strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-6)


def test_flat_layout_is_log_diag_then_lower_then_mean() -> None:
    var = gaussian()
    flat = var.flatten_param()
    np.testing.assert_allclose(flat[:P], np.log(np.diag(var.chol)))
    np.testing.assert_allclose(flat[P : P + 3], var.chol[np.tril_indices(P, -1)])


def test_reshape_to_linear_predictor_returns_factor_and_effects() -> None:
    var = gaussian()
    flat = jnp.asarray(var.flatten_param())
    chol, eta = var.reshape_to_linear_predictor(flat, None)
    np.testing.assert_allclose(chol, var.chol, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(eta, var.linear_predictor(None), rtol=1e-5)


def reference_log_density(y: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> float:
    seen = ~np.isnan(y)
    d = (y - mean)[seen]
    sub = cov[np.ix_(seen, seen)]
    _, log_det = np.linalg.slogdet(sub)
    k = seen.sum()
    return float(-0.5 * (k * np.log(2 * np.pi) + log_det + d @ np.linalg.solve(sub, d)))


def test_log_density_matches_the_gaussian_formula() -> None:
    var = gaussian()
    condition = rng.integers(0, K, size=(5, C))
    y = rng.normal(size=(5, P))
    mean = var.mean(condition, None)
    out = var.log_density(y, condition, None)
    for i in range(5):
        np.testing.assert_allclose(
            out[i], reference_log_density(y[i], mean[i], var.cov), rtol=1e-9
        )
    np.testing.assert_allclose(var.density(y, condition, None), np.exp(out))


def test_log_density_marginalizes_missing_values() -> None:
    var = gaussian()
    condition = rng.integers(0, K, size=(4, C))
    y = rng.normal(size=(4, P))
    y[0, 1] = np.nan
    y[1, [0, 2]] = np.nan
    y[2] = np.nan  # nothing observed: probability one
    mean = var.mean(condition, None)
    out = var.log_density(y, condition, None)
    for i in range(4):
        np.testing.assert_allclose(
            out[i], reference_log_density(y[i], mean[i], var.cov), rtol=1e-9
        )
    assert out[2] == 0.0


def test_gaussian_sample_matches_mean_and_covariance() -> None:
    cov = random_cov()
    var = gaussian(cov)
    condition = np.tile(rng.integers(0, K, size=(1, C)), (60_000, 1))
    draws = var.sample(np.random.default_rng(2), condition, None)
    assert draws.shape == (60_000, P)
    np.testing.assert_allclose(
        draws.mean(axis=0), var.mean(condition[:1], None)[0], atol=0.05
    )
    np.testing.assert_allclose(np.cov(draws.T), cov, rtol=0.05, atol=0.1)


def test_setting_chol_updates_derived_quantities() -> None:
    var = gaussian()
    new_chol = np.linalg.cholesky(random_cov())
    var.chol = new_chol
    np.testing.assert_allclose(var.cov, new_chol @ new_chol.T)
    np.testing.assert_allclose(var.inv_cov, np.linalg.inv(var.cov), rtol=1e-8)


def test_intercept_of_patient_specific_variable_lists_every_patient() -> None:
    intercepts = rng.normal(size=(6, P))
    var = additive((intercepts, rng.normal(size=(P, C, K))))
    np.testing.assert_allclose(var.intercept, intercepts)
