"""Tests of the M-step machinery of `BaseEmission`, with a toy least-squares emission.

The toy emission also shows what a new emission has to implement.
"""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray

from fhmm.emissions.base import BaseEmission
from fhmm.emissions.variables import AdditiveMean
from fhmm.parametrizations import emission_monotone, emission_simple
from fhmm.penalties import NonSmoothTerm, Penalty, SmoothTerm, l2
from fhmm.utils.data import row_selection

rng = np.random.default_rng(0)
N, P, C, K = 30, 2, 1, 3


class LeastSquares(BaseEmission):
    """Gaussian outputs with identity covariance: loss = ||y - E[mean]||^2 / 2."""

    def _prepare(
        self,
        obs: ArrayLike,
        gamma: ArrayLike,
        index: ArrayLike | None,
        weight: ArrayLike | None,
        *,
        joint: bool = False,
    ) -> tuple[tuple[Any, ...], float]:
        assert not joint
        y = np.asarray(obs, dtype=float)
        post = self._check_gamma(gamma, y.shape[0])
        rows, w, count = row_selection(weight, y.shape[0])
        arrays = (
            y[rows],
            post[rows].reshape(len(rows), C * K),
            self._select_index(index, rows),
            w,
        )
        return arrays, float(count)

    def _sum_loss(self, theta: Any, *arrays: Any) -> Any:
        y, gamma, index, w = arrays
        eta = self.variable.reshape_to_linear_predictor(theta, index)
        mean = (eta * gamma[:, None, :]).sum(axis=-1)
        return jnp.sum(w[:, None] * (y - mean) ** 2) / 2

    def _flat(self) -> NDArray[np.float64]:
        return self.variable.flatten_param()

    def _load(self, theta: NDArray[np.float64]) -> None:
        self.variable.param = tuple(
            np.asarray(b) for b in self.variable.reshape_param(theta)
        )

    def variational_logh(self, obs: Any, gamma: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def joint_loglik(self, obs: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


def simple_variable(**kwargs: Any) -> AdditiveMean:
    param = (np.zeros((1, P)), np.zeros((P, C, K)))
    return AdditiveMean(param, emission_simple, dep_dim=C, dimension=P, **kwargs)


def monotone_variable(**kwargs: Any) -> AdditiveMean:
    param = (np.zeros((1, P)), np.full((2, P, C, K - 1), 0.5))
    return AdditiveMean(param, emission_monotone, dep_dim=C, dimension=P, **kwargs)


def data(one_hot: bool = True) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    states = rng.integers(0, K, size=N)
    gamma = np.eye(K)[states][:, None, :]
    if not one_hot:
        gamma = rng.dirichlet(np.ones(K), size=(N, C))
    obs = states[:, None] * np.array([1.0, -2.0]) + rng.normal(scale=0.1, size=(N, P))
    return obs, gamma


def group_penalty_spec(template: Any) -> Penalty:
    return Penalty(
        template,
        smooth=[SmoothTerm(l2, (0,))],
        nonsmooth=[NonSmoothTerm("glasso", (-1,), -1)],
    )


# ------------------------------------------------------------------ information


def test_information_and_repr() -> None:
    emission = LeastSquares(simple_variable())
    assert (emission.dimension, emission.n_chain, emission.n_states) == (P, C, K)
    assert emission.name == "mean"
    assert "LeastSquares" in repr(emission)


# ------------------------------------------------------------------- validation


def test_negative_strengths_are_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        LeastSquares(simple_variable(), lmbda=-1.0)
    with pytest.raises(ValueError, match="non-negative"):
        LeastSquares(simple_variable(), lmbda_l2=-1.0)


def test_unknown_penalty_kind_is_rejected() -> None:
    penalty = Penalty(
        (np.zeros((1, P)), np.zeros((P, C, K))),
        nonsmooth=[NonSmoothTerm("nuclear", (-1,), -1)],
    )
    with pytest.raises(ValueError, match="Unknown penalty kind"):
        LeastSquares(simple_variable(), penalty=penalty)


def test_nonnegative_needs_one_entry_per_block() -> None:
    with pytest.raises(ValueError, match="one flag per parameter block"):
        LeastSquares(simple_variable(), nonnegative=(True,))


def test_inputs_are_validated() -> None:
    emission = LeastSquares(simple_variable())
    obs, gamma = data()
    with pytest.raises(ValueError, match="`gamma` must have shape"):
        emission.fit(obs, gamma[:, :, :2])
    with pytest.raises(ValueError, match="`weight` has"):
        emission.fit(obs, gamma, weight=np.ones(N - 1))
    with pytest.raises(ValueError, match="no observation with positive weight"):
        emission.fit(obs, gamma, weight=np.zeros(N))


# ------------------------------------------------------------------------ fitting


def test_unpenalized_fit_recovers_the_state_means() -> None:
    obs, gamma = data()
    emission = LeastSquares(simple_variable(), max_iter=300, tol=0.0)
    before = emission.objective(obs, gamma)
    assert emission.fit(obs, gamma) == 300
    assert emission.objective(obs, gamma) < before
    states = gamma[:, 0, :].argmax(axis=-1)
    fitted = emission.variable.mean(states[:, None], None)
    for k in range(K):
        np.testing.assert_allclose(
            fitted[states == k].mean(axis=0), obs[states == k].mean(axis=0), atol=2e-3
        )


def test_objective_is_normalized_by_n() -> None:
    obs, gamma = data()
    emission = LeastSquares(simple_variable())
    base = emission.objective(obs, gamma)
    assert emission.objective(obs, gamma, n=2 * N) == pytest.approx(base / 2, rel=1e-5)


def test_smooth_penalty_enters_the_objective() -> None:
    obs, gamma = data()
    variable = simple_variable()
    variable.param = (np.ones((1, P)), np.zeros((P, C, K)))
    plain = LeastSquares(variable)
    penalized = LeastSquares(variable, penalty=group_penalty_spec, lmbda_l2=0.5)
    assert penalized.objective(obs, gamma) == pytest.approx(
        plain.objective(obs, gamma) + 0.5,
        rel=1e-5,  # mean square of the intercept
    )


def test_rows_with_zero_weight_are_ignored() -> None:
    obs, gamma = data()
    weight = (np.arange(N) % 2).astype(float)
    full = LeastSquares(simple_variable(), max_iter=200, tol=0.0)
    full.fit(obs, gamma, weight=weight)
    subset = LeastSquares(simple_variable(), max_iter=200, tol=0.0)
    subset.fit(obs[weight > 0], gamma[weight > 0])
    kept = weight > 0
    assert full.objective(obs, gamma, weight=weight) == pytest.approx(
        subset.objective(obs[kept], gamma[kept]), abs=1e-6
    )


def test_varying_row_selections_reuse_the_compiled_functions() -> None:
    n = 1000
    states = rng.integers(0, K, size=n)
    gamma = np.eye(K)[states][:, None, :]
    obs = states[:, None] * np.array([1.0, -2.0]) + rng.normal(size=(n, P))
    emission = LeastSquares(simple_variable(), max_iter=2, tol=0.0)
    for n_kept in range(500, 600, 10):  # 10 different numbers of selected rows
        weight = np.zeros(n)
        weight[:n_kept] = 1.0
        emission.fit(obs, gamma, weight=weight)
    objective: Any = emission._functions()[0]  # noqa: SLF001
    assert 0 < objective._cache_size() <= 3  # noqa: SLF001


def test_patient_specific_intercepts_are_fitted() -> None:
    variable = simple_variable()
    variable.param = (np.zeros((3, P)), np.zeros((P, C, K)))
    obs, gamma = data()
    index = rng.integers(0, 3, size=N)
    obs = obs + 5 * index[:, None]
    emission = LeastSquares(variable, max_iter=200, tol=0.0)
    emission.fit(obs, gamma, index=index)
    intercepts = emission.variable.intercept
    assert intercepts[2, 0] - intercepts[0, 0] == pytest.approx(10, abs=0.2)


# ---------------------------------------------------------------------- penalties


def test_group_lasso_zeroes_the_increments() -> None:
    obs, gamma = data()
    obs = rng.normal(scale=0.01, size=obs.shape)  # no effect of the states
    emission = LeastSquares(
        monotone_variable(),
        penalty=group_penalty_spec,
        lmbda=50.0,
        max_iter=50,
        tol=0.0,
        nonnegative=(False, True),
    )
    emission.fit(obs, gamma)
    assert np.all(emission.variable.param[1] == 0)


def test_group_penalty_value_and_proximal_operator() -> None:
    emission = LeastSquares(
        monotone_variable(), penalty=group_penalty_spec, lmbda=2.0, lmbda_l2=0.0
    )
    theta = np.concatenate(
        [np.zeros(P), np.arange(2 * P * C * (K - 1), dtype=float)]
    )  # intercept, then increments (2, P, C, K-1)
    groups = theta[P:].reshape(2, P, C, K - 1)
    norms = np.sqrt((groups**2).sum(axis=-1))
    assert emission.group_penalty(theta) == pytest.approx(
        2.0 / theta.size * norms.sum()
    )
    # prox: each group shrinks by step * lmbda / size in Euclidean norm
    step = 0.3
    out = emission._prox(theta, step)
    threshold = step * 2.0 / theta.size
    expected = (
        groups * np.maximum(0, 1 - threshold / np.maximum(norms, 1e-12))[..., None]
    )
    np.testing.assert_allclose(out[P:], expected.ravel())
    np.testing.assert_array_equal(out[:P], theta[:P])


def test_without_penalty_the_prox_is_the_identity_and_the_penalty_zero() -> None:
    emission = LeastSquares(simple_variable())
    theta = emission._flat()
    assert emission._prox(theta, 1.0) is theta
    assert emission.group_penalty() == 0.0


# ------------------------------------------------------------------- constraints


def test_nonnegative_coordinates_stay_in_the_box() -> None:
    obs, gamma = data()
    emission = LeastSquares(
        monotone_variable(),
        nonnegative=(False, True),
        max_value=0.7,
        max_iter=30,
        tol=0.0,
    )
    emission.fit(-obs, gamma)  # decreasing means push the increments negative
    increments = emission.variable.param[1]
    assert increments.min() >= 0
    assert increments.max() <= 0.7
    assert increments.max() == pytest.approx(0.7)  # the upper bound is active


def test_nonnegative_accepts_arrays_per_block() -> None:
    flags = (False, np.array([True, False]).reshape(2, 1, 1, 1))
    emission = LeastSquares(monotone_variable(), nonnegative=flags)
    assert emission.solver.lower is not None
    assert (emission.solver.lower == 0).sum() == P * C * (K - 1)


# ------------------------------------------------------------------- compilation


def scaled_parametrization(
    mu: Any, index: Any, dimension: int, dep_dim: int, no_intercept: bool, scale: float
) -> Any:
    return scale * emission_simple(mu, index, dimension, dep_dim, no_intercept)


def test_changing_hyper_param_rebuilds_the_compiled_functions() -> None:
    param = (np.ones((1, P)), np.ones((P, C, K)))
    variable = AdditiveMean(
        param, scaled_parametrization, dep_dim=C, dimension=P, scale=1.0
    )
    emission = LeastSquares(variable)
    obs, gamma = data()
    first = emission.objective(obs, gamma)
    variable.hyper_param = {"scale": 0.0}
    second = emission.objective(obs, gamma)
    assert second == pytest.approx(0.5 * (obs**2).sum() / N, rel=1e-5)
    assert second != pytest.approx(first)


def test_reset_clears_the_solver_state() -> None:
    obs, gamma = data()
    emission = LeastSquares(simple_variable(), max_iter=3)
    emission.fit(obs, gamma)
    assert emission.solver.L is not None
    emission.reset()
    assert emission.solver.L is None


def test_the_global_jax_precision_is_not_changed() -> None:
    obs, gamma = data()
    emission = LeastSquares(simple_variable(), max_iter=2)
    emission.fit(obs, gamma)
    emission.objective(obs, gamma)
    assert not jax.config.jax_enable_x64
    assert jnp.asarray(1.0).dtype == jnp.float32


def test_weights_must_match_the_observations() -> None:
    with pytest.raises(ValueError, match="`weight` has"):
        LeastSquares._weights(np.ones(3), 5)  # noqa: SLF001
    assert LeastSquares._weights(None, 4).shape == (4,)  # noqa: SLF001


def test_emissions_without_exact_inference_say_so() -> None:
    emission = LeastSquares(simple_variable())
    with pytest.raises(NotImplementedError, match="exact inference"):
        emission._sum_loss_joint(emission._flat())  # noqa: SLF001
