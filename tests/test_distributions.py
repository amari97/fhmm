import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fhmm.distributions import ConditionalCategorical, ParametrizedVariable
from fhmm.parametrizations import (
    initial_simple,
    transition_covariates,
    transition_simple,
)

rng = np.random.default_rng(0)
C, K, Q = 3, 4, 2  # chains, states, covariates


def upper_mask() -> np.ndarray:
    return np.triu(np.ones((K, K)))


# ------------------------------------------------------------ ParametrizedVariable


def test_param_is_a_tuple_of_float64_arrays() -> None:
    var = ParametrizedVariable([[1, 2], [3, 4]])
    assert isinstance(var.param, tuple)
    assert len(var.param) == 1
    assert var.param[0].dtype == np.float64
    var.param = (np.zeros(3), np.ones((2, 2)))
    assert var.shapes == [(3,), (2, 2)]


def test_param_is_copied() -> None:
    a = np.zeros(3)
    var = ParametrizedVariable(a)
    a[0] = 5
    assert var.param[0][0] == 0


@pytest.mark.parametrize("use_jnp", [False, True])
def test_flatten_reshape_round_trip(use_jnp: bool) -> None:
    blocks = (rng.normal(size=(2, 3)), rng.normal(size=4), rng.normal(size=(1, 2, 2)))
    var = ParametrizedVariable(blocks)
    flat = var.flatten_param()
    assert flat.shape == (var.nb_param(),) == (14,)
    out = var.reshape_param(jnp.asarray(flat) if use_jnp else flat, use_jnp=use_jnp)
    for got, want in zip(out, blocks, strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-6)


def test_single_block_reshape() -> None:
    var = ParametrizedVariable(np.zeros((2, 3)))
    (out,) = var.reshape_param(np.arange(6.0))
    np.testing.assert_array_equal(out, np.arange(6.0).reshape(2, 3))


def test_dimension_must_be_positive() -> None:
    with pytest.raises(ValueError, match="positive"):
        ParametrizedVariable(np.zeros(1), dimension=0)


# --------------------------------------------------------- ConditionalCategorical


def initial_variable() -> ConditionalCategorical:
    return ConditionalCategorical(
        (rng.normal(size=(C, 1, K)),),
        initial_simple,
        support_size=K,
        dimension=C,
        dep_dim=1,
        name="pi",
    )


def transition_variable() -> ConditionalCategorical:
    return ConditionalCategorical(
        (rng.normal(size=(C, K, K)),),
        transition_simple,
        support_size=K,
        dimension=C,
        dep_dim=K,
        name="p",
        mask=upper_mask(),
    )


def test_support_size_must_be_positive() -> None:
    with pytest.raises(ValueError, match="support"):
        ConditionalCategorical(
            np.zeros((1, 1, 1)), initial_simple, support_size=0, dimension=1
        )


def test_repr_mentions_shapes() -> None:
    assert "support_size=4" in repr(initial_variable())


def test_conditional_probs_batched_matches_function() -> None:
    var = transition_variable()
    n = 5
    out = var.conditional_probs(np.zeros((n, Q)), np.arange(n))
    assert out.shape == (n, C, K, K)
    expected = transition_simple(None, None, var.param, None, mask=upper_mask())
    for i in range(n):
        np.testing.assert_allclose(out[i], expected, rtol=1e-6)


def test_conditional_probs_uses_explicit_parameters() -> None:
    var = initial_variable()
    other = (np.zeros((C, 1, K)),)
    out = var.conditional_probs(np.zeros((2, 1)), np.arange(2), other)
    np.testing.assert_allclose(out, 1 / K, rtol=1e-6)


def test_conditional_probs_depends_on_covariates() -> None:
    param = (
        rng.normal(size=(C, K, K)),
        rng.normal(size=(C, K, Q)),
        rng.normal(size=(C, K, Q)),
    )
    var = ConditionalCategorical(
        param,
        transition_covariates,
        support_size=K,
        dimension=C,
        dep_dim=K,
        mask=np.ones((K, K)),
    )
    covariates = rng.random((3, Q))
    out = np.asarray(var.conditional_probs(covariates, np.arange(3)))
    for i in range(3):
        expected = transition_covariates(
            covariates[i], None, param, None, mask=np.ones((K, K))
        )
        np.testing.assert_allclose(out[i], expected, rtol=1e-5)
    assert not np.allclose(out[0], out[1])


def test_density_selects_condition_value_and_chains() -> None:
    var = transition_variable()
    n = 3
    table = np.asarray(var.conditional_probs(np.zeros((n, 1)), np.arange(n)))
    out = var.density(
        [1, 3], condition=[0, 2], dim_index=[2, 0], covariates=np.zeros((n, 1))
    )
    assert out.shape == (n, 2, 2, 2)
    np.testing.assert_allclose(out, table[:, [2, 0]][:, :, [0, 2]][..., [1, 3]])


def test_density_all_and_defaults() -> None:
    var = initial_variable()
    out = var.density("all", covariates=np.zeros((2, 1)))
    assert out.shape == (2, C, 1, K)
    np.testing.assert_allclose(out.sum(-1), 1.0, rtol=1e-6)
    # without covariates a single observation is evaluated
    assert var.density("all").shape == (1, C, 1, K)
    with pytest.raises(ValueError, match="eval_val"):
        var.density("some")
    with pytest.raises(ValueError, match="condition"):
        var.density(0, condition="some")


def test_log_density_reports_zero_probabilities_as_zero() -> None:
    var = transition_variable()  # upper-triangular mask: P[i, j] = 0 for j < i
    prob = var.density([0], condition=[3])  # probability of going from 3 to 0
    log = var.log_density([0], condition=[3])
    assert np.all(prob == 0)
    assert np.all(log == 0)
    ok = var.log_density([3], condition=[3])
    np.testing.assert_allclose(ok, 0.0, atol=1e-6)  # 3 -> 3 is certain
    some = var.log_density([1], condition=[0])
    np.testing.assert_allclose(some, np.log(var.density([1], condition=[0])), rtol=1e-5)


def test_density_jnp_matches_density_for_one_observation() -> None:
    var = transition_variable()
    eval_val, condition, dims = np.arange(K), np.array([1, 2]), np.array([0, 2])
    ref = var.density(eval_val, condition, dim_index=dims)[0]
    for log in (False, True):
        out = var.density_jnp(
            var.param, eval_val, condition, 0, dims, log=log, covariates=np.zeros(1)
        )
        want = var.density(eval_val, condition, dim_index=dims, log=log)[0]
        np.testing.assert_allclose(out, want, rtol=1e-5, atol=1e-7)
    assert ref.shape == (2, 2, K)


def test_density_jnp_is_differentiable_and_vmappable() -> None:
    var = initial_variable()
    eval_val, condition, dims = np.arange(K), np.array([0]), np.arange(C)

    def loss(param: tuple[jax.Array, ...]) -> jax.Array:
        return -var.density_jnp(
            param, eval_val, condition, 0, dims, log=True, covariates=jnp.zeros(1)
        ).sum()

    grad = jax.grad(loss)(tuple(jnp.asarray(p) for p in var.param))
    assert grad[0].shape == (C, 1, K)
    batched = jax.vmap(
        lambda c: var.density_jnp(var.param, eval_val, condition, 0, dims, covariates=c)
    )(jnp.zeros((5, 1)))
    assert batched.shape == (5, C, 1, K)


def test_sample_shape_and_range() -> None:
    var = initial_variable()
    out = var.sample(np.random.default_rng(0), None, np.arange(7))
    assert out.shape == (7, C)
    assert out.min() >= 0
    assert out.max() < K


def test_sample_matches_probabilities() -> None:
    var = initial_variable()
    n = 40_000
    draws = var.sample(np.random.default_rng(1), None, np.zeros(n, dtype=int))
    expected = np.asarray(var.conditional_probs(np.zeros((1, 1)), np.zeros(1)))[0, :, 0]
    for c in range(C):
        freq = np.bincount(draws[:, c], minlength=K) / n
        np.testing.assert_allclose(freq, expected[c], atol=0.01)


def test_sample_respects_condition_and_mask() -> None:
    var = transition_variable()
    n = 2000
    condition = np.full(n * C, 2)  # every chain currently in state 2
    draws = var.sample(np.random.default_rng(2), condition, np.zeros(n, dtype=int))
    assert draws.min() >= 2  # upper-triangular mask: cannot go back
    # an absorbing state stays put
    stay = var.sample(np.random.default_rng(3), np.full(n * C, K - 1), np.zeros(n, int))
    assert np.all(stay == K - 1)


def test_sample_accepts_legacy_random_state() -> None:
    var = initial_variable()
    out = var.sample(np.random.RandomState(0), None, np.arange(3))
    assert out.shape == (3, C)


def test_sample_is_reproducible() -> None:
    var = initial_variable()
    a = var.sample(np.random.default_rng(5), None, np.arange(10))
    b = var.sample(np.random.default_rng(5), None, np.arange(10))
    np.testing.assert_array_equal(a, b)


def test_density_jnp_without_covariates() -> None:
    var = initial_variable()
    out = var.density_jnp(var.param, np.arange(K), np.array([0]), 0, np.arange(C))
    np.testing.assert_allclose(out, var.density("all")[0], rtol=1e-6)


def test_changing_hyper_param_updates_every_code_path() -> None:
    var = ConditionalCategorical(
        (np.zeros((C, K, K)),),
        transition_simple,
        support_size=K,
        dimension=C,
        dep_dim=K,
        mask=np.ones((K, K)),
    )
    args = (np.arange(K), np.arange(K))
    assert var.hyper_param["mask"].all()
    full = np.asarray(
        var.density_jnp(var.param, *args, 0, np.arange(C), covariates=np.zeros(1))
    )
    assert full[0, 2, 0] == pytest.approx(1 / K)

    var.hyper_param = {"mask": upper_mask()}  # forbid transitions to a lower state
    jitted = var.density_jnp(var.param, *args, 0, np.arange(C), covariates=np.zeros(1))
    batched = var.conditional_probs(np.zeros((1, 1)), np.zeros(1))
    numpy_path = var.density(*args, covariates=np.zeros((1, 1)))
    for table in (np.asarray(jitted), np.asarray(batched)[0], numpy_path[0]):
        assert table[0, 2, 0] == 0  # 2 -> 0 is now impossible
        np.testing.assert_allclose(table.sum(-1), 1.0, rtol=1e-6)


def test_hyper_param_is_copied_on_assignment() -> None:
    hyper = {"mask": upper_mask()}
    var = transition_variable()
    var.hyper_param = hyper
    hyper["mask"] = np.ones((K, K))
    assert var.hyper_param["mask"][2, 0] == 0


def test_conditional_probs_single_matches_batched() -> None:
    var = transition_variable()
    single = var.conditional_probs_single(np.zeros(1), 0, var.param)
    batched = var.conditional_probs(np.zeros((1, 1)), np.zeros(1))[0]
    assert single.shape == (C, K, K)
    np.testing.assert_allclose(single, batched, rtol=1e-6)


def test_version_changes_with_parameters_and_hyper_parameters() -> None:
    var = ConditionalCategorical(
        (np.zeros((1, 2, 2)),),
        transition_simple,
        support_size=2,
        dimension=1,
        dep_dim=2,
    )
    start = var.version
    var.param = (np.ones((1, 2, 2)),)
    assert var.version == start + 1
    var.hyper_param = {"mask": np.ones((2, 2))}
    assert var.version == start + 2


def test_parameter_arrays_are_read_only() -> None:
    var = ConditionalCategorical(
        (np.zeros((1, 2, 2)),),
        transition_simple,
        support_size=2,
        dimension=1,
        dep_dim=2,
    )
    with pytest.raises(ValueError, match="read-only"):
        var.param[0][0, 0, 0] = 1.0
