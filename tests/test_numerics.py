from functools import reduce

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fhmm._numerics import (
    hvp,
    is_pos_def,
    kron_matvec,
    kron_probs,
    kron_vecmat,
    normalize_prob,
    normalize_prob_jnp,
    positive_part,
    softmax,
)

rng = np.random.default_rng(0)


def random_stochastic(*shape: int) -> np.ndarray:
    x = rng.random(shape)
    return x / x.sum(axis=-1, keepdims=True)


def test_softmax_sums_to_one_and_is_stable() -> None:
    p = softmax(jnp.array([[1000.0, 1001.0, 1002.0]]))
    np.testing.assert_allclose(p.sum(-1), 1.0, rtol=1e-6)
    assert np.all(np.isfinite(p))


def test_softmax_mask_zeroes_entries() -> None:
    p = softmax(jnp.array([0.0, 1.0, 2.0]), mask=jnp.array([1, 0, 1]))
    assert p[1] == 0
    np.testing.assert_allclose(p.sum(), 1.0, rtol=1e-6)


def test_positive_part() -> None:
    out = positive_part(jnp.array([-1.0, 0.0, 2.0]))
    np.testing.assert_array_equal(out, [0.0, 0.0, 2.0])


def test_normalize_prob_axis() -> None:
    a = rng.random((4, 5))
    out = normalize_prob(a, axis=1)
    np.testing.assert_allclose(out.sum(1), 1.0)
    np.testing.assert_allclose(out, a / a.sum(1, keepdims=True))


def test_normalize_prob_does_not_modify_input() -> None:
    a = np.zeros((2, 3))
    normalize_prob(a, axis=1)
    assert not a.any()


def test_normalize_prob_zero_slice_becomes_uniform() -> None:
    a = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 2.0]])
    out = normalize_prob(a, axis=1)
    np.testing.assert_allclose(out[0], 1 / 3)
    np.testing.assert_allclose(out[1], [0.25, 0.25, 0.5])


def test_normalize_prob_multiple_axes_and_norm_factor() -> None:
    a = rng.random((3, 2, 2))
    out, total = normalize_prob(a, axis=(1, 2), include_norm_factor=True, squeeze=True)
    np.testing.assert_allclose(out.sum((1, 2)), 1.0)
    np.testing.assert_allclose(total, a.sum((1, 2)))
    assert total.shape == (3,)


def test_normalize_prob_ignores_nan_in_total() -> None:
    out = normalize_prob(np.array([1.0, np.nan, 3.0]), axis=0)
    np.testing.assert_allclose(out[[0, 2]], [0.25, 0.75])


def test_normalize_prob_slice_index() -> None:
    a = np.array([[1.0, 1.0, 2.0, 6.0]])
    out = normalize_prob(a, axis=1, slice_index=[0, 2, 4])
    np.testing.assert_allclose(out, [[0.5, 0.5, 0.25, 0.75]])


def test_normalize_prob_slice_index_rejects_norm_factor() -> None:
    with pytest.raises(ValueError, match="cannot be used together"):
        normalize_prob(
            np.ones((1, 4)), axis=1, slice_index=[0, 4], include_norm_factor=True
        )


def test_normalize_prob_jax_backends_match_numpy() -> None:
    a = rng.random((4, 3, 2))
    expected = normalize_prob(a, axis=(1, 2))
    np.testing.assert_allclose(normalize_prob(a, axis=(1, 2), use_jnp=True), expected)
    jitted, total = normalize_prob_jnp(
        jnp.asarray(a), axis=(1, 2), include_norm_factor=True, squeeze=True
    )
    np.testing.assert_allclose(jitted, expected, rtol=1e-5)
    np.testing.assert_allclose(total, a.sum((1, 2)), rtol=1e-5)


@pytest.mark.parametrize(("n_chain", "n_state"), [(1, 3), (2, 3), (3, 2), (4, 2)])
def test_kron_matvec_matches_explicit_kron(n_chain: int, n_state: int) -> None:
    n = 3
    A = random_stochastic(n, n_chain, n_state, n_state)
    v = rng.random((n,) + (n_state,) * n_chain)
    out = kron_matvec(A, v)
    for i in range(n):
        big = reduce(np.kron, list(A[i]))
        np.testing.assert_allclose(out[i].reshape(-1), big @ v[i].reshape(-1))


@pytest.mark.parametrize(("n_chain", "n_state"), [(1, 3), (2, 3), (3, 2)])
def test_kron_vecmat_matches_explicit_kron(n_chain: int, n_state: int) -> None:
    n = 2
    A = random_stochastic(n, n_chain, n_state, n_state)
    v = rng.random((n,) + (n_state,) * n_chain)
    out = kron_vecmat(A, v)
    for i in range(n):
        big = reduce(np.kron, list(A[i]))
        np.testing.assert_allclose(out[i].reshape(-1), v[i].reshape(-1) @ big)


def test_kron_matvec_preserves_total_mass_for_stochastic_matrices() -> None:
    # Columns of A^T sum to one, so v^T kron(A) keeps the total mass of v.
    A = random_stochastic(2, 3, 2, 2)
    v = rng.random((2, 2, 2, 2))
    np.testing.assert_allclose(
        kron_vecmat(A, v).sum((1, 2, 3)), v.sum((1, 2, 3)), rtol=1e-12
    )


def test_kron_matvec_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError, match=r"shape \(n, C, K, K\)"):
        kron_matvec(np.ones((2, 2, 3)), np.ones((2, 3, 3)))
    with pytest.raises(ValueError, match=r"shape \(n, K, ..., K\)"):
        kron_matvec(np.ones((2, 2, 3, 3)), np.ones((2, 3)))


@pytest.mark.parametrize(("n_chain", "n_state"), [(1, 3), (2, 3), (3, 2)])
def test_kron_probs_matches_explicit_kron(n_chain: int, n_state: int) -> None:
    p = random_stochastic(4, n_chain, n_state)
    out = np.asarray(kron_probs(jnp.asarray(p)))
    assert out.shape == (4,) + (n_state,) * n_chain
    for i in range(4):
        expected = reduce(np.kron, list(p[i]))
        np.testing.assert_allclose(out[i].reshape(-1), expected, rtol=1e-5)
    np.testing.assert_allclose(out.sum(tuple(range(1, n_chain + 1))), 1.0, rtol=1e-5)


def test_hvp_matches_analytic_hessian() -> None:
    def f(x: jax.Array, scale: float) -> jax.Array:
        return scale * jnp.sum(x**3)

    x = jnp.array([1.0, 2.0, 3.0])
    t = jnp.array([1.0, -1.0, 0.5])
    out = hvp(jax.grad(f), x, t, 2.0)
    np.testing.assert_allclose(out, 12.0 * x * t)


def test_is_pos_def() -> None:
    assert is_pos_def(np.eye(3))
    assert not is_pos_def(np.array([[1.0, 2.0], [2.0, 1.0]]))  # indefinite
    assert not is_pos_def(np.array([[1.0, 2.0], [0.0, 1.0]]))  # not symmetric
