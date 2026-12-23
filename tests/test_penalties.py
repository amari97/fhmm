import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fhmm.penalties import (
    NonSmoothBlock,
    NonSmoothTerm,
    Penalty,
    SmoothTerm,
    block_masks,
    block_penalty,
    l2,
    sum_penalties,
)
from fhmm.utils.numerics import flatten_params

rng = np.random.default_rng(0)
TEMPLATE = (np.zeros(3), np.zeros((2, 2)), np.zeros((1, 2, 2)))  # sizes 3, 4, 4


def random_params() -> tuple[np.ndarray, ...]:
    return tuple(rng.normal(size=b.shape) for b in TEMPLATE)


def test_flatten_params() -> None:
    params = random_params()
    flat = flatten_params(params)
    assert flat.shape == (11,)
    np.testing.assert_array_equal(flat[3:7], params[1].ravel())
    np.testing.assert_array_equal(flatten_params(params[1]), params[1].ravel())
    np.testing.assert_array_equal(flatten_params(jnp.ones((2, 2))), np.ones(4))


def test_l2_matches_definition() -> None:
    x = jnp.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(l2(x), (1 + 4 + 9) / 3)
    np.testing.assert_allclose(l2(x, 1.0), (0 + 1 + 4) / 3)


def test_block_masks_locate_blocks() -> None:
    masks, shapes = block_masks(TEMPLATE, [1, -1])
    assert shapes == [(2, 2), (1, 2, 2)]
    np.testing.assert_array_equal(np.flatnonzero(masks[0]), np.arange(3, 7))
    np.testing.assert_array_equal(np.flatnonzero(masks[1]), np.arange(7, 11))


def test_block_masks_rejects_out_of_range_block() -> None:
    with pytest.raises(IndexError):
        block_masks(TEMPLATE, [3])


def test_block_penalty_sums_selected_blocks_only() -> None:
    params = random_params()
    pen = block_penalty(TEMPLATE, l2, [0, 2])
    expected = np.mean(params[0] ** 2) + np.mean(params[2] ** 2)
    np.testing.assert_allclose(pen(jnp.asarray(flatten_params(params))), expected)


def test_block_penalty_forwards_extra_arguments() -> None:
    params = random_params()
    pen = block_penalty(TEMPLATE, l2, [1], 1.0)
    np.testing.assert_allclose(
        pen(jnp.asarray(flatten_params(params))), np.mean((params[1] - 1) ** 2)
    )


def test_block_penalty_is_differentiable_and_jittable() -> None:
    pen = jax.jit(block_penalty(TEMPLATE, l2, [1]))
    x = jnp.asarray(flatten_params(random_params()))
    grad = jax.grad(pen)(x)
    expected = np.zeros(11)
    expected[3:7] = 2 * np.asarray(x[3:7]) / 4
    np.testing.assert_allclose(grad, expected, rtol=1e-5, atol=1e-7)


def test_sum_penalties() -> None:
    f = sum_penalties([lambda x: x.sum(), lambda x: 2 * x.sum()])
    np.testing.assert_allclose(f(jnp.ones(4)), 12.0)
    np.testing.assert_allclose(sum_penalties([])(jnp.ones(4)), 0.0)


def test_empty_penalty_is_zero() -> None:
    pen = Penalty(TEMPLATE)
    assert pen.smooth(jnp.ones(11)) == 0
    assert pen.nonsmooth == []


def test_penalty_combines_smooth_terms_and_callables() -> None:
    x = jnp.asarray(flatten_params(random_params()))
    pen = Penalty(
        TEMPLATE,
        smooth=[SmoothTerm(l2, (0,)), SmoothTerm(l2, (1,), (1.0,)), lambda v: v.sum()],
    )
    expected = (
        block_penalty(TEMPLATE, l2, [0])(x)
        + block_penalty(TEMPLATE, l2, [1], 1.0)(x)
        + x.sum()
    )
    np.testing.assert_allclose(pen.smooth(x), expected, rtol=1e-6)


def test_penalty_nonsmooth_blocks() -> None:
    pen = Penalty(
        TEMPLATE,
        nonsmooth=[NonSmoothTerm("glasso", (-1,), -1), NonSmoothTerm("x", (0, 1), 0)],
    )
    assert [b.kind for b in pen.nonsmooth] == ["glasso", "x", "x"]
    last, first, second = pen.nonsmooth
    assert isinstance(last, NonSmoothBlock)
    assert last.shape == (1, 2, 2)
    assert last.axis == -1
    np.testing.assert_array_equal(np.flatnonzero(last.mask), np.arange(7, 11))
    assert first.shape == (3,)
    assert second.axis == 0
