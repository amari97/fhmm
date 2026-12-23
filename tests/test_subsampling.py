import numpy as np

from fhmm._subsampling import subsample_weights


def test_uniform_weights() -> None:
    w = subsample_weights(100, 20, 5.0, np.random.default_rng(0))
    assert w.shape == (100,)
    assert (w > 0).sum() == 20
    np.testing.assert_array_equal(np.unique(w), [0.0, 5.0])
    assert w.sum() == 100  # unbiased estimate of the number of observations


def test_weighted_sampling_scales_by_probability() -> None:
    p = np.arange(1, 11, dtype=float)
    p /= p.sum()
    w = subsample_weights(10, 4, 2.0, np.random.default_rng(1), p=p)
    chosen = w > 0
    assert chosen.sum() == 4
    np.testing.assert_allclose(w[chosen], 2.0 * p[chosen])


def test_reproducible_with_seed() -> None:
    a = subsample_weights(50, 10, 1.0, np.random.default_rng(7))
    b = subsample_weights(50, 10, 1.0, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)
