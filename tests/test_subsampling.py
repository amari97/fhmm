import numpy as np
import pytest

from fhmm._subsampling import Subsampling, event_probability, subsample_weights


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


def test_subsampling_class_draws_weights() -> None:
    data = np.zeros((20, 2))
    weights = Subsampling(batch_size=5).draw(data, np.random.default_rng(0))
    assert weights.shape == (20,)
    assert (weights > 0).sum() == 5
    with pytest.raises(ValueError, match="batch_size"):
        Subsampling(batch_size=50).draw(data, np.random.default_rng(0))


def test_event_probability_favors_events() -> None:
    data = np.array([[0.0, 5], [1.0, 5], [np.nan, 5], [1.0, 5]])
    prob = event_probability(slice(0, 1))(data)
    assert prob.sum() == pytest.approx(1.0)
    assert prob[1] > prob[0]
    weights = Subsampling(2, event_probability(slice(0, 1))).draw(
        data, np.random.default_rng(0)
    )
    assert (weights > 0).sum() <= 2
