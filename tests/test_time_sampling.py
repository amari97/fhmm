import numpy as np
import pytest

from fhmm.time_sampling import AllTimes, NewEventSampling, UniformTimes

DATA = [np.zeros((n, 3)) for n in (1, 2, 4, 9)]


def test_all_times_is_the_sequence_length() -> None:
    sampler = AllTimes()
    sampler.init(DATA)
    assert list(sampler.sample(np.random.default_rng(0))) == [1, 2, 4, 9]


def test_uniform_times_draws_from_first_on() -> None:
    sampler = UniformTimes(first=4)
    sampler.init(DATA)
    draws = np.array([sampler.sample(np.random.default_rng(s)) for s in range(200)])
    assert set(draws[:, 3]) == {4, 5, 6, 7, 8}
    # short sequences: one observation shown and one hidden, or the first of one
    assert set(draws[:, 0]) == {0}
    assert set(draws[:, 1]) == {0}
    assert set(draws[:, 2]) == {2}


def test_uniform_times_rejects_negative_first() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        UniformTimes(first=-1)


def test_new_event_sampling_prefers_new_events() -> None:
    obs = np.zeros((10, 2))
    obs[6:, 0] = 1  # a new event at time 6
    sampler = NewEventSampling(n_binary=2, first=4, floor=0.05)
    sampler.init([obs])
    prob = sampler.probabilities[0]
    assert prob.sum() == pytest.approx(1.0)
    assert prob[6] > 0.75
    assert prob[:4].sum() == 0
    assert prob[9] < 0.05  # the last time only has the floor probability
    assert sampler.sample(np.random.default_rng(0)).shape == (1,)


def test_new_event_sampling_without_events_and_short_sequences() -> None:
    sampler = NewEventSampling(n_binary=1, first=2, floor=0.0)
    sampler.init([np.zeros((6, 1)), np.zeros((1, 1))])
    first, second = sampler.probabilities
    assert first[4] == 1.0  # fallback: second to last time
    assert list(second) == [1.0]


def test_new_event_sampling_validates() -> None:
    with pytest.raises(ValueError, match="n_binary"):
        NewEventSampling(n_binary=0)
