import numpy as np
import pytest

from fhmm.utils.data import (
    data_indexing,
    handle_covariates,
    hidden_state_index,
    lengths,
    reshape_data,
    row_selection,
    time_mask,
)

# Three sequences of lengths 3, 1, 2 with a single feature.
DATA = [[[10], [11], [12]], [[20]], [[30], [31]]]


def test_lengths() -> None:
    assert lengths(DATA) == [3, 1, 2]


def test_reshape_data_is_time_major() -> None:
    out = reshape_data(DATA, max_time=3, dim=1)
    np.testing.assert_array_equal(out.ravel(), [10, 20, 30, 11, 31, 12])


def test_reshape_data_multiple_features() -> None:
    data = [np.arange(6).reshape(3, 2), np.arange(2).reshape(1, 2) + 100]
    out = reshape_data(data, max_time=3, dim=2)
    np.testing.assert_array_equal(out, [[0, 1], [100, 101], [2, 3], [4, 5]])


def test_reshape_data_rejects_too_short_max_time() -> None:
    with pytest.raises(ValueError, match="max_time"):
        reshape_data(DATA, max_time=2, dim=1)


def test_data_indexing() -> None:
    split_time, sequence_index = data_indexing(DATA, max_time=3)
    np.testing.assert_array_equal(split_time, [0, 3, 5, 6])
    np.testing.assert_array_equal(sequence_index, [0, 1, 2, 0, 2, 0])


def test_data_indexing_matches_reshape_data_layout() -> None:
    flat = reshape_data(DATA, max_time=3, dim=1).ravel()
    _, sequence_index = data_indexing(DATA, max_time=3)
    # Row r belongs to sequence_index[r]: first observation of sequence 2 is 30.
    assert flat[2] == 30
    assert sequence_index[2] == 2


def test_time_mask() -> None:
    masks = time_mask([2, 0, 5], [3, 1, 2])
    np.testing.assert_array_equal(masks[0], [True, True, False])
    np.testing.assert_array_equal(masks[1], [False])
    np.testing.assert_array_equal(masks[2], [True, True])


def test_hidden_state_index() -> None:
    assert hidden_state_index(3, 4) == [0, 3, 6, 9, 12]
    assert hidden_state_index(5, 0) == [0]


SPLIT = [0, 3, 5, 6]
ENUM = np.array([0, 1, 2, 0, 2, 0])


def test_handle_covariates_initial_defaults_to_zeros() -> None:
    out = handle_covariates(0, SPLIT, ENUM)
    np.testing.assert_array_equal(out["covariates"], np.zeros(3))
    np.testing.assert_array_equal(out["index"], [0, 1, 2])


def test_handle_covariates_initial_given_and_repeated() -> None:
    out = handle_covariates(
        0, SPLIT, ENUM, covariates_initial=np.array([1.0, 2.0, 3.0]), repeat=2
    )
    np.testing.assert_array_equal(out["covariates"], [1, 1, 2, 2, 3, 3])
    np.testing.assert_array_equal(out["index"], [0, 0, 1, 1, 2, 2])


def test_handle_covariates_single_time_step_replaces_nan() -> None:
    cov = np.array([0.0, 0.0, 0.0, 5.0, np.nan, 7.0])
    out = handle_covariates(1, SPLIT, ENUM, covariates_transition=cov)
    np.testing.assert_array_equal(out["covariates"], [5.0, 0.0])
    np.testing.assert_array_equal(out["index"], [0, 2])


def test_handle_covariates_all_but_first() -> None:
    cov = np.arange(6.0)
    out = handle_covariates("all-1", SPLIT, ENUM, covariates_transition=cov)
    np.testing.assert_array_equal(out["covariates"], [3.0, 4.0, 5.0])
    np.testing.assert_array_equal(out["index"], [0, 2, 0])


def test_handle_covariates_transition_defaults_to_zeros() -> None:
    out = handle_covariates("all-1", SPLIT, ENUM)
    np.testing.assert_array_equal(out["covariates"], np.zeros(3))


def test_handle_covariates_rejects_unknown_string() -> None:
    with pytest.raises(ValueError, match="all-1"):
        handle_covariates("all", SPLIT, ENUM)


def test_row_selection_pads_to_few_sizes() -> None:
    sizes = set()
    for kept in range(1, 1000):
        weight = np.zeros(1000)
        weight[:kept] = 2.0
        rows, weights, count = row_selection(weight, 1000)
        assert count == kept
        np.testing.assert_array_equal(rows[:kept], np.arange(kept))
        np.testing.assert_array_equal(weights[:kept], 2.0)
        assert np.all(weights[kept:] == 0)
        assert np.all(rows[kept:] == 0)
        assert (
            len(rows) == 1000
            if 2 * kept >= 1000
            else kept <= len(rows) <= kept * 9 / 8 + 1
        )
        sizes.add(len(rows))
    assert len(sizes) < 100  # instead of 999 different shapes


def test_row_selection_without_padding_when_nothing_or_everything_is_selected() -> None:
    rows, weights, count = row_selection(None, 5)
    assert (list(rows), list(weights), count) == ([0, 1, 2, 3, 4], [1.0] * 5, 5)
    rows, weights, count = row_selection(np.zeros(4), 4)
    assert (len(rows), len(weights), count) == (0, 0, 0)
    with pytest.raises(ValueError, match="`weight` has"):
        row_selection(np.ones(3), 4)
