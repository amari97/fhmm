"""Helpers for variable-length sequence data.

A dataset is a sequence of ``n`` observation sequences. Sequence ``i`` has ``len_i``
time steps and ``dim`` features per step. Internally, observations are stored
*time-major*: first all sequences observed at ``t = 0`` (in sequence order), then all
those observed at ``t = 1``, and so on. Sequences that have ended are skipped.
"""

from collections.abc import Iterable, Sequence, Sized
from typing import Any

import numpy as np
from numpy.typing import NDArray


def lengths(data: Iterable[Sized]) -> list[int]:
    """Return the number of time steps of each sequence."""
    return [len(obs) for obs in data]


def reshape_data(data: Sequence[Any], max_time: int, dim: int) -> NDArray[np.float64]:
    """Stack variable-length sequences into a time-major array.

    Args:
        data: ``n`` sequences, each of shape ``(len_i, dim)`` (or reshapeable to it).
        max_time: Upper bound on the sequence lengths.
        dim: Number of features per time step.

    Returns:
        Array of shape ``(sum_i len_i, dim)`` ordered by time, then by sequence.
    """
    seq_lengths = np.array(lengths(data), dtype=np.int64)
    _check_lengths(seq_lengths, max_time)
    padded = np.zeros((len(data), max_time, dim))
    for i, obs in enumerate(data):
        padded[i, : seq_lengths[i]] = np.asarray(obs).reshape(-1, dim)
    observed = np.arange(max_time)[:, None] < seq_lengths[None, :]  # (T, n)
    return padded.transpose(1, 0, 2)[observed]


def data_indexing(
    data: Sequence[Sized], max_time: int
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Locate the sequences observed at each time step of the time-major layout.

    Args:
        data: ``n`` sequences.
        max_time: Upper bound on the sequence lengths.

    Returns:
        ``(split_time, sequence_index)``. ``split_time`` has ``max_time + 1`` entries:
        rows ``split_time[t]:split_time[t + 1]`` of the time-major array belong to time
        ``t``. ``sequence_index`` gives, for each row, the index of its sequence.
    """
    seq_lengths = np.array(lengths(data), dtype=np.int64)
    _check_lengths(seq_lengths, max_time)
    observed = seq_lengths[None, :] > np.arange(max_time)[:, None]  # (T, n)
    split_time = np.concatenate([[0], observed.sum(axis=1)]).cumsum()
    sequence_index = np.concatenate([np.flatnonzero(row) for row in observed])
    return split_time, sequence_index


def time_mask(
    times: Sequence[int], seq_lengths: Sequence[int]
) -> list[NDArray[np.bool_]]:
    """Mask the time steps strictly before a cut-off, for each sequence.

    Args:
        times: Cut-off time of each sequence.
        seq_lengths: Length of each sequence.

    Returns:
        For each sequence, a boolean array of length ``len_i`` that is true at the
        time steps ``t < times[i]``.
    """
    return [
        np.arange(length) < cutoff
        for cutoff, length in zip(times, seq_lengths, strict=True)
    ]


def hidden_state_index(n_hidden: int, n_chain: int) -> list[int]:
    """Return the start offset of each chain in the stacked state vector.

    The result is ``[0, K, 2K, ..., C*K]`` for ``K = n_hidden`` and ``C = n_chain``.
    """
    return list(range(0, n_hidden * n_chain + 1, n_hidden))


def handle_covariates(
    index: int | str,
    split_time: Sequence[int] | NDArray[np.int64],
    enumeration: NDArray[Any],
    *,
    covariates_initial: NDArray[Any] | None = None,
    covariates_transition: NDArray[Any] | None = None,
    repeat: int = 1,
) -> dict[str, NDArray[Any]]:
    """Select the covariates and sequence indices of one or several time steps.

    Args:
        index: ``0`` for the initial time step, a positive integer ``t`` for time step
            ``t``, or ``"all-1"`` for every time step except the first.
        split_time: Boundaries of the time steps in the time-major layout, as
            returned by `data_indexing`.
        enumeration: Sequence index of each row of the time-major layout.
        covariates_initial: Covariates of the initial time step. Defaults to zeros.
        covariates_transition: Covariates of the transitions, one entry per row of the
            time-major layout. Defaults to zeros. NaNs are replaced by zero.
        repeat: Number of times each selected row is repeated.

    Returns:
        A dict with keys ``"covariates"`` and ``"index"``.
    """
    if isinstance(index, str):
        if index != "all-1":
            msg = f"`index` must be an integer or 'all-1', got {index!r}."
            raise ValueError(msg)
        rows = slice(split_time[1], split_time[-1])
    else:
        rows = slice(split_time[index], split_time[index + 1])

    if index == 0:
        covariates = (
            np.zeros(split_time[1])
            if covariates_initial is None
            else np.asarray(covariates_initial)
        )
    elif covariates_transition is None:
        covariates = np.zeros(rows.stop - rows.start)
    else:
        covariates = np.nan_to_num(np.asarray(covariates_transition)[rows])

    return {
        "covariates": np.repeat(covariates, repeat, axis=0),
        "index": np.repeat(enumeration[rows], repeat, axis=0),
    }


def _check_lengths(seq_lengths: NDArray[np.int64], max_time: int) -> None:
    if seq_lengths.size and seq_lengths.max() > max_time:
        msg = f"A sequence has {seq_lengths.max()} time steps, more than {max_time=}."
        raise ValueError(msg)
