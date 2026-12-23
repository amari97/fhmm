"""Training times: how much of each sequence the model sees at each EM iteration.

The model can be trained to predict the future. At each EM iteration, a *cut-off time*
is drawn for every sequence: the observations from that time on are hidden from the
posterior of the hidden states, and the observations up to ``cut-off + horizon`` count
in the objective. A `TimeSampler` draws these cut-offs. Write your own by implementing
the protocol: ``init`` receives the data once, ``sample`` is called at every iteration.
"""

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray


class TimeSampler(Protocol):
    """Draws the cut-off time of every sequence."""

    def init(self, data: Sequence[NDArray[np.float64]]) -> None:
        """Called once with the training sequences, each of shape ``(len_i, p)``."""
        ...

    def sample(self, rng: np.random.Generator) -> ArrayLike:
        """Cut-off time of each sequence, in ``[0, len_i]``.

        The observations at times ``t >= cutoff`` are hidden; a cut-off of ``len_i``
        hides nothing.
        """
        ...


class AllTimes:
    """Show the whole sequences: the cut-off is the length of each sequence."""

    def __init__(self) -> None:
        self._lengths: NDArray[np.int64] = np.zeros(0, dtype=np.int64)

    def init(self, data: Sequence[NDArray[np.float64]]) -> None:
        self._lengths = np.array([len(d) for d in data], dtype=np.int64)

    def sample(self, rng: np.random.Generator) -> NDArray[np.int64]:  # noqa: ARG002
        return self._lengths


class _Weighted:
    """Draws one cut-off per sequence from per-sequence probabilities."""

    def __init__(self) -> None:
        self.probabilities: list[NDArray[np.float64]] = []

    def sample(self, rng: np.random.Generator) -> NDArray[np.int64]:
        return np.array(
            [rng.choice(len(prob), p=prob) for prob in self.probabilities],
            dtype=np.int64,
        )


class UniformTimes(_Weighted):
    """Cut-off uniform over the times from ``first`` on.

    A sequence with at most ``first`` observations gets the cut-off ``len - 2`` (or 0
    for a single observation), so that at least one observation is shown and one
    hidden.

    Args:
        first: Earliest cut-off.
    """

    def __init__(self, first: int = 4) -> None:
        super().__init__()
        if first < 0:
            msg = f"`first` must be non-negative, got {first}."
            raise ValueError(msg)
        self.first = first

    def init(self, data: Sequence[NDArray[np.float64]]) -> None:
        self.probabilities = []
        for obs in data:
            length = len(obs)
            prob = np.zeros(length)
            if length > self.first:
                prob[self.first :] = 1.0
            else:
                prob[max(length - 2, 0)] = 1.0
            self.probabilities.append(prob / prob.sum())


class NewEventSampling(_Weighted):
    """Cut-off preferably at the times when a new event (a new 1) appears.

    The first ``n_binary`` columns of the data are binary indicators. The probability
    of a cut-off at time ``t`` is proportional to ``1`` if the number of indicators set
    increases at ``t`` and ``0`` otherwise, plus ``floor`` for ``t >= first``. The
    last time and the times before ``first`` have no event weight.

    Args:
        n_binary: Number of leading binary columns.
        first: Earliest cut-off carrying the floor probability.
        floor: Probability added to every time from ``first`` on.
    """

    def __init__(self, n_binary: int, first: int = 4, floor: float = 0.05) -> None:
        super().__init__()
        if n_binary < 1 or first < 0 or floor < 0:
            msg = "Need `n_binary` >= 1, `first` >= 0 and `floor` >= 0."
            raise ValueError(msg)
        self.n_binary = n_binary
        self.first = first
        self.floor = floor

    def init(self, data: Sequence[NDArray[np.float64]]) -> None:
        self.probabilities = []
        for obs in data:
            count = np.asarray(obs)[:, : self.n_binary].sum(axis=1)
            weight = (np.diff(count, prepend=0) >= 1).astype(np.float64)
            if len(weight) == 1:
                self.probabilities.append(np.ones(1))
                continue
            weight[-1] = 0.0
            weight[: self.first] = 0.0
            if weight.sum() == 0:
                weight[-2] = 1.0
            weight[self.first :] += self.floor
            self.probabilities.append(weight / weight.sum())
