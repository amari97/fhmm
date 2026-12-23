"""Minibatch subsampling of observations."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def subsample_weights(
    n_data: int,
    batch_size: int,
    scaling: float,
    rng: np.random.Generator,
    p: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Draw a minibatch and return per-observation weights.

    ``batch_size`` observations are drawn without replacement, uniformly or with
    probabilities ``p``. Observations outside the batch get weight zero. Selected ones
    get ``scaling`` (or ``scaling * p`` if ``p`` is given), so that weighted sums over
    the batch estimate sums over the full dataset.

    Args:
        n_data: Total number of observations.
        batch_size: Number of observations to select, at most ``n_data``.
        scaling: Weight of a selected observation.
        rng: Source of randomness.
        p: Optional sampling probabilities, shape ``(n_data,)``, summing to one.

    Returns:
        Array of shape ``(n_data,)``.
    """
    selected = np.isin(
        np.arange(n_data), rng.choice(n_data, batch_size, replace=False, p=p)
    )
    weights = (selected * scaling).astype(np.float64)
    return weights if p is None else weights * p


@dataclass(frozen=True)
class Subsampling:
    """Minibatch subsampling of the observations in the M-step.

    Attributes:
        batch_size: Number of observations drawn at each iteration.
        probability: Optional function of the data, ``(N, p)``, returning the sampling
            probability of each observation (summing to one), for example
            `event_probability`. Uniform by default.
    """

    batch_size: int
    probability: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None

    def draw(
        self, data: NDArray[np.float64], rng: np.random.Generator
    ) -> NDArray[np.float64]:
        """Weights of the observations of one minibatch, see `subsample_weights`."""
        n_data = data.shape[0]
        if not 0 < self.batch_size <= n_data:
            msg = f"`batch_size` must be in [1, {n_data}], got {self.batch_size}."
            raise ValueError(msg)
        prob = None if self.probability is None else self.probability(data)
        return subsample_weights(
            n_data, self.batch_size, n_data / self.batch_size, rng, prob
        )


def event_probability(
    columns: slice,
) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """Sampling probability that favors the observations with many events.

    The probability of an observation is proportional to one plus the number of
    ones among the given binary ``columns``.
    """

    def probability(data: NDArray[np.float64]) -> NDArray[np.float64]:
        counts = np.nansum(data[:, columns], axis=1)
        return (counts + 1) / (counts.sum() + len(counts))

    return probability
