"""Minibatch subsampling of observations."""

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
