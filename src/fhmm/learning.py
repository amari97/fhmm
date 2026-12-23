"""Fitting loops: expectation-maximization and variational inference.

The loops are generic. They drive a model (or a single update function) until a
convergence monitor (see `fhmm.convergence`) says to stop, and report progress through
an optional callback::

    def callback(name: str, value: float, step: int) -> None: ...

``step`` is the cumulative iteration count of the monitor. The events are
``"elbo_e_step"`` and ``"elbo_m_step"`` (EM) and ``"vi_objective"`` (variational
inference).
"""

from collections.abc import Callable, Sequence
from typing import NamedTuple, Protocol

from fhmm.convergence import Monitor

type Callback = Callable[[str, float, int], None]


class Score(NamedTuple):
    """Result of an M-step.

    Attributes:
        elbo: The objective after the step.
        monitor: The value(s) reported to the convergence monitor: a number for a
            single monitor, one number per monitor for `fhmm.convergence.Combined`.
    """

    elbo: float
    monitor: float | Sequence[float]


class EMModel(Protocol):
    """What `fit_em` needs from a model. The model holds its own data."""

    def e_step(self) -> float:
        """Update the posterior of the hidden states; return the ELBO."""
        ...

    def m_step(self) -> Score:
        """Update the parameters; return the new score."""
        ...

    def finalize(self) -> None:
        """Called once when fitting ends, including after an error or interruption."""
        ...


def fit_em(
    model: EMModel, monitor: Monitor, *, callback: Callback | None = None
) -> int:
    """Alternate E and M steps until the monitor stops the run.

    Args:
        model: The model to fit, starting from its current state.
        monitor: Stopping rule; it is reset first and receives ``Score.monitor`` after
            each M-step.
        callback: Optional progress callback.

    Returns:
        The number of EM iterations performed. ``model.finalize()`` is always called
        before returning or raising.
    """
    monitor.reset()
    try:
        while not monitor.converged:
            elbo = model.e_step()
            if callback is not None:
                callback("elbo_e_step", elbo, monitor.cumul_iter)
            score = model.m_step()
            if callback is not None:
                callback("elbo_m_step", score.elbo, monitor.cumul_iter)
            monitor.report(score.monitor)
    finally:
        model.finalize()
    return monitor.iter


def fit_vi(
    update: Callable[[], float], monitor: Monitor, *, callback: Callback | None = None
) -> int:
    """Repeat a variational update until the monitor stops the run.

    Args:
        update: Performs one update of the variational parameters and returns the
            value to monitor.
        monitor: Stopping rule; it is reset first and receives the value of ``update``.
        callback: Optional progress callback.

    Returns:
        The number of updates performed.
    """
    monitor.reset()
    while not monitor.converged:
        value = update()
        if callback is not None:
            callback("vi_objective", value, monitor.cumul_iter)
        monitor.report(value)
    return monitor.iter
