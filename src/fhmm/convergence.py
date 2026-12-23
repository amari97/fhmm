"""Stopping rules of the iterative algorithms (EM, variational inference).

A monitor receives one value per iteration through `report` and tells, through
`converged`, whether to stop. Every monitor stops after ``max_iter`` iterations, and
also when its tolerance criterion has held for more than ``waiting_time`` consecutive
iterations.

Per-iteration messages are emitted on the ``fhmm.convergence`` logger at ``INFO`` level.
"""

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Protocol

logger = logging.getLogger(__name__)


class Monitor(Protocol):
    """Interface of the stopping rules, as used by the fitting loops."""

    max_iter: int

    @property
    def iter(self) -> int:
        """Number of iterations since the last `reset`."""
        ...

    @property
    def cumul_iter(self) -> int:
        """Number of iterations since creation."""
        ...

    @property
    def converged(self) -> bool:
        """Whether to stop."""
        ...

    def reset(self) -> None:
        """Start a new run."""
        ...

    def report(self, value: float | Sequence[float]) -> None:
        """Record the value of an iteration."""
        ...


class _Criterion(ABC):
    """Base class of the monitors of a single value.

    Args:
        tol: Tolerance of the criterion.
        max_iter: Maximum number of iterations.
        waiting_time: Number of *additional* consecutive iterations for which the
            criterion must hold before stopping; 0 stops as soon as it holds.
    """

    def __init__(self, tol: float, max_iter: int, waiting_time: int = 0) -> None:
        if tol < 0:
            msg = f"`tol` must be non-negative, got {tol}."
            raise ValueError(msg)
        if max_iter < 0 or waiting_time < 0:
            msg = "`max_iter` and `waiting_time` must be non-negative."
            raise ValueError(msg)
        self.tol = tol
        self.max_iter = max_iter
        self.waiting_time = waiting_time
        self.history: list[float] = []
        self._iter = 0
        self._cumul_iter = 0
        self._waiting = 0

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(tol={self.tol}, max_iter={self.max_iter}, "
            f"waiting_time={self.waiting_time})"
        )

    @property
    def iter(self) -> int:
        """Number of iterations since the last `reset`."""
        return self._iter

    @property
    def cumul_iter(self) -> int:
        """Number of iterations since creation."""
        return self._cumul_iter

    def reset(self) -> None:
        """Start a new run: clear the history and the iteration counter."""
        self.history.clear()
        self._iter = 0
        self._waiting = 0

    def report(self, value: float | Sequence[float]) -> None:
        """Record the value of an iteration."""
        if not isinstance(value, int | float):
            msg = f"{type(self).__name__} monitors a single value, got {value!r}."
            raise TypeError(msg)
        previous = self.history[-1] if self.history else float("nan")
        logger.info(
            "iteration %d: %.6g (change %+.3g)", self._iter + 1, value, value - previous
        )
        self.history.append(float(value))
        self._iter += 1
        self._cumul_iter += 1
        self._waiting = self._waiting + 1 if self._criterion_holds() else 0

    @property
    def converged(self) -> bool:
        """Whether to stop: ``max_iter`` reached, or the criterion held long enough."""
        return self._iter >= self.max_iter or self._waiting > self.waiting_time

    @abstractmethod
    def _criterion_holds(self) -> bool:
        """Whether the tolerance criterion holds for the current history."""


class RelativeDiff(_Criterion):
    """Stops when the last change is small relative to the total change so far.

    The criterion holds when ``|h[-1] - h[-2]| <= tol * |h[-1] - h[0]|``, where ``h`` is
    the history of the monitored value. It needs two reported values.
    """

    def _criterion_holds(self) -> bool:
        h = self.history
        if len(h) < 2:
            return False
        return abs(h[-1] - h[-2]) <= self.tol * abs(h[-1] - h[0])


class Threshold(_Criterion):
    """Stops when the last reported value is below ``tol``."""

    def _criterion_holds(self) -> bool:
        return bool(self.history) and self.history[-1] < self.tol


class Combined:
    """Monitors several values at once; stops when all of the monitors have stopped.

    Args:
        monitors: One monitor per value.
        combine: Maps the reported values to the single value that is logged and
            stored in `history`, for example their sum.
    """

    def __init__(
        self,
        monitors: Sequence[_Criterion],
        combine: Callable[[Sequence[float]], float],
    ) -> None:
        if not monitors:
            msg = "At least one monitor is required."
            raise ValueError(msg)
        self.monitors = list(monitors)
        self.combine = combine
        self.history: list[float] = []

    def __repr__(self) -> str:
        return f"Combined({self.monitors!r})"

    @property
    def iter(self) -> int:
        """Number of iterations since the last `reset`."""
        return self.monitors[0].iter

    @property
    def cumul_iter(self) -> int:
        """Number of iterations since creation."""
        return self.monitors[0].cumul_iter

    @property
    def max_iter(self) -> int:
        """Largest ``max_iter`` of the monitors; assigning sets all of them."""
        return max(m.max_iter for m in self.monitors)

    @max_iter.setter
    def max_iter(self, value: int) -> None:
        for monitor in self.monitors:
            monitor.max_iter = value

    def reset(self) -> None:
        """Start a new run."""
        self.history.clear()
        for monitor in self.monitors:
            monitor.reset()

    def report(self, value: float | Sequence[float]) -> None:
        """Record one value per monitor."""
        if isinstance(value, int | float) or len(value) != len(self.monitors):
            msg = f"Expected {len(self.monitors)} values, got {value!r}."
            raise ValueError(msg)
        for monitor, single in zip(self.monitors, value, strict=True):
            monitor.report(single)
        total = float(self.combine(value))
        logger.info("iteration %d: combined value %.6g", self.iter, total)
        self.history.append(total)

    @property
    def converged(self) -> bool:
        """Whether every monitor has stopped."""
        return all(monitor.converged for monitor in self.monitors)
