"""Solvers of the M-step subproblems.

Two solvers are provided:

- `minimize_tnc`: bound-constrained quasi-Newton minimization of a smooth objective
  (scipy's truncated Newton), used for the initial and transition parameters;
- `ProximalGradient`: accelerated proximal gradient (FISTA with backtracking) for a
  smooth objective plus a non-smooth penalty with a known proximal operator, for
  example a group lasso. Used for the emission parameters.

Both return a `SolveResult`.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import Bounds, minimize

type Objective = Callable[[NDArray[np.float64]], float]
type Gradient = Callable[[NDArray[np.float64]], NDArray[np.float64]]
type HessianProduct = Callable[
    [NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]
]
type Prox = Callable[[NDArray[np.float64], float], NDArray[np.float64]]


@dataclass(frozen=True)
class SolveResult:
    """Outcome of a solver.

    Attributes:
        x: Solution.
        n_iter: Number of iterations performed.
        fun: Value of the objective at ``x`` (for `ProximalGradient`, of its smooth
            part, which excludes the penalty).
    """

    x: NDArray[np.float64]
    n_iter: int
    fun: float


def minimize_tnc(
    objective: Objective,
    gradient: Gradient,
    x0: ArrayLike,
    *,
    max_iter: int = 100,
    tol: float = 1e-5,
    bounds: Bounds | None = None,
) -> SolveResult:
    """Minimize a smooth objective with scipy's truncated Newton method.

    Args:
        objective: Function to minimize.
        gradient: Its gradient.
        x0: Starting point.
        max_iter: Maximum number of *function evaluations* (scipy's ``maxfun``).
        tol: Tolerance on the projected gradient (``gtol``).
        bounds: Optional box constraints.
    """
    result = minimize(
        objective,
        np.asarray(x0, dtype=np.float64),
        method="TNC",
        jac=gradient,
        bounds=bounds,
        options={"maxfun": max_iter, "gtol": tol, "maxCGit": 3},
    )
    return SolveResult(np.asarray(result.x), int(result.nit), float(result.fun))


class ProximalGradient:
    """Accelerated proximal gradient for ``f(x) + g(x)``, ``f`` smooth.

    Each iteration takes a gradient step from the extrapolated point ``y``, applies
    the proximal operator of ``g`` and extrapolates with Nesterov's momentum (FISTA).
    The step size ``1 / L`` is found by backtracking: ``L`` is multiplied by ``growth``
    until the quadratic upper bound of ``f`` holds, and is shrunk by ``growth`` every
    ``shrink_every`` iterations to let the step grow back.

    The step size ``L`` is carried over from one `solve` to the next (the subproblems
    of successive M-steps are similar). The first `solve` after creation or `reset`
    initializes ``L`` with the Cauchy estimate ``g^T H g / g^T g`` if a Hessian-vector
    product is given.

    By default the momentum restarts at every `solve`. With ``warm_momentum``, a
    `solve` that starts exactly where the previous one stopped continues the same
    accelerated run (same momentum parameter and extrapolated point), so that short
    successive solves behave like one long run. If the starting point differs, the
    momentum restarts.

    Args:
        prox: ``prox(v, step)`` is the proximal operator of ``step * g`` at ``v``.
        max_iter: Maximum number of iterations per `solve`.
        tol: Stop when ``||x_new - y|| < tol``.
        lower: Lower bound on each coordinate, or ``None``.
        upper: Upper bound on each coordinate, or ``None``.
        initial_L: Initial inverse step size when no Hessian-vector product is given.
        growth: Factor by which ``L`` is changed when backtracking.
        max_backtrack: Maximum number of backtracking steps per iteration.
        shrink_every: Period, in iterations, of the attempt to shrink ``L``; 0
            disables it.
        momentum: Use Nesterov momentum. Without it this is plain proximal gradient.
        warm_momentum: Continue the momentum across `solve` calls, as described above.

    The bounds are enforced by projecting the point before applying ``prox``. This
    gives the exact proximal operator of ``g`` restricted to the box when each group
    of ``g`` lies entirely inside or outside the constrained coordinates and the box
    contains zero.
    """

    def __init__(
        self,
        prox: Prox,
        *,
        max_iter: int = 100,
        tol: float = 1e-5,
        lower: ArrayLike | None = None,
        upper: ArrayLike | None = None,
        initial_L: float = 1.0,
        growth: float = 1.2,
        max_backtrack: int = 10,
        shrink_every: int = 5,
        momentum: bool = True,
        warm_momentum: bool = False,
    ) -> None:
        if max_iter < 0 or max_backtrack < 0 or shrink_every < 0:
            msg = "`max_iter`, `max_backtrack` and `shrink_every` must be non-negative."
            raise ValueError(msg)
        if tol < 0 or initial_L <= 0 or growth <= 1:
            msg = "Need `tol` >= 0, `initial_L` > 0 and `growth` > 1."
            raise ValueError(msg)
        self.prox = prox
        self.max_iter = max_iter
        self.tol = tol
        self.lower = None if lower is None else np.asarray(lower, dtype=np.float64)
        self.upper = None if upper is None else np.asarray(upper, dtype=np.float64)
        self.initial_L = initial_L
        self.growth = growth
        self.max_backtrack = max_backtrack
        self.shrink_every = shrink_every
        self.momentum = momentum
        self.warm_momentum = warm_momentum
        self.L: float | None = None
        self._carry: tuple[NDArray[np.float64], NDArray[np.float64], float] | None = (
            None
        )

    def reset(self) -> None:
        """Forget the step size and momentum, as for a new solver."""
        self.L = None
        self._carry = None

    def _project(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.lower is None and self.upper is None:
            return x
        return np.clip(x, self.lower, self.upper)

    def _initial_L(
        self, x: NDArray[np.float64], gradient: Gradient, hvp: HessianProduct | None
    ) -> float:
        if hvp is None:
            return self.initial_L
        grad = gradient(x)
        den = float(np.sum(grad * grad))
        num = float(np.sum(grad * hvp(x, grad)))
        estimate = num / den if den > 0 else math.nan
        return estimate if math.isfinite(estimate) and estimate > 0 else self.initial_L

    def solve(
        self,
        x0: ArrayLike,
        objective: Objective,
        gradient: Gradient,
        hvp: HessianProduct | None = None,
    ) -> SolveResult:
        """Run at most ``max_iter`` iterations from ``x0``.

        Args:
            x0: Starting point.
            objective: The smooth function ``f``.
            gradient: Its gradient.
            hvp: Optional Hessian-vector product ``hvp(x, v)`` of ``f``, used to
                initialize the step size on the first call.

        Returns:
            The `SolveResult`; ``fun`` is ``f`` at the solution.
        """
        x = self._project(np.asarray(x0, dtype=np.float64))
        if self.L is None:
            self.L = self._initial_L(x, gradient, hvp)
        y, t = x, 1.0
        if self.warm_momentum and self._carry is not None:
            last_x, last_y, last_t = self._carry
            if np.array_equal(x, last_x):
                y, t = last_y, last_t
        f_x = objective(x)
        n_iter = 0
        for k in range(self.max_iter):
            n_iter += 1
            grad_y = gradient(y)
            f_y = objective(y)
            for _ in range(self.max_backtrack + 1):
                x_new = self.prox(self._project(y - grad_y / self.L), 1.0 / self.L)
                f_new = objective(x_new)
                diff = x_new - y
                bound = f_y + float(np.sum(grad_y * diff))
                bound += 0.5 * self.L * float(np.sum(diff * diff))
                if f_new <= bound:
                    break
                self.L *= self.growth
            if self.shrink_every and k % self.shrink_every == 0:
                self.L /= self.growth
            residual = float(np.linalg.norm(diff))
            if self.momentum:
                t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
                y = x_new + ((t - 1.0) / t_new) * (x_new - x)
                t = t_new
            else:
                y = x_new
            x, f_x = x_new, f_new
            if residual < self.tol:
                break
        if self.warm_momentum and n_iter > 0:
            self._carry = (x, y, t)
        return SolveResult(x, n_iter, f_x)


def group_soft_threshold(
    v: ArrayLike, step: float | ArrayLike, axis: int | tuple[int, ...] = -1
) -> NDArray[np.float64]:
    """Proximal operator of ``step * sum_groups ||group||_2`` (group lasso).

    Each group is the set of entries sharing their indices outside ``axis``; it is
    shrunk towards zero by ``step`` in Euclidean norm, and set to zero if its norm is
    below ``step``.

    Args:
        v: Input array.
        step: Threshold; a scalar or an array broadcastable to ``v`` that is constant
            within each group.
        axis: Axis or axes that make up a group.
    """
    v = np.asarray(v, dtype=np.float64)
    norm = np.sqrt(np.sum(v * v, axis=axis, keepdims=True))
    kept = np.maximum(0.0, norm - step)
    nonzero = np.broadcast_to(norm > 0, kept.shape)
    scale = np.divide(
        kept, np.broadcast_to(norm, kept.shape), out=np.zeros_like(kept), where=nonzero
    )
    return np.asarray(scale * v)
