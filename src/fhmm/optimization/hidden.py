"""M-step of the initial and transition distributions of the hidden chains.

Both are `fhmm.distributions.ConditionalCategorical` variables, and both M-steps
minimize the same kind of objective: the negative expected log-probability of the
hidden states, ``-sum_n w_n * sum_{c,i,j} E_n[i, j] log p_n[c, i, j] / n`` plus a smooth
penalty, where ``E_n`` is the posterior expectation of the indicator of the pair
``(conditioning value, value)``:

* for the initial distribution (one conditioning value), the posterior ``gamma`` of the
  first time step;
* for the transitions, the posterior ``xi`` of consecutive pairs.

The optimizer is truncated Newton (`fhmm.optimization.solvers.minimize_tnc`).
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import Bounds

from fhmm.distributions import ConditionalCategorical
from fhmm.optimization.solvers import minimize_tnc
from fhmm.penalties import Penalty, PenaltySpec
from fhmm.utils.data import row_selection
from fhmm.utils.numerics import flag_mask, float64

_EPS = 1e-12  # keeps the logarithm finite where a probability is zero


class CategoricalMStep:
    """Penalized maximum likelihood of a `ConditionalCategorical` from expected counts.

    Args:
        variable: The variable to fit. If it has a ``mask`` hyper-parameter (allowed
            transitions), forbidden entries do not contribute.
        penalty: A `fhmm.penalties.Penalty` on the parameter blocks, or a function
            building it from ``variable.param``. Only its smooth part is used.
        lmbda: Multiplier of the smooth penalty.
        nonnegative: One entry per parameter block: ``True``, ``False`` or a boolean
            array broadcastable to the block, marking the coordinates constrained to be
            non-negative.
        max_iter: Maximum number of function evaluations per M-step.
        tol: Tolerance on the projected gradient.
    """

    def __init__(
        self,
        variable: ConditionalCategorical,
        *,
        penalty: PenaltySpec | None = None,
        lmbda: float = 0.0,
        nonnegative: list[bool | ArrayLike]
        | tuple[bool | ArrayLike, ...]
        | None = None,
        max_iter: int = 25,
        tol: float = 1e-3,
    ) -> None:
        if lmbda < 0:
            msg = "`lmbda` must be non-negative."
            raise ValueError(msg)
        self.variable = variable
        self.lmbda = lmbda
        self.max_iter = max_iter
        self.tol = tol
        resolved: Penalty | None = (
            penalty(variable.param) if callable(penalty) else penalty
        )
        self.penalty = resolved
        self.bounds: Bounds | None = None
        if nonnegative is not None:
            constrained = flag_mask(variable.param, nonnegative)
            self.bounds = Bounds(np.where(constrained, 0.0, -np.inf), np.inf)
        self._key: Any = None
        self._functions: tuple[Callable[..., Any], ...] | None = None

    def _compiled(self) -> tuple[Callable[..., Any], ...]:
        key = self.variable.hyper_version
        if self._functions is None or key != self._key:
            variable = self.variable
            mask = variable.hyper_param.get("mask")
            allowed = None if mask is None else jnp.asarray(mask)
            penalty = self.penalty

            def total(
                theta: Any,
                lmbda: Any,
                n: Any,
                expected: Any,
                covariates: Any,
                index: Any,
                weight: Any,
                nb_iter: Any,
            ) -> Any:
                param = variable.reshape_param(theta, use_jnp=True)
                probs = variable.conditional_probs(covariates, index, param, nb_iter)
                if allowed is None:
                    log_prob = jnp.log(probs + _EPS)
                else:
                    log_prob = jnp.log(probs + _EPS + (1 - allowed)) * allowed
                loss = -jnp.sum(log_prob * expected * weight[:, None, None, None]) / n
                smooth = 0.0 if penalty is None else penalty.smooth(theta)
                return loss + lmbda * smooth

            self._functions = (jax.jit(total), jax.jit(jax.grad(total)))
            self._key = key
        return self._functions

    @staticmethod
    def _select(
        weight: ArrayLike, *arrays: Any
    ) -> tuple[NDArray[np.float64], int, list[Any]]:
        rows, w, count = row_selection(weight, len(np.asarray(weight)))
        return w, count, [None if a is None else np.asarray(a)[rows] for a in arrays]

    @float64
    def objective(
        self,
        expected: ArrayLike,
        covariates: ArrayLike | None,
        index: ArrayLike,
        weight: ArrayLike,
        n: float,
        nb_iter: int = 1,
        *,
        theta: ArrayLike | None = None,
    ) -> float:
        """Value of the objective, at the current parameters or at ``theta``.

        Args:
            expected: Expected indicators, ``(n_obs, dimension, dep_dim, K)``.
            covariates: One row of covariates per observation (or ``None``).
            index: Patient of each observation.
            weight: Weight of each observation; those with zero weight are ignored.
            n: Normalization.
            nb_iter: Iteration counter forwarded to the parametrization.
            theta: Flat parameters to evaluate instead of the current ones.
        """
        w, _, (exp, cov, idx) = self._select(weight, expected, covariates, index)
        flat = self.variable.flatten_param() if theta is None else np.asarray(theta)
        value = self._compiled()[0](flat, self.lmbda, n, exp, cov, idx, w, nb_iter)
        return float(value)

    @float64
    def fit(
        self,
        expected: ArrayLike,
        covariates: ArrayLike | None,
        index: ArrayLike,
        weight: ArrayLike,
        n: float,
        nb_iter: int = 1,
    ) -> int:
        """Update the parameters of the variable; arguments as in `objective`.

        Returns:
            The number of iterations of the optimizer.
        """
        w, count, (exp, cov, idx) = self._select(weight, expected, covariates, index)
        if count == 0 or n <= 0:
            msg = "There is no observation with positive weight to fit."
            raise ValueError(msg)
        value, gradient = self._compiled()
        args = (self.lmbda, n, exp, cov, idx, w, nb_iter)

        def objective(x: NDArray[np.float64]) -> float:
            return float(value(x, *args))

        def grad(x: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.asarray(gradient(x, *args), dtype=np.float64)

        result = minimize_tnc(
            objective,
            grad,
            self.variable.flatten_param(),
            max_iter=self.max_iter,
            tol=self.tol,
            bounds=self.bounds,
        )
        self.variable.param = self.variable.reshape_param(result.x)
        return result.n_iter
