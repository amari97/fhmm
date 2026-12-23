"""Base class of the emissions, and the machinery of their M-step.

An *emission* couples an emission variable (see `fhmm.emissions.variables`) with what
the FHMM needs from it:

* `BaseEmission.variational_logh`: its contribution to the log-potentials ``logh`` of
  the structured mean-field posterior of the hidden states;
* `BaseEmission.joint_loglik`: its log-likelihood of every joint hidden state, for
  exact inference;
* `BaseEmission.objective`: the penalized negative expected log-likelihood (the term
  of the ELBO) at the current parameters;
* `BaseEmission.fit`: its M-step, a few iterations of accelerated proximal gradient
  (`fhmm.optimization.solvers.ProximalGradient`) on that objective.

New emissions are written by subclassing `BaseEmission`. A subclass provides a pure
JAX function of the flat parameter vector, `_sum_loss`, the sum over the observations
of the expected negative log-likelihood (or a bound of it) under the posterior of the
hidden states, and says how to read and write the parameters of its variable. The
penalties, the box constraints, the compilation and the solver are handled here.

Shapes: ``N`` observations, ``p`` outputs, ``C`` chains and ``K`` states. The posterior
of the hidden states is passed as ``gamma`` of shape ``(N, C, K)``: the marginal
posterior of each chain, which are independent under the structured mean-field
posterior.

The *objective* that the M-step minimizes is::

    sum_n weight_n * loss_n / n  +  lmbda_l2 * smooth(theta)
        +  lmbda / theta.size * sum_groups ||group||_2

The last term is the non-smooth group lasso penalty, handled by its proximal
operator; ``smooth`` is the smooth part of the `fhmm.penalties.Penalty`.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike, NDArray

from fhmm.emissions.variables import AdditiveMean
from fhmm.optimization.solvers import ProximalGradient, group_soft_threshold
from fhmm.penalties import PenaltySpec
from fhmm.utils.numerics import flag_mask, float64, hvp

_PROX_KINDS = ("glasso",)


def joint_predictor(eta: Any, n_chain: int, n_states: int) -> Any:
    """Linear predictor of every joint hidden state.

    Args:
        eta: Linear predictor of each chain and state, ``(m, p, C * K)``.

    Returns:
        Array ``(m, p, K ** C)``; the joint state is ordered like the axes of
        ``(K, ..., K)`` (the last chain varies fastest).
    """
    eta = eta.reshape(*eta.shape[:2], n_chain, n_states)
    out = eta[:, :, 0, :]
    for c in range(1, n_chain):
        out = (out[..., :, None] + eta[:, :, None, c, :]).reshape(*out.shape[:2], -1)
    return out


class BaseEmission(ABC):
    """Base class of the emissions.

    Args:
        variable: The emission variable. Its parameter blocks are the *mean blocks*
            that penalties and constraints refer to.
        penalty: A `fhmm.penalties.Penalty` on the mean blocks, or a function that
            builds it from ``variable.param``. Its non-smooth terms must be of kind
            ``"glasso"`` (group lasso).
        lmbda: Strength of the group lasso. The penalty is
            ``lmbda / theta.size * sum_groups ||group||_2``, where ``theta`` is the
            whole flat parameter vector.
        lmbda_l2: Multiplier of the smooth part of the penalty.
        nonnegative: One entry per mean block: ``True`` (the whole block), ``False``,
            or a boolean array broadcastable to the block, marking the coordinates
            constrained to ``[0, max_value]``. Each group of the group lasso must lie
            entirely inside or entirely outside the constrained coordinates, for the
            proximal step to be exact.
        max_value: Upper bound of the constrained coordinates.
        max_iter: Maximum number of proximal gradient iterations per M-step.
        tol: Stopping tolerance of the proximal gradient.
        warm_momentum: Continue the momentum across successive M-steps, see
            `fhmm.optimization.solvers.ProximalGradient`.
    """

    variable: AdditiveMean

    @property
    def _offset(self) -> int:
        """Number of leading entries of the flat vector that are not mean blocks."""
        return 0

    def __init__(
        self,
        variable: AdditiveMean,
        *,
        penalty: PenaltySpec | None = None,
        lmbda: float = 0.0,
        lmbda_l2: float = 0.0,
        nonnegative: Sequence[bool | ArrayLike] | None = None,
        max_value: float = 1e3,
        max_iter: int = 5,
        tol: float = 1e-10,
        warm_momentum: bool = False,
    ) -> None:
        if lmbda < 0 or lmbda_l2 < 0:
            msg = "`lmbda` and `lmbda_l2` must be non-negative."
            raise ValueError(msg)
        self.variable = variable
        self._n_states = int(variable.param_no_intercept.shape[1] // variable.dep_dim)
        self.lmbda = lmbda
        self.lmbda_l2 = lmbda_l2
        self.penalty = penalty(variable.param) if callable(penalty) else penalty
        if self.penalty is not None:
            for block in self.penalty.nonsmooth:
                if block.kind not in _PROX_KINDS:
                    msg = f"Unknown penalty kind {block.kind!r}; use {_PROX_KINDS}."
                    raise ValueError(msg)
        lower, upper = self._bounds(nonnegative, max_value)
        self.solver = ProximalGradient(
            self._prox,
            max_iter=max_iter,
            tol=tol,
            lower=lower,
            upper=upper,
            warm_momentum=warm_momentum,
        )
        self._compiled_key: Any = None
        self._compiled_fns: dict[bool, tuple[Callable[..., Any], ...]] = {}

    # ------------------------------------------------------------- information

    @property
    def name(self) -> str:
        """Name of the emission variable."""
        return self.variable.name

    @property
    def dimension(self) -> int:
        """Number of output dimensions ``p``."""
        return self.variable.dimension

    @property
    def n_chain(self) -> int:
        """Number of chains ``C``."""
        return self.variable.dep_dim

    @property
    def n_states(self) -> int:
        """Number of states ``K`` of each chain."""
        return self._n_states

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name={self.name!r}, dimension={self.dimension}, "
            f"n_chain={self.n_chain}, n_states={self.n_states}, lmbda={self.lmbda}, "
            f"lmbda_l2={self.lmbda_l2})"
        )

    # ------------------------------------------------------- to implement

    @abstractmethod
    def variational_logh(
        self,
        obs: ArrayLike,
        gamma: ArrayLike,
        *,
        index: ArrayLike | None = None,
        weight: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """Log-potentials of the structured mean-field posterior of the hidden states.

        Args:
            obs: Observations, ``(N, p)``.
            gamma: Current posterior, ``(N, C, K)``.
            index: Patient of each observation, ``(N,)``, for patient-specific
                parameters.
            weight: Multiplies the contribution of each observation, ``(N,)``.

        Returns:
            Array of shape ``(N, C, K)``, defined up to a constant for each
            observation and chain.
        """

    @abstractmethod
    def joint_loglik(
        self,
        obs: ArrayLike,
        *,
        index: ArrayLike | None = None,
        weight: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """Log-likelihood of every joint hidden state, for exact inference.

        Returns:
            Array of shape ``(N, K, ..., K)`` (``C`` times ``K``): entry
            ``[n, k_1, ..., k_C]`` is ``weight_n * log p(obs_n | h = (k_1, ..., k_C))``.
            Missing observations do not contribute.
        """

    @abstractmethod
    def _flat(self) -> NDArray[np.float64]:
        """Current parameters as a flat vector."""

    @abstractmethod
    def _load(self, theta: NDArray[np.float64]) -> None:
        """Set the parameters of the variable from a flat vector."""

    @abstractmethod
    def _prepare(
        self,
        obs: ArrayLike,
        gamma: ArrayLike,
        index: ArrayLike | None,
        weight: ArrayLike | None,
        *,
        joint: bool = False,
    ) -> tuple[tuple[Any, ...], float]:
        """Arrays for `_sum_loss`, restricted to the rows with positive weight.

        If ``joint``, ``gamma`` is the joint posterior of the chains,
        ``(N, K, ..., K)``, and the arrays are those of `_sum_loss_joint`.

        Returns:
            ``(arrays, count)``, ``count`` being the default normalization ``n``.
        """

    @abstractmethod
    def _sum_loss(self, theta: Any, *arrays: Any) -> Any:
        """Sum over the observations of the expected negative log-likelihood.

        Pure JAX function of the flat parameter vector; ``arrays`` is the output of
        `_prepare`.
        """

    def _sum_loss_joint(self, theta: Any, *arrays: Any) -> Any:
        """Like `_sum_loss`, with the expectation under a joint posterior of the chains.

        ``arrays`` is the output of `_prepare` with ``joint=True``. Emissions that
        support exact inference override it.
        """
        msg = f"{type(self).__name__} does not support exact inference."
        raise NotImplementedError(msg)

    def _cache_key(self) -> Any:
        """Changes whenever the compiled functions must be rebuilt."""
        return self.variable.hyper_version

    # ----------------------------------------------------------- helpers

    @staticmethod
    def _weights(weight: ArrayLike | None, n_rows: int) -> NDArray[np.float64]:
        if weight is None:
            return np.ones(n_rows)
        out = np.asarray(weight, dtype=np.float64).reshape(-1)
        if out.shape[0] != n_rows:
            msg = f"`weight` has {out.shape[0]} entries for {n_rows} observations."
            raise ValueError(msg)
        return out

    def _check_joint(self, joint: ArrayLike, n_rows: int) -> NDArray[np.float64]:
        """Joint posterior ``(N, K, ..., K)`` as an ``(N, K ** C)`` array."""
        out = np.asarray(joint, dtype=np.float64)
        expected = (n_rows, *[self.n_states] * self.n_chain)
        if out.shape != expected:
            msg = f"The joint posterior must have shape {expected}, got {out.shape}."
            raise ValueError(msg)
        return out.reshape(n_rows, -1)

    def _check_gamma(self, gamma: ArrayLike, n_rows: int) -> NDArray[np.float64]:
        out = np.asarray(gamma, dtype=np.float64)
        expected = (n_rows, self.n_chain, self.n_states)
        if out.shape != expected:
            msg = f"`gamma` must have shape {expected}, got {out.shape}."
            raise ValueError(msg)
        return out

    @staticmethod
    def _select_index(index: ArrayLike | None, rows: NDArray[np.int64]) -> Any:
        return None if index is None else np.asarray(index, dtype=int)[rows]

    def expected_mean(
        self, joint: ArrayLike, *, index: ArrayLike | None = None
    ) -> NDArray[np.float64]:
        """Mean of the observations under a distribution of the joint hidden state.

        Args:
            joint: Distribution of the joint state, ``(N, K, ..., K)`` (``C`` axes).
            index: Patient of each observation, ``(N,)``.

        Returns:
            Array ``(N, p)``.
        """
        weights = self._check_joint(joint, np.shape(joint)[0])
        eta = self.variable.linear_predictor(
            None if index is None else np.asarray(index, dtype=int)
        )
        mean = np.asarray(
            self.variable.link_func(joint_predictor(eta, self.n_chain, self.n_states))
        )  # (n or 1, p, S)
        return np.asarray(
            np.einsum(
                "npk,nk->np",
                np.broadcast_to(mean, (weights.shape[0], *mean.shape[1:])),
                weights,
            )
        )

    # ---------------------------------------------------------- penalties

    def _bounds(
        self, nonnegative: Sequence[bool | ArrayLike] | None, max_value: float
    ) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
        if nonnegative is None:
            return None, None
        constrained = self._pad(flag_mask(self.variable.param, nonnegative))
        lower = np.where(constrained, 0.0, -np.inf)
        upper = np.where(constrained, max_value, np.inf)
        return lower, upper

    def _pad(self, mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
        return np.concatenate([np.zeros(self._offset, dtype=bool), mask])

    def _smooth(self, theta: Any) -> Any:
        if self.penalty is None:
            return jnp.zeros(())
        return self.penalty.smooth(theta[self._offset :])

    def _prox(
        self, v: NDArray[np.float64], step: float | NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Proximal operator of ``step`` times the group lasso penalty."""
        if self.penalty is None or self.lmbda == 0 or not self.penalty.nonsmooth:
            return v
        out = v.copy()
        threshold = step * self.lmbda / v.size
        for block in self.penalty.nonsmooth:
            mask = self._pad(block.mask)
            out[mask] = group_soft_threshold(
                v[mask].reshape(block.shape), threshold, axis=block.axis
            ).ravel()
        return out

    def group_penalty(self, theta: ArrayLike | None = None) -> float:
        """Value of the group lasso penalty, at ``theta`` or the current parameters."""
        x = self._flat() if theta is None else np.asarray(theta, dtype=np.float64)
        if self.penalty is None:
            return 0.0
        total = 0.0
        for block in self.penalty.nonsmooth:
            groups = x[self._pad(block.mask)].reshape(block.shape)
            total += float(np.sum(np.sqrt(np.sum(groups**2, axis=block.axis))))
        return self.lmbda / x.size * total

    # ---------------------------------------------------------- compiled

    def _functions(self, joint: bool = False) -> tuple[Callable[..., Any], ...]:
        """Compiled objective, gradient and Hessian-vector product."""
        key = self._cache_key()
        if key != self._compiled_key:
            self._compiled_fns = {}
            self._compiled_key = key
        if joint not in self._compiled_fns:
            loss = self._sum_loss_joint if joint else self._sum_loss

            def total(theta: Any, lmbda_l2: Any, n: Any, *arrays: Any) -> Any:
                return loss(theta, *arrays) / n + lmbda_l2 * self._smooth(theta)

            gradient = jax.grad(total)
            self._compiled_fns[joint] = (
                jax.jit(total),
                jax.jit(gradient),
                jax.jit(partial(hvp, gradient)),
            )
        return self._compiled_fns[joint]

    # ------------------------------------------------------------ public

    @float64
    def objective(
        self,
        obs: ArrayLike,
        gamma: ArrayLike,
        *,
        index: ArrayLike | None = None,
        weight: ArrayLike | None = None,
        n: float | None = None,
        joint: bool = False,
    ) -> float:
        """Smooth objective at the current parameters: minus the ELBO term.

        It is ``sum_n weight_n * loss_n / n + lmbda_l2 * smooth(theta)``, where
        ``loss_n`` is the expected negative log-likelihood (or its bound) under
        ``gamma``. The group lasso penalty is not included, see `group_penalty`.

        Args:
            obs: Observations, ``(N, p)``.
            gamma: Posterior of the hidden states, ``(N, C, K)``.
            index: Patient of each observation, ``(N,)``.
            weight: Weight of each observation, ``(N,)``; those with zero weight are
                ignored.
            n: Normalization; by default the number of weighted observations (a
                number of observed entries for binary outputs, of rows for Gaussian
                outputs).
            joint: ``gamma`` is the joint posterior of the chains, ``(N, K, ..., K)``
                (exact inference). The expectation is then exact, whatever the
                approximation of the emission.
        """
        arrays, count = self._prepare(obs, gamma, index, weight, joint=joint)
        value = self._functions(joint)[0](
            self._flat(), self.lmbda_l2, count if n is None else n, *arrays
        )
        return float(value)

    @float64
    def fit(
        self,
        obs: ArrayLike,
        gamma: ArrayLike,
        *,
        index: ArrayLike | None = None,
        weight: ArrayLike | None = None,
        joint: bool = False,
    ) -> int:
        """M-step: update the parameters to decrease the penalized objective.

        The objective is normalized by the number of weighted observations. Arguments
        as in `objective`.

        Returns:
            The number of proximal gradient iterations performed.
        """
        arrays, count = self._prepare(obs, gamma, index, weight, joint=joint)
        if count <= 0:
            msg = "There is no observation with positive weight to fit."
            raise ValueError(msg)
        value, gradient, product = self._functions(joint)
        lmbda_l2 = self.lmbda_l2

        def objective(x: NDArray[np.float64]) -> float:
            return float(value(x, lmbda_l2, count, *arrays))

        def grad(x: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.asarray(gradient(x, lmbda_l2, count, *arrays), dtype=np.float64)

        def hessian(
            x: NDArray[np.float64], v: NDArray[np.float64]
        ) -> NDArray[np.float64]:
            out = product(x, v, lmbda_l2, count, *arrays)
            return np.asarray(out, dtype=np.float64)

        result = self.solver.solve(self._flat(), objective, grad, hessian)
        self._load(result.x)
        return result.n_iter

    def reset(self) -> None:
        """Forget the state of the solver (step size and momentum)."""
        self.solver.reset()
