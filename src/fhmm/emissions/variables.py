"""Emission variables: distributions of the observations given the hidden states.

The mean of an emission variable is *additive* in the hidden state of the chains:
the observation ``y`` of an individual in states ``(h_1, ..., h_C)`` has linear
predictor ``eta = sum_c eta[c, h_c]``, where ``eta[c, k]`` is the effect of state ``k``
of chain ``c`` (one entry per output dimension) and the mean is ``link(eta)``. How the
parameters build the effects ``eta[c, k]`` is given by an emission parametrization,
see `fhmm.parametrizations`.

Shapes: ``n`` observations, ``p`` output dimensions, ``C`` chains and ``K`` states.
"""

import warnings
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike, NDArray

from fhmm.distributions import ParametrizedVariable
from fhmm.utils.numerics import is_pos_def


def _identity(x: Any) -> Any:
    return x


class AdditiveMean(ParametrizedVariable):
    """Variable whose mean is a link function of an additive linear predictor.

    Args:
        param: ``(intercept, other blocks...)`` passed to ``mean_func``.
        mean_func: Emission parametrization
            ``mean_func(mu, index, dimension, dep_dim, no_intercept, **hyper_param)``
            returning the effects of shape ``(n or 1, p, C*K)``.
        link_func: Link from the linear predictor to the mean (default: identity).
        dep_dim: Number of chains ``C``.
        dimension: Number of output dimensions ``p``.
        mask: Multiplies the effects (zero forbids an effect), broadcastable to
            ``(n, p, C*K)``.
        name: Name of the variable.
        **hyper_param: Fixed extra keyword arguments of ``mean_func``.
    """

    def __init__(
        self,
        param: ArrayLike | Sequence[ArrayLike],
        mean_func: Callable[..., Any],
        *,
        link_func: Callable[[Any], Any] | None = None,
        dep_dim: int = 1,
        dimension: int = 1,
        mask: ArrayLike | None = None,
        name: str = "mean",
        **hyper_param: Any,
    ) -> None:
        self.link_func = _identity if link_func is None else link_func
        self.mask = None if mask is None else np.asarray(mask)
        self._raw_mean_func = mean_func
        self.hyper_param = hyper_param
        super().__init__(param, dimension=dimension, dep_dim=dep_dim, name=name)

    def _validate_param(self, param: tuple[NDArray[np.float64], ...]) -> None:
        if len(param) < 2:
            msg = (
                "Expected the intercept followed by at least one more parameter block."
            )
            raise ValueError(msg)

    @property
    def hyper_param(self) -> dict[str, Any]:
        """Fixed keyword arguments of the parametrization; can be reassigned."""
        return self._hyper_param

    @hyper_param.setter
    def hyper_param(self, value: dict[str, Any]) -> None:
        self._hyper_param = dict(value)
        self.mean_func = partial(self._raw_mean_func, **self._hyper_param)
        # Compiled here, so that the cache cannot outlive a change of hyper-parameters.
        self._jit_predictor = jax.jit(self.build_linear_predictor)
        self._hyper_version = getattr(self, "_hyper_version", 0) + 1
        if hasattr(self, "_version"):
            self._version += 1

    @property
    def hyper_version(self) -> int:
        """Counter incremented whenever the hyper-parameters are reassigned.

        Functions compiled from `mean_func` must be rebuilt when it changes.
        """
        return self._hyper_version

    # ---------------------------------------------------------- linear predictor

    def build_linear_predictor(
        self,
        mu: Sequence[Any],
        index: ArrayLike | None,
        *,
        no_intercept: bool = False,
        only_intercept: bool = False,
    ) -> Any:
        """Effects built from parameter blocks ``mu`` (possibly JAX tracers).

        Returns:
            Array of shape ``(n or 1, p, C*K)``; the intercepts alone, shape
            ``(1, p)`` (or ``(n_patients, p)`` if they are patient-specific), if
            ``only_intercept``; the effects without intercept, shape
            ``(p, C*K)``, if ``no_intercept``.
        """
        if only_intercept:
            return jnp.asarray(mu[0]).reshape(-1, self.dimension)
        out = self.mean_func(
            mu,
            index,
            dimension=self.dimension,
            dep_dim=self.dep_dim,
            no_intercept=no_intercept,
        )
        return out if self.mask is None else out * self.mask

    def reshape_to_linear_predictor(self, value: Any, index: ArrayLike | None) -> Any:
        """Linear predictor from a flat parameter vector (differentiable)."""
        mu = self.reshape_param(value, use_jnp=True)
        return self.build_linear_predictor(mu, index)

    def linear_predictor(self, index: ArrayLike | None) -> NDArray[Any]:
        """Linear predictor of the current parameters, shape ``(n or 1, p, C*K)``."""
        return np.asarray(self._jit_predictor(self._param, index))

    @property
    def intercept(self) -> NDArray[Any]:
        """Intercept, shape ``(1, p)``, or ``(n_patients, p)`` if patient-specific."""
        return np.asarray(
            self.build_linear_predictor(self._param, None, only_intercept=True)
        )

    @property
    def param_no_intercept(self) -> NDArray[Any]:
        """Effects without intercept, shape ``(p, C*K)``."""
        return np.asarray(
            self.build_linear_predictor(self._param, None, no_intercept=True)
        )

    # ---------------------------------------------------------------------- mean

    def summed_predictor(
        self, condition: ArrayLike, index: ArrayLike | None
    ) -> NDArray[Any]:
        """Linear predictor of given hidden states, before the link, shape ``(n, p)``.

        Args:
            condition: Hidden state of every chain for each observation, ``(n, C)``.
            index: Patient index of each observation.
        """
        condition = np.asarray(condition, dtype=int)
        n, n_chain = condition.shape
        effects = self.linear_predictor(index)
        effects = effects.reshape(effects.shape[0], self.dimension, n_chain, -1)
        chains = np.arange(n_chain)
        if effects.shape[0] == 1:
            picked = effects[0, :, chains, condition]  # n x C x p
        else:
            picked = effects[np.arange(n)[:, None], :, chains, condition]
        return np.asarray(picked.sum(axis=-2))

    def mean(self, condition: ArrayLike, index: ArrayLike | None) -> NDArray[Any]:
        """Mean of the observations given the hidden states, shape ``(n, p)``."""
        return np.asarray(self.link_func(self.summed_predictor(condition, index)))

    def sample(
        self,
        rng: np.random.Generator | np.random.RandomState,
        condition: ArrayLike,
        index: ArrayLike | None,
    ) -> NDArray[Any]:
        """Draw observations given the hidden states, shape ``(n, p)``."""
        raise NotImplementedError  # pragma: no cover


def _sigmoid(x: Any) -> Any:
    return 0.5 * (1 + np.tanh(0.5 * np.asarray(x)))


class ParametricBernoulli(AdditiveMean):
    """Independent binary outputs with a logistic link.

    Args:
        param: ``(intercept, other blocks...)``, see `AdditiveMean`.
        mean_func: Emission parametrization, see `AdditiveMean`.
        dep_dim: Number of chains ``C``.
        dimension: Number of binary outputs ``p``.
        mask: Multiplies the effects, see `AdditiveMean`.
        name: Name of the variable.
        class_weight: Array of shape ``(2, 1, p)`` that reweights the likelihood:
            ``class_weight[0]`` weighs each output, ``class_weight[1]`` weighs the
            positive class of each output. Defaults to ones.
        **hyper_param: Fixed extra keyword arguments of ``mean_func``.
    """

    def __init__(
        self,
        param: ArrayLike | Sequence[ArrayLike],
        mean_func: Callable[..., Any],
        *,
        dep_dim: int = 1,
        dimension: int = 1,
        mask: ArrayLike | None = None,
        name: str = "bernoulli",
        class_weight: ArrayLike | None = None,
        **hyper_param: Any,
    ) -> None:
        super().__init__(
            param,
            mean_func,
            link_func=_sigmoid,
            dep_dim=dep_dim,
            dimension=dimension,
            mask=mask,
            name=name,
            **hyper_param,
        )
        self.class_weight = class_weight

    @property
    def class_weight(self) -> NDArray[np.float64]:
        """Likelihood weights, shape ``(2, 1, p)``."""
        return self._class_weight

    @class_weight.setter
    def class_weight(self, value: ArrayLike | None) -> None:
        if value is None:
            value = np.ones((2, 1, self.dimension))
        weight = np.asarray(value, dtype=np.float64)
        if weight.shape != (2, 1, self.dimension):
            msg = (
                f"`class_weight` must have shape (2, 1, {self.dimension}), "
                f"got {weight.shape}."
            )
            raise ValueError(msg)
        self._class_weight = weight

    def log_density(
        self, eval_val: ArrayLike, condition: ArrayLike, index: ArrayLike | None
    ) -> NDArray[np.float64]:
        """Weighted log-likelihood of binary observations, summed over outputs.

        For output ``j`` with weights ``w = class_weight[0]`` and
        ``a = class_weight[1]`` this is
        ``w * (a * y * log(p) + (1 - y) * log(1 - p))``. Missing values (NaN) do not
        contribute. With unit weights it is the Bernoulli log-probability.

        Args:
            eval_val: Observations, ``(n, p)``, with 0, 1 or NaN.
            condition: Hidden state of every chain for each observation, ``(n, C)``.
            index: Patient index of each observation.

        Returns:
            Array of shape ``(n,)``.
        """
        y = np.asarray(eval_val, dtype=np.float64)
        observed = ~np.isnan(y)
        y = np.where(observed, y, 0.0)
        eta = self.summed_predictor(condition, index)
        weight, positive = self.class_weight[0], self.class_weight[1]
        log_p = -np.logaddexp(0.0, -eta)
        log_not_p = -np.logaddexp(0.0, eta)
        terms = weight * (positive * y * log_p + (1 - y) * log_not_p)
        return np.asarray(np.where(observed, terms, 0.0).sum(axis=1))

    def density(
        self, eval_val: ArrayLike, condition: ArrayLike, index: ArrayLike | None
    ) -> NDArray[np.float64]:
        """Exponential of `log_density`."""
        return np.exp(self.log_density(eval_val, condition, index))

    def sample(
        self,
        rng: np.random.Generator | np.random.RandomState,
        condition: ArrayLike,
        index: ArrayLike | None,
    ) -> NDArray[np.int_]:
        """Draw binary observations, shape ``(n, p)``."""
        prob = self.mean(condition, index)
        return (prob > rng.random(prob.shape)).astype(int)


class MultivariateNormal(AdditiveMean):
    """Gaussian outputs with a covariance matrix shared by all hidden states.

    The covariance is stored through its Cholesky factor ``L`` (``cov = L @ L.T``).
    The flat parameter vector, used by the optimizer, is the concatenation of
    ``log(diag(L))``, the strictly lower-triangular entries of ``L`` and the mean
    parameters.

    Args:
        mu: ``(intercept, other blocks...)``, see `AdditiveMean`.
        cov: Initial covariance matrix, ``(p, p)``.
        mean_func: Emission parametrization, see `AdditiveMean`.
        dimension: Number of output dimensions ``p``.
        dep_dim: Number of chains ``C``.
        mask: Multiplies the effects, see `AdditiveMean`.
        epsilon: Smallest eigenvalue allowed when a covariance is projected onto the
            positive definite matrices.
        name: Name of the variable.
        **hyper_param: Fixed extra keyword arguments of ``mean_func``.
    """

    def __init__(
        self,
        mu: ArrayLike | Sequence[ArrayLike],
        cov: ArrayLike,
        mean_func: Callable[..., Any],
        *,
        dimension: int = 1,
        dep_dim: int = 1,
        mask: ArrayLike | None = None,
        epsilon: float = 1e-5,
        name: str = "normal",
        **hyper_param: Any,
    ) -> None:
        self.epsilon = epsilon
        super().__init__(
            mu,
            mean_func,
            dep_dim=dep_dim,
            dimension=dimension,
            mask=mask,
            name=name,
            **hyper_param,
        )
        self.cov = cov

    @property
    def cov(self) -> NDArray[np.float64]:
        """Covariance matrix, ``(p, p)``."""
        return self._cov

    @cov.setter
    def cov(self, value: ArrayLike) -> None:
        matrix = np.array(value, dtype=np.float64)
        if not is_pos_def(matrix):
            sym = (matrix + matrix.T) / 2
            eigval, eigvec = np.linalg.eigh(sym)
            eigval = np.maximum(eigval, self.epsilon)
            matrix = eigvec @ np.diag(eigval) @ eigvec.T
            warnings.warn(
                "Covariance is not positive definite; projected onto the positive "
                f"definite matrices with smallest eigenvalue {self.epsilon}.",
                stacklevel=2,
            )
        self.chol = np.linalg.cholesky(matrix)

    @property
    def chol(self) -> NDArray[np.float64]:
        """Lower Cholesky factor of the covariance."""
        return self._chol

    @chol.setter
    def chol(self, value: ArrayLike) -> None:
        chol = np.asarray(value, dtype=np.float64)
        self._chol = chol
        if hasattr(self, "_version"):
            self._version += 1
        self._cov = chol @ chol.T
        inverse = np.linalg.inv(chol)
        self._inv_cov = inverse.T @ inverse
        self._log_det = 2 * float(np.sum(np.log(np.diag(chol))))

    @property
    def inv_cov(self) -> NDArray[np.float64]:
        """Inverse of the covariance matrix."""
        return self._inv_cov

    @property
    def log_det(self) -> float:
        """Logarithm of the determinant of the covariance matrix."""
        return self._log_det

    @property
    def det(self) -> float:
        """Determinant of the covariance matrix."""
        return float(np.exp(self._log_det))

    # ---------------------------------------------------------------- parameters

    def flatten_param(self) -> NDArray[np.float64]:
        """Flat vector ``[log diag(L), strict lower part of L, mean parameters]``."""
        return np.concatenate(
            (
                np.log(np.diag(self._chol)),
                self._chol[np.tril_indices(self.dimension, -1)],
                super().flatten_param(),
            )
        )

    def reshape_param(self, value: Any, use_jnp: bool = True) -> tuple[Any, ...]:
        """Split a flat vector into ``(L, mean parameter blocks)``."""
        xp: Any = jnp if use_jnp else np
        p = self.dimension
        diag, lower, mu = xp.split(value, [p, p * (p + 1) // 2])
        rows, cols = np.tril_indices(p, -1)
        chol = xp.diag(xp.exp(diag))
        chol = chol.at[rows, cols].set(lower) if use_jnp else _set_lower(chol, lower)
        return chol, super().reshape_param(mu, use_jnp=use_jnp)

    def reshape_to_linear_predictor(self, value: Any, index: ArrayLike | None) -> Any:
        """``(L, linear predictor)`` from a flat parameter vector (differentiable)."""
        chol, mu = self.reshape_param(value, use_jnp=True)
        return chol, self.build_linear_predictor(mu, index)

    # ---------------------------------------------------------------- densities

    def log_density(
        self, eval_val: ArrayLike, condition: ArrayLike, index: ArrayLike | None
    ) -> NDArray[np.float64]:
        """Log-density of observations, ``(n,)``.

        Missing values (NaN) are marginalized out: an observation is evaluated under
        the sub-vector of the mean and the sub-matrix of the covariance of its
        observed entries.

        Args:
            eval_val: Observations, ``(n, p)``.
            condition: Hidden state of every chain for each observation, ``(n, C)``.
            index: Patient index of each observation.
        """
        y = np.asarray(eval_val, dtype=np.float64)
        observed = ~np.isnan(y)
        diff = np.where(observed, y - self.mean(condition, index), 0.0)
        out = np.zeros(y.shape[0])
        for pattern in np.unique(observed, axis=0):
            rows = np.all(observed == pattern, axis=1)
            k = int(pattern.sum())
            if k == 0:
                continue
            sub = self._cov[np.ix_(pattern, pattern)]
            chol = np.linalg.cholesky(sub)
            z = np.linalg.solve(chol, diff[rows][:, pattern].T)
            log_det = 2 * np.sum(np.log(np.diag(chol)))
            out[rows] = -0.5 * (k * np.log(2 * np.pi) + log_det + (z**2).sum(axis=0))
        return out

    def density(
        self, eval_val: ArrayLike, condition: ArrayLike, index: ArrayLike | None
    ) -> NDArray[np.float64]:
        """Exponential of `log_density`."""
        return np.exp(self.log_density(eval_val, condition, index))

    def sample(
        self,
        rng: np.random.Generator | np.random.RandomState,
        condition: ArrayLike,
        index: ArrayLike | None,
    ) -> NDArray[np.float64]:
        """Draw observations, shape ``(n, p)``."""
        mean = self.mean(condition, index)
        return np.asarray(mean + rng.standard_normal(mean.shape) @ self._chol.T)


def _set_lower(chol: NDArray[Any], lower: Any) -> NDArray[Any]:
    chol = np.array(chol)
    chol[np.tril_indices(chol.shape[0], -1)] = np.asarray(lower)
    return chol
