"""Parametrized probability distributions used by the model.

A *variable* couples a tuple of parameter arrays (see `fhmm.penalties` for the
layout) with a function mapping parameters, and optionally covariates, to a
distribution (see `fhmm.parametrizations`). The optimizer works on the flat
concatenation of the parameters, which variables convert to and from.
"""

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike, NDArray

# Probabilities with an absolute value below this are treated as zero when taking logs.
_TINY = 1e-32


class ParametrizedVariable:
    """A variable with a tuple of parameter arrays that can be (un)flattened.

    Args:
        param: Parameter arrays, or a single array.
        dimension: Number of variables (for example, chains).
        dep_dim: Number of values of the variable(s) it is conditioned on.
        name: Name of the variable.
    """

    def __init__(
        self,
        param: ArrayLike | Sequence[ArrayLike],
        *,
        dimension: int = 1,
        dep_dim: int = 1,
        name: str = "variable",
    ) -> None:
        if dimension < 1:
            msg = f"The dimension should be positive, got {dimension}."
            raise ValueError(msg)
        self.dimension = dimension
        self.dep_dim = dep_dim
        self.name = name
        self._version = 0
        self.param = param

    @property
    def version(self) -> int:
        """Counter incremented whenever the parameters or hyper-parameters change.

        Lets other objects cache quantities computed from this variable.
        """
        return self._version

    @property
    def param(self) -> tuple[NDArray[np.float64], ...]:
        """Tuple of parameter arrays (float64).

        The arrays are read-only: assign a new value to change the parameters.
        """
        return self._param

    @param.setter
    def param(self, value: ArrayLike | Sequence[ArrayLike]) -> None:
        blocks = value if isinstance(value, tuple) else (value,)
        converted = tuple(np.array(x, dtype=np.float64) for x in blocks)
        self._validate_param(converted)
        for block in converted:
            block.setflags(write=False)
        self._param = converted
        self._version += 1
        self._shapes = [p.shape for p in self._param]

    def _validate_param(self, param: tuple[NDArray[np.float64], ...]) -> None:
        """Hook for subclasses to reject invalid parameters."""

    @property
    def shapes(self) -> list[tuple[int, ...]]:
        """Shape of each parameter block."""
        return self._shapes

    def flatten_param(self) -> NDArray[np.float64]:
        """Concatenate the flattened parameter blocks into a 1-D array."""
        return np.concatenate([p.ravel() for p in self._param])

    def nb_param(self) -> int:
        """Total number of scalar parameters."""
        return int(self.flatten_param().shape[0])

    def reshape_param(self, value: Any, use_jnp: bool = False) -> tuple[Any, ...]:
        """Split a flat vector into parameter blocks of the right shapes."""
        xp: Any = jnp if use_jnp else np
        sizes = [int(np.prod(s)) for s in self._shapes]
        pieces = xp.split(value, np.cumsum(sizes)[:-1])
        return tuple(x.reshape(s) for x, s in zip(pieces, self._shapes, strict=True))


class ConditionalCategorical(ParametrizedVariable):
    """Categorical variables whose probabilities come from a parametrization.

    For each observation, ``func`` returns an array of shape
    ``(dimension, dep_dim, support_size)``: entry ``[d, c, k]`` is the probability that
    variable ``d`` takes value ``k`` when the variable it is conditioned on takes
    value ``c``. Typical uses are the initial distribution (``dep_dim = 1``) and the
    transition matrices (``dep_dim = support_size = K``) of ``dimension`` chains.

    Args:
        param: Parameters passed to ``func``.
        func: ``func(covariates, index, param, nb_iter, **hyper_parameters)``, see
            `fhmm.parametrizations`.
        support_size: Number of values each variable can take.
        dimension: Number of variables (chains).
        dep_dim: Number of values of the conditioning variable.
        name: Name of the variable.
        **hyper_parameters: Fixed extra keyword arguments of ``func`` (a transition
            ``mask``, ``out_size``, ...).
    """

    def __init__(
        self,
        param: ArrayLike | Sequence[ArrayLike],
        func: Callable[..., Any],
        *,
        support_size: int,
        dimension: int = 1,
        dep_dim: int = 1,
        name: str = "categorical",
        **hyper_parameters: Any,
    ) -> None:
        if support_size < 1:
            msg = (
                "The size of the support of a discrete random variable should be "
                f"positive, got {support_size}."
            )
            raise ValueError(msg)
        super().__init__(param, dimension=dimension, dep_dim=dep_dim, name=name)
        self.support_size = support_size
        self.func = func
        self.hyper_param = hyper_parameters

    def __repr__(self) -> str:
        return (
            f"ConditionalCategorical(name={self.name!r}, dimension={self.dimension}, "
            f"dep_dim={self.dep_dim}, support_size={self.support_size}, "
            f"param={self.shapes})"
        )

    @property
    def hyper_version(self) -> int:
        """Counter incremented whenever the hyper-parameters are reassigned.

        Functions compiled from `func` must be rebuilt when it changes.
        """
        return self._hyper_version

    @property
    def hyper_param(self) -> dict[str, Any]:
        """Fixed keyword arguments of ``func`` (a transition ``mask``, ...).

        Assigning a new dictionary rebuilds the compiled functions, so the change also
        applies to `density_jnp`.
        """
        return self._hyper_param

    @hyper_param.setter
    def hyper_param(self, value: dict[str, Any]) -> None:
        self._hyper_param = dict(value)
        self._version += 1
        self._hyper_version = getattr(self, "_hyper_version", 0) + 1
        bound = partial(self.func, **self._hyper_param)
        single = jax.jit(bound)
        self._single = single
        self._batched = jax.jit(jax.vmap(bound, in_axes=(0, 0, None, None)))

        # The jitted function is created here, not decorated on the class, so that its
        # compilation cache cannot outlive a change of hyper-parameters.
        def density_single(
            param: Sequence[Any],
            eval_val: Any,
            condition: Any,
            index: Any,
            dim_index: Any,
            log: bool,
            covariates: Any,
            nb_iter: Any,
        ) -> jax.Array:
            tmp = single(covariates, index, tuple(param), nb_iter)
            tmp = tmp[:, condition, :][:, :, eval_val][dim_index, :, :]
            if log:
                mask = jnp.abs(tmp) < _TINY
                return jnp.asarray(jnp.log(tmp + mask) * (1 - mask))
            return jnp.asarray(tmp)

        self._density_jnp = jax.jit(density_single, static_argnums=(5,))

    # ------------------------------------------------------------ probabilities

    def conditional_probs(
        self,
        covariates: Any,
        index: ArrayLike,
        param: Sequence[Any] | None = None,
        nb_iter: int = 1,
    ) -> jax.Array:
        """Probability tables of several observations at once.

        Args:
            covariates: One row of covariates per observation (or ``None``).
            index: Patient index of each observation.
            param: Parameters to use, by default the current ones.
            nb_iter: Iteration counter forwarded to ``func``.

        Returns:
            Array of shape ``(n, dimension, dep_dim, support_size)``.
        """
        param = self._param if param is None else param
        out = self._batched(covariates, jnp.asarray(index), tuple(param), nb_iter)
        return jnp.asarray(out)

    def conditional_probs_single(
        self, covariates: Any, index: Any, param: Sequence[Any], nb_iter: int = 1
    ) -> jax.Array:
        """Probability table of one observation, shape ``(dimension, dep_dim, K)``.

        Not vectorized: meant to be called inside a function that is itself
        vectorized and jitted.
        """
        return jnp.asarray(self._single(covariates, index, tuple(param), nb_iter))

    # ---------------------------------------------------------------- densities

    def density(
        self,
        eval_val: ArrayLike | str,
        condition: ArrayLike | str | None = None,
        index: ArrayLike | None = None,
        dim_index: ArrayLike | None = None,
        log: bool = False,
        nb_iter: int = 1,
        covariates: Any = None,
    ) -> NDArray[Any]:
        """Evaluate the probability mass function.

        Args:
            eval_val: Values to evaluate, or ``"all"`` for the whole support.
            condition: Values of the conditioning variable (default ``0``), or
                ``"all"``.
            index: Patient index of each observation; defaults to ``0, 1, ...``.
            dim_index: Variables (chains) to evaluate, by default all.
            log: Return log-probabilities. Entries that are numerically zero get log
                zero, not ``-inf``.
            nb_iter: Iteration counter forwarded to the parametrization.
            covariates: One row of covariates per observation (or ``None``).

        Returns:
            Array of shape ``(n, len(dim_index), len(condition), len(eval_val))``.
        """
        if covariates is None:
            index = (0,)
        elif index is None:
            index = np.arange(len(covariates))
        eval_arr = self._resolve(eval_val, self.support_size, "eval_val")
        cond_arr = (
            np.zeros(1, dtype=int)
            if condition is None
            else self._resolve(condition, self.dep_dim, "condition")
        )
        dims = np.arange(self.dimension) if dim_index is None else np.asarray(dim_index)
        tmp = np.asarray(self.conditional_probs(covariates, index, None, nb_iter))
        tmp = tmp[:, :, cond_arr, :][:, :, :, eval_arr][:, dims, :, :]
        if log:
            mask = np.abs(tmp) < _TINY
            return np.asarray(np.log(tmp + mask) * (1 - mask))
        return tmp

    def log_density(
        self,
        eval_val: ArrayLike | str,
        condition: ArrayLike | str | None = None,
        index: ArrayLike | None = None,
        dim_index: ArrayLike | None = None,
        nb_iter: int = 1,
        covariates: Any = None,
    ) -> NDArray[Any]:
        """Same as `density` with ``log=True``."""
        return self.density(
            eval_val, condition, index, dim_index, True, nb_iter, covariates
        )

    @staticmethod
    def _resolve(value: ArrayLike | str, size: int, what: str) -> NDArray[np.int_]:
        if isinstance(value, str):
            if value != "all":
                msg = f"`{what}` must be an array of values or 'all', got {value!r}."
                raise ValueError(msg)
            return np.arange(size)
        return np.atleast_1d(np.asarray(value, dtype=int))

    def density_jnp(
        self,
        param: Sequence[Any],
        eval_val: Any,
        condition: Any,
        index: Any,
        dim_index: Any,
        log: bool = False,
        nb_iter: int = 1,
        covariates: Any = None,
    ) -> jax.Array:
        """Jitted, differentiable, single-observation version of `density`.

        Unlike `density`, the parameters are passed explicitly and the result has shape
        ``(len(dim_index), len(condition), len(eval_val))``. ``eval_val``,
        ``condition`` and ``dim_index`` must be integer arrays.
        """
        if covariates is None:
            index = (0,)
        out = self._density_jnp(
            param, eval_val, condition, index, dim_index, log, covariates, nb_iter
        )
        return jnp.asarray(out)

    # ----------------------------------------------------------------- sampling

    def sample(
        self,
        rng: np.random.Generator | np.random.RandomState,
        condition: ArrayLike | None,
        index: ArrayLike,
        covariates: Any = None,
        nb_iter: int = 1,
    ) -> NDArray[np.int_]:
        """Draw one value per observation and variable.

        Args:
            rng: Source of randomness.
            condition: Value of the conditioning variable of every (observation,
                variable) pair, flattened to ``n * dimension`` entries; ``None`` means
                all zeros.
            index: Patient index of each of the ``n`` observations.
            covariates: One row of covariates per observation; defaults to zeros.
            nb_iter: Iteration counter forwarded to the parametrization.

        Returns:
            Integer array of shape ``(n, dimension)``.
        """
        index = np.asarray(index)
        if covariates is None:
            covariates = np.zeros(index.shape)
        n = len(index)
        cond = (
            np.zeros(n * self.dimension, dtype=int)
            if condition is None
            else np.asarray(condition, dtype=int).reshape(-1)
        )
        table = np.asarray(self.conditional_probs(covariates, index, None, nb_iter))
        table = table.reshape(-1, self.dep_dim, self.support_size)
        prob = table[np.arange(n * self.dimension), cond, :]
        uniform = rng.random((n * self.dimension, 1))
        draws = (prob.cumsum(axis=-1) > uniform).argmax(axis=-1)
        return draws.reshape(n, self.dimension)
