"""Parametrizations of the initial, transition and emission distributions.

Each function maps a tuple of parameter arrays (see `fhmm.penalties` for how
parameters are laid out) to a distribution, and is differentiable with JAX. The model
calls them as ``func(covariates, index, param, t, **hyper_parameters)`` for the initial
and transition distributions, so ``index`` and ``t`` are part of the common signature
even when a parametrization does not use them. Custom parametrizations only need to
follow the same signature.

Notation: ``C`` chains, ``K`` states per chain, ``p`` output dimensions and ``q``
covariates. Every parametrization comes with a ``*_penalty`` factory returning the
`Penalty` that goes with it.

Initial distribution
    `initial_simple`, `initial_gamma`
Transition matrix
    `transition_simple`, `transition_covariates`
Emission linear predictor
    `emission_simple`, `emission_monotone`
"""

from collections.abc import Sequence
from typing import Any

import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import ArrayLike, NDArray

from fhmm.penalties import NonSmoothTerm, Penalty, SmoothTerm, l2
from fhmm.utils.numerics import softmax

Params = Sequence[Any]
"""Tuple of parameter arrays."""

# --------------------------------------------------------------------------------------
# Initial distribution
# --------------------------------------------------------------------------------------


def initial_simple(
    _covariates: ArrayLike | None,
    _index: Any,
    param: Params,
    _t: Any,
    **_kwargs: Any,
) -> Array:
    """Softmax of free logits.

    Args:
        param: ``(logits,)`` with ``logits`` of shape ``(C, 1, K)``.

    Returns:
        Initial probabilities, shape ``(C, 1, K)``.
    """
    if len(param) != 1:
        msg = f"Expected 1 parameter block, got {len(param)}."
        raise ValueError(msg)
    return softmax(jnp.asarray(param[0]), axis=-1)


def initial_gamma(
    covariates: ArrayLike,
    _index: Any,
    param: Params,
    _t: Any,
    out_size: int,
    **_kwargs: Any,
) -> Array:
    """Unimodal initial distribution, a discretized gamma depending on covariates.

    The probability of starting in state ``i = 1, ..., K`` is proportional to
    ``i**(alpha - 1) * exp(-beta * i)`` with ``alpha = alpha_0 + w @ x``, where ``x``
    are the covariates.

    Args:
        covariates: Covariates ``x``, ``q`` values.
        param: ``(alpha_0, beta, w)`` of shapes ``(C, 1, 1)``, ``(C, 1, 1)`` and
            ``(C, 1, q)``.
        out_size: Number of states ``K``.

    Returns:
        Initial probabilities, shape ``(C, 1, K)``.
    """
    if len(param) != 3:
        msg = f"Expected 3 parameter blocks, got {len(param)}."
        raise ValueError(msg)
    alpha_0, beta, weights = (jnp.asarray(p) for p in param)
    x = jnp.asarray(covariates).reshape(-1, 1)
    alpha = alpha_0 + jnp.matmul(weights, x)  # C x 1 x 1
    i = np.arange(1, out_size + 1).reshape(1, 1, out_size)
    return softmax(np.log(i) * (alpha - 1) - i * beta, axis=-1)


def initial_gamma_penalty(template: Params) -> Penalty:
    """Gaussian priors of `initial_gamma`, as L2 penalties.

    ``alpha_0`` and ``beta`` are shrunk towards 1 and the covariate weights ``w``
    towards 0. With ``alpha_0 = beta = 1`` and ``w = 0`` the initial distribution is
    proportional to ``exp(-i)``.

    Args:
        template: Parameters of `initial_gamma` (or arrays of the same shapes).
    """
    return Penalty(
        template,
        smooth=[SmoothTerm(l2, (2,)), SmoothTerm(l2, (0, 1), (1.0,))],
    )


# --------------------------------------------------------------------------------------
# Transition matrix
# --------------------------------------------------------------------------------------


def band_mask(n_states: int, bandwidth: int = 1) -> NDArray[np.float64]:
    """Allowed transitions of a chain that moves by at most ``bandwidth`` states.

    Returns:
        Array of shape ``(K, K)``: entry ``[i, j]`` is 1 if ``|i - j| <= bandwidth``
        and 0 otherwise.
    """
    if bandwidth < 0:
        msg = f"`bandwidth` must be non-negative, got {bandwidth}."
        raise ValueError(msg)
    offset = np.abs(np.arange(n_states)[:, None] - np.arange(n_states)[None, :])
    return (offset <= bandwidth).astype(np.float64)


def transition_simple(
    _covariates: ArrayLike | None,
    _index: Any,
    param: Params,
    _t: Any,
    mask: ArrayLike | None = None,
    **_kwargs: Any,
) -> Array:
    """Row-wise softmax of free logits, restricted to the allowed transitions.

    Args:
        param: ``(logits,)`` with ``logits`` of shape ``(C, K, K)``.
        mask: Allowed transitions, 1 where a transition is possible and 0 elsewhere.

    Returns:
        Transition matrices, shape ``(C, K, K)``; rows sum to one.
    """
    if len(param) != 1:
        msg = f"Expected 1 parameter block, got {len(param)}."
        raise ValueError(msg)
    return softmax(jnp.asarray(param[0]), axis=-1, mask=mask)


def transition_covariates(
    covariates: ArrayLike,
    _index: Any,
    param: Params,
    _t: Any,
    mask: ArrayLike | None = None,
    **_kwargs: Any,
) -> Array:
    """Transition matrix whose logits depend on covariates through the origin state.

    The logit of moving from state ``i`` to ``j`` is ``alpha[i, j] + f_l(x, i)`` if
    ``i > j`` (improvement) and ``alpha[i, j] + f_r(x, i)`` if ``j > i`` (worsening),
    with ``f_l(x, i) = W_l[i] @ x`` and ``f_r(x, i) = W_r[i] @ x``.

    Args:
        covariates: Covariates ``x``, ``q`` values.
        param: ``(alpha, W_r, W_l)`` of shapes ``(C, K, K)``, ``(C, K, q)`` and
            ``(C, K, q)``.
        mask: Allowed transitions, 1 where a transition is possible and 0 elsewhere.

    Returns:
        Transition matrices, shape ``(C, K, K)``; rows sum to one.
    """
    if len(param) != 3:
        msg = f"Expected 3 parameter blocks, got {len(param)}."
        raise ValueError(msg)
    alpha, w_right, w_left = (jnp.asarray(p) for p in param)
    n_state = w_left.shape[-2]
    i = np.arange(n_state).reshape(-1, 1)
    improving = (i - i.T > 0).reshape(1, n_state, n_state)
    worsening = (i.T - i > 0).reshape(1, n_state, n_state)
    x = jnp.asarray(covariates).reshape(1, -1, 1)
    effect_improving = jnp.matmul(w_left, x)  # C x K x 1
    effect_worsening = jnp.matmul(w_right, x)  # C x K x 1
    logits = alpha + effect_improving * improving + effect_worsening * worsening
    return softmax(logits, axis=-1, mask=mask)


def transition_covariates_penalty(template: Params) -> Penalty:
    """Gaussian priors of `transition_covariates`: the covariate weights shrink to 0."""
    return Penalty(template, smooth=[SmoothTerm(l2, (1, 2))])


# --------------------------------------------------------------------------------------
# Emission linear predictor
# --------------------------------------------------------------------------------------


def _first_chain_intercept(
    intercept: ArrayLike, index: ArrayLike | None, dimension: int, dep_dim: int
) -> Array:
    """Select the intercepts and place them on the first chain, ``(n, p, C, 1)``.

    A shared intercept (``p`` values, or shape ``(1, p)``) gives ``n = 1``. A
    patient-specific intercept of shape ``(n_patients, p)`` is indexed by ``index``.
    """
    intercept = jnp.asarray(intercept)
    if intercept.ndim == 1 or intercept.shape[0] == 1:
        intercept = intercept.reshape(1, -1)
    else:
        if index is None:
            msg = "`index` is required for a patient-specific intercept."
            raise ValueError(msg)
        intercept = intercept[jnp.asarray(index), :]
    intercept = intercept.reshape(-1, dimension, 1)
    padded = jnp.concatenate(
        (intercept, jnp.zeros((intercept.shape[0], dimension, dep_dim - 1))), axis=-1
    )
    return padded[..., None]


def emission_simple(
    mu: Params,
    index: ArrayLike | None,
    dimension: int,
    dep_dim: int,
    no_intercept: bool = False,
) -> Array:
    """Linear predictor with a free effect for every (chain, state) pair.

    Args:
        mu: ``(intercept, effects)``. ``intercept`` is shared (``p`` values) or
            patient-specific (shape ``(n_patients, p)``); ``effects`` has shape
            ``(p, C, K)``.
        index: Patient of each observation, used to select the rows of a
            patient-specific intercept. Ignored for a shared intercept.
        dimension: Number of output dimensions ``p``.
        dep_dim: Number of chains ``C``.
        no_intercept: Return only the effects, shape ``(p, C*K)``.

    Returns:
        Linear predictor of shape ``(n, p, C*K)``, with ``n = len(index)`` for a
        patient-specific intercept and ``n = 1`` otherwise. The intercept is added to
        the first chain only.
    """
    if len(mu) != 2:
        msg = f"Expected 2 parameter blocks, got {len(mu)}."
        raise ValueError(msg)
    effects = jnp.asarray(mu[1])
    if no_intercept:
        return effects.reshape(dimension, -1)
    intercept = _first_chain_intercept(mu[0], index, dimension, dep_dim)
    return (effects + intercept).reshape(intercept.shape[0], dimension, -1)


def emission_monotone(
    mu: Params,
    index: ArrayLike | None,
    dimension: int,
    dep_dim: int,
    no_intercept: bool = False,
) -> Array:
    """Linear predictor that is monotone in the state of every chain.

    The effect of state ``k`` of a chain is the cumulative sum of the increments up to
    ``k``, with state 1 as reference (effect zero). If the increments have a leading
    axis of size 2, they are written as ``increase - decrease`` with both parts
    non-negative, so that each chain is either non-decreasing or non-increasing; a
    group lasso on the two parts (see `emission_monotone_penalty`) selects the
    direction.

    Args:
        mu: ``(intercept, increments)``. ``intercept`` is shared (``p`` values) or
            patient-specific (shape ``(n_patients, p)``); ``increments`` has shape
            ``(2, p, C, K-1)`` (increase and decrease parts: only a four-dimensional
            array whose first three axes are ``(2, p, C)`` is read this way), or any
            other shape holding ``p * C * (K-1)`` free increments, such as
            ``(p, C, K-1)``.
        index: Patient of each observation, used to select the rows of a
            patient-specific intercept. Ignored for a shared intercept.
        dimension: Number of output dimensions ``p``.
        dep_dim: Number of chains ``C``.
        no_intercept: Return only the cumulative effects, shape ``(p, C*K)``.

    Returns:
        Linear predictor of shape ``(n, p, C*K)``, with ``n = len(index)`` for a
        patient-specific intercept and ``n = 1`` otherwise. The intercept is added to
        the first chain only.
    """
    if len(mu) != 2:
        msg = f"Expected 2 parameter blocks, got {len(mu)}."
        raise ValueError(msg)
    increments = jnp.asarray(mu[1])
    if increments.ndim == 4 and increments.shape[:3] == (2, dimension, dep_dim):
        increments = increments[0] - increments[1]
    if increments.size % (dimension * dep_dim) != 0:
        msg = (
            f"The increments ({increments.size} values) must hold p * C * (K - 1) "
            f"values, with p={dimension} and C={dep_dim}."
        )
        raise ValueError(msg)
    increments = increments.reshape(dimension, dep_dim, -1)  # p x C x (K-1)
    cumulative = jnp.cumsum(
        jnp.concatenate((jnp.zeros((dimension, dep_dim, 1)), increments), axis=-1),
        axis=-1,
    )  # p x C x K
    if no_intercept:
        return cumulative.reshape(dimension, -1)
    intercept = _first_chain_intercept(mu[0], index, dimension, dep_dim)
    return (cumulative + intercept).reshape(intercept.shape[0], dimension, -1)


def emission_monotone_penalty(template: Params) -> Penalty:
    """Weighted group lasso on the increments of `emission_monotone`.

    The increments are the last parameter block. Groups are formed along the last axis.
    """
    return Penalty(template, nonsmooth=[NonSmoothTerm("glasso", (-1,), -1)])


__all__ = [
    "band_mask",
    "emission_monotone",
    "emission_monotone_penalty",
    "emission_simple",
    "initial_gamma",
    "initial_gamma_penalty",
    "initial_simple",
    "transition_covariates",
    "transition_covariates_penalty",
    "transition_simple",
]
