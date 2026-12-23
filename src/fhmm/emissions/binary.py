"""Emission of independent binary outputs with a logistic link.

For an observation ``y`` (``p`` binary outputs, possibly with missing values) and the
linear predictor ``e = sum_c eta[c, h_c]`` of the hidden states, the weighted
negative log-likelihood of output ``j`` is::

    w_j * ( a_j * y * softplus(-e) + (1 - y) * softplus(e) )

where ``w`` and ``a`` are the two rows of ``class_weight`` (see
`fhmm.emissions.variables.ParametricBernoulli`). Its expectation under independent
hidden states has no closed form when there are several chains, so the E-step and the
M-step use a bound, chosen by ``approximation``:

``"tanh"``
    The variational bound of Jaakkola and Jordan, a quadratic minorant of the
    log-likelihood that is tight at ``|e| = xi``. The parameter ``xi`` is set to the
    optimal ``sqrt(E[e^2])``, recomputed from the posterior at each call.
``"taylor"``
    A second-order Taylor expansion of the expectation around ``E[e]``.
``"exact"``
    The exact expectation, summing over the ``K^C`` joint states (small models only).

The log-potentials of the E-step are the gradient of the same expected loss with respect
to the posterior, so that the E-step and the M-step optimize the same bound.
"""

from functools import partial
from typing import Any, Literal, get_args

import jax
import jax.numpy as jnp
import numpy as np
from jax.nn import softplus
from jax.scipy.special import expit
from numpy.typing import ArrayLike, NDArray

from fhmm.emissions.base import BaseEmission, joint_predictor
from fhmm.emissions.variables import ParametricBernoulli
from fhmm.penalties import PenaltySpec
from fhmm.utils.data import row_selection
from fhmm.utils.numerics import float64

Approximation = Literal["tanh", "taylor", "exact"]
_APPROXIMATIONS: tuple[str, ...] = get_args(Approximation)
_XI_MIN = 1e-8


def normalize_class_weight(
    output_weight: ArrayLike, positive_weight: ArrayLike | None = None
) -> NDArray[np.float64]:
    """Class weights in the form expected by `ParametricBernoulli`.

    Args:
        output_weight: Weight of each output, shape ``(p,)``.
        positive_weight: Total weight of the positive class of each output, shape
            ``(p,)``, i.e. the product of the output weight and of the relative weight
            of the positive class. By default the positive class is not reweighted.

    Returns:
        Array of shape ``(2, 1, p)``: the output weights, and the weights of the
        positive class relative to the negative one.
    """
    weight = np.asarray(output_weight, dtype=np.float64).reshape(-1)
    positive = weight if positive_weight is None else positive_weight
    positive = np.asarray(positive, dtype=np.float64).reshape(-1)
    if positive.shape != weight.shape:
        msg = "`output_weight` and `positive_weight` must have the same shape."
        raise ValueError(msg)
    if np.any(weight <= 0) or np.any(positive <= 0):
        msg = "Class weights must be positive."
        raise ValueError(msg)
    return np.stack((weight, positive / weight))[:, None, :]


def _moments(eta: Any, gamma: Any, n_chain: int, n_states: int) -> tuple[Any, Any]:
    """Mean and variance of the linear predictor, ``(n, p)`` each.

    ``eta`` is ``(n or 1, p, C*K)`` and ``gamma`` is ``(n, C*K)``.
    """
    weighted = eta * gamma[:, None, :]
    mean = weighted.sum(axis=-1)
    chains = weighted.reshape(*weighted.shape[:-1], n_chain, n_states).sum(axis=-1)
    second = (eta**2 * gamma[:, None, :]).sum(axis=-1)
    return mean, second - (chains**2).sum(axis=-1)


@partial(jax.jit, static_argnums=(2, 3))
def _optimal_xi(eta: Any, gamma: Any, n_chain: int, n_states: int) -> Any:
    mean, variance = _moments(eta, gamma, n_chain, n_states)
    return jax.lax.stop_gradient(
        jnp.maximum(jnp.sqrt(jnp.abs(variance + mean**2)), _XI_MIN)
    )


def _expected_softplus(eta: Any, gamma: Any, n_chain: int, n_states: int) -> Any:
    """``E[softplus(e)]`` summing over the joint states of the chains, ``(n, p)``."""
    eta = eta.reshape(*eta.shape[:2], n_chain, n_states)
    gamma = gamma.reshape(-1, n_chain, n_states)
    joint = eta[:, :, 0, :]  # (n or 1, p, K)
    prob = gamma[:, 0, :]  # (n, K)
    for c in range(1, n_chain):
        joint = (joint[..., :, None] + eta[:, :, None, c, :]).reshape(
            *joint.shape[:2], -1
        )
        prob = (prob[:, :, None] * gamma[:, None, c, :]).reshape(prob.shape[0], -1)
    return jnp.einsum("ns,nps->np", prob, softplus(joint))


def _expected_loss(
    eta: Any,
    gamma: Any,
    y: Any,
    mask: Any,
    weight: Any,
    class_weight: Any,
    xi: Any,
    kind: str,
    n_chain: int,
    n_states: int,
) -> Any:
    """Sum of the expected negative log-likelihood (or its bound) over the rows."""
    output_weight, positive = class_weight[0], class_weight[1]  # (1, p)
    negative_part = 1 - y * (1 - positive)  # (n, p)
    mean, variance = _moments(eta, gamma, n_chain, n_states)
    if kind == "exact":
        inner = (
            -y * positive * mean
            + _expected_softplus(eta, gamma, n_chain, n_states) * negative_part
        )
    elif kind == "taylor":
        sigma = expit(mean)
        curvature = sigma * (1 - sigma) / 2 * variance
        inner = -y * positive * mean + (softplus(mean) + curvature) * negative_part
    else:  # tanh
        second_moment = variance + mean**2
        constant = -softplus(-xi) - xi / 2 + jnp.tanh(xi / 2) / 4 * xi
        slope = jnp.tanh(xi / 2) / (4 * xi)
        inner = -(
            y * positive * mean
            + (constant - mean / 2 - slope * second_moment) * negative_part
        )
    return jnp.sum(inner * mask * output_weight * weight[:, None])


class BinaryEmission(BaseEmission):
    """Binary outputs with a logistic link.

    Args:
        variable: The `fhmm.emissions.variables.ParametricBernoulli` variable.
        approximation: ``"tanh"``, ``"taylor"`` or ``"exact"``, see the module
            documentation.
        **kwargs: Penalties, constraints and solver options, see `BaseEmission`.

    Missing observations (NaN) do not contribute.
    """

    variable: ParametricBernoulli

    def __init__(
        self,
        variable: ParametricBernoulli,
        *,
        approximation: Approximation = "tanh",
        penalty: PenaltySpec | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(variable, penalty=penalty, **kwargs)
        self.approximation = approximation
        self._logh_key: Any = None
        self._logh_fn: Any = None

    @property
    def approximation(self) -> Approximation:
        """The bound used by the E-step and the M-step."""
        return self._approximation

    @approximation.setter
    def approximation(self, value: Approximation) -> None:
        if value not in _APPROXIMATIONS:
            msg = f"`approximation` must be one of {_APPROXIMATIONS}, got {value!r}."
            raise ValueError(msg)
        self._approximation: Approximation = value

    def _cache_key(self) -> Any:
        return (self.variable.hyper_version, self._approximation)

    # ------------------------------------------------------------- data

    def _split(self, obs: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        y = np.asarray(obs, dtype=np.float64)
        if y.ndim != 2 or y.shape[1] != self.dimension:
            msg = f"`obs` must have shape (N, {self.dimension}), got {y.shape}."
            raise ValueError(msg)
        observed = ~np.isnan(y)
        return np.where(observed, y, 0.0), observed.astype(np.float64)

    def _xi(self, eta: Any, gamma: Any) -> Any:
        """Optimal variational parameter of the tanh bound, ``sqrt(E[e^2])``."""
        return _optimal_xi(eta, gamma, self.n_chain, self.n_states)

    def _prepare(
        self,
        obs: ArrayLike,
        gamma: ArrayLike,
        index: ArrayLike | None,
        weight: ArrayLike | None,
        *,
        joint: bool = False,
    ) -> tuple[tuple[Any, ...], float]:
        y, mask = self._split(obs)
        n_rows = y.shape[0]
        post = (
            self._check_joint(gamma, n_rows)
            if joint
            else self._check_gamma(gamma, n_rows)
        )
        rows, w, count = row_selection(weight, n_rows)
        y, mask, post = y[rows], mask[rows], post[rows]
        selected = self._select_index(index, rows)
        flat = post.reshape(post.shape[0], -1)
        xi = None
        if self._approximation == "tanh" and not joint:
            eta = self.variable.linear_predictor(selected)
            xi = np.asarray(self._xi(eta, flat))
        arrays = (y, mask, flat, selected, w, self.variable.class_weight, xi)
        return arrays, float(mask[:count].sum())

    def _sum_loss(self, theta: Any, *arrays: Any) -> Any:
        y, mask, gamma, index, w, class_weight, xi = arrays
        eta = self.variable.reshape_to_linear_predictor(theta, index)
        return _expected_loss(
            eta,
            gamma,
            y,
            mask,
            w,
            class_weight,
            xi,
            self._approximation,
            self.n_chain,
            self.n_states,
        )

    def _sum_loss_joint(self, theta: Any, *arrays: Any) -> Any:
        y, mask, post, index, w, class_weight, _ = arrays
        eta = self.variable.reshape_to_linear_predictor(theta, index)
        joint = joint_predictor(eta, self.n_chain, self.n_states)  # (m, p, S)
        output_weight, positive = class_weight[0], class_weight[1]  # (1, p)
        yy = y[:, :, None]
        terms = output_weight[:, :, None] * (
            yy * positive[:, :, None] * joint
            - softplus(joint) * (positive[:, :, None] * yy + 1 - yy)
        )
        loglik = (terms * mask[:, :, None]).sum(axis=1)  # (n, S)
        return -jnp.sum(w * jnp.sum(post * loglik, axis=-1))

    def _flat(self) -> NDArray[np.float64]:
        return self.variable.flatten_param()

    def _load(self, theta: NDArray[np.float64]) -> None:
        self.variable.param = tuple(
            np.asarray(block) for block in self.variable.reshape_param(theta)
        )

    # ------------------------------------------------------------ E-step

    def _logh_function(self) -> Any:
        key = self._cache_key()
        if self._logh_fn is None or key != self._logh_key:
            kind, n_chain, n_states = self._approximation, self.n_chain, self.n_states

            def loss(gamma: Any, eta: Any, y: Any, mask: Any, w: Any, cw: Any) -> Any:
                xi = self._xi(eta, gamma) if kind == "tanh" else None
                return _expected_loss(
                    eta, gamma, y, mask, w, cw, xi, kind, n_chain, n_states
                )

            self._logh_fn = jax.jit(jax.grad(loss))
            self._logh_key = key
        return self._logh_fn

    @float64
    def variational_logh(
        self,
        obs: ArrayLike,
        gamma: ArrayLike,
        *,
        index: ArrayLike | None = None,
        weight: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        y, mask = self._split(obs)
        n_rows = y.shape[0]
        post = self._check_gamma(gamma, n_rows).reshape(n_rows, -1)
        w = self._weights(weight, n_rows)
        eta = self.variable.linear_predictor(
            None if index is None else np.asarray(index, dtype=int)
        )
        gradient = self._logh_function()(
            post, eta, y, mask, w, self.variable.class_weight
        )
        return np.asarray(-gradient, dtype=np.float64).reshape(
            n_rows, self.n_chain, self.n_states
        )

    # ------------------------------------------------------ exact inference

    def joint_loglik(
        self,
        obs: ArrayLike,
        *,
        index: ArrayLike | None = None,
        weight: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        y, mask = self._split(obs)
        n_rows = y.shape[0]
        w = self._weights(weight, n_rows)
        eta = self.variable.linear_predictor(
            None if index is None else np.asarray(index, dtype=int)
        )
        joint = joint_predictor(eta, self.n_chain, self.n_states)  # (n or 1, p, K^C)
        output_weight, positive = (
            self.variable.class_weight[0],
            self.variable.class_weight[1],
        )
        yy = y[:, :, None]
        terms = output_weight[:, :, None] * (
            yy * positive[:, :, None] * joint
            - np.logaddexp(0.0, joint) * (positive[:, :, None] * yy + 1 - yy)
        )
        loglik = (terms * mask[:, :, None]).sum(axis=1) * w[:, None]
        return np.asarray(loglik.reshape(n_rows, *([self.n_states] * self.n_chain)))
