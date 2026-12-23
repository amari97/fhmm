"""Emission of Gaussian outputs with a covariance shared by all hidden states.

The observation ``y`` of an individual in hidden states ``h`` is
``N(sum_c mu[c, h_c], Sigma)``. The expected log-likelihood under independent
chains has a closed form, so the M-step is exact and no bound is needed. The
parameters of the M-step are those of `fhmm.emissions.variables.MultivariateNormal`:
the Cholesky parametrization of the covariance, followed by the mean blocks. The
penalties and constraints refer to the mean blocks only.

Complete data is required: the observations must not contain missing values.
"""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_triangular as np_solve_triangular

from fhmm.emissions.base import BaseEmission, joint_predictor
from fhmm.emissions.variables import MultivariateNormal
from fhmm.penalties import PenaltySpec
from fhmm.utils.data import row_selection
from fhmm.utils.numerics import float64


def _expected_loss(
    chol: Any,
    eta: Any,
    gamma: Any,
    y: Any,
    weight: Any,
    n_chain: int,
    n_states: int,
) -> Any:
    """Sum over the rows of the expected negative log-likelihood.

    ``eta`` is ``(n or 1, p, C*K)``, ``gamma`` is ``(n, C*K)``.
    """
    p = chol.shape[0]
    inv_chol = solve_triangular(chol, jnp.eye(p), lower=True)
    inv = inv_chol.T @ inv_chol  # inverse of the covariance
    log_det = 2 * jnp.sum(jnp.log(jnp.diag(chol)))

    weighted = eta * gamma[:, None, :]  # (n, p, C*K)
    chains = weighted.reshape(*weighted.shape[:2], n_chain, n_states).sum(axis=-1)
    mean = chains.sum(axis=-1)  # (n, p)
    # E[(sum_c mu_c)' inv (sum_c mu_c)] for independent chains.
    within = jnp.einsum("npj,pq,nqj->nj", eta, inv, eta)  # (n or 1, C*K)
    quad = (
        jnp.einsum("np,pq,nq->n", mean, inv, mean)
        - jnp.einsum("npc,pq,nqc->n", chains, inv, chains)
        + jnp.sum(gamma * within, axis=-1)
    )
    cross = -2 * jnp.einsum("np,pq,nq->n", mean, inv, y)
    yy = jnp.einsum("np,pq,nq->n", y, inv, y)
    const = p * jnp.log(2 * jnp.pi) + log_det
    return jnp.sum(weight * ((yy + cross + quad) / 2 + const / 2))


class GaussianEmission(BaseEmission):
    """Gaussian outputs.

    Args:
        variable: The `fhmm.emissions.variables.MultivariateNormal` variable.
        penalty: Penalty on the mean blocks (not on the covariance), see
            `BaseEmission`.
        **kwargs: Penalties, constraints and solver options, see `BaseEmission`.
    """

    variable: MultivariateNormal

    def __init__(
        self,
        variable: MultivariateNormal,
        *,
        penalty: PenaltySpec | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(variable, penalty=penalty, **kwargs)
        self._logh_key: Any = None
        self._logh_fn: Any = None

    @property
    def _offset(self) -> int:
        p = self.variable.dimension
        return p * (p + 1) // 2

    # ------------------------------------------------------------- data

    def _check_obs(self, obs: ArrayLike) -> NDArray[np.float64]:
        y = np.asarray(obs, dtype=np.float64)
        if y.ndim != 2 or y.shape[1] != self.dimension:
            msg = f"`obs` must have shape (N, {self.dimension}), got {y.shape}."
            raise ValueError(msg)
        if np.isnan(y).any():
            msg = "Missing values are not supported by the Gaussian emission."
            raise ValueError(msg)
        return y

    def _prepare(
        self,
        obs: ArrayLike,
        gamma: ArrayLike,
        index: ArrayLike | None,
        weight: ArrayLike | None,
        *,
        joint: bool = False,
    ) -> tuple[tuple[Any, ...], float]:
        y = self._check_obs(obs)
        post = (
            self._check_joint(gamma, y.shape[0])
            if joint
            else self._check_gamma(gamma, y.shape[0])
        )
        rows, w, count = row_selection(weight, y.shape[0])
        arrays = (
            y[rows],
            post[rows].reshape(len(rows), -1),
            self._select_index(index, rows),
            w,
        )
        return arrays, float(count)

    def _sum_loss(self, theta: Any, *arrays: Any) -> Any:
        y, gamma, index, w = arrays
        chol, eta = self.variable.reshape_to_linear_predictor(theta, index)
        return _expected_loss(chol, eta, gamma, y, w, self.n_chain, self.n_states)

    def _sum_loss_joint(self, theta: Any, *arrays: Any) -> Any:
        y, post, index, w = arrays
        chol, eta = self.variable.reshape_to_linear_predictor(theta, index)
        p = chol.shape[0]
        joint = joint_predictor(eta, self.n_chain, self.n_states)  # (m, p, S)
        diff = y[:, :, None] - joint  # (n, p, S)
        flat = diff.transpose(1, 0, 2).reshape(p, -1)
        z = solve_triangular(chol, flat, lower=True)
        quad = (z**2).sum(axis=0).reshape(diff.shape[0], diff.shape[2])
        log_det = 2 * jnp.sum(jnp.log(jnp.diag(chol)))
        loss = (p * jnp.log(2 * jnp.pi) + log_det + quad) / 2  # (n, S)
        return jnp.sum(w * jnp.sum(post * loss, axis=-1))

    def _flat(self) -> NDArray[np.float64]:
        return self.variable.flatten_param()

    def _load(self, theta: NDArray[np.float64]) -> None:
        chol, mu = self.variable.reshape_param(theta, use_jnp=False)
        self.variable.chol = chol
        self.variable.param = tuple(np.asarray(block) for block in mu)

    # ------------------------------------------------------------ E-step

    @float64
    def variational_logh(
        self,
        obs: ArrayLike,
        gamma: ArrayLike,
        *,
        index: ArrayLike | None = None,
        weight: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        y = self._check_obs(obs)
        n_rows = y.shape[0]
        post = self._check_gamma(gamma, n_rows).reshape(n_rows, -1)
        w = self._weights(weight, n_rows)
        eta = self.variable.linear_predictor(
            None if index is None else np.asarray(index, dtype=int)
        )
        key = self.variable.hyper_version
        if self._logh_fn is None or key != self._logh_key:
            n_chain, n_states = self.n_chain, self.n_states

            def loss(g: Any, chol: Any, eta: Any, y: Any, w: Any) -> Any:
                return _expected_loss(chol, eta, g, y, w, n_chain, n_states)

            self._logh_fn = jax.jit(jax.grad(loss))
            self._logh_key = key
        gradient = self._logh_fn(post, self.variable.chol, eta, y, w)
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
        y = self._check_obs(obs)
        n_rows, p = y.shape
        w = self._weights(weight, n_rows)
        eta = self.variable.linear_predictor(
            None if index is None else np.asarray(index, dtype=int)
        )
        joint = joint_predictor(eta, self.n_chain, self.n_states)  # (n or 1, p, K^C)
        diff = y[:, :, None] - joint  # (n, p, S)
        n_joint = diff.shape[-1]
        flat = diff.transpose(1, 0, 2).reshape(p, -1)
        z = np_solve_triangular(self.variable.chol, flat, lower=True)
        quad = (z**2).sum(axis=0).reshape(n_rows, n_joint)
        loglik = -0.5 * (p * np.log(2 * np.pi) + self.variable.log_det + quad)
        loglik = loglik * w[:, None]
        return np.asarray(loglik.reshape(n_rows, *([self.n_states] * self.n_chain)))
