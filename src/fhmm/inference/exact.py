"""Exact inference over the joint hidden state of all chains.

The joint state ``(h_1, ..., h_C)`` takes ``K^C`` values and the joint transition
matrix is the Kronecker product of the chain matrices. Forward-backward is run on the
joint state without forming the ``K^C x K^C`` matrix (see
`fhmm.utils.numerics.kron_matvec`), which costs ``O(C K^(C+1))`` per time step and
observation. Use it when ``K^C`` is small, or as a reference for the variational
approximation.

Shapes: ``N`` observations, ``C`` chains and ``K`` states per chain. Distributions
over the joint state have shape ``(N, K, ..., K)`` with ``C`` state axes.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fhmm.distributions import ConditionalCategorical
from fhmm.inference.forward_backward import Sequences, transition_matrices
from fhmm.utils.numerics import kron_matvec, kron_vecmat, normalize_prob


@dataclass(frozen=True, eq=False)
class ExactPosterior:
    """Result of an exact forward-backward pass.

    Attributes:
        gamma: Smoothing distribution of the joint state, ``(N, K, ..., K)``.
        alpha: Filtering distribution of the joint state, ``(N, K, ..., K)``.
        beta: Scaled backward messages, ``(N, K, ..., K)``. Each row is defined up to
            a positive factor: only ratios between states are meaningful.
        log_norm: Sum over sequences of the log marginal likelihood
            ``log sum_h p(h) prod_t exp(emission_loglik)``.
    """

    gamma: NDArray[np.float64]
    alpha: NDArray[np.float64]
    beta: NDArray[np.float64]
    log_norm: float


def marginals(joint: ArrayLike) -> NDArray[np.float64]:
    """Distribution of each chain, from a distribution of the joint state.

    Args:
        joint: Array of shape ``(N, K, ..., K)``.

    Returns:
        Array of shape ``(N, C, K)``.
    """
    joint = np.asarray(joint, dtype=np.float64)
    n_chain = joint.ndim - 1
    axes = range(1, n_chain + 1)
    return np.stack(
        [joint.sum(axis=tuple(a for a in axes if a != c)) for c in axes], axis=1
    )


def _check_inputs(
    emission_loglik: NDArray[np.float64],
    sequences: Sequences,
    initial: ConditionalCategorical,
    transition: ConditionalCategorical,
    compute_transition: NDArray[np.bool_] | None,
) -> None:
    n_chain = emission_loglik.ndim - 1
    n_state = emission_loglik.shape[1] if n_chain else 0
    expected = (sequences.n_rows,) + (n_state,) * n_chain
    if n_chain < 1 or emission_loglik.shape != expected:
        msg = (
            f"`emission_loglik` must have shape ({sequences.n_rows}, K, ..., K), "
            f"got {emission_loglik.shape}."
        )
        raise ValueError(msg)
    for name, var in (("initial", initial), ("transition", transition)):
        if var.dimension != n_chain or var.support_size != n_state:
            msg = (
                f"The {name} distribution has {var.dimension} chains with "
                f"{var.support_size} states, but `emission_loglik` has {n_chain} "
                f"and {n_state}."
            )
            raise ValueError(msg)
    if np.isnan(emission_loglik).any() or (emission_loglik == np.inf).any():
        msg = "`emission_loglik` must not contain NaN or +inf."
        raise ValueError(msg)
    if compute_transition is not None and compute_transition.shape != (
        sequences.n_rows,
    ):
        msg = "`compute_transition` must have one entry per row."
        raise ValueError(msg)


def _outer(marginal: NDArray[np.float64]) -> NDArray[np.float64]:
    """Joint distribution of independent chains, ``(n, C, K)`` -> ``(n, K, ..., K)``."""
    n, n_chain, n_state = marginal.shape
    out = marginal[:, 0]
    for c in range(1, n_chain):
        out = out[..., None] * marginal[:, c].reshape((n,) + (1,) * c + (n_state,))
    return out


def _shifted_exp(
    loglik: NDArray[np.float64],
) -> tuple[NDArray[Any], NDArray[Any]]:
    """``exp(loglik)`` shifted by its maximum over the joint states, and the maximum."""
    axes = tuple(range(1, loglik.ndim))
    peak = loglik.max(axis=axes, keepdims=True)
    peak = np.where(np.isfinite(peak), peak, 0.0)
    return np.exp(loglik - peak), peak.reshape(-1)


def forward_backward_exact(
    emission_loglik: ArrayLike,
    sequences: Sequences,
    initial: ConditionalCategorical,
    transition: ConditionalCategorical,
    *,
    compute_transition: ArrayLike | None = None,
    nb_iter: int = 1,
) -> ExactPosterior:
    """Scaled forward-backward recursion of the joint hidden state.

    Args:
        emission_loglik: Log-likelihood of the observation of each row given each joint
            state, shape ``(N, K, ..., K)``. ``-inf`` is allowed; NaN and ``+inf`` are
            not.
        sequences: Layout of the rows.
        initial: Initial distribution of the chains (independent).
        transition: Transition matrices of the chains (independent).
        compute_transition: Boolean array with one entry per row. Where false, the
            transition into that row is replaced by the identity. By default,
            transitions are computed everywhere.
        nb_iter: Iteration counter forwarded to the parametrizations.

    Returns:
        The `ExactPosterior` of the joint state.
    """
    loglik = np.asarray(emission_loglik, dtype=np.float64)
    mask = None if compute_transition is None else np.asarray(compute_transition, bool)
    _check_inputs(loglik, sequences, initial, transition, mask)
    emission, peak = _shifted_exp(loglik)
    split = sequences.split_time
    n_first = int(split[1])
    joint_axes = tuple(range(1, loglik.ndim))

    alpha = np.zeros_like(emission)
    scale = np.zeros(sequences.n_rows)
    cov = sequences.covariates(0)
    start = np.asarray(
        initial.conditional_probs(cov["covariates"], cov["index"], None, nb_iter),
        dtype=np.float64,
    )[:, :, 0, :]
    first, first_scale = normalize_prob(
        _outer(start) * emission[:n_first],
        axis=joint_axes,
        include_norm_factor=True,
        squeeze=False,
    )
    alpha[:n_first], scale[:n_first] = first, first_scale.reshape(-1)
    for t in range(1, sequences.max_time):
        rows = sequences.rows(t)
        trans = transition_matrices(transition, sequences, t, mask, nb_iter)
        previous = alpha[sequences.rows(t - 1)][sequences.continues(t)]
        predicted = kron_vecmat(trans, previous)
        current, current_scale = normalize_prob(
            predicted * emission[rows],
            axis=joint_axes,
            include_norm_factor=True,
            squeeze=False,
        )
        alpha[rows], scale[rows] = current, current_scale.reshape(-1)

    shape = (-1,) + (1,) * (loglik.ndim - 1)
    beta = np.ones_like(emission) / scale.reshape(shape)
    for t in range(sequences.max_time - 1, 0, -1):
        rows = sequences.rows(t)
        trans = transition_matrices(transition, sequences, t, mask, nb_iter)
        message = kron_matvec(trans, beta[rows] * emission[rows])
        target = np.flatnonzero(sequences.continues(t)) + split[t - 1]
        beta[target] = message / scale[target].reshape(shape)

    gamma = normalize_prob(alpha * beta, axis=joint_axes)
    log_norm = float(np.log(scale).sum() + peak.sum())
    return ExactPosterior(gamma, alpha, beta, log_norm)


def two_slice_exact(
    emission_loglik: ArrayLike,
    posterior: ExactPosterior,
    sequences: Sequences,
    transition: ConditionalCategorical,
    *,
    compute_transition: ArrayLike | None = None,
    nb_iter: int = 1,
) -> NDArray[np.float64]:
    """Posterior of consecutive states of each chain, ``P(h_{t-1}=i, h_t=j | y_1:T)``.

    The joint posterior of consecutive *joint* states has ``K^(2C)`` entries; only its
    marginal for each chain is returned, which is what the M-step needs.

    Args:
        emission_loglik: The log-likelihood used to compute ``posterior``.
        posterior: Result of `forward_backward_exact`.
        sequences: Layout of the rows.
        transition: Transition matrices.
        compute_transition: As in `forward_backward_exact`; must be the same.
        nb_iter: Iteration counter forwarded to the parametrizations.

    Returns:
        Array of shape ``(N - n_sequences, C, K, K)``, laid out as in
        `fhmm.inference.forward_backward.two_slice`.
    """
    loglik = np.asarray(emission_loglik, dtype=np.float64)
    mask = None if compute_transition is None else np.asarray(compute_transition, bool)
    emission, _ = _shifted_exp(loglik)
    split = sequences.split_time
    n_chain, n_state = loglik.ndim - 1, loglik.shape[1]
    xi = np.zeros((sequences.n_rows - int(split[1]), n_chain, n_state, n_state))
    for t in range(1, sequences.max_time):
        rows = sequences.rows(t)
        trans = transition_matrices(transition, sequences, t, mask, nb_iter)
        previous = posterior.alpha[sequences.rows(t - 1)][sequences.continues(t)]
        future = posterior.beta[rows] * emission[rows]
        n = future.shape[0]
        joint = np.zeros((n, n_chain, n_state, n_state))
        for c in range(n_chain):
            # propagate ``future`` through every chain but c, which keeps its index
            others = trans.copy()
            others[:, c] = np.eye(n_state)
            reached = kron_matvec(others, future)
            before = np.moveaxis(previous, c + 1, 1).reshape(n, n_state, -1)
            after = np.moveaxis(reached, c + 1, 1).reshape(n, n_state, -1)
            joint[:, c] = trans[:, c] * np.einsum("nir,njr->nij", before, after)
        xi[rows.start - split[1] : rows.stop - split[1]] = normalize_prob(
            joint, axis=(-2, -1)
        )
    return xi
