"""Forward-backward inference for the structured variational approximation.

In the variational approximation the chains are independent given the variational
parameters ``logh``: chain ``c`` is a hidden Markov chain whose emission
log-likelihood at row ``r`` is ``logh[r, c]``. Inference is thus one scaled
forward-backward recursion per chain, performed here for all chains at once.

Shapes: ``N`` observations (rows of the time-major layout, see `fhmm.utils.data`), ``C``
chains and ``K`` states per chain.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fhmm.distributions import ConditionalCategorical
from fhmm.utils.data import data_indexing, handle_covariates
from fhmm.utils.numerics import normalize_prob


@dataclass(frozen=True, eq=False)
class Sequences:
    """Layout of a dataset of variable-length sequences, and its covariates.

    Attributes:
        split_time: ``max_time + 1`` boundaries: rows ``split_time[t]:split_time[t+1]``
            of the time-major layout belong to time ``t``.
        sequence_index: Index of the sequence of each row.
        covariates_initial: Covariates of the initial distribution, one per sequence,
            or ``None`` for zeros.
        covariates_transition: Covariates of the transition *into* each row, one per
            row, or ``None`` for zeros. NaNs are replaced by zero.
    """

    split_time: NDArray[np.int64]
    sequence_index: NDArray[np.int64]
    covariates_initial: NDArray[Any] | None = None
    covariates_transition: NDArray[Any] | None = None

    @classmethod
    def from_data(
        cls,
        data: Any,
        max_time: int | None = None,
        *,
        covariates_initial: ArrayLike | None = None,
        covariates_transition: ArrayLike | None = None,
    ) -> "Sequences":
        """Build the layout of ``data``, a list of sequences."""
        if max_time is None:
            max_time = max(len(obs) for obs in data)
        split_time, sequence_index = data_indexing(data, max_time)
        return cls(
            split_time,
            sequence_index,
            None if covariates_initial is None else np.asarray(covariates_initial),
            None
            if covariates_transition is None
            else np.asarray(covariates_transition),
        )

    @property
    def max_time(self) -> int:
        """Length of the longest sequence."""
        return len(self.split_time) - 1

    @property
    def n_rows(self) -> int:
        """Total number of observations."""
        return int(self.split_time[-1])

    def rows(self, t: int) -> slice:
        """Rows of time step ``t``."""
        return slice(self.split_time[t], self.split_time[t + 1])

    def covariates(self, t: int) -> dict[str, NDArray[Any]]:
        """``{"covariates", "index"}`` of the rows of time step ``t``."""
        return handle_covariates(
            t,
            self.split_time,
            self.sequence_index,
            covariates_initial=self.covariates_initial,
            covariates_transition=self.covariates_transition,
        )

    def covariates_after_first(self) -> dict[str, NDArray[Any]]:
        """``{"covariates", "index"}`` of all the rows after the first time step."""
        return handle_covariates(
            "all-1",
            self.split_time,
            self.sequence_index,
            covariates_initial=self.covariates_initial,
            covariates_transition=self.covariates_transition,
        )

    def continues(self, t: int) -> NDArray[np.bool_]:
        """For each row of time ``t - 1``, whether its sequence is observed at ``t``."""
        previous = self.sequence_index[self.rows(t - 1)]
        return np.isin(previous, self.sequence_index[self.rows(t)])


@dataclass(frozen=True, eq=False)
class Posterior:
    """Result of a forward-backward pass.

    Attributes:
        gamma: Smoothing distribution ``P(h_t | y_1:T)``, shape ``(N, C, K)``.
        alpha: Filtering distribution ``P(h_t | y_1:t)``, shape ``(N, C, K)``.
        beta: Scaled backward messages, shape ``(N, C, K)``. Each row of each chain
            is defined up to a positive factor: only ratios between states are
            meaningful.
        log_norm: Sum over chains and sequences of the log-normalizer of the chain
            posterior, ``sum_c log sum_h p(h_c) prod_t exp(logh)``.
    """

    gamma: NDArray[np.float64]
    alpha: NDArray[np.float64]
    beta: NDArray[np.float64]
    log_norm: float


def _check_inputs(
    logh: NDArray[np.float64],
    sequences: Sequences,
    initial: ConditionalCategorical,
    transition: ConditionalCategorical,
    compute_transition: NDArray[np.bool_] | None,
) -> None:
    if logh.ndim != 3 or logh.shape[0] != sequences.n_rows:
        msg = f"`logh` must have shape ({sequences.n_rows}, C, K), got {logh.shape}."
        raise ValueError(msg)
    _, n_chain, n_state = logh.shape
    for name, var in (("initial", initial), ("transition", transition)):
        if var.dimension != n_chain or var.support_size != n_state:
            msg = (
                f"The {name} distribution has {var.dimension} chains with "
                f"{var.support_size} states, but `logh` has {n_chain} and {n_state}."
            )
            raise ValueError(msg)
    if np.isnan(logh).any() or (logh == np.inf).any():
        msg = "`logh` must not contain NaN or +inf."
        raise ValueError(msg)
    if compute_transition is not None and compute_transition.shape != (
        sequences.n_rows,
    ):
        msg = "`compute_transition` must have one entry per row."
        raise ValueError(msg)


def _shifted_exp(logh: NDArray[np.float64]) -> tuple[NDArray[Any], NDArray[Any]]:
    """``exp(logh)`` shifted by its maximum over states, and that maximum."""
    peak = logh.max(axis=-1, keepdims=True)
    peak = np.where(np.isfinite(peak), peak, 0.0)
    return np.exp(logh - peak), peak[..., 0]


def transition_matrices(
    transition: ConditionalCategorical,
    sequences: Sequences,
    t: int,
    compute_transition: NDArray[np.bool_] | None,
    nb_iter: int,
) -> NDArray[np.float64]:
    """``P(h_t = j | h_{t-1} = i)`` of the rows of time ``t``, shape ``(n, C, K, K)``.

    Rows where ``compute_transition`` is false keep their state (identity matrix).
    """
    cov = sequences.covariates(t)
    probs = np.asarray(
        transition.conditional_probs(cov["covariates"], cov["index"], None, nb_iter),
        dtype=np.float64,
    )
    if compute_transition is not None:
        keep = ~compute_transition[sequences.rows(t)]
        probs[keep] = np.eye(probs.shape[-1])
    return probs


def forward_backward(
    logh: ArrayLike,
    sequences: Sequences,
    initial: ConditionalCategorical,
    transition: ConditionalCategorical,
    *,
    compute_transition: ArrayLike | None = None,
    nb_iter: int = 1,
) -> Posterior:
    """Scaled forward-backward recursion of every chain.

    Args:
        logh: Emission log-likelihood of each state of each chain, ``(N, C, K)``.
            ``-inf`` is allowed; NaN and ``+inf`` are not.
        sequences: Layout of the rows.
        initial: Initial distribution, ``C`` variables with ``K`` values.
        transition: Transition matrices, ``C`` variables with ``K`` values each
            conditioned on ``K`` values.
        compute_transition: Boolean array with one entry per row. Where false, the
            transition into that row is replaced by the identity (the chain does not
            move). By default, transitions are computed everywhere.
        nb_iter: Iteration counter forwarded to the parametrizations.

    Returns:
        The `Posterior` of the hidden states.
    """
    logh = np.asarray(logh, dtype=np.float64)
    mask = None if compute_transition is None else np.asarray(compute_transition, bool)
    _check_inputs(logh, sequences, initial, transition, mask)
    emission, peak = _shifted_exp(logh)
    split = sequences.split_time
    n_first = int(split[1])

    # forward: alpha_t = P(h_t | y_1:t), scale_t = P(y_t | y_1:t-1) (up to the shift)
    alpha = np.zeros_like(emission)
    scale = np.zeros(logh.shape[:2])
    cov = sequences.covariates(0)
    start = np.asarray(
        initial.conditional_probs(cov["covariates"], cov["index"], None, nb_iter),
        dtype=np.float64,
    )[:, :, 0, :]
    first, first_scale = normalize_prob(
        start * emission[:n_first], axis=-1, include_norm_factor=True
    )
    alpha[:n_first], scale[:n_first] = first, first_scale[..., 0]
    for t in range(1, sequences.max_time):
        rows = sequences.rows(t)
        trans = transition_matrices(transition, sequences, t, mask, nb_iter)
        previous = alpha[sequences.rows(t - 1)][sequences.continues(t)]
        predicted = np.einsum("nci,ncij->ncj", previous, trans)
        current, current_scale = normalize_prob(
            predicted * emission[rows], axis=-1, include_norm_factor=True
        )
        alpha[rows], scale[rows] = current, current_scale[..., 0]

    # backward: beta_t = P(y_t+1:T | h_t) / prod_{s>t} scale_s
    beta = np.ones_like(emission) / scale[..., None]
    for t in range(sequences.max_time - 1, 0, -1):
        rows = sequences.rows(t)
        trans = transition_matrices(transition, sequences, t, mask, nb_iter)
        message = np.einsum("ncj,ncij->nci", beta[rows] * emission[rows], trans)
        target = np.flatnonzero(sequences.continues(t)) + split[t - 1]
        beta[target] = message / scale[target][..., None]

    gamma = normalize_prob(alpha * beta, axis=-1)
    log_norm = float(np.log(scale).sum() + peak.sum())
    return Posterior(gamma, alpha, beta, log_norm)


def two_slice(
    logh: ArrayLike,
    posterior: Posterior,
    sequences: Sequences,
    transition: ConditionalCategorical,
    *,
    compute_transition: ArrayLike | None = None,
    nb_iter: int = 1,
) -> NDArray[np.float64]:
    """Joint posterior of consecutive states, ``P(h_{t-1}=i, h_t=j | y_1:T)``.

    Args:
        logh: The ``logh`` used to compute ``posterior``.
        posterior: Result of `forward_backward`.
        sequences: Layout of the rows.
        transition: Transition matrices.
        compute_transition: As in `forward_backward`; must be the same.
        nb_iter: Iteration counter forwarded to the parametrizations.

    Returns:
        Array of shape ``(N - n_sequences, C, K, K)``. Entry ``r - n_sequences`` holds
        the joint distribution of the states at the previous time and at the time of
        row ``r``, for every row ``r`` that is not the first of its sequence.
    """
    logh = np.asarray(logh, dtype=np.float64)
    mask = None if compute_transition is None else np.asarray(compute_transition, bool)
    emission, _ = _shifted_exp(logh)
    split = sequences.split_time
    xi = np.zeros((sequences.n_rows - int(split[1]), *logh.shape[1:], logh.shape[2]))
    for t in range(1, sequences.max_time):
        rows = sequences.rows(t)
        trans = transition_matrices(transition, sequences, t, mask, nb_iter)
        previous = posterior.alpha[sequences.rows(t - 1)][sequences.continues(t)]
        future = posterior.beta[rows] * emission[rows]
        joint = trans * previous[..., :, None] * future[..., None, :]
        xi[rows.start - split[1] : rows.stop - split[1]] = normalize_prob(
            joint, axis=(-2, -1)
        )
    return xi
