"""Posterior states, reconstruction and forecasts of a fitted `fhmm.model.FHMM`.

`FHMM.infer` computes the posterior of the hidden states of some sequences, with all
their observations visible, and returns an `Inference`:

* `Inference.smoothing`: posterior of the states at each time given all the data;
* `Inference.filtering`: the same given the data up to that time (the forward
  messages ``alpha``);
* `Inference.reconstruct`: expected observations under the smoothing posterior;
* `Inference.forecast`: state probabilities and expected observations for the time
  steps after the end of each sequence;
* `Inference.simulate`: sampled future states and observations.

Patient-specific parameters are looked up by the position of the sequence in the data,
as in `FHMM.fit`: to predict for individuals seen in training, pass them in the same
order.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fhmm.inference.exact import marginals
from fhmm.utils.numerics import kron_probs, kron_vecmat, sample_categorical

if TYPE_CHECKING:
    from fhmm.model import FHMM, _Run


class Forecast(NamedTuple):
    """Forecast of the time steps after the end of each sequence.

    Attributes:
        states: Probability of each state of each chain, ``(n, horizon, C, K)``.
        mean: Expected observations, ``(n, horizon, p)``.
    """

    states: NDArray[np.float64]
    mean: NDArray[np.float64]


class Simulation(NamedTuple):
    """Sampled futures.

    Attributes:
        data: Observations, ``(n, n_samples, horizon, p)``.
        states: Hidden states, ``(n, n_samples, horizon, C)``.
    """

    data: NDArray[np.float64]
    states: NDArray[np.int64]


class Inference:
    """Posterior of the hidden states of a set of sequences, see the module docstring.

    Do not build it directly: use `fhmm.model.FHMM.infer`.
    """

    def __init__(self, model: "FHMM", run: "_Run") -> None:
        self.model = model
        self._run = run
        seq = run.sequences.sequence_index
        self._order = np.lexsort((run.data.row_time, seq))
        self._counts = np.bincount(seq, minlength=run.n_seq)
        self._ends = self._order[
            np.cumsum(self._counts) - 1
        ]  # last row of each sequence

    @property
    def lengths(self) -> list[int]:
        """Length of each sequence."""
        return [int(n) for n in self._counts]

    def _split(self, array: NDArray[Any]) -> list[NDArray[Any]]:
        """Rows in the time-major layout to one array per sequence, in time order."""
        return np.split(array[self._order], np.cumsum(self._counts)[:-1])

    def _query(self) -> dict[str, Any]:
        return self._run._query()  # noqa: SLF001

    # ---------------------------------------------------------------- the past

    def smoothing(self) -> list[NDArray[np.float64]]:
        """Posterior of each chain given all the data: ``(len_i, C, K)`` each."""
        return self._split(self._run.posterior.gamma(**self._query()))

    def filtering(self) -> list[NDArray[np.float64]]:
        """Posterior given the data up to each time (``alpha``), as `smoothing`."""
        return self._split(self._run.posterior.alpha(**self._query()))

    def _joint(self, which: str, rows: NDArray[np.int64] | None = None) -> NDArray[Any]:
        """Joint distribution of the states (product of marginals in VI)."""
        post = self._run.posterior
        q = self._query()
        if self.model.exact:
            full = post.joint_gamma(**q) if which == "gamma" else post.joint_alpha(**q)
            return full if rows is None else full[rows]
        marg = post.gamma(**q) if which == "gamma" else post.alpha(**q)
        return np.asarray(kron_probs(marg if rows is None else marg[rows]))

    def reconstruct(self) -> list[NDArray[np.float64]]:
        """Expected observations at each time under the smoothing posterior.

        One ``(len_i, p)`` array per sequence. In exact mode the expectation is over the
        joint posterior of the chains, otherwise over the product of their marginals.
        """
        joint = self._joint("gamma")
        index = self._run.sequences.sequence_index
        columns = [e.expected_mean(joint, index=index) for e in self.model.emissions]
        return self._split(np.concatenate(columns, axis=1))

    # --------------------------------------------------------------- the future

    def _covariates(
        self, covariates_future: Sequence[ArrayLike] | None, horizon: int
    ) -> list[NDArray[np.float64] | None]:
        n = self._run.n_seq
        if covariates_future is None:
            return [None] * horizon
        cov = [np.asarray(c, dtype=np.float64) for c in covariates_future]
        if len(cov) != n or any(c.shape[0] < horizon for c in cov):
            msg = (
                f"`covariates_future` needs one array with {horizon} rows per sequence."
            )
            raise ValueError(msg)
        return [np.stack([c[h] for c in cov]) for h in range(horizon)]

    @staticmethod
    def _check_horizon(horizon: int) -> None:
        if horizon < 1:
            msg = f"`horizon` must be at least 1, got {horizon}."
            raise ValueError(msg)

    def forecast(
        self,
        horizon: int,
        covariates_future: Sequence[ArrayLike] | None = None,
    ) -> Forecast:
        """State probabilities and expected observations after the end of each sequence.

        The filtering distribution at the last observation is propagated by the
        transition matrices. Expected observations are taken over the joint
        distribution of the chains (exact mode) or over the product of their
        marginals (variational mode).

        Args:
            horizon: Number of future time steps.
            covariates_future: Covariates of the transitions of the future time steps,
                one array ``(>= horizon, q)`` per sequence; row ``h`` drives the
                transition into step ``h + 1`` after the end of the data. Required if
                the transition depends on covariates.
        """
        self._check_horizon(horizon)
        model, n = self.model, self._run.n_seq
        covs = self._covariates(covariates_future, horizon)
        index = np.arange(n)
        joint_state = self._joint("alpha", self._ends) if model.exact else None
        marg = self._run.posterior.alpha(**self._query())[self._ends]
        states, means = [], []
        for h in range(horizon):
            trans = np.asarray(model.transition.conditional_probs(covs[h], index))
            if joint_state is not None:
                joint_state = np.asarray(kron_vecmat(trans, joint_state))
                joint = joint_state
                states.append(marginals(joint_state))
            else:
                marg = np.einsum("nci,ncik->nck", marg, trans)
                joint = np.asarray(kron_probs(marg))
                states.append(marg)
            means.append(
                np.concatenate(
                    [e.expected_mean(joint, index=index) for e in model.emissions],
                    axis=1,
                )
            )
        return Forecast(np.stack(states, axis=1), np.stack(means, axis=1))

    def simulate(
        self,
        horizon: int,
        n_samples: int = 1,
        covariates_future: Sequence[ArrayLike] | None = None,
        rng: np.random.Generator | None = None,
    ) -> Simulation:
        """Sample futures: states from the filtering distribution, then forward.

        Args:
            horizon: Number of future time steps.
            n_samples: Number of futures per sequence.
            covariates_future: As in `forecast`.
            rng: Random number generator (default: the one of the model).
        """
        self._check_horizon(horizon)
        if n_samples < 1:
            msg = f"`n_samples` must be at least 1, got {n_samples}."
            raise ValueError(msg)
        model, n = self.model, self._run.n_seq
        rng = model.rng if rng is None else rng
        covs = self._covariates(covariates_future, horizon)
        index = np.repeat(np.arange(n), n_samples)
        if model.exact:
            start = self._joint("alpha", self._ends).reshape(n, -1)
            flat = sample_categorical(rng, np.repeat(start, n_samples, axis=0))
            state = np.stack(
                np.unravel_index(flat, (model.n_states,) * model.n_chain), axis=1
            )
        else:
            marg = self._run.posterior.alpha(**self._query())[self._ends]
            state = sample_categorical(rng, np.repeat(marg, n_samples, axis=0))
        chains = np.arange(model.n_chain)
        all_states, all_data = [], []
        for h in range(horizon):
            step = covs[h]
            cov = None if step is None else np.repeat(step, n_samples, axis=0)
            trans = np.asarray(model.transition.conditional_probs(cov, index))
            state = sample_categorical(
                rng, trans[np.arange(len(index))[:, None], chains, state]
            )
            all_states.append(state)
            columns = [e.variable.sample(rng, state, index) for e in model.emissions]
            all_data.append(np.hstack(columns).astype(np.float64))
        data = np.stack(all_data, axis=1).reshape(n, n_samples, horizon, -1)
        states = np.stack(all_states, axis=1).reshape(
            n, n_samples, horizon, model.n_chain
        )
        return Simulation(data, states)
