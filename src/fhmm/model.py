"""The factorial hidden Markov model and its EM fitting.

``C`` chains of ``K`` states evolve independently; the observations of an individual
depend on the states of all chains through the emissions (see `fhmm.base_emission`).
The posterior of the hidden states is approximated by structured mean-field
variational inference (independent chains given the emission log-potentials), or
computed exactly over the ``K ** C`` joint states.

Fitting alternates

* an *E-step*: refresh the posterior of the hidden states (a few variational
  iterations, each summing the log-potentials of the emissions);
* an *M-step*: update the initial distribution, the transition matrices and the
  emissions to maximize the expected log-likelihood (the evidence lower bound, ELBO).

The model can be trained to predict: at each iteration a cut-off time is drawn for
every sequence (see `fhmm.time_sampling`); the observations from the cut-off on are
hidden from the posterior and the observations up to ``cut-off + horizon`` count in
the objective.
"""

import copy
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fhmm._data import lengths, reshape_data
from fhmm._numerics import sample_categorical
from fhmm._subsampling import Subsampling
from fhmm.base_emission import BaseEmission
from fhmm.convergence import Combined, Monitor, RelativeDiff, Threshold
from fhmm.distributions import ConditionalCategorical
from fhmm.forward_backward import Sequences
from fhmm.hidden import CategoricalMStep
from fhmm.latent import LatentPosterior
from fhmm.learning import Callback, Score, fit_em, fit_vi
from fhmm.penalties import PenaltySpec
from fhmm.prediction import Inference
from fhmm.time_sampling import AllTimes, TimeSampler

logger = logging.getLogger(__name__)

_TINY = 1e-300


@dataclass(frozen=True)
class _Data:
    """Training data in the time-major layout."""

    sequences: Sequences
    obs: NDArray[np.float64]
    row_time: NDArray[np.int64]
    sequence_data: list[NDArray[np.float64]]

    @property
    def n_rows(self) -> int:
        return self.sequences.n_rows

    @property
    def n_sequences(self) -> int:
        return len(self.sequence_data)


def _prepare(
    data: Sequence[ArrayLike],
    dimension: int,
    covariates_initial: ArrayLike | None,
    covariates_transition: Sequence[ArrayLike] | None,
) -> _Data:
    sequence_data = [
        np.asarray(d, dtype=np.float64).reshape(-1, dimension) for d in data
    ]
    max_time = max(lengths(sequence_data))
    obs = reshape_data(sequence_data, max_time, dimension).astype(np.float64)
    initial = None
    if covariates_initial is not None:
        initial = np.asarray(covariates_initial, dtype=np.float64)
        initial = initial.reshape(len(sequence_data), -1, 1)
    transition = None
    if covariates_transition is not None:
        q = (
            np.asarray(covariates_transition[0])
            .reshape(len(sequence_data[0]), -1)
            .shape[1]
        )
        transition = reshape_data(
            [
                np.asarray(c).reshape(len(d), q)
                for c, d in zip(covariates_transition, sequence_data, strict=True)
            ],
            max_time,
            q,
        ).astype(np.float64)
    sequences = Sequences.from_data(
        sequence_data,
        max_time,
        covariates_initial=initial,
        covariates_transition=transition,
    )
    row_time = np.repeat(np.arange(max_time), np.diff(sequences.split_time))
    return _Data(sequences, obs, row_time, sequence_data)


class FHMM:
    """Factorial hidden Markov model.

    Args:
        emissions: The emissions, `fhmm.base_emission.BaseEmission` instances. The
            columns of the data are split between them in order, according to their
            dimension.
        initial: Initial distribution of the chains: a
            `fhmm.distributions.ConditionalCategorical` with ``dimension = C`` chains,
            ``dep_dim = 1`` and ``support_size = K``.
        transition: Transition matrices: a ``ConditionalCategorical`` with
            ``dimension = C`` and ``dep_dim = support_size = K``.
        initial_penalty: Penalty (or function building it from the parameters) of the
            initial distribution; only its smooth part is used.
        transition_penalty: The same for the transitions.
        lmbda_initial: Multiplier of the smooth penalty of the initial distribution.
        lmbda_transition: Multiplier of the smooth penalty of the transitions.
        initial_nonnegative: Per parameter block, the coordinates of the initial
            distribution constrained to be non-negative, see `CategoricalMStep`.
        transition_nonnegative: The same for the transitions.
        max_iter: Maximum number of function evaluations of the optimizer of the
            initial distribution and of the transitions, at each M-step.
        tol: Tolerance of that optimizer.
        likelihood_weights: Weight of the log-likelihood of each emission, in the
            E-step and in the ELBO. Default: all ones.
        horizon: Number of time steps after the cut-off that count in the objective.
        time_sampler: Draws the cut-off times at each iteration, a
            `fhmm.time_sampling.TimeSampler`. Default: `AllTimes` (no hiding).
        subsampling: Minibatch subsampling of the observations in the M-step.
        exact: Exact inference over the joint states instead of variational inference.
            The emissions are then fitted under the exact joint posterior, whatever
            their approximation.
        vi_tol: Tolerance of the variational iterations (on the change of the
            posterior).
        vi_max_iter: Maximum number of variational iterations per E-step.
        vi_update: How a variational iteration updates the chains. ``"parallel"``
            updates all chains from the same posterior, damped by ``vi_damping``;
            ``"sequential"`` updates one chain at a time, which costs ``C`` times
            more and increases the ELBO at every step. Undamped parallel updates
            (``vi_damping=1``) can oscillate and stall far from the optimum.
        vi_damping: Weight of the new log-potentials in a parallel update, in
            ``(0, 1]``; the rest is kept from the previous iteration.
        fit_initial: Update the initial distribution in the M-step.
        fit_transition: Update the transitions in the M-step.
        fit_emission: Update the emissions in the M-step.
        store_best: Restore the parameters with the best ELBO at the end of `fit`.
        seed: Seed of the random number generator.
    """

    def __init__(
        self,
        emissions: Sequence[BaseEmission],
        initial: ConditionalCategorical,
        transition: ConditionalCategorical,
        *,
        initial_penalty: PenaltySpec | None = None,
        transition_penalty: PenaltySpec | None = None,
        lmbda_initial: float = 0.0,
        lmbda_transition: float = 0.0,
        initial_nonnegative: Sequence[bool | ArrayLike] | None = None,
        transition_nonnegative: Sequence[bool | ArrayLike] | None = None,
        max_iter: int = 25,
        tol: float = 1e-3,
        likelihood_weights: Sequence[float] | None = None,
        horizon: int = 1,
        time_sampler: TimeSampler | None = None,
        subsampling: Subsampling | None = None,
        exact: bool = False,
        vi_tol: float = 1e-4,
        vi_max_iter: int = 10,
        vi_update: str = "parallel",
        vi_damping: float = 0.5,
        fit_initial: bool = True,
        fit_transition: bool = True,
        fit_emission: bool = True,
        store_best: bool = True,
        seed: int | None = 0,
    ) -> None:
        self.emissions = list(emissions)
        if not self.emissions:
            msg = "At least one emission is needed."
            raise ValueError(msg)
        self.initial = initial
        self.transition = transition
        self.n_chain = initial.dimension
        self.n_states = initial.support_size
        self._check_structure()
        self.likelihood_weights = (
            [1.0] * len(self.emissions)
            if likelihood_weights is None
            else [float(w) for w in likelihood_weights]
        )
        if len(self.likelihood_weights) != len(self.emissions):
            msg = "`likelihood_weights` needs one entry per emission."
            raise ValueError(msg)
        if horizon < 1:
            msg = f"`horizon` must be at least 1, got {horizon}."
            raise ValueError(msg)
        self.horizon = horizon
        self.time_sampler: TimeSampler = (
            AllTimes() if time_sampler is None else time_sampler
        )
        self.subsampling = subsampling
        self.exact = exact
        self.vi_tol = vi_tol
        self.vi_max_iter = vi_max_iter
        if vi_update not in ("parallel", "sequential"):
            msg = f"`vi_update` must be 'parallel' or 'sequential', got {vi_update!r}."
            raise ValueError(msg)
        if not 0 < vi_damping <= 1:
            msg = f"`vi_damping` must be in (0, 1], got {vi_damping}."
            raise ValueError(msg)
        self.vi_update = vi_update
        self.vi_damping = vi_damping
        self.fit_initial = fit_initial
        self.fit_transition = fit_transition
        self.fit_emission = fit_emission
        self.store_best = store_best
        self.rng = np.random.default_rng(seed)
        self.initial_step = CategoricalMStep(
            initial,
            penalty=initial_penalty,
            lmbda=lmbda_initial,
            nonnegative=initial_nonnegative,  # type: ignore[arg-type]
            max_iter=max_iter,
            tol=tol,
        )
        self.transition_step = CategoricalMStep(
            transition,
            penalty=transition_penalty,
            lmbda=lmbda_transition,
            nonnegative=transition_nonnegative,  # type: ignore[arg-type]
            max_iter=max_iter,
            tol=tol,
        )
        self.columns: list[slice] = []
        start = 0
        for emission in self.emissions:
            self.columns.append(slice(start, start + emission.dimension))
            start += emission.dimension
        self.dimension = start
        self.is_fitted = False
        self.elbo_: float | None = None
        self.n_iter_ = 0
        self.posterior_: LatentPosterior | None = None
        self.sequences_: Sequences | None = None

    def _check_structure(self) -> None:
        c, k = self.n_chain, self.n_states
        if (self.transition.dimension, self.transition.support_size) != (c, k):
            msg = "`initial` and `transition` must have the same chains and states."
            raise ValueError(msg)
        if self.transition.dep_dim != k or self.initial.dep_dim != 1:
            msg = "`transition` needs `dep_dim = K` and `initial` needs `dep_dim = 1`."
            raise ValueError(msg)
        for emission in self.emissions:
            if (emission.n_chain, emission.n_states) != (c, k):
                msg = (
                    f"Emission {emission.name!r} has {emission.n_chain} chains and "
                    f"{emission.n_states} states, the model has {c} and {k}."
                )
                raise ValueError(msg)

    def __repr__(self) -> str:
        return (
            f"FHMM(n_chain={self.n_chain}, n_states={self.n_states}, "
            f"emissions={self.emissions}, exact={self.exact})"
        )

    # --------------------------------------------------------------- fitting

    def fit(
        self,
        data: Sequence[ArrayLike],
        *,
        covariates_initial: ArrayLike | None = None,
        covariates_transition: Sequence[ArrayLike] | None = None,
        monitor: Monitor | None = None,
        callback: Callback | None = None,
    ) -> "FHMM":
        """Fit the model by EM.

        Args:
            data: One array of shape ``(len_i, p)`` per individual, ``p`` being the
                total dimension of the emissions; binary outputs may be NaN where
                missing.
            covariates_initial: Covariates of the initial distribution, one row per
                individual.
            covariates_transition: Covariates of the transitions, one array
                ``(len_i, q)`` per individual (row ``t`` drives the transition into
                time ``t``).
            monitor: Stopping rule, fed with the ELBO (or with the pair
                ``(-reconstruction, KL)`` per iteration for a
                `fhmm.convergence.Combined` monitor). Default: relative change of the
                ELBO below 1e-4, with a waiting time of 10 and at most 100 iterations.
            callback: Optional ``callback(name, value, step)`` called with the ELBO
                after each E-step and M-step.

        Returns:
            The fitted model.
        """
        if monitor is None:
            monitor = RelativeDiff(tol=1e-4, max_iter=100, waiting_time=10)
        prepared = _prepare(
            data, self.dimension, covariates_initial, covariates_transition
        )
        self.time_sampler.init(prepared.sequence_data)
        run = _Run(self, prepared, training=True, paired=isinstance(monitor, Combined))
        self.n_iter_ = fit_em(run, monitor, callback=callback)
        return self

    def sample(
        self,
        lengths: Sequence[int],
        *,
        covariates_initial: ArrayLike | None = None,
        covariates_transition: Sequence[ArrayLike] | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[list[NDArray[np.float64]], list[NDArray[np.int64]]]:
        """Draw sequences from the model.

        Args:
            lengths: Length of each sequence to draw. Individual ``i`` uses the
                patient-specific parameters of index ``i``.
            covariates_initial: Covariates of the initial distribution, one row per
                individual.
            covariates_transition: One array ``(len_i, q)`` per individual, as in `fit`.
            rng: Random number generator (default: the one of the model).

        Returns:
            ``(data, states)``: per individual, the observations ``(len_i, p)`` and the
            hidden states ``(len_i, C)``.
        """
        rng = self.rng if rng is None else rng
        n = len(lengths)
        index = np.arange(n)
        cov0 = None
        if covariates_initial is not None:
            cov0 = np.asarray(covariates_initial, dtype=np.float64).reshape(n, -1, 1)
        covt = None
        if covariates_transition is not None:
            covt = [np.asarray(c, dtype=np.float64) for c in covariates_transition]
        horizon = max(lengths)
        states = np.zeros((n, horizon, self.n_chain), dtype=np.int64)
        chains = np.arange(self.n_chain)

        initial = np.asarray(self.initial.conditional_probs(cov0, index))
        states[:, 0] = sample_categorical(rng, initial[:, :, 0, :])
        for t in range(1, horizon):
            cov = None
            if covt is not None:
                cov = np.stack([c[min(t, len(c) - 1)] for c in covt])
            probs = np.asarray(self.transition.conditional_probs(cov, index))
            states[:, t] = sample_categorical(
                rng, probs[np.arange(n)[:, None], chains, states[:, t - 1]]
            )
        data = []
        for i, length in enumerate(lengths):
            idx = np.full(length, i)
            columns = [
                e.variable.sample(rng, states[i, :length], idx) for e in self.emissions
            ]
            data.append(np.hstack(columns).astype(np.float64))
        return data, [states[i, :length] for i, length in enumerate(lengths)]

    def infer(
        self,
        data: Sequence[ArrayLike],
        *,
        covariates_initial: ArrayLike | None = None,
        covariates_transition: Sequence[ArrayLike] | None = None,
        vi_max_iter: int = 100,
    ) -> Inference:
        """Posterior of the hidden states of ``data``, to predict from.

        All the observations are visible; the parameters are not updated. Returns an
        `fhmm.prediction.Inference` with the smoothing and filtering posteriors,
        the reconstruction and the forecasts.

        Args:
            data, covariates_initial, covariates_transition: As in `fit`.
            vi_max_iter: Maximum number of variational iterations (the posterior is
                started from scratch); ignored with exact inference.
        """
        prepared = _prepare(
            data, self.dimension, covariates_initial, covariates_transition
        )
        run = _Run(self, prepared, training=False, paired=False)
        run.infer(vi_max_iter)
        return Inference(self, run)

    def score(
        self,
        data: Sequence[ArrayLike],
        *,
        covariates_initial: ArrayLike | None = None,
        covariates_transition: Sequence[ArrayLike] | None = None,
    ) -> float:
        """ELBO per individual of ``data`` under the current parameters.

        The posterior of the hidden states is refreshed (parameters are not updated),
        and all the observations are used.
        """
        prepared = _prepare(
            data, self.dimension, covariates_initial, covariates_transition
        )
        run = _Run(self, prepared, training=False, paired=False)
        return run.e_step()

    def nb_param(self) -> int:
        """Number of parameters of the model."""
        return (
            self.initial.nb_param()
            + self.transition.nb_param()
            + sum(e.variable.nb_param() for e in self.emissions)
        )

    def bic(self, data: Sequence[ArrayLike], **kwargs: Any) -> float:
        """Bayesian information criterion, with the ELBO as log-likelihood."""
        elbo = self.score(data, **kwargs) * len(data)
        n_obs = sum(int(np.sum(~np.isnan(np.asarray(d)))) for d in data)
        return -2 * elbo + self.nb_param() * float(np.log(n_obs))

    def aic(self, data: Sequence[ArrayLike], **kwargs: Any) -> float:
        """Akaike information criterion, with the ELBO as log-likelihood."""
        elbo = self.score(data, **kwargs) * len(data)
        return -2 * elbo + 2 * self.nb_param()


class _Run:
    """One fit (or one scoring) of a model on a dataset: implements `EMModel`."""

    def __init__(
        self, model: FHMM, data: _Data, *, training: bool, paired: bool
    ) -> None:
        self.model = model
        self.data = data
        self.training = training
        self.paired = paired
        self.sequences = data.sequences
        self.n_rows = data.n_rows
        self.n_seq = data.n_sequences
        self.iteration = 0
        n = self.n_rows
        self.unobserved = np.zeros(n, dtype=bool)
        self.row_weight = np.ones(n)
        self.subsample = np.ones(n)
        # The posterior is computed under a snapshot of the hidden parameters, which
        # is refreshed after each M-step; the ELBO compares it with the current ones.
        self._initial = copy.deepcopy(model.initial)
        self._transition = copy.deepcopy(model.transition)
        self.posterior = LatentPosterior(
            self._initial_logh(),
            self.sequences,
            self._initial,
            self._transition,
            exact=model.exact,
        )
        self._best: tuple[float, dict[str, Any]] | None = None
        self._last_elbo = -np.inf

    # ------------------------------------------------------------- set-up

    def _initial_logh(self) -> NDArray[np.float64]:
        model = self.model
        n, c, k = self.n_rows, model.n_chain, model.n_states
        if model.exact:
            return np.zeros((n, *[k] * c))
        first = self.sequences.covariates(0)
        probs = self._initial.density(
            "all", None, first["index"], None, False, 1, first["covariates"]
        )[:, :, 0, :]  # (n_seq, C, K)
        init = probs[self.sequences.sequence_index]
        return np.asarray(np.log(np.maximum(init, _TINY)))

    def _query(self) -> dict[str, Any]:
        return {
            "unobserved": self.unobserved,
            "compute_transition": self.row_weight > 0,
            "nb_iter": self.iteration,
        }

    def _draw_masks(self) -> None:
        model, data = self.model, self.data
        lens = np.array([len(d) for d in data.sequence_data])
        if not self.training:
            self.unobserved = np.zeros(self.n_rows, dtype=bool)
            self.row_weight = np.ones(self.n_rows)
            self.subsample = np.ones(self.n_rows)
            return
        cutoff = np.asarray(model.time_sampler.sample(model.rng), dtype=np.int64)
        if cutoff.shape != (self.n_seq,) or np.any(cutoff < 0) or np.any(cutoff > lens):
            msg = "The time sampler must return one cut-off in [0, len_i] per sequence."
            raise ValueError(msg)
        cut = cutoff[self.sequences.sequence_index]
        until = np.minimum(cutoff + model.horizon, lens)[self.sequences.sequence_index]
        self.unobserved = data.row_time >= cut
        self.row_weight = (data.row_time < until).astype(np.float64)
        if model.subsampling is None:
            self.subsample = np.ones(self.n_rows)
        else:
            self.subsample = model.subsampling.draw(data.obs, model.rng)

    # -------------------------------------------------------------- E-step

    def _logh(self, gamma: NDArray[np.float64]) -> NDArray[np.float64]:
        """Sum of the log-potentials of the emissions, for a given posterior."""
        model, index = self.model, self.sequences.sequence_index
        total: Any = 0.0
        for weight, emission, cols in zip(
            model.likelihood_weights, model.emissions, model.columns, strict=True
        ):
            obs = self.data.obs[:, cols]
            if model.exact:
                total = total + weight * emission.joint_loglik(obs, index=index)
            else:
                total = total + weight * emission.variational_logh(
                    obs, gamma, index=index
                )
        logh = np.asarray(total, dtype=np.float64)
        if model.exact:
            return logh
        shifted = logh - logh.max(axis=-1, keepdims=True)
        return shifted

    def e_step(self) -> float:
        self.iteration += 1
        self._draw_masks()
        self._variational(self.model.vi_max_iter)
        self._last_elbo = self._elbo()[0]
        logger.info("E-step %d: ELBO %.6f", self.iteration, self._last_elbo)
        return self._last_elbo

    def infer(self, max_iter: int) -> None:
        """Posterior with nothing hidden, after at most ``max_iter`` VI steps."""
        self.iteration += 1
        self._draw_masks()
        self._variational(max_iter)

    def _variational(self, max_iter: int) -> None:
        model = self.model
        rows = self.row_weight > 0

        def update() -> float:
            q = self._query()
            before = self.posterior.gamma(**q)
            if model.vi_update == "sequential":
                for chain in range(model.n_chain):
                    new = self._logh(self.posterior.gamma(**q))
                    logh = self.posterior.logh.copy()
                    logh[:, chain] = new[:, chain]
                    self.posterior.update(logh, rows)
            else:
                logh = self._logh(before)
                if model.vi_damping < 1:
                    logh = (1 - model.vi_damping) * self.posterior.logh + (
                        model.vi_damping * logh
                    )
                self.posterior.update(logh, rows)
            after = self.posterior.gamma(**q)
            log_ratio = np.log(np.maximum(after, _TINY)) - np.log(
                np.maximum(before, _TINY)
            )
            return float((after * log_ratio).sum() / self.n_rows)

        if model.exact:
            self.posterior.update(self._logh(np.empty(0)), rows)
        else:
            fit_vi(update, Threshold(model.vi_tol, max_iter))

    # -------------------------------------------------------------- M-step

    def m_step(self) -> Score:
        model, post, seq = self.model, self.posterior, self.sequences
        q = self._query()
        gamma = post.gamma(**q)
        joint = post.joint_gamma(**q) if model.exact else gamma
        weight = self.row_weight
        n_seq = self.n_seq
        first = slice(0, n_seq)
        if model.fit_initial:
            cov = seq.covariates(0)
            w = weight[first]
            model.initial_step.fit(
                gamma[first][:, :, None, :],
                cov["covariates"],
                cov["index"],
                w * self.subsample[first],
                float(w.sum()),
                self.iteration,
            )
        if model.fit_transition and self.n_rows > n_seq:
            cov = seq.covariates_after_first()
            w = weight[n_seq:]
            model.transition_step.fit(
                post.xi(**q),
                cov["covariates"],
                cov["index"],
                w * self.subsample[n_seq:],
                float(w.sum()),
                self.iteration,
            )
        if model.fit_emission:
            for emission, cols in zip(model.emissions, model.columns, strict=True):
                emission.fit(
                    self.data.obs[:, cols],
                    joint if model.exact else gamma,
                    index=seq.sequence_index,
                    weight=self.subsample * weight,
                    joint=model.exact,
                )
        elbo, reconstruction, kl = self._elbo()
        self._store_best(elbo)
        self._sync()
        monitored: float | tuple[float, float] = (
            (-reconstruction / n_seq, kl / n_seq) if self.paired else elbo
        )
        logger.info("M-step %d: ELBO %.6f", self.iteration, elbo)
        self._last_elbo = elbo
        return Score(elbo, monitored)

    def _sync(self) -> None:
        """Make the hidden parameters of the posterior those of the model."""
        self._initial.param = self.model.initial.param
        self._transition.param = self.model.transition.param

    # ------------------------------------------------------------------ ELBO

    def _elbo(self) -> tuple[float, float, float]:
        """ELBO per individual, minus its reconstruction part, and its KL part."""
        model, post, seq = self.model, self.posterior, self.sequences
        q = self._query()
        gamma = post.gamma(**q)
        joint = post.joint_gamma(**q) if model.exact else gamma
        weight, n_rows, n_seq = self.row_weight, self.n_rows, self.n_seq
        reconstruction = 0.0
        for coef, emission, cols in zip(
            model.likelihood_weights, model.emissions, model.columns, strict=True
        ):
            reconstruction -= coef * emission.objective(
                self.data.obs[:, cols],
                joint if model.exact else gamma,
                index=seq.sequence_index,
                weight=weight,
                n=weight.sum() / n_rows,
                joint=model.exact,
            )
        kl = 0.0
        first = slice(0, n_seq)
        cov = seq.covariates(0)
        expected = gamma[first][:, :, None, :]
        w = weight[first]
        n = w.sum() / n_seq
        for theta in (None, self._initial.flatten_param()):
            value = model.initial_step.objective(
                expected,
                cov["covariates"],
                cov["index"],
                w,
                n,
                self.iteration,
                theta=theta,
            )
            kl += value if theta is None else -value
        if n_rows > n_seq:
            cov = seq.covariates_after_first()
            xi = post.xi(**q)
            w = weight[n_seq:]
            n = w.sum() / (n_rows - n_seq)
            for theta in (None, self._transition.flatten_param()):
                value = model.transition_step.objective(
                    xi,
                    cov["covariates"],
                    cov["index"],
                    w,
                    n,
                    self.iteration,
                    theta=theta,
                )
                kl += value if theta is None else -value
        logh = post.logh.copy()
        logh[self.unobserved] = 0.0
        kl += float((post.joint_gamma(**q) * logh).sum()) - post.log_norm(**q)
        elbo = (reconstruction - kl) / n_seq
        return float(elbo), float(reconstruction), float(kl)

    # ------------------------------------------------------------ best model

    def _state(self) -> dict[str, Any]:
        model = self.model
        return {
            "initial": model.initial.param,
            "transition": model.transition.param,
            "emissions": [e._flat().copy() for e in model.emissions],  # noqa: SLF001
        }

    def _store_best(self, elbo: float) -> None:
        if self.model.store_best and (self._best is None or elbo > self._best[0]):
            self._best = (elbo, self._state())

    def finalize(self) -> None:
        model = self.model
        if model.store_best and self._best is not None:
            elbo, state = self._best
            model.initial.param = state["initial"]
            model.transition.param = state["transition"]
            for emission, flat in zip(model.emissions, state["emissions"], strict=True):
                emission._load(flat)  # noqa: SLF001
            self._sync()
            model.elbo_ = elbo
        else:
            model.elbo_ = self._last_elbo
        model.is_fitted = True
        model.posterior_ = self.posterior
        model.sequences_ = self.sequences
