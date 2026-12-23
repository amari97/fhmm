"""Factorial mixture model (FMM): the FHMM without time dependence.

The observations are independent: each row of the data has its own ``C`` latent states,
drawn from the initial distribution (which may depend on the covariates of that row),
and the emissions are the same as in the `fhmm.model.FHMM`. There is no transition, so
the E-step has no recursion over time and is vectorized over all the rows at once.

The model is built on the FHMM machinery, a dataset of ``n`` rows being ``n`` sequences
of length one: variational or exact inference, subsampling, penalties, emissions,
saving and tracking work as for the FHMM. Parameters that are specific to an
individual (``n`` leading entries) are specific to a row.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fhmm.convergence import Monitor
from fhmm.distributions import ConditionalCategorical
from fhmm.emissions.base import BaseEmission
from fhmm.model import FHMM
from fhmm.optimization.learning import Callback
from fhmm.parametrizations import transition_simple
from fhmm.penalties import PenaltySpec
from fhmm.subsampling import Subsampling


def _rows(data: ArrayLike, dimension: int) -> list[NDArray[np.float64]]:
    """A ``(n, p)`` array as ``n`` sequences of length one."""
    array = np.asarray(data, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != dimension:
        msg = f"`data` must have shape (n, {dimension}), got {array.shape}."
        raise ValueError(msg)
    return list(array[:, None, :])


class FMM(FHMM):
    """Factorial mixture model.

    Args:
        emissions: The emissions, as in `fhmm.model.FHMM`.
        initial: Distribution of the states of each chain, a
            `fhmm.distributions.ConditionalCategorical` with ``dimension = C`` chains,
            ``dep_dim = 1`` and ``support_size = K``. Its covariates are the ones of
            each row.
        **kwargs: Options of `fhmm.model.FHMM` that do not concern time:
            ``initial_penalty``, ``lmbda_initial``, ``initial_nonnegative``,
            ``max_iter``, ``tol``, ``likelihood_weights``, ``subsampling``, ``exact``,
            ``vi_*``, ``fit_initial``, ``fit_emission``, ``store_best`` and ``seed``.
    """

    def __init__(
        self,
        emissions: Sequence[BaseEmission],
        initial: ConditionalCategorical,
        *,
        initial_penalty: PenaltySpec | None = None,
        lmbda_initial: float = 0.0,
        initial_nonnegative: Sequence[bool | ArrayLike] | None = None,
        subsampling: Subsampling | None = None,
        **kwargs: Any,
    ) -> None:
        forbidden = {"time_sampler", "horizon", "fit_transition", "lmbda_transition"}
        forbidden |= {"transition_penalty", "transition_nonnegative"}
        if forbidden & kwargs.keys():
            msg = f"A mixture has no time: {sorted(forbidden & kwargs.keys())}."
            raise TypeError(msg)
        c, k = initial.dimension, initial.support_size
        unused = ConditionalCategorical(
            (np.zeros((c, k, k)),),
            transition_simple,
            support_size=k,
            dimension=c,
            dep_dim=k,
            name="unused transition",
        )
        super().__init__(
            emissions,
            initial,
            unused,
            initial_penalty=initial_penalty,
            lmbda_initial=lmbda_initial,
            initial_nonnegative=initial_nonnegative,
            subsampling=subsampling,
            fit_transition=False,
            **kwargs,
        )

    def __repr__(self) -> str:
        return (
            f"FMM(n_chain={self.n_chain}, n_states={self.n_states}, "
            f"emissions={self.emissions}, exact={self.exact})"
        )

    def fit(  # type: ignore[override]
        self,
        data: ArrayLike,
        *,
        covariates: ArrayLike | None = None,
        monitor: Monitor | None = None,
        callback: Callback | None = None,
        warm_start: bool = False,
    ) -> "FMM":
        """Fit the model to independent observations.

        Args:
            data: Observations, ``(n, p)``.
            covariates: Covariates of the initial distribution, ``(n, q)``.
            monitor: Convergence monitor, as in `fhmm.model.FHMM.fit`.
            callback: Optional ``callback(name, value, step)``.
            warm_start: Start from the posterior of the previous fit, see
                `fhmm.model.FHMM.fit`; the rows must be the same.
        """
        super().fit(
            _rows(data, self.dimension),
            covariates_initial=covariates,
            monitor=monitor,
            callback=callback,
            warm_start=warm_start,
        )
        return self

    def score(  # type: ignore[override]
        self, data: ArrayLike, *, covariates: ArrayLike | None = None
    ) -> float:
        """ELBO per row of ``data`` under the current parameters."""
        return super().score(_rows(data, self.dimension), covariates_initial=covariates)

    def bic(  # type: ignore[override]
        self, data: ArrayLike, *, covariates: ArrayLike | None = None
    ) -> float:
        """Bayesian information criterion, with the ELBO as log-likelihood."""
        array = np.asarray(data, dtype=np.float64)
        elbo = self.score(array, covariates=covariates) * len(array)
        n_obs = int(np.sum(~np.isnan(array)))
        return -2 * elbo + self.nb_param() * float(np.log(n_obs))

    def aic(  # type: ignore[override]
        self, data: ArrayLike, *, covariates: ArrayLike | None = None
    ) -> float:
        """Akaike information criterion, with the ELBO as log-likelihood."""
        elbo = self.score(data, covariates=covariates) * len(np.asarray(data))
        return -2 * elbo + 2 * self.nb_param()

    def sample(  # type: ignore[override]
        self,
        n: int,
        *,
        covariates: ArrayLike | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        """Draw ``n`` independent rows.

        Returns:
            ``(data, states)`` of shapes ``(n, p)`` and ``(n, C)``.
        """
        data, states = super().sample([1] * n, covariates_initial=covariates, rng=rng)
        return np.concatenate(data), np.concatenate(states)

    def predict_proba(
        self,
        data: ArrayLike,
        *,
        covariates: ArrayLike | None = None,
        vi_max_iter: int = 100,
    ) -> NDArray[np.float64]:
        """Posterior probability of each state of each chain for each row.

        Returns:
            Array ``(n, C, K)``. In exact mode these are the marginals of the joint
            posterior; otherwise the variational marginals.
        """
        inference = self.infer(
            _rows(data, self.dimension),
            covariates_initial=covariates,
            vi_max_iter=vi_max_iter,
        )
        return np.concatenate(inference.smoothing())

    def predict(
        self,
        data: ArrayLike,
        *,
        covariates: ArrayLike | None = None,
        vi_max_iter: int = 100,
    ) -> NDArray[np.float64]:
        """Expected observations ``(n, p)`` under the posterior of each row."""
        inference = self.infer(
            _rows(data, self.dimension),
            covariates_initial=covariates,
            vi_max_iter=vi_max_iter,
        )
        return np.concatenate(inference.reconstruct())

    def nb_param(self) -> int:
        """Number of parameters (the transitions do not exist)."""
        return self.initial.nb_param() + sum(
            e.variable.nb_param() for e in self.emissions
        )
