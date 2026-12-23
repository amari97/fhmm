"""Posterior of the hidden states given the emission log-likelihoods, with caching.

Fitting needs several quantities of the same posterior in a row (the marginals
``gamma``, the pairs ``xi``, the log-normalizer for the ELBO). `LatentPosterior` runs
the forward-backward recursion once and reuses the result until something it depends on
changes: the emission log-likelihoods, the initial or transition distributions (or their
parameters), or the arguments of the query.
"""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fhmm.distributions import ConditionalCategorical
from fhmm.inference.exact import (
    ExactPosterior,
    forward_backward_exact,
    marginals,
    two_slice_exact,
)
from fhmm.inference.forward_backward import (
    Posterior,
    Sequences,
    forward_backward,
    two_slice,
)

type _Key = tuple[Any, ...]


def _digest(mask: ArrayLike | None, n_rows: int) -> bytes | None:
    if mask is None:
        return None
    array = np.asarray(mask, dtype=bool)
    if array.shape != (n_rows,):
        msg = f"A row mask must have shape ({n_rows},), got {array.shape}."
        raise ValueError(msg)
    return array.tobytes()


class LatentPosterior:
    """Cached posterior of the hidden states.

    Two inference modes are available:

    - variational (default): the chains are independent given ``logh``, of shape
      ``(N, C, K)``;
    - exact (``exact=True``): inference over the joint state, with the emission
      log-likelihood of every joint state, of shape ``(N, K, ..., K)``.

    The queries (`gamma`, `alpha`, `xi`, `log_norm`) share their keyword arguments:

    - ``unobserved``: boolean mask of the rows whose emission is ignored (``logh`` is
      treated as zero there), for example the time steps to predict;
    - ``compute_transition``: boolean mask of the rows whose transition is computed;
      elsewhere the chain keeps its state. By default, all rows;
    - ``nb_iter``: iteration counter forwarded to the parametrizations.

    Args:
        logh: Emission log-likelihoods.
        sequences: Layout of the rows.
        initial: Initial distribution of the chains.
        transition: Transition matrices of the chains.
        exact: Use exact inference over the joint state.
    """

    def __init__(
        self,
        logh: ArrayLike,
        sequences: Sequences,
        initial: ConditionalCategorical,
        transition: ConditionalCategorical,
        *,
        exact: bool = False,
    ) -> None:
        self.sequences = sequences
        self.exact = exact
        self._initial = initial
        self._transition = transition
        self._epoch = 0
        self._logh = np.empty(0)
        self._cache: dict[str, Any] = {}
        self._cache_key: _Key | None = None
        self.logh = logh

    # ------------------------------------------------------------------ inputs

    @property
    def logh(self) -> NDArray[np.float64]:
        """Emission log-likelihoods (read-only; use the setter or `update`)."""
        return self._logh

    @logh.setter
    def logh(self, value: ArrayLike) -> None:
        logh = np.array(value, dtype=np.float64)
        if logh.shape[:1] != (self.sequences.n_rows,):
            msg = f"`logh` must have {self.sequences.n_rows} rows, got {logh.shape}."
            raise ValueError(msg)
        logh.setflags(write=False)
        self._logh = logh
        self._epoch += 1

    def update(self, logh: ArrayLike, rows: ArrayLike | None = None) -> None:
        """Replace the emission log-likelihoods, everywhere or only on some rows.

        Args:
            logh: New values, with the shape of `logh`.
            rows: Boolean mask of the rows to overwrite; the others keep their value.
        """
        if rows is None:
            self.logh = logh
            return
        new = np.asarray(logh, dtype=np.float64)
        if new.shape != self._logh.shape:
            msg = f"`logh` must have shape {self._logh.shape}, got {new.shape}."
            raise ValueError(msg)
        selected = np.asarray(rows, dtype=bool)
        merged = self._logh.copy()
        merged[selected] = new[selected]
        self.logh = merged

    @property
    def initial(self) -> ConditionalCategorical:
        """Initial distribution of the chains."""
        return self._initial

    @initial.setter
    def initial(self, value: ConditionalCategorical) -> None:
        self._initial = value
        self._epoch += 1

    @property
    def transition(self) -> ConditionalCategorical:
        """Transition matrices of the chains."""
        return self._transition

    @transition.setter
    def transition(self, value: ConditionalCategorical) -> None:
        self._transition = value
        self._epoch += 1

    # ----------------------------------------------------------------- queries

    def gamma(self, **kwargs: Any) -> NDArray[np.float64]:
        """Marginal posterior of each chain, ``P(h_t | y)``, shape ``(N, C, K)``."""
        post = self._posterior(**kwargs)
        return marginals(post.gamma) if self.exact else post.gamma

    def joint_gamma(self, **kwargs: Any) -> NDArray[np.float64]:
        """Posterior with the shape of `logh`: the joint one in exact mode."""
        return self._posterior(**kwargs).gamma

    def joint_alpha(self, **kwargs: Any) -> NDArray[np.float64]:
        """Filtering distribution shaped like `logh` (joint in exact mode)."""
        return self._posterior(**kwargs).alpha

    def alpha(self, **kwargs: Any) -> NDArray[np.float64]:
        """Marginal filtering distribution of each chain, ``(N, C, K)``."""
        post = self._posterior(**kwargs)
        return marginals(post.alpha) if self.exact else post.alpha

    def xi(self, **kwargs: Any) -> NDArray[np.float64]:
        """Posterior of consecutive states of each chain, ``(N - n_seq, C, K, K)``."""
        post = self._posterior(**kwargs)
        if "xi" not in self._cache:
            args = self._cache["args"]
            two = two_slice_exact if self.exact else two_slice
            self._cache["xi"] = two(
                args["logh"],
                post,  # type: ignore[arg-type]
                self.sequences,
                self._transition,
                compute_transition=args["compute_transition"],
                nb_iter=args["nb_iter"],
            )
        return np.asarray(self._cache["xi"])

    def log_norm(self, **kwargs: Any) -> float:
        """Log-normalizer of the posterior (log marginal likelihood in exact mode)."""
        return self._posterior(**kwargs).log_norm

    # ---------------------------------------------------------------- internals

    def _resolve(
        self,
        *,
        unobserved: ArrayLike | None = None,
        compute_transition: ArrayLike | None = None,
        nb_iter: int = 1,
    ) -> tuple[_Key, dict[str, Any]]:
        n_rows = self.sequences.n_rows
        key: _Key = (
            self._epoch,
            self._initial.version,
            self._transition.version,
            _digest(unobserved, n_rows),
            _digest(compute_transition, n_rows),
            nb_iter,
        )
        logh = self._logh
        if unobserved is not None:
            logh = logh.copy()
            logh[np.asarray(unobserved, dtype=bool)] = 0.0
        compute = (
            None if compute_transition is None else np.asarray(compute_transition, bool)
        )
        return key, {"logh": logh, "compute_transition": compute, "nb_iter": nb_iter}

    def _posterior(self, **kwargs: Any) -> Posterior | ExactPosterior:
        key, args = self._resolve(**kwargs)
        if key != self._cache_key:
            run = forward_backward_exact if self.exact else forward_backward
            self._cache = {
                "args": args,
                "posterior": run(
                    args["logh"],
                    self.sequences,
                    self._initial,
                    self._transition,
                    compute_transition=args["compute_transition"],
                    nb_iter=args["nb_iter"],
                ),
            }
            self._cache_key = key
        posterior: Posterior | ExactPosterior = self._cache["posterior"]
        return posterior
