"""Small models shared by the inference tests."""

from typing import Any

import jax
import numpy as np

from fhmm.distributions import ConditionalCategorical
from fhmm.inference.forward_backward import Sequences

C, K = 2, 3


def logsumexp(x: np.ndarray) -> float:
    peak = x.max()
    return float(peak + np.log(np.exp(x - peak).sum()))


LENGTHS = [4, 2, 3, 1]


def initial_func(cov: Any, index: Any, param: Any, t: Any) -> Any:
    logits = param[0] + param[1] * cov  # (C, 1, K)
    return jax.nn.softmax(logits, axis=-1)


def transition_func(cov: Any, index: Any, param: Any, t: Any) -> Any:
    logits = param[0] + param[1] * cov  # (C, K, K)
    return jax.nn.softmax(logits, axis=-1)


def fixed_func(cov: Any, index: Any, param: Any, t: Any) -> Any:
    return param[0]


def make_model(rng: np.random.Generator) -> tuple[Any, Any]:
    initial = ConditionalCategorical(
        (rng.normal(size=(C, 1, K)), rng.normal(size=(C, 1, K))),
        initial_func,
        support_size=K,
        dimension=C,
        dep_dim=1,
    )
    transition = ConditionalCategorical(
        (rng.normal(size=(C, K, K)), rng.normal(size=(C, K, K))),
        transition_func,
        support_size=K,
        dimension=C,
        dep_dim=K,
    )
    return initial, transition


def make_sequences(rng: np.random.Generator, covariates: bool = True) -> Sequences:
    data = [np.zeros(n) for n in LENGTHS]
    n_rows = sum(LENGTHS)
    return Sequences.from_data(
        data,
        covariates_initial=rng.normal(size=len(LENGTHS)) if covariates else None,
        covariates_transition=rng.normal(size=n_rows) if covariates else None,
    )
