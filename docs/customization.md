# Customization

The parts that define a model are Python objects and functions that you can replace.
The table lists the extension points.

| To change | Provide |
|---|---|
| How parameters give initial or transition probabilities | a parametrization function |
| How parameters give the mean of the observed variables | a parametrization function |
| Regularization and constraints | a penalty (smooth and/or proximal), `nonnegative` bounds |
| What the model is trained to predict | a time sampler and `horizon` |
| Which transitions are possible | a mask (`band_mask` or any 0/1 matrix) |
| The weight of each emission in the likelihood | `likelihood_weights` |
| Which parts are learned | `fit_initial`, `fit_transition`, `fit_emission` |
| A new type of observation | a `BaseEmission` subclass |

The first three are shown below. The snippets are executed when the documentation is
built, and the last one uses all of them in one fit.

```python exec="on" session="custom" html="0"
import numpy as np
```

## A custom parametrization

A parametrization is a [JAX](https://jax.readthedocs.io) function from the parameters
to probabilities. It needs no base class and no registration. In this example a process
stays in its current level with some probability and otherwise moves up one level; the
last level is absorbing. The parameters are the `(C, K-1)` logits of staying, and the
optimizer differentiates the function to fit them.

```python exec="on" source="block" session="custom" result="text"
import jax
import jax.numpy as jnp

from fhmm.distributions import ConditionalCategorical

K = 3


def sticky_progression(_covariates, _index, param, _t, **_kwargs):
    stay = jax.nn.sigmoid(param[0])  # (C, K-1)
    n_chain, k = stay.shape[0], stay.shape[1] + 1
    up = jnp.arange(k - 1)
    probs = jnp.zeros((n_chain, k, k))
    probs = probs.at[:, up, up].set(stay).at[:, up, up + 1].set(1 - stay)
    return probs.at[:, k - 1, k - 1].set(1.0)  # the last level is absorbing


transition = ConditionalCategorical(
    (np.zeros((1, K - 1)),),
    sticky_progression,
    support_size=K,
    dimension=1,
    dep_dim=K,
    name="transition",
)
print(np.round(np.asarray(transition.conditional_probs(None, [0]))[0, 0], 2))
```

Covariates are passed in the first argument, so a transition that depends on a
treatment is a function of `covariates` and `param`. `transition_covariates` in
[`fhmm.parametrizations`](api.md) is an example.

## A custom penalty

A `Penalty` has a smooth part, any differentiable function of the flat parameter
vector, and a non-smooth part made of proximal terms such as a group lasso. This one
penalizes differences between the initial log-probabilities of neighbouring levels:

```python exec="on" source="block" session="custom" result="text"
from fhmm.penalties import Penalty


def smooth_initial(param):
    return Penalty(param, smooth=[lambda x: jnp.mean(jnp.diff(x) ** 2)])


print("penalty built from the parameter blocks of the initial distribution")
```

It is passed as `initial_penalty=smooth_initial, lmbda_initial=0.1`. Non-negativity is
an argument (`nonnegative=(False, True)`), and a group lasso for the monotone emissions
is provided as `emission_monotone_penalty`.

## A custom training schedule

At each iteration, a time sampler gives the time up to which each individual is
shown, and the model is trained to explain the next `horizon` steps. Any object with
two methods works:

```python exec="on" source="block" session="custom" result="text"
class HideLastTwo:
    """Show everything but the last two observations of every individual."""

    def init(self, data):
        self.lengths = np.array([len(d) for d in data])

    def sample(self, rng):
        return np.maximum(self.lengths - 2, 0)


sampler = HideLastTwo()
sampler.init([np.zeros((5, 6)), np.zeros((8, 6))])
print("cut-off times:", sampler.sample(np.random.default_rng(0)))
```

The package provides `UniformTimes` and `NewEventSampling`, which prefers cut-offs at
the times a new event appears. `Subsampling` gives minibatch M-steps.

## Putting them together

```python exec="on" source="block" session="custom" result="text"
from fhmm import FHMM
from fhmm.convergence import RelativeDiff
from fhmm.emissions import (
    BinaryEmission,
    GaussianEmission,
    MultivariateNormal,
    ParametricBernoulli,
)
from fhmm.parametrizations import (
    emission_monotone,
    emission_monotone_penalty,
    initial_simple,
)

rng = np.random.default_rng(0)


def increments(p):
    out = np.zeros((2, p, 1, K - 1))
    out[0] = rng.uniform(0.1, 0.5, (p, 1, K - 1))
    return out


initial = ConditionalCategorical(
    (np.zeros((1, 1, K)),),
    initial_simple,
    support_size=K,
    dimension=1,
    dep_dim=1,
    name="initial",
)
emissions = [
    BinaryEmission(
        ParametricBernoulli(
            (np.full((1, 4), -1.0), increments(4)),
            emission_monotone,
            dep_dim=1,
            dimension=4,
        ),
        penalty=emission_monotone_penalty,
        nonnegative=(False, True),
    ),
    GaussianEmission(
        MultivariateNormal(
            (np.zeros((1, 2)), increments(2)),
            np.eye(2),
            emission_monotone,
            dep_dim=1,
            dimension=2,
        ),
        penalty=emission_monotone_penalty,
        nonnegative=(False, True),
    ),
]
model = FHMM(
    emissions,
    initial,
    transition,
    initial_penalty=smooth_initial,
    lmbda_initial=0.1,
    time_sampler=sampler,
    horizon=2,
)
# `sampler` is the schedule above; `transition` is the custom progression.
data = [
    np.hstack([rng.integers(0, 2, (8, 4)), rng.normal(size=(8, 2))]) for _ in range(60)
]
sampler.init(data)
model.fit(data, monitor=RelativeDiff(0.0, 6))
print("stay probabilities:", np.round(jax.nn.sigmoid(model.transition.param[0]), 2))
```

The custom transition, penalty and schedule are used in the same fit, with the
emissions of the package.

## New observation families

Binary and Gaussian emissions are provided. Another type of observation (counts,
ordinal values, ...) is a subclass of `BaseEmission`, which supplies the
log-likelihood terms used by the E-step and the M-step objective of its parameters.
`BinaryEmission` is a complete example; see the [API](api.md).
