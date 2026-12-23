# Tutorial

This tutorial simulates a small cohort from a known model, fits an FHMM to it, and
compares the fit with the truth. Every code block is executed when the documentation is
built.

The data have two hidden processes with three severity levels each. Each process drives
its own variables: four binary ones (say diagnoses) and two continuous ones (say lab
values). The variables are measured every 6 months for 2 years. The processes
themselves are never observed.

```python exec="on" session="tut" html="0"
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_figures = 0


def show(fig):
    """Print a matplotlib figure as inline SVG."""
    global _figures
    _figures += 1
    plt.rcParams["svg.hashsalt"] = f"figure-{_figures}"
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(f'<div class="figure">{buffer.getvalue()}</div>')
```

## 1. Define the model

A model has a distribution for the initial states, one for the transitions, and one
emission per type of variable. Each of them pairs its parameters with a
parametrization, the function that maps the parameters to probabilities or means.

```python exec="on" source="block" session="tut" result="text"
from fhmm import FHMM
from fhmm.distributions import ConditionalCategorical
from fhmm.emissions import (
    BinaryEmission,
    GaussianEmission,
    MultivariateNormal,
    ParametricBernoulli,
)
from fhmm.parametrizations import (
    band_mask,
    emission_monotone,
    emission_monotone_penalty,
    initial_simple,
    transition_simple,
)

C, K = 2, 3  # two latent processes with three levels each
P_BIN, P_GAUSS = 4, 2  # four binary and two continuous markers


def make_model(increments=None, seed=0):
    """An FHMM; ``increments`` are the true effects (to simulate) or None (to fit)."""
    rng = np.random.default_rng(seed)

    def effects(p, given):
        out = np.zeros((2, p, C, K - 1))  # (increase, decrease) of each effect
        out[0] = rng.uniform(0.1, 0.5, (p, C, K - 1)) if given is None else given
        return out

    bin_inc, gauss_inc = increments or (None, None)
    initial = ConditionalCategorical(
        (np.zeros((C, 1, K)),),
        initial_simple,
        support_size=K,
        dimension=C,
        dep_dim=1,
        name="initial",
    )
    transition = ConditionalCategorical(
        (np.zeros((C, K, K)),),
        transition_simple,
        support_size=K,
        dimension=C,
        dep_dim=K,
        name="transition",
        mask=band_mask(K, 1),  # a process moves at most one level per step
    )
    binary = ParametricBernoulli(
        (np.full((1, P_BIN), -1.0), effects(P_BIN, bin_inc)),
        emission_monotone,
        dep_dim=C,
        dimension=P_BIN,
    )
    gauss = MultivariateNormal(
        (np.zeros((1, P_GAUSS)), effects(P_GAUSS, gauss_inc)),
        np.eye(P_GAUSS),
        emission_monotone,
        dep_dim=C,
        dimension=P_GAUSS,
    )
    emissions = [
        BinaryEmission(
            binary, penalty=emission_monotone_penalty, nonnegative=(False, True)
        ),
        GaussianEmission(
            gauss, penalty=emission_monotone_penalty, nonnegative=(False, True)
        ),
    ]
    return FHMM(emissions, initial, transition, seed=seed)


print("model defined")
```

With `emission_monotone`, the effect of a process on a variable is a cumulative sum of
increments, and `nonnegative=(False, True)` keeps the increments non-negative. A
process can therefore only push a variable in one direction as it progresses.

## 2. Simulate a cohort

In the true model, process 1 raises the first two binary variables and the first
continuous variable, and process 2 raises the others.

```python exec="on" source="block" session="tut" result="text"
effect_bin = np.zeros((P_BIN, C, K - 1))
effect_bin[:2, 0] = 1.2
effect_bin[2:, 1] = 1.2
effect_gauss = np.zeros((P_GAUSS, C, K - 1))
effect_gauss[0, 0] = 1.0
effect_gauss[1, 1] = 1.0

truth = make_model(increments=(effect_bin, effect_gauss))
truth.initial.param = (np.array([[[1.5, 0.0, -1.5]]] * C),)  # most start mild
truth.transition.param = (np.array([[[0, -1.5, 0], [0, 0, -1.5], [0, 0, 0.0]]] * C),)

data, states = truth.sample([5] * 300, rng=np.random.default_rng(0))
print(f"{len(data)} individuals, each an array of shape {data[0].shape}")
print("first individual, markers over time:")
print(np.round(data[0], 1))
```

Each individual is an array of shape `(time, variables)`. The first four columns are
the binary variables and the last two the continuous ones. Individuals can have
different lengths, and missing values can be `NaN`.

## 3. Fit

We start from a model with small random effects. The default fit is variational EM, and
`RelativeDiff` stops it when the objective stops improving or after 40 iterations.

```python exec="on" source="block" session="tut" result="text"
from fhmm.convergence import RelativeDiff

model = make_model(seed=1)
print(f"score before: {model.score(data):.2f}")
model.fit(data, monitor=RelativeDiff(1e-4, 40))
print(f"score after:  {model.score(data):.2f}   ({model.n_iter_} iterations)")
```

`score` is the ELBO per individual, a lower bound on the log-likelihood. Higher is
better.

## 4. Read the result

The effect of each state of each process on each binary variable, for the true model
and then for the fitted one:

```python exec="on" source="block" session="tut" html="1"
from fhmm.plotting import plot_emission_effects

names = [f"binary {i + 1}" for i in range(P_BIN)]
chains = ["process 1", "process 2"]
show(plot_emission_effects(truth, 0, names=names, chain_names=chains))
show(plot_emission_effects(model, 0, names=names, chain_names=chains))
```

Each fitted process is associated with the variables of one true process. The fitted
effects are smaller than the true ones (about 2 against 2.4 for the top state), which is
usual with 300 short sequences.

!!! note "Label switching"
    The labels of the processes are arbitrary, so a fit can return them in another
    order. Compare the effect maps, not the indices.

`infer` computes the posterior of the hidden states of some individuals, and
`smoothing` gives it using all their observations:

```python exec="on" source="block" session="tut" html="1"
from fhmm.plotting import plot_states

inference = model.infer(data[:3])
posterior = inference.smoothing()  # one (time, chains, levels) array per individual
show(plot_states(posterior[0], chain_names=chains, time=np.arange(5) * 0.5))
```

With `backend="plotly"` the same figure is interactive:

```python exec="on" source="block" session="tut" html="1"
fig = plot_states(posterior[0], chain_names=chains, backend="plotly")
print(fig.to_html(full_html=False, include_plotlyjs="cdn"))
```

## 5. Predict

`forecast` gives the probability of each state and the expected observations for the
steps after the end of each sequence:

```python exec="on" source="block" session="tut" result="text"
forecast = inference.forecast(horizon=2)
print("probability of each level in the next two steps, individual 1, process 1:")
print(np.round(forecast.states[0, :, 0], 2))
print("expected markers at the next step, individual 1:")
print(np.round(forecast.mean[0, 0], 2))
```

`inference.simulate(horizon, n_samples)` draws futures instead of expectations.

## 6. Save and reuse

```python exec="on" source="block" session="tut" result="text"
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as folder:
    model.save(Path(folder) / "model.npz")  # numbers only, no pickle
    restored = make_model(seed=7)  # same structure, other parameters
    restored.load(Path(folder) / "model.npz")
print(f"same score after loading: {restored.score(data):.2f}")
```

The file contains the parameters only, and it is read without `pickle`. The structure
of the model is rebuilt in code before loading.

## Where to go next

* [Customization](customization.md) for your own parametrizations, penalties and
  training schedules.
* Covariates in the initial or transition distributions: `initial_gamma` and
  `transition_covariates` in [`fhmm.parametrizations`](api.md).
* Exact inference: `FHMM(..., exact=True)`.
* Data without time dependence: `fhmm.FMM`.
* Experiment tracking: `fhmm.tracking`.
