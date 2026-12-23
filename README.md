# fhmm

[![CI](https://github.com/amari97/fhmm/actions/workflows/ci.yml/badge.svg)](https://github.com/amari97/fhmm/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/amari97/fhmm/graph/badge.svg?token=5PSML7CCJY)](https://codecov.io/gh/amari97/fhmm)

Factorial hidden Markov models in Python (JAX), with a custom fitting procedure and
user-defined parametrizations, penalties and constraints. It was written to learn
health trajectories from repeated measurements, but nothing in it is specific to health.

![Two hidden chains evolving in time and jointly emitting the observations](docs/assets/model.svg)

## The model

An individual is described by `C` hidden chains. Each chain has `K` ordered states and
its own Markov dynamics. At every time step the observation depends on the current
state of all chains: the mean of each observed variable is a baseline plus one
additive effect per chain. With monotone effects and a group penalty, a fitted model
tells you which chain acts on which variable, and in which direction.

The chains are independent a priori, so the `K^C` joint states cost `C K (K - 1)`
transition parameters instead of `K^C (K^C - 1)`. Inference is exact for a few chains
and variational (one Markov chain per chain, chains treated as independent) beyond that.

Covariates can enter the initial distribution and the transitions. Observations can be
binary or Gaussian, and can be missing. After fitting you can compute the posterior of
the states, forecast the next steps, or simulate futures. `FMM` is the same model
without the time dependence, for independent rows.

The [method page](https://amari97.github.io/fhmm/method/) has the equations.

## Usage

```python
from fhmm import FHMM

# emissions, initial and transition are built from library parts, see the tutorial
model = FHMM(emissions, initial, transition)
model.fit(data)                      # data: a list of (time, variables) arrays

inference = model.infer(data)
posterior = inference.smoothing()    # state probabilities, one array per individual
forecast = inference.forecast(horizon=2)
```

The [tutorial](https://amari97.github.io/fhmm/tutorial/) builds a model from scratch on
simulated data and goes through fitting, interpretation and prediction.

A parametrization is a differentiable function, a penalty is a function of the
parameters (or a group lasso), and a training schedule is an object with two methods,
so changing the model usually means writing a short function. Examples are in the
[customization guide](https://amari97.github.io/fhmm/customization/).

Fitting is compiled with JAX. In the benchmarks of the [speed
page](https://amari97.github.io/fhmm/performance/), a compiled EM iteration takes 0.2 to
0.5 seconds for 400 to 2000 individuals, 4 to 10 times faster than the research code
this package comes from.

## Reference

The model and the fitting procedure come from: A. Mari, E. Krymova, G. Obozinski,
M. L. Marques de Sa Faquetti, A. Martinez de la Torre and A. Burden, [*A Structural FHMM
for Interpretable Disease Trajectories in T2DM*](https://arxiv.org/abs/2608.24328),
arXiv:2608.24328, 2026. This package is a rewrite of the research code of that paper.

```bibtex
@misc{mari2026structural,
  title         = {A Structural {FHMM} for Interpretable Disease Trajectories in {T2DM}},
  author        = {Mari, Alessandro and Krymova, Ekaterina and Obozinski, Guillaume and
                   Marques de Sa Faquetti, Maria Luisa and
                   Martinez de la Torre, Adrian and Burden, Andrea},
  year          = {2026},
  eprint        = {2608.24328},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
}
```

## Installation

```bash
uv add fhmm                 # or: pip install fhmm
uv add "fhmm[plot]"         # matplotlib figures
uv add "fhmm[interactive]"  # plotly figures
uv add "fhmm[tracking]"     # MLflow tracking
```

Python 3.12 or later.

## Documentation

Method, tutorial, customization, speed and API reference:
<https://amari97.github.io/fhmm/>. To build it locally:

```bash
uv sync --group docs
uv run mkdocs serve
```

## Development

```bash
uv sync                          # create the environment from uv.lock
uv run pre-commit install        # enable git hooks
uv run pre-commit run --all-files
uv run pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow.

## License

MIT, see [LICENSE](LICENSE).
