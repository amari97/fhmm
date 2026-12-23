# fhmm

Factorial hidden Markov models in Python (JAX), with a custom fitting procedure and
user-defined parametrizations, penalties and constraints. It was written to learn
health trajectories from repeated measurements, but nothing in it is specific to health.

![Two hidden chains evolving in time and jointly emitting the observations](assets/model.svg)

An individual is described by `C` hidden chains, each with `K` ordered states and its
own Markov dynamics. At every time step the observation depends on the current state of
all chains. The [method page](method.md) has the details.

* [Method](method.md): the model and how it is fitted.
* [Tutorial](tutorial.md): build a model, simulate data, fit, interpret, predict.
* [Customization](customization.md): your own parametrizations, penalties and
  training schedules.
* [Speed](performance.md): timings against the research code and scaling with the
  number of chains.
* [API reference](api.md).

## Installation

```bash
uv add fhmm                 # or: pip install fhmm
uv add "fhmm[plot]"         # matplotlib figures
uv add "fhmm[interactive]"  # plotly figures
uv add "fhmm[tracking]"     # MLflow tracking
```

Python 3.12 or later.
