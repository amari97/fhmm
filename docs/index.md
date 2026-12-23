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

## Reference

A. Mari, E. Krymova, G. Obozinski, M. L. Marques de Sa Faquetti, A. Martinez de la Torre
and A. Burden, [*A Structural FHMM for Interpretable Disease Trajectories in
T2DM*](https://arxiv.org/abs/2608.24328), arXiv:2608.24328, 2026. This package is a
rewrite of the research code of that paper.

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
