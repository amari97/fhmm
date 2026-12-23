# fhmm

Factorial hidden Markov models with a fast custom fitting procedure.
Parametrizations, penalties and constraints are customizable, which makes the
model suitable for learning trajectories (for example in health) among other uses.

> **Status:** early development. The model code is being ported piece by piece from
> the research code accompanying the original paper.

## Installation

```bash
uv add fhmm        # or: pip install fhmm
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
