# Contributing

## Setup

```bash
uv sync
uv run pre-commit install
```

## Checks

All of these run in CI and must pass:

```bash
uv run pre-commit run --all-files   # hygiene, ruff, ruff-format, mypy, lockfile
uv run pytest                       # tests with coverage
```

## Porting code from the paper repository

The model code is imported in small steps, bottom-up in dependency order. Each piece:

1. is its own commit (Conventional Commits, e.g. `feat: add softmax utilities`);
2. is cleaned up, fully type-annotated and documented;
3. comes with tests;
4. adds a runtime dependency only when the code needs it (`uv add <package>`);
5. leaves out features that are not needed, rather than carrying them over.
