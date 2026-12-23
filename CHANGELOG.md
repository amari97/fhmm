# Changelog

All notable changes are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Project skeleton: uv, ruff, mypy, pytest, pre-commit and GitHub Actions.
- Internal numerics (`normalize_prob`, `softmax`, Kronecker-structured products,
  Hessian-vector products), sequence-data helpers and minibatch subsampling, ported
  from the research code.
- `fhmm.penalties`: one `Penalty` class (smooth L2 terms and non-smooth proximal terms
  on parameter blocks), replacing the three preset-based classes of the research code.
