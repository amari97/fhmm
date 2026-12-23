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
- `fhmm.parametrizations`: initial (`initial_simple`, `initial_gamma`), transition
  (`transition_simple`, `transition_covariates`) and emission (`emission_simple`,
  `emission_monotone`) parametrizations with their penalties. `initial_gamma_penalty`
  uses the Gaussian priors described in the paper: `alpha` and `beta` centered at 1,
  covariate weights centered at 0. Emission
  intercepts can be shared or patient-specific.
- `fhmm.distributions`: `ParametrizedVariable` (flat/blocked parameters) and
  `ConditionalCategorical`, the variable behind the initial and transition
  distributions, with working `sample`.
- `fhmm.emission_variables`: `AdditiveMean`, `ParametricBernoulli` (logistic link, class
  weights) and `MultivariateNormal` (tied covariance), with shared or patient-specific
  intercepts and a settable `hyper_param`. Log-densities are correct and handle missing
  values.
- `fhmm.forward_backward`: scaled forward-backward recursion of the structured
  variational approximation (`forward_backward`, `two_slice`), for sequences of
  unequal length with covariates and frozen transitions. Returns an immutable
  `Posterior` with the smoothing (`gamma`) and filtering (`alpha`) distributions.
- `fhmm.exact_inference`: exact forward-backward over the joint hidden state
  (`forward_backward_exact`, `two_slice_exact`, `marginals`), without forming the
  Kronecker product of the transition matrices.
- `fhmm.latent.LatentPosterior`: posterior of the hidden states (variational or exact)
  that is computed once and reused until the log-emissions, the distributions or the
  query arguments change. Parameter arrays of variables are now read-only and
  variables expose a `version` counter.
