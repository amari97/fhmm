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
- `fhmm.convergence`: stopping rules of the iterative algorithms (`RelativeDiff`,
  `Threshold`, `Combined`) with a hard `max_iter` limit, an optional `waiting_time`, and
  `logging` output instead of prints.
- `fhmm.solvers`: `minimize_tnc` (bounded smooth minimization with scipy) and
  `ProximalGradient`, an accelerated proximal gradient solver with backtracking and a
  Cauchy step-size initialization, plus `group_soft_threshold`, the group-lasso
  proximal operator. `ProximalGradient(warm_momentum=True)` continues the
  momentum across successive solves. Adds `scipy` as a dependency.
- `fhmm.learning`: `fit_em` and `fit_vi` fitting loops driven by a convergence monitor,
  with an `EMModel` protocol and an optional progress callback. The model is always
  finalized, also after an error or a keyboard interrupt.
- `fhmm.base_emission`, `fhmm.binary`, `fhmm.gaussian`: the emissions. `BaseEmission`
  holds the penalties, the box constraints, the compilation and the proximal gradient
  M-step; a new emission only provides the expected loss and how to read and write its
  parameters. `BinaryEmission` has the `"tanh"`, `"taylor"` and `"exact"` objectives
  (the exact one for any number of chains), `GaussianEmission` the closed-form one.
  The log-potentials of the E-step are the gradient of the expected loss with respect
  to the posterior, so the E-step and the M-step use the same bound, and the
  variational parameter of the tanh bound is recomputed at each call. Computations run
  in double precision inside a local scope; the global JAX setting is untouched.
- The `"glasso_w"` penalty kind is now `"glasso"` (its weights were never used).
- `fhmm.FHMM` (`fhmm.model`): the factorial HMM with EM fitting. Variational inference
  by default (exact inference with `exact=True`), static per-emission likelihood
  weights, patient-specific initial/transition parameters and covariates, prediction
  horizon with customizable cut-off sampling (`fhmm.time_sampling`: `TimeSampler`
  protocol, `AllTimes`, `UniformTimes`, `NewEventSampling`), minibatch `Subsampling`,
  best-model restoration, `sample`, `score`, `aic`, `bic`.
- `fhmm.hidden.CategoricalMStep`: penalized M-step of the initial and transition
  distributions; `band_mask` for banded transitions.
- Exact inference fits the emissions under the joint posterior of the chains
  (`joint=True` in `BaseEmission.objective`/`fit`): the ELBO then equals the log-likelihood.
- Variational E-step options `vi_update` (`"parallel"`, `"sequential"`) and `vi_damping`:
  undamped parallel updates of the chains oscillate and stall far from the optimum
  (ELBO -118.7 against -80 with damping, -76.5 exact, on a two-chain example); the
  default is now damped parallel updates.
- `emission_monotone` reads increments as an increase/decrease pair only if they
  have shape `(2, p, C, K-1)`; with two outputs, free increments of shape `(p, C, K-1)`
  were previously misread as a pair.
- `FHMM.infer` and `fhmm.prediction.Inference`: posterior of the hidden states of some
  sequences with `smoothing`, `filtering` (the forward messages `alpha`), `reconstruct`,
  `forecast` (state probabilities and expected observations after the end of each
  sequence, with future transition covariates) and `simulate`. Expectations use the
  joint posterior in exact mode and the product of the chains' marginals otherwise.
- `FHMM.save`/`FHMM.load` (and `state_dict`/`load_state_dict`): parameters and fit
  results in a compressed `.npz` read without `pickle`, so untrusted files cannot run
  code. The model structure is rebuilt by the caller; shapes, chains, states and emission
  names are checked, and parts (initial, transition, emissions) can be loaded separately.
  `save(include_posterior=True)` also stores the posterior of the training data, and
  `fit(warm_start=True)` restarts variational inference from the posterior of the
  previous fit or of a loaded file (the data must have the same layout).
- `fhmm.tracking` (optional extra `fhmm[tracking]`): `MlflowCallback` logs the model
  configuration, the ELBO at every iteration and, optionally, parameter summaries to the
  active MLflow run; `log_model` stores the fitted model as an artifact. `FHMM.fit` now
  also reports the variational iterations (`vi_objective`) to the callback.
- `fhmm.plotting` (optional extras `fhmm[plot]` for matplotlib and `fhmm[interactive]`
  for plotly, chosen with `backend=`): `plot_states`
  (stacked state probabilities per chain), `plot_emission_effects` (heatmaps of the state
  effects of an emission) and `plot_effects` (signed bars per chain and covariate), with
  the SDSC colour palettes. The original seaborn/pandas dependencies are not needed;
  the plotly figures add hover values, zoom and legend toggling.
- `fhmm.mixture.FMM`: factorial mixture model, the FHMM without time dependence. Rows
  are independent, each with its own initial-distribution covariates, so inference is
  vectorized over all the rows (no recursion over time). It reuses the FHMM machinery
  (variational or exact inference, subsampling, penalties, saving, tracking) and offers
  `fit`, `score`, `sample`, `predict_proba`, `predict`, `bic` and `aic` on `(n, p)` arrays.
- The package is organized by topic: public modules stay at the top level (`model`,
  `mixture`, `prediction`, `parametrizations`, `penalties`, `distributions`,
  `convergence`, `time_sampling`, `subsampling`, `tracking`, `plotting`), the emissions
  are in `fhmm.emissions` (`base`, `binary`, `gaussian`, `variables`), the recursions
  in `fhmm.inference`, the solvers, M-steps and fitting loops in `fhmm.optimization`,
  and the helpers in `fhmm.utils`. `FHMM`, `FMM` are exported by `fhmm`. The tests mirror
  this layout. Earlier entries below use the previous module names.
- Documentation site (MkDocs Material, built with `uv run mkdocs build --strict` and
  deployed to GitHub Pages by `.github/workflows/docs.yml`): method, an executed
  tutorial on simulated data, a customization guide, speed benchmarks and the API
  reference. The README now explains the method and shows the model diagram.
- CI uploads the coverage report to Codecov (from the Ubuntu, Python 3.12 job) and the
  README shows the badge.
- Row selections of the M-steps are padded to few distinct sizes
  (`fhmm._data.row_selection`), so changing masks and minibatches do not trigger
  recompilation by JAX.
