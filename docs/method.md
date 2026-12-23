# Method

![Two hidden chains evolving in time and jointly emitting the observations](assets/model.svg)

## The model

An individual has \(C\) hidden chains. Chain \(c\) takes \(K\) ordered states (for
example mild, moderate, severe), starts from an initial distribution \(\pi^c\) and moves
with transition matrices \(P^c\). Both can depend on covariates. The observation
\(x_t\) at time \(t\) depends on the states of all chains at that time:

\[
p(x_{1:T}, s_{1:T}) =
\prod_{c=1}^{C} \Big[ \pi^c(s^c_1) \prod_{t=2}^{T} P^c(s^c_t \mid s^c_{t-1}) \Big]
\; \prod_{t=1}^{T} p\big(x_t \mid s^1_t, \dots, s^C_t\big).
\]

The joint state \((s^1, \dots, s^C)\) takes \(K^C\) values, but the chains are
independent a priori, so the dynamics need \(C\,K(K-1)\) parameters rather than
\(K^C(K^C-1)\). The chains are coupled only through the observations.

## Emissions

For each group of observed variables, the linear predictor is a baseline plus one
effect per chain, evaluated at the current state of that chain:

\[
\eta_{t} = b + \sum_{c=1}^{C} \theta^{c}_{s^c_t}, \qquad
x_t \sim \begin{cases}
\text{Bernoulli}\big(\sigma(\eta_t)\big) & \text{binary variables},\\[2pt]
\mathcal{N}(\eta_t, \Sigma) & \text{continuous variables.}
\end{cases}
\]

Binary and Gaussian emissions are provided. `BaseEmission` is the interface for others.
Missing values (`NaN`) are allowed and do not contribute to the likelihood.

With the `emission_monotone` parametrization, the effect of a state is the cumulative
sum of non-negative increments. A chain therefore moves each variable in one direction
only. A group penalty on the increments (`emission_monotone_penalty`) can switch off
whole chain-variable links, which gives sparse effect maps (see the
[tutorial](tutorial.md)).

## Fitting

The parameters are fitted by variational expectation-maximization.

**E-step.** The posterior of the hidden states is computed with the current parameters.
By default it is a structured mean-field approximation: each chain keeps its Markov
structure, the chains are treated as independent, and the updates are damped. The cost
per time step is \(O(C K^2)\), against \(O(K^{2C})\) for the exact posterior. With
`exact=True` the exact posterior over the \(K^C\) joint states is used; this is
practical for a few chains.

**M-step.** The initial distributions, the transitions and the emissions are updated
one block at a time with a bounded optimizer. Smooth penalties are added to the
objective, group lasso penalties are handled with a proximal method, and some
parameters can be constrained to be non-negative. For the logistic link, the
objective uses a bound (`tanh` by default, or a Taylor expansion; the exact objective is
also available). The M-step can use random minibatches (`Subsampling`).

**Training for prediction.** A time sampler hides the observations of each individual
after a random cut-off, and the objective is the fit of the next `horizon` steps. The
default sampler hides nothing.

## Time-independent version

`FMM` is the same model without the time dependence. Each row of the data is an
independent individual with its own latent states. There is no recursion over time, so
the E-step is computed for all rows at once.

## After fitting

| Task | Where |
|---|---|
| State probabilities given all the data, or given the past | `FHMM.infer(...).smoothing()`, `.filtering()` |
| Expected observations | `.reconstruct()` |
| Forecasts, simulated futures | `.forecast(h)`, `.simulate(h)` |
| Model comparison | `FHMM.score`, `bic`, `aic` |
| Saving and loading (no `pickle`) | `FHMM.save`, `FHMM.load` |
| Experiment tracking | `fhmm.tracking.MlflowCallback` |
| Figures | `fhmm.plotting` (matplotlib or plotly) |
