# Speed

The recursions, expected log-likelihoods and M-step objectives are compiled with
[JAX](https://jax.readthedocs.io). The observations selected at each iteration (random
cut-offs, minibatches) are padded to a few fixed sizes, so that the compiled functions
are reused: a 100-iteration fit compiles each function a handful of times.

The numbers below come from one laptop CPU and simulated data. They give orders of
magnitude. `docs/scripts/benchmark_scaling.py` reproduces the scaling table.

## Compared with the research code

Same simulated problem (2 chains, 3 states, 4 binary and 2 continuous variables), same
starting parameters, variational inference, 10 EM iterations, each implementation in its
own process:

| Individuals | Rows | Research code | This package, first call | This package, compiled |
|---:|---:|---:|---:|---:|
| 400 | 2 600 | 2.1 s | 1.1 s | 0.2 s |
| 2 000 | 13 000 | 2.2 s | 1.6 s | 0.5 s |

The first call includes compilation, which is paid once per process. Once compiled, the
package is 4 to 10 times faster on these two problems. The two implementations do not
run the same variational iteration (the package damps the updates), so this compares the
time per EM iteration, not the time to reach the same solution. The comparison code is
not in this repository.

## Number of chains

Seconds per EM iteration, 300 individuals, 10 time steps, \(K=3\), compiled:

| Chains | Joint states | Variational (default) | Exact |
|---:|---:|---:|---:|
| 1 | 3 | 0.02 | 0.01 |
| 2 | 9 | 0.02 | 0.01 |
| 3 | 27 | 0.03 | 0.03 |
| 4 | 81 | 0.03 | 0.08 |
| 5 | 243 | 0.04 | 0.22 |
| 6 | 729 | 0.05 | 0.69 |

Exact inference costs about 3 times more for each added chain (a factor \(K\));
variational inference grows roughly linearly. Exact inference is faster for one or two
chains and similar at three.

## Without time dependence

`FMM` takes about 0.01 s per iteration for 2 000 rows and 0.06 s for 20 000 rows
(2 chains, variational inference).

## Reducing the cost on large datasets

* `Subsampling(batch_size=...)` runs the M-step on a random batch of observations.
* `fit(..., warm_start=True)` restarts the variational inference from the previous
  posterior. `save(..., include_posterior=True)` keeps it in the file.
* Numerically sensitive objectives run in float64 inside a scoped context, so the global
  JAX settings of your program are left unchanged.
