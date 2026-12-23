from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from scipy.optimize import Bounds, minimize

from fhmm.optimization.solvers import (
    ProximalGradient,
    group_soft_threshold,
    minimize_tnc,
)

rng = np.random.default_rng(0)
N, P, GROUP = 80, 12, 3


def make_problem(
    seed: int = 0, ill_conditioned: bool = False
) -> tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any], float]:
    """Least squares ``f(x) = ||Ax - b||^2 / (2N)``, its gradient, Hessian product."""
    r = np.random.default_rng(seed)
    a = r.normal(size=(N, P))
    if ill_conditioned:
        a = a * np.logspace(0, -1.5, P)
    b = r.normal(size=N)
    lipschitz = float(np.linalg.eigvalsh(a.T @ a / N).max())

    def f(x: np.ndarray) -> float:
        return float(0.5 * np.sum((a @ x - b) ** 2) / N)

    def grad(x: np.ndarray) -> np.ndarray:
        return np.asarray(a.T @ (a @ x - b) / N)

    def hvp(_x: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.asarray(a.T @ (a @ v) / N)

    return f, grad, hvp, lipschitz


def step_size(solver: ProximalGradient) -> float | None:
    return solver.L


def glasso(strength: float) -> Callable[[np.ndarray, float], np.ndarray]:
    def prox(v: np.ndarray, step: float) -> np.ndarray:
        out = group_soft_threshold(v.reshape(-1, GROUP), strength * step, axis=-1)
        return out.reshape(v.shape)

    return prox


def fixed_point_residual(
    x: np.ndarray, grad: Callable[..., Any], prox: Callable[..., Any], lipschitz: float
) -> float:
    return float(np.linalg.norm(x - prox(x - grad(x) / lipschitz, 1 / lipschitz)))


# ------------------------------------------------------------ group_soft_threshold


def test_group_soft_threshold_shrinks_the_norm_of_each_group() -> None:
    v = np.array([[3.0, 4.0], [0.3, 0.4], [0.0, 0.0]])
    out = group_soft_threshold(v, 1.0, axis=-1)
    np.testing.assert_allclose(out[0], [3.0 * 0.8, 4.0 * 0.8])  # norm 5 -> 4
    np.testing.assert_array_equal(out[1], [0.0, 0.0])  # norm 0.5 < 1
    np.testing.assert_array_equal(out[2], [0.0, 0.0])  # no NaN for a zero group


def test_group_soft_threshold_is_the_proximal_operator() -> None:
    v = rng.normal(size=4)
    step = 0.4
    out = group_soft_threshold(v, step)

    def objective(u: np.ndarray) -> float:
        return float(0.5 * np.sum((u - v) ** 2) + step * np.linalg.norm(u))

    result = minimize(objective, v * 0.5 + 0.1)
    np.testing.assert_allclose(out, result.x, atol=1e-4)


def test_group_soft_threshold_axes_and_array_steps() -> None:
    v = rng.normal(size=(2, 3, 4))
    out = group_soft_threshold(v, 0.2, axis=(0, 2))  # groups of 8 entries, one per j
    for j in range(3):
        group = v[:, j, :]
        norm = np.linalg.norm(group)
        np.testing.assert_allclose(out[:, j, :], group * max(0, 1 - 0.2 / norm))
    steps = np.full((2, 3, 1), 0.2)
    np.testing.assert_allclose(group_soft_threshold(v, steps, axis=(0, 2)), out)


# ------------------------------------------------------------------ ProximalGradient


@pytest.mark.parametrize("ill_conditioned", [False, True])
def test_converges_to_a_fixed_point_of_the_proximal_gradient_map(
    ill_conditioned: bool,
) -> None:
    f, grad, hvp, lipschitz = make_problem(1, ill_conditioned)
    prox = glasso(0.05)
    solver = ProximalGradient(prox, max_iter=5000, tol=1e-12)
    result = solver.solve(np.zeros(P), f, grad, hvp)
    assert fixed_point_residual(result.x, grad, prox, lipschitz) < 1e-8
    assert result.fun == pytest.approx(f(result.x))
    assert np.any(result.x == 0)  # the penalty zeroes some groups


def test_acceleration_helps_on_an_ill_conditioned_problem() -> None:
    f, grad, hvp, _ = make_problem(2, ill_conditioned=True)
    prox = glasso(0.01)
    fast = ProximalGradient(prox, max_iter=60, tol=0.0).solve(np.zeros(P), f, grad, hvp)
    slow = ProximalGradient(prox, max_iter=60, tol=0.0, momentum=False).solve(
        np.zeros(P), f, grad, hvp
    )

    def total(x: np.ndarray) -> float:
        return float(f(x) + 0.01 * np.linalg.norm(x.reshape(-1, GROUP), axis=1).sum())

    assert total(fast.x) < total(slow.x)


def test_backtracking_recovers_from_a_too_small_step_size_estimate() -> None:
    f, grad, _, lipschitz = make_problem(3)
    prox = glasso(0.05)
    solver = ProximalGradient(prox, max_iter=3000, tol=1e-12, initial_L=1e-4)
    result = solver.solve(np.zeros(P), f, grad)
    assert solver.L is not None
    assert lipschitz / solver.growth <= solver.L
    assert fixed_point_residual(result.x, grad, prox, lipschitz) < 1e-7


def test_the_step_size_is_carried_over_and_can_be_reset() -> None:
    f, grad, hvp, _ = make_problem(4)
    solver = ProximalGradient(glasso(0.05), max_iter=5, tol=0.0)
    assert step_size(solver) is None
    first = solver.solve(np.zeros(P), f, grad, hvp)
    carried = step_size(solver)
    assert carried is not None
    solver.solve(first.x, f, grad, None)  # no hvp: L is not re-estimated
    assert step_size(solver) != 1.0
    solver.reset()
    assert step_size(solver) is None


def test_initial_step_size_is_the_cauchy_estimate() -> None:
    f, grad, hvp, _ = make_problem(5)
    x0 = np.random.default_rng(1).normal(size=P)
    g = grad(x0)
    expected = float(g @ hvp(x0, g) / (g @ g))
    solver = ProximalGradient(glasso(0.0), max_iter=0)
    solver.solve(x0, f, grad, hvp)
    assert pytest.approx(expected) == solver.L
    plain = ProximalGradient(glasso(0.0), max_iter=0, initial_L=7.0)
    plain.solve(x0, f, grad)
    assert plain.L == 7.0


def test_cauchy_estimate_falls_back_when_the_gradient_vanishes() -> None:
    solver = ProximalGradient(glasso(0.0), max_iter=0, initial_L=3.0)
    solver.solve(np.zeros(2), lambda x: 0.0, lambda x: np.zeros(2), lambda x, v: v)
    assert solver.L == 3.0


def test_box_constraints_match_a_reference_solver() -> None:
    f, grad, hvp, _ = make_problem(6)
    lower = np.zeros(P)
    upper = np.full(P, 0.05)
    solver = ProximalGradient(
        lambda v, step: v, lower=lower, upper=upper, max_iter=5000, tol=1e-13
    )
    result = solver.solve(np.zeros(P), f, grad, hvp)
    reference = minimize(
        f, np.zeros(P), jac=grad, method="L-BFGS-B", bounds=Bounds(lower, upper)
    )
    np.testing.assert_allclose(result.x, reference.x, atol=1e-5)
    assert np.all(result.x >= 0) and np.all(result.x <= 0.05)
    assert np.any(result.x == 0) and np.any(result.x == 0.05)


def test_group_lasso_with_a_non_negativity_constraint_is_exact() -> None:
    # min_u 0.5 ||u - v||^2 + t ||u||_2  s.t. u >= 0  is solved by shrink(max(v, 0)).
    v = rng.normal(size=GROUP)
    t = 0.3
    solver = ProximalGradient(
        lambda z, step: group_soft_threshold(z, t * step),
        lower=np.zeros(GROUP),
        max_iter=2000,
        tol=1e-14,
    )
    result = solver.solve(
        np.zeros(GROUP), lambda u: 0.5 * np.sum((u - v) ** 2), lambda u: u - v
    )
    np.testing.assert_allclose(
        result.x, group_soft_threshold(np.maximum(v, 0), t), atol=1e-8
    )
    # brute force over the constrained problem

    def penalized(u: np.ndarray) -> float:
        return float(0.5 * np.sum((u - v) ** 2) + t * np.linalg.norm(u))

    ref = minimize(
        penalized,
        np.ones(GROUP),
        bounds=Bounds(np.zeros(GROUP), np.full(GROUP, np.inf)),
        method="L-BFGS-B",
    )
    assert (
        0.5 * np.sum((result.x - v) ** 2) + t * np.linalg.norm(result.x)
        <= ref.fun + 1e-7
    )


def test_starting_point_is_projected_onto_the_box() -> None:
    f, grad, _, _ = make_problem(7)
    solver = ProximalGradient(lambda v, s: v, lower=np.zeros(P), max_iter=0)
    result = solver.solve(np.full(P, -3.0), f, grad)
    np.testing.assert_array_equal(result.x, np.zeros(P))
    assert result.n_iter == 0


def test_stops_when_the_step_is_below_the_tolerance() -> None:
    f, grad, hvp, _ = make_problem(8)
    solver = ProximalGradient(glasso(0.05), max_iter=500, tol=1e-6)
    result = solver.solve(np.zeros(P), f, grad, hvp)
    assert 1 < result.n_iter < 500
    assert (
        ProximalGradient(glasso(0.05), max_iter=500, tol=1e9)
        .solve(np.zeros(P), f, grad, hvp)
        .n_iter
        == 1
    )


def test_shrinking_can_be_disabled() -> None:
    f, grad, hvp, _ = make_problem(9)
    solver = ProximalGradient(glasso(0.05), max_iter=20, tol=0.0, shrink_every=0)
    result = solver.solve(np.zeros(P), f, grad, hvp)
    assert result.n_iter == 20


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_iter": -1},
        {"max_backtrack": -1},
        {"shrink_every": -1},
        {"tol": -1.0},
        {"initial_L": 0.0},
        {"growth": 1.0},
    ],
)
def test_invalid_arguments(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="must be|Need"):
        ProximalGradient(lambda v, s: v, **kwargs)


# --------------------------------------------------------------------- minimize_tnc


def test_tnc_matches_scipy_with_and_without_bounds() -> None:
    f, grad, _, _ = make_problem(10)
    free = minimize_tnc(f, grad, np.zeros(P), max_iter=2000, tol=1e-10)
    assert free.fun == pytest.approx(f(free.x))
    assert np.linalg.norm(grad(free.x)) < 1e-4
    assert free.n_iter > 0

    bounds = Bounds(np.zeros(P), np.full(P, 0.05))
    bounded = minimize_tnc(
        f, grad, np.zeros(P), max_iter=2000, tol=1e-10, bounds=bounds
    )
    reference = minimize(f, np.zeros(P), jac=grad, method="L-BFGS-B", bounds=bounds)
    np.testing.assert_allclose(bounded.x, reference.x, atol=1e-4)
    assert np.all(bounded.x >= 0) and np.all(bounded.x <= 0.05)


# ------------------------------------------------------------------ warm momentum


def test_warm_momentum_continues_a_single_accelerated_run() -> None:
    f, grad, hvp, _ = make_problem(11, ill_conditioned=True)
    prox = glasso(0.01)
    single = ProximalGradient(prox, max_iter=10, tol=0.0).solve(
        np.zeros(P), f, grad, hvp
    )
    warm = ProximalGradient(prox, max_iter=5, tol=0.0, warm_momentum=True)
    first = warm.solve(np.zeros(P), f, grad, hvp)
    second = warm.solve(first.x, f, grad, hvp)
    np.testing.assert_allclose(second.x, single.x, rtol=1e-12, atol=1e-14)
    # without it the momentum restarts, and the iterates differ
    cold = ProximalGradient(prox, max_iter=5, tol=0.0)
    again = cold.solve(cold.solve(np.zeros(P), f, grad, hvp).x, f, grad, hvp)
    assert not np.allclose(again.x, single.x, rtol=1e-8)


def test_warm_momentum_speeds_up_successive_short_solves() -> None:
    f, grad, hvp, _ = make_problem(12, ill_conditioned=True)
    prox = glasso(0.01)

    def total(x: np.ndarray) -> float:
        return float(f(x) + 0.01 * np.linalg.norm(x.reshape(-1, GROUP), axis=1).sum())

    best = total(
        ProximalGradient(prox, max_iter=20000, tol=1e-15)
        .solve(np.zeros(P), f, grad, hvp)
        .x
    )
    gaps = {}
    for warm in (False, True):
        solver = ProximalGradient(prox, max_iter=5, tol=0.0, warm_momentum=warm)
        x = np.zeros(P)
        for _ in range(8):
            x = solver.solve(x, f, grad, hvp).x
        gaps[warm] = total(x) - best
    assert gaps[True] < gaps[False]


def test_warm_momentum_restarts_when_the_starting_point_changes() -> None:
    f, grad, hvp, _ = make_problem(13)
    prox = glasso(0.05)
    warm = ProximalGradient(prox, max_iter=5, tol=0.0, warm_momentum=True)
    first = warm.solve(np.zeros(P), f, grad, hvp)
    moved = first.x + 0.01
    after = warm.solve(moved, f, grad, hvp)
    # a cold solver that starts from the same step size must give the same result
    reference = ProximalGradient(prox, max_iter=5, tol=0.0, warm_momentum=True)
    reference.solve(np.zeros(P), f, grad, hvp)
    cold_again = ProximalGradient(prox, max_iter=5, tol=0.0)
    cold_again.L = reference.L
    np.testing.assert_allclose(after.x, cold_again.solve(moved, f, grad, hvp).x)


def test_reset_clears_the_carried_momentum() -> None:
    f, grad, hvp, _ = make_problem(14)
    prox = glasso(0.05)
    warm = ProximalGradient(prox, max_iter=5, tol=0.0, warm_momentum=True)
    first = warm.solve(np.zeros(P), f, grad, hvp)
    warm.reset()
    fresh = ProximalGradient(prox, max_iter=5, tol=0.0, warm_momentum=True)
    np.testing.assert_allclose(
        warm.solve(first.x, f, grad, hvp).x, fresh.solve(first.x, f, grad, hvp).x
    )


def test_zero_iterations_do_not_overwrite_the_carried_momentum() -> None:
    f, grad, hvp, _ = make_problem(15, ill_conditioned=True)
    prox = glasso(0.01)
    single = ProximalGradient(prox, max_iter=10, tol=0.0).solve(
        np.zeros(P), f, grad, hvp
    )
    warm = ProximalGradient(prox, max_iter=5, tol=0.0, warm_momentum=True)
    first = warm.solve(np.zeros(P), f, grad, hvp)
    warm.max_iter = 0
    warm.solve(first.x, f, grad, hvp)
    warm.max_iter = 5
    np.testing.assert_allclose(
        warm.solve(first.x, f, grad, hvp).x, single.x, rtol=1e-12, atol=1e-14
    )
