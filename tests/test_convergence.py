import logging

import pytest

from fhmm.convergence import Combined, Monitor, RelativeDiff, Threshold


def stopped(monitor: Monitor) -> bool:
    return monitor.converged


def run(monitor: Monitor, values: list[float]) -> int:
    """Report ``values`` until the monitor stops; return the number of iterations."""
    monitor.reset()
    for value in values:
        if monitor.converged:
            break
        monitor.report(value)
    return monitor.iter


# --------------------------------------------------------------------- RelativeDiff


def test_relative_diff_stops_when_progress_stalls() -> None:
    values = [0.0, 10.0, 14.0, 15.0, 15.001, 15.0011, 99.0]
    monitor = RelativeDiff(tol=1e-3, max_iter=100)
    # |h[-1] - h[-2]| <= 1e-3 * |h[-1] - h[0]| first holds at the 5th value
    assert run(monitor, values) == 5


def test_relative_diff_needs_two_values() -> None:
    monitor = RelativeDiff(tol=10.0, max_iter=100)
    monitor.report(1.0)
    assert not monitor.converged
    monitor.report(1.0)
    assert monitor.converged


def test_relative_diff_stops_on_an_exactly_constant_value() -> None:
    assert run(RelativeDiff(tol=1e-3, max_iter=100), [3.0] * 10) == 2


def test_relative_diff_is_symmetric_in_the_sign_of_the_change() -> None:
    assert run(RelativeDiff(tol=0.01, max_iter=100), [0.0, -10.0, -10.5, -10.51]) == 4


# ----------------------------------------------------------------------- Threshold


def test_threshold_stops_below_tol() -> None:
    monitor = Threshold(tol=0.1, max_iter=100)
    assert run(monitor, [5.0, 1.0, 0.2, 0.05, 7.0]) == 4
    assert monitor.history == [5.0, 1.0, 0.2, 0.05]


def test_threshold_does_not_stop_before_the_first_value() -> None:
    assert not Threshold(tol=0.1, max_iter=100).converged


# ------------------------------------------------------------- max_iter, waiting


def test_max_iter_is_a_hard_limit() -> None:
    monitor = Threshold(tol=0.0, max_iter=3, waiting_time=10)
    assert run(monitor, [1.0] * 20) == 3


def test_zero_max_iter_stops_immediately() -> None:
    assert Threshold(tol=0.1, max_iter=0).converged


def test_waiting_time_requires_consecutive_successes() -> None:
    monitor = Threshold(tol=1.0, max_iter=100, waiting_time=2)
    # holds at iterations 2, 3, fails at 4, then holds at 5, 6, 7
    values = [5.0, 0.5, 0.5, 5.0, 0.5, 0.5, 0.5, 0.5]
    assert run(monitor, values) == 7


def test_waiting_time_zero_stops_at_the_first_success() -> None:
    assert run(Threshold(tol=1.0, max_iter=100), [5.0, 0.5, 0.5]) == 2


def test_reading_converged_has_no_side_effect() -> None:
    monitor = Threshold(tol=1.0, max_iter=100, waiting_time=2)
    monitor.report(0.5)
    assert [monitor.converged for _ in range(10)] == [False] * 10
    monitor.report(0.5)
    monitor.report(0.5)
    assert monitor.converged


def test_reset_clears_the_run_but_not_the_cumulative_count() -> None:
    monitor = Threshold(tol=1.0, max_iter=100, waiting_time=1)
    monitor.report(0.5)
    monitor.reset()
    assert (monitor.iter, monitor.cumul_iter, monitor.history) == (0, 1, [])
    monitor.report(0.5)
    assert not stopped(monitor)  # the success before the reset does not count
    monitor.report(0.5)
    assert stopped(monitor)
    assert monitor.cumul_iter == 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tol": -1.0, "max_iter": 1},
        {"tol": 1.0, "max_iter": -1},
        {"tol": 1.0, "max_iter": 1, "waiting_time": -1},
    ],
)
def test_invalid_arguments(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        Threshold(**kwargs)  # type: ignore[arg-type]


def test_single_value_monitor_rejects_sequences() -> None:
    with pytest.raises(TypeError, match="single value"):
        Threshold(tol=1.0, max_iter=1).report([1.0, 2.0])


def test_repr_and_logging(caplog: pytest.LogCaptureFixture) -> None:
    monitor = Threshold(tol=0.5, max_iter=7, waiting_time=1)
    assert repr(monitor) == "Threshold(tol=0.5, max_iter=7, waiting_time=1)"
    with caplog.at_level(logging.INFO, logger="fhmm.convergence"):
        monitor.report(2.0)
        monitor.report(1.5)
    assert "iteration 1: 2" in caplog.messages[0]
    assert "iteration 2: 1.5 (change -0.5)" in caplog.messages[1]


# ---------------------------------------------------------------------- Combined


def make_combined() -> Combined:
    return Combined(
        [
            RelativeDiff(tol=1e-2, max_iter=50, waiting_time=1),
            RelativeDiff(tol=1e-2, max_iter=50, waiting_time=1),
        ],
        combine=lambda x: -x[0] - x[1],
    )


def test_combined_waits_for_every_monitor() -> None:
    combined = make_combined()
    fast = [0.0, 10.0] + [10.0] * 10  # stalls from the third value
    slow = [float(i) for i in range(1, 9)] + [8.0] * 4  # progresses, then stalls
    stops = 0
    combined.reset()
    for a, b in zip(fast, slow, strict=True):
        if combined.converged:
            break
        combined.report([a, b])
        stops += 1
    assert combined.monitors[0].converged
    assert combined.monitors[1].converged
    # the slow monitor, which stalls last, decides when the combination stops
    assert stops > combined.monitors[0].iter - 1
    assert stops == combined.iter


def test_every_monitor_advances_its_waiting_counter() -> None:
    # Regression test: the original `all(crit.converged ...)` short-circuited, so the
    # second monitor's waiting counter did not advance while the first was running.
    combined = Combined(
        [
            Threshold(tol=1.0, max_iter=100),
            Threshold(tol=1.0, max_iter=100, waiting_time=2),
        ],
        combine=sum,
    )
    for first, second in [(5.0, 0.5), (5.0, 0.5), (5.0, 0.5), (0.5, 0.5)]:
        assert not combined.converged
        combined.report([first, second])
    assert combined.monitors[1].converged
    assert combined.converged


def test_combined_history_iterations_and_max_iter() -> None:
    combined = make_combined()
    combined.report([1.0, 2.0])
    combined.report([2.0, 4.0])
    assert combined.history == [-3.0, -6.0]
    assert (combined.iter, combined.cumul_iter, combined.max_iter) == (2, 2, 50)
    combined.max_iter = 5
    assert [m.max_iter for m in combined.monitors] == [5, 5]
    combined.reset()
    assert (combined.history, combined.iter, combined.cumul_iter) == ([], 0, 2)
    assert "Combined" in repr(combined)


def test_combined_validation() -> None:
    with pytest.raises(ValueError, match="At least one"):
        Combined([], combine=sum)
    combined = make_combined()
    with pytest.raises(ValueError, match="Expected 2 values"):
        combined.report([1.0])
    with pytest.raises(ValueError, match="Expected 2 values"):
        combined.report(1.0)
