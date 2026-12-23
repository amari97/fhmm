from collections.abc import Sequence

import pytest

from fhmm.convergence import Combined, Monitor, RelativeDiff, Threshold
from fhmm.optimization.learning import EMModel, Score, fit_em, fit_vi


class FakeModel:
    """Scripted EM model that records the order of the calls."""

    def __init__(
        self,
        scores: Sequence[Score],
        e_values: Sequence[float] | None = None,
        fail_at: int | None = None,
    ) -> None:
        self.scores = list(scores)
        self.e_values = list(e_values) if e_values is not None else [0.5] * len(scores)
        self.calls: list[str] = []
        self.fail_at = fail_at

    def e_step(self) -> float:
        self.calls.append("e")
        return self.e_values[len([c for c in self.calls if c == "e"]) - 1]

    def m_step(self) -> Score:
        self.calls.append("m")
        if self.fail_at is not None and self.calls.count("m") == self.fail_at:
            raise self.error
        return self.scores[self.calls.count("m") - 1]

    def finalize(self) -> None:
        self.calls.append("finalize")

    error: BaseException = RuntimeError("boom")


def test_protocol_is_satisfied_by_the_fake_model() -> None:
    model: EMModel = FakeModel([Score(0.0, 0.0)])
    assert model.m_step() == Score(0.0, 0.0)


def test_em_alternates_steps_and_reports_the_monitored_value() -> None:
    scores = [Score(-10.0, 4.0), Score(-5.0, 3.0), Score(-4.0, 0.01), Score(-9.0, 9.0)]
    model = FakeModel(scores)
    monitor = Threshold(tol=0.1, max_iter=10)
    assert fit_em(model, monitor) == 3
    assert model.calls == ["e", "m", "e", "m", "e", "m", "finalize"]
    assert monitor.history == [4.0, 3.0, 0.01]


def test_em_with_a_combined_monitor_and_callback() -> None:
    values = [(0.0, 0.0), (10.0, 5.0), (12.0, 6.0), (12.0, 6.0), (12.0, 6.0)]
    model = FakeModel(
        [Score(-a - b, (a, b)) for a, b in values], e_values=[1.0, 2.0, 3.0, 4.0, 5.0]
    )
    monitor = Combined(
        [RelativeDiff(1e-3, 50), RelativeDiff(1e-3, 50)], combine=lambda x: -x[0] - x[1]
    )
    events: list[tuple[str, float, int]] = []
    n_iter = fit_em(model, monitor, callback=lambda *event: events.append(event))
    assert n_iter == 4  # the monitor stops once both values stall
    assert model.calls[-1] == "finalize"
    assert events[:4] == [
        ("elbo_e_step", 1.0, 0),
        ("elbo_m_step", 0.0, 0),
        ("elbo_e_step", 2.0, 1),
        ("elbo_m_step", -15.0, 1),
    ]
    assert len(events) == 2 * n_iter
    assert monitor.history[1] == -15.0


def test_em_stops_at_max_iter() -> None:
    model = FakeModel([Score(0.0, float(i)) for i in range(20)])
    assert fit_em(model, Threshold(tol=0.0, max_iter=4)) == 4
    assert model.calls.count("m") == 4


def test_em_with_max_iter_zero_only_finalizes() -> None:
    model = FakeModel([])
    assert fit_em(model, Threshold(tol=0.1, max_iter=0)) == 0
    assert model.calls == ["finalize"]


def test_em_resets_the_monitor_but_keeps_the_cumulative_count() -> None:
    monitor = Threshold(tol=0.0, max_iter=2)
    fit_em(FakeModel([Score(0.0, 1.0)] * 2), monitor)
    events: list[tuple[str, float, int]] = []
    fit_em(
        FakeModel([Score(0.0, 1.0)] * 2),
        monitor,
        callback=lambda *event: events.append(event),
    )
    assert monitor.iter == 2
    assert [e[2] for e in events] == [2, 2, 3, 3]


@pytest.mark.parametrize("error", [RuntimeError("boom"), KeyboardInterrupt()])
def test_em_finalizes_after_an_error_or_an_interruption(error: BaseException) -> None:
    model = FakeModel([Score(0.0, 1.0)] * 5, fail_at=2)
    model.error = error
    with pytest.raises(type(error)):
        fit_em(model, Threshold(tol=0.0, max_iter=5))
    assert model.calls == ["e", "m", "e", "m", "finalize"]


def test_vi_runs_until_the_monitor_stops() -> None:
    values = iter([5.0, 2.0, 0.5, 0.01, 99.0])
    events: list[tuple[str, float, int]] = []
    monitor: Monitor = Threshold(tol=0.1, max_iter=10)
    n_iter = fit_vi(
        lambda: next(values), monitor, callback=lambda *event: events.append(event)
    )
    assert n_iter == 4
    assert events == [
        ("vi_objective", 5.0, 0),
        ("vi_objective", 2.0, 1),
        ("vi_objective", 0.5, 2),
        ("vi_objective", 0.01, 3),
    ]


def test_vi_without_callback_and_with_max_iter() -> None:
    calls = [0]

    def update() -> float:
        calls[0] += 1
        return 1.0

    assert fit_vi(update, Threshold(tol=0.0, max_iter=3)) == 3
    assert calls[0] == 3
