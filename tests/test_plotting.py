import sys
from typing import Any

import matplotlib
import numpy as np
import pytest
from test_model import build

from fhmm.plotting import plot_effects, plot_emission_effects, plot_states

matplotlib.use("Agg")

BACKENDS = ["matplotlib", "plotly"]


def probs(n_time: int = 12, n_chain: int = 7) -> np.ndarray:
    return np.random.default_rng(0).dirichlet(np.ones(3), size=(n_time, n_chain))


def test_plot_states_matplotlib_has_one_panel_per_chain() -> None:
    fig = plot_states(probs(), chain_names=[f"c{i}" for i in range(7)], columns=3)
    visible = [ax for ax in fig.axes if ax.get_visible()]
    assert len(visible) == 7
    assert [ax.get_title() for ax in visible][:2] == ["c0", "c1"]
    assert len(fig.legends[0].get_texts()) == 3
    single = plot_states(probs(1, 1), time=[5])  # one time point, one chain
    assert len(single.axes) == 1


def test_plot_states_plotly_stacks_the_states_of_each_chain() -> None:
    fig = plot_states(probs(), backend="plotly", columns=3, chain_names=list("abcdefg"))
    assert len(fig.data) == 7 * 3
    assert sum(trace.showlegend for trace in fig.data) == 3  # legend once per state
    assert {trace.stackgroup for trace in fig.data} == {f"chain{i}" for i in range(7)}
    np.testing.assert_allclose(fig.data[1].y, probs()[:, 0, 1])
    assert [a.text for a in fig.layout.annotations][:2] == ["a", "b"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_plot_states_validates_input(backend: Any) -> None:
    with pytest.raises(ValueError, match=r"\(T, C, K\)"):
        plot_states(np.ones((4, 3)), backend=backend)
    with pytest.raises(ValueError, match="`time`"):
        plot_states(np.ones((4, 1, 3)) / 3, time=[1, 2], backend=backend)
    with pytest.raises(ValueError, match="Expected 2 names"):
        plot_states(np.ones((4, 2, 3)) / 3, chain_names=["a"], backend=backend)


def test_unknown_backend() -> None:
    with pytest.raises(ValueError, match="Unknown backend"):
        plot_effects(np.ones((1, 2)), backend="bokeh")  # type: ignore[arg-type]


def test_plot_emission_effects_matplotlib() -> None:
    model = build(2)
    fig = plot_emission_effects(model, 0, names=["a", "b", "c", "d"], columns=1)
    images = [ax.images[0] for ax in fig.axes if ax.images]
    assert len(images) == 2
    array = images[0].get_array()
    assert array is not None
    assert array.shape == (4, 3)
    low, high = images[0].get_clim()
    assert low == -high  # symmetric scale, zero at the neutral colour
    wrapped = plot_emission_effects(build(3), 0, columns=2)  # 3 chains, 2 columns
    assert not wrapped.axes[3].get_visible()  # the fourth panel is empty
    fixed = plot_emission_effects(model, 1, vmax=2.0)
    assert [ax.images[0].get_clim() for ax in fixed.axes if ax.images][0] == (-2, 2)


def test_plot_emission_effects_plotly_matches_the_parameters() -> None:
    model = build(2)
    fig = plot_emission_effects(model, 0, names=list("abcd"), backend="plotly")
    assert len(fig.data) == 2
    effects: Any = model.emissions[0].variable
    expected = np.asarray(effects.param_no_intercept).reshape(4, 2, 3)
    np.testing.assert_allclose(fig.data[1].z, expected[:, 1, :])
    assert fig.data[0].zmin == -fig.data[0].zmax
    assert [t.showscale for t in fig.data] == [True, False]


def test_plot_effects_matplotlib_colours_follow_the_sign() -> None:
    fig = plot_effects([[1.0, -2.0], [0.5, 0.0]], ["x", "y"], limit=3.0)
    bars = fig.axes[0].patches
    assert bars[0].get_facecolor() != bars[1].get_facecolor()
    assert fig.axes[0].get_ylim()[1] > 3.0
    assert [t.get_text() for t in fig.axes[-1].get_xticklabels()] == ["x", "y"]
    zeros = plot_effects(np.zeros((1, 3)))  # no division by zero
    assert zeros.axes[0].get_ylim()[1] > 0


def test_plot_effects_plotly() -> None:
    values = np.array([[1.0, -2.0], [0.5, 0.0]])
    fig = plot_effects(values, ["x", "y"], backend="plotly", limit=3.0)
    assert len(fig.data) == 2
    assert list(fig.data[0].marker.color) != [fig.data[0].marker.color[0]] * 2
    np.testing.assert_allclose(fig.data[1].y, values[1])
    assert fig.layout.yaxis.range[1] > 3.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_plot_effects_validates_input(backend: Any) -> None:
    with pytest.raises(ValueError, match=r"\(C, n\)"):
        plot_effects(np.ones(3), backend=backend)


def test_missing_libraries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "plotly.graph_objects", None)
    with pytest.raises(ImportError, match=r"fhmm\[interactive\]"):
        plot_effects(np.ones((1, 2)), backend="plotly")
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    with pytest.raises(ImportError, match=r"fhmm\[plot\]"):
        plot_effects(np.ones((1, 2)))
