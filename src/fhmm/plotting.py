"""Figures for fitted models, static (matplotlib) or interactive (plotly).

* `plot_states`: stacked posterior probabilities of the states of each chain over time
  (from `fhmm.prediction.Inference.smoothing` or `filtering`);
* `plot_emission_effects`: heatmap of the effect of each variable of an emission on the
  state-specific part of its mean, for each chain;
* `plot_effects`: signed bars of one effect per chain and covariate (initial or
  transition covariates).

Every function takes ``backend="matplotlib"`` (default, extra ``fhmm[plot]``) or
``backend="plotly"`` (extra ``fhmm[interactive]``: hover values, zoom, legend toggling)
and returns the figure of that library; saving and showing it is left to the caller.

Colours follow the SDSC chart palettes: states are ordered, so they use a sequential
colormap (viridis); signed effects use the diverging palette with the zero at the
neutral colour.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from fhmm.model import FHMM

type Backend = Literal["matplotlib", "plotly"]

# SDSC diverging palette: strong negative ... strong positive.
_DIVERGING = ["#26235c", "#7a7ab5", "#f0eeeb", "#cf7d42", "#b34a00"]
_NEGATIVE, _POSITIVE = _DIVERGING[0], _DIVERGING[-1]
_GRID = "#e5e5e5"
_AXIS = "#848484"


def _pyplot() -> Any:
    try:
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError as error:
        msg = "Matplotlib is not installed: `pip install fhmm[plot]`."
        raise ImportError(msg) from error
    return plt


def _plotly() -> tuple[Any, Any, Any]:
    try:
        import plotly.graph_objects as go  # noqa: PLC0415
        from plotly import colors  # noqa: PLC0415
        from plotly.subplots import make_subplots  # noqa: PLC0415
    except ImportError as error:
        msg = "Plotly is not installed: `pip install fhmm[interactive]`."
        raise ImportError(msg) from error
    return go, make_subplots, colors


def _check_backend(backend: str) -> None:
    if backend not in ("matplotlib", "plotly"):
        msg = f"Unknown backend {backend!r}; choose 'matplotlib' or 'plotly'."
        raise ValueError(msg)


def _labels(names: Sequence[str] | None, size: int, default: str) -> list[str]:
    if names is None:
        return [f"{default} {i}" for i in range(size)]
    if len(names) != size:
        msg = f"Expected {size} names, got {len(names)}."
        raise ValueError(msg)
    return list(names)


def _shape(columns: int, n_panels: int) -> tuple[int, int]:
    columns = max(1, min(columns, n_panels))
    return -(-n_panels // columns), columns


def _viridis(n: int) -> list[str]:
    """``n`` colours of viridis from dark to light, as hex strings."""
    plt = _pyplot()
    from matplotlib.colors import to_hex  # noqa: PLC0415

    return [to_hex(c) for c in plt.get_cmap("viridis")(np.linspace(0.0, 0.95, n))]


def _diverging_scale() -> list[list[Any]]:
    return [[i / (len(_DIVERGING) - 1), c] for i, c in enumerate(_DIVERGING)]


# ------------------------------------------------------------------ states


def plot_states(
    probabilities: ArrayLike,
    *,
    chain_names: Sequence[str] | None = None,
    time: ArrayLike | None = None,
    columns: int = 5,
    backend: Backend = "matplotlib",
) -> Any:
    """Stacked probabilities of the states of each chain over time.

    Args:
        probabilities: ``(T, C, K)``: for one individual, one element of the list
            returned by `fhmm.prediction.Inference.smoothing`.
        chain_names: Title of each chain; default ``"Chain i"``.
        time: The ``T`` time values of the horizontal axis; default ``0..T-1``.
        columns: Panels per row.
        backend: ``"matplotlib"`` or ``"plotly"``.

    Returns:
        The figure, with one panel per chain and one colour per state (lower states
        are darker).
    """
    _check_backend(backend)
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 3:
        msg = f"`probabilities` must have shape (T, C, K), got {probs.shape}."
        raise ValueError(msg)
    n_time, n_chain, n_states = probs.shape
    x = np.arange(n_time) if time is None else np.asarray(time)
    if x.shape != (n_time,):
        msg = f"`time` must have {n_time} values, got shape {x.shape}."
        raise ValueError(msg)
    titles = _labels(chain_names, n_chain, "Chain")
    rows, columns = _shape(columns, n_chain)
    colors = _viridis(n_states)
    if backend == "plotly":
        return _states_plotly(probs, x, titles, rows, columns, colors)
    return _states_matplotlib(probs, x, titles, rows, columns, colors)


def _states_matplotlib(
    probs: NDArray[np.float64],
    x: NDArray[Any],
    titles: list[str],
    rows: int,
    columns: int,
    colors: list[str],
) -> Any:
    plt = _pyplot()
    n_time, n_chain, n_states = probs.shape
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(2.4 * columns, 2.4 * rows),
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )
    flat = list(axes.ravel())
    for ax in flat[n_chain:]:
        ax.set_visible(False)
    for chain, ax in enumerate(flat[:n_chain]):
        ax.stackplot(
            x,
            probs[:, chain, :].T,
            colors=colors,
            labels=[f"State {k}" for k in range(n_states)],
        )
        ax.set_title(titles[chain])
        ax.set_ylim(0, 1)
        if n_time > 1:
            ax.set_xlim(x[0], x[-1])
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Time")
    flat[0].set_ylabel("Probability")
    handles, labels = flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=min(n_states, 5))
    plt.close(fig)
    return fig


def _states_plotly(
    probs: NDArray[np.float64],
    x: NDArray[Any],
    titles: list[str],
    rows: int,
    columns: int,
    colors: list[str],
) -> Any:
    go, make_subplots, _ = _plotly()
    n_chain, n_states = probs.shape[1:]
    fig = make_subplots(
        rows=rows,
        cols=columns,
        subplot_titles=titles,
        shared_yaxes=True,
        horizontal_spacing=0.04,
        vertical_spacing=0.18 / rows,
    )
    for chain in range(n_chain):
        row, col = divmod(chain, columns)
        for k in range(n_states):
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=probs[:, chain, k],
                    name=f"State {k}",
                    legendgroup=f"State {k}",
                    showlegend=chain == 0,
                    mode="lines",
                    line={"width": 0.5, "color": colors[k]},
                    stackgroup=f"chain{chain}",
                    fillcolor=colors[k],
                    hovertemplate="t=%{x}<br>P=%{y:.3f}<extra>State "
                    + f"{k}, {titles[chain]}</extra>",
                ),
                row=row + 1,
                col=col + 1,
            )
    fig.update_yaxes(range=[0, 1])
    fig.update_xaxes(title_text="Time", row=rows)
    fig.update_yaxes(title_text="Probability", col=1)
    fig.update_layout(
        template="simple_white",
        height=260 * rows + 60,
        legend={"orientation": "h", "y": -0.2 / rows - 0.05},
        hovermode="x unified",
    )
    return fig


# ---------------------------------------------------------- emission effects


def plot_emission_effects(
    model: "FHMM",
    emission: int = 0,
    *,
    names: Sequence[str] | None = None,
    chain_names: Sequence[str] | None = None,
    columns: int = 5,
    vmax: float | None = None,
    backend: Backend = "matplotlib",
) -> Any:
    """Effect of each state on each variable of an emission, for each chain.

    Heatmaps of ``(variables, states)``, one panel per chain, of the part of the linear
    predictor that depends on the states (without the intercept), on the scale of the
    predictor. Zero is the neutral colour; the colour scale is shared and symmetric.

    Args:
        model: A model (fitted, or at least with the parameters to show).
        emission: Index of the emission.
        names: Names of the ``p`` variables of the emission.
        chain_names: Title of each chain.
        columns: Panels per row.
        vmax: Limit of the symmetric colour scale; default the largest absolute effect.
        backend: ``"matplotlib"`` or ``"plotly"``.
    """
    _check_backend(backend)
    variable: Any = model.emissions[emission].variable
    effects = np.asarray(variable.param_no_intercept)
    n_chain, n_states = model.n_chain, model.n_states
    effects = effects.reshape(effects.shape[0], n_chain, n_states)
    rows_names = _labels(names, effects.shape[0], "Variable")
    titles = _labels(chain_names, n_chain, "Chain")
    limit = (float(np.abs(effects).max()) if vmax is None else vmax) or 1.0
    rows, columns = _shape(columns, n_chain)
    if backend == "plotly":
        return _emission_plotly(effects, rows_names, titles, rows, columns, limit)
    return _emission_matplotlib(effects, rows_names, titles, rows, columns, limit)


def _emission_matplotlib(
    effects: NDArray[np.float64],
    names: list[str],
    titles: list[str],
    rows: int,
    columns: int,
    limit: float,
) -> Any:
    plt = _pyplot()
    from matplotlib.colors import LinearSegmentedColormap  # noqa: PLC0415

    n_chain, n_states = effects.shape[1:]
    cmap = LinearSegmentedColormap.from_list("sdsc_diverging", _DIVERGING)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(2.6 * columns + 1.2, (0.45 * len(names) + 1.2) * rows),
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )
    flat = list(axes.ravel())
    for ax in flat[n_chain:]:
        ax.set_visible(False)
    image = None
    for chain, ax in enumerate(flat[:n_chain]):
        image = ax.imshow(
            effects[:, chain, :], cmap=cmap, vmin=-limit, vmax=limit, aspect="auto"
        )
        ax.set_title(titles[chain])
        ax.set_xticks(range(n_states), [str(k) for k in range(n_states)])
        ax.set_xlabel("State")
        ax.set_yticks(range(len(names)), names)
    fig.colorbar(image, ax=flat[:n_chain], label="Effect on the linear predictor")
    plt.close(fig)
    return fig


def _emission_plotly(
    effects: NDArray[np.float64],
    names: list[str],
    titles: list[str],
    rows: int,
    columns: int,
    limit: float,
) -> Any:
    go, make_subplots, _ = _plotly()
    n_chain, n_states = effects.shape[1:]
    fig = make_subplots(
        rows=rows,
        cols=columns,
        subplot_titles=titles,
        shared_yaxes=True,
        horizontal_spacing=0.04,
    )
    for chain in range(n_chain):
        row, col = divmod(chain, columns)
        fig.add_trace(
            go.Heatmap(
                z=effects[:, chain, :],
                x=[str(k) for k in range(n_states)],
                y=names,
                zmin=-limit,
                zmax=limit,
                colorscale=_diverging_scale(),
                showscale=chain == 0,
                colorbar={"title": "Effect on the<br>linear predictor"},
                hovertemplate="%{y}, state %{x}<br>effect=%{z:.3f}"
                + f"<extra>{titles[chain]}</extra>",
            ),
            row=row + 1,
            col=col + 1,
        )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="State", type="category", row=rows)
    fig.update_layout(template="simple_white", height=120 * len(names) * rows + 160)
    return fig


# ------------------------------------------------------------------- effects


def plot_effects(
    values: ArrayLike,
    names: Sequence[str] | None = None,
    *,
    chain_names: Sequence[str] | None = None,
    ylabel: str = "Effect",
    limit: float | None = None,
    backend: Backend = "matplotlib",
) -> Any:
    """Signed bars of one value per covariate, for each chain.

    Positive bars are orange, negative bars are blue, and the direction of the bar
    shows the same: colour is not the only cue.

    Args:
        values: ``(C, n)`` effects, for example the initial-state or transition
            parameters of the covariates, one row per chain.
        names: Names of the ``n`` covariates.
        chain_names: Label of each chain (vertical panels, shared axes).
        ylabel: Label of the vertical axes.
        limit: Half-range of the vertical axes; default the largest absolute value.
        backend: ``"matplotlib"`` or ``"plotly"``.
    """
    _check_backend(backend)
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        msg = f"`values` must have shape (C, n), got {array.shape}."
        raise ValueError(msg)
    n_chain, n = array.shape
    labels = _labels(names, n, "Covariate")
    titles = _labels(chain_names, n_chain, "Chain")
    bound = float(np.abs(array).max()) if limit is None else limit
    bound = (bound or 1.0) * 1.05
    if backend == "plotly":
        return _effects_plotly(array, labels, titles, ylabel, bound)
    return _effects_matplotlib(array, labels, titles, ylabel, bound)


def _effects_matplotlib(
    array: NDArray[np.float64],
    labels: list[str],
    titles: list[str],
    ylabel: str,
    bound: float,
) -> Any:
    plt = _pyplot()
    n_chain, n = array.shape
    fig, axes = plt.subplots(
        n_chain,
        1,
        figsize=(max(4.0, 0.4 * n + 2), 1.6 * n_chain + 1.2),
        sharex=True,
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )
    for chain, ax in enumerate(axes.ravel()):
        row = array[chain]
        ax.bar(range(n), row, color=[_POSITIVE if v >= 0 else _NEGATIVE for v in row])
        ax.axhline(0, color=_AXIS, linewidth=0.8)
        ax.set_ylim(-bound, bound)
        ax.set_ylabel(titles[chain], rotation=0, ha="right", va="center")
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.grid(axis="y", color=_GRID)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    axes.ravel()[-1].set_xticks(range(n), labels, rotation=90)
    fig.supylabel(ylabel)
    plt.close(fig)
    return fig


def _effects_plotly(
    array: NDArray[np.float64],
    labels: list[str],
    titles: list[str],
    ylabel: str,
    bound: float,
) -> Any:
    go, make_subplots, _ = _plotly()
    n_chain = array.shape[0]
    fig = make_subplots(
        rows=n_chain,
        cols=1,
        shared_xaxes=True,
        shared_yaxes=True,
        row_titles=titles,
        vertical_spacing=0.06 / n_chain**0.5,
    )
    for chain in range(n_chain):
        row = array[chain]
        fig.add_trace(
            go.Bar(
                x=labels,
                y=row,
                marker_color=[_POSITIVE if v >= 0 else _NEGATIVE for v in row],
                showlegend=False,
                hovertemplate="%{x}<br>effect=%{y:.3f}"
                + f"<extra>{titles[chain]}</extra>",
            ),
            row=chain + 1,
            col=1,
        )
    fig.update_yaxes(range=[-bound, bound], zeroline=True, gridcolor=_GRID)
    fig.update_yaxes(title_text=ylabel, row=(n_chain + 1) // 2, col=1)
    fig.update_layout(template="simple_white", height=170 * n_chain + 140)
    return fig


__all__ = ["plot_effects", "plot_emission_effects", "plot_states"]
