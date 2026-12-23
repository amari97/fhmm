"""Penalties on the model parameters.

Parameters are stored as a *tuple of arrays* (blocks), e.g. ``(intercept, slopes)``,
and the optimizer works on their concatenation, a flat vector. A penalty is described
relative to a *template*, a tuple of arrays with the same shapes as the parameters,
which is used to locate each block inside the flat vector.

A `Penalty` has two parts:

* a **smooth** part, a differentiable function of the flat vector, added to the
  objective (for example an L2 prior on some blocks);
* a **non-smooth** part, a list of terms handled by proximal operators in the M-step
  (for example a group lasso on some blocks).
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import NDArray

Template = Sequence[Any]
"""Tuple of arrays whose shapes define the parameter blocks."""
FlatPenalty = Callable[[Array], Any]
"""Scalar function of the flat parameter vector."""


def l2(param: Array, target: float = 0.0) -> Array:
    """Mean squared deviation of ``param`` from ``target`` (a Gaussian prior)."""
    return jnp.sum((param - target) ** 2) / param.size


def block_masks(
    template: Template, blocks: Iterable[int]
) -> tuple[list[NDArray[np.bool_]], list[tuple[int, ...]]]:
    """Locate parameter blocks inside the flat vector.

    Args:
        template: Tuple of arrays with the shapes of the parameter blocks.
        blocks: Indices of the blocks to select. Negative indices count from the end.

    Returns:
        ``(masks, shapes)``: for each selected block, a boolean mask over the flat
        vector and the shape of the block.
    """
    sizes = [np.size(block) for block in template]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    masks, shapes = [], []
    for i in blocks:
        k = range(len(template))[i]  # normalizes negative indices, checks the range
        mask = np.zeros(offsets[-1], dtype=bool)
        mask[offsets[k] : offsets[k + 1]] = True
        masks.append(mask)
        shapes.append(np.shape(template[k]))
    return masks, shapes


def block_penalty(
    template: Template,
    func: Callable[..., Array],
    blocks: Iterable[int],
    *args: Any,
) -> FlatPenalty:
    """Apply ``func`` to each selected block of the flat vector and sum the results.

    Args:
        template: Tuple of arrays with the shapes of the parameter blocks.
        func: Function ``func(block, *args)`` returning a scalar, e.g. `l2`.
        blocks: Indices of the blocks to penalize.
        *args: Extra arguments forwarded to ``func``, e.g. a target for `l2`.

    Returns:
        A function of the flat parameter vector.
    """
    masks, shapes = block_masks(template, blocks)

    def penalty(x: Array) -> Array:
        return sum(
            (func(x[m].reshape(s), *args) for m, s in zip(masks, shapes, strict=True)),
            start=jnp.zeros(()),
        )

    return penalty


def sum_penalties(funcs: Iterable[FlatPenalty]) -> FlatPenalty:
    """Return the sum of several functions of the flat parameter vector."""
    funcs = list(funcs)

    def total(x: Array) -> Array:
        return sum((f(x) for f in funcs), start=jnp.zeros(()))

    return total


@dataclass(frozen=True)
class SmoothTerm:
    """``func(block, *args)`` summed over the given parameter ``blocks``."""

    func: Callable[..., Array]
    blocks: tuple[int, ...]
    args: tuple[Any, ...] = ()


@dataclass(frozen=True)
class NonSmoothTerm:
    """A proximal penalty of type ``kind`` on the given parameter ``blocks``.

    ``kind`` is the name of a proximal operator known to the M-step solver (for
    example ``"glasso"``, a group lasso); ``axis`` is the axis of each block
    along which groups are formed.
    """

    kind: str
    blocks: tuple[int, ...]
    axis: int


class NonSmoothBlock(NamedTuple):
    """A non-smooth term resolved against a template, as consumed by the solver."""

    mask: NDArray[np.bool_]
    kind: str
    shape: tuple[int, ...]
    axis: int


class Penalty:
    """Smooth and non-smooth penalties on a tuple of parameters.

    Example:
        >>> import numpy as np
        >>> template = (np.zeros(3), np.zeros((2, 2)))
        >>> penalty = Penalty(template, smooth=[SmoothTerm(l2, (1,))])
        >>> float(penalty.smooth(np.arange(7.0)))  # mean of 3^2, 4^2, 5^2, 6^2
        21.5

    Args:
        template: Tuple of arrays with the shapes of the parameter blocks.
        smooth: `SmoothTerm` instances, or any function of the flat parameter vector.
        nonsmooth: `NonSmoothTerm` instances.
    """

    def __init__(
        self,
        template: Template,
        smooth: Iterable[SmoothTerm | FlatPenalty] = (),
        nonsmooth: Iterable[NonSmoothTerm] = (),
    ) -> None:
        smooth_funcs = [
            block_penalty(template, t.func, t.blocks, *t.args)
            if isinstance(t, SmoothTerm)
            else t
            for t in smooth
        ]
        self._smooth = sum_penalties(smooth_funcs)
        self._nonsmooth = [
            NonSmoothBlock(mask, term.kind, shape, term.axis)
            for term in nonsmooth
            for mask, shape in zip(*block_masks(template, term.blocks), strict=True)
        ]

    @property
    def smooth(self) -> FlatPenalty:
        """Smooth penalty, a function of the flat parameter vector (zero if empty)."""
        return self._smooth

    @property
    def nonsmooth(self) -> list[NonSmoothBlock]:
        """Non-smooth terms, one entry per penalized block."""
        return self._nonsmooth


PenaltySpec = Penalty | Callable[[tuple[NDArray[np.float64], ...]], Penalty]
"""A penalty, or a function building it from the parameters of a variable."""
