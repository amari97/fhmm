"""Numerical helpers shared across the model code.

Conventions
-----------
``n``  number of observations processed together (batch axis),
``C``  number of hidden chains,
``K``  number of states per chain.
"""

from collections.abc import Callable, Sequence
from functools import partial, wraps
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import ArrayLike, NDArray

# Entries with an absolute value below this are treated as zero when looking for
# all-zero slices in `normalize_prob`.
_ZERO_ATOL = 1e-8


def softmax(x: Array, axis: int = -1, mask: ArrayLike | None = None) -> Array:
    """Softmax along ``axis``, optionally masking entries.

    Args:
        x: Input logits.
        axis: Axis along which the result sums to one.
        mask: Multiplicative mask broadcastable to ``x``. Entries with a zero mask get
            probability zero. If every entry of a slice is masked the result is NaN.
    """
    weights = 1 if mask is None else jnp.asarray(mask)
    unnormalized = jnp.exp(x - jax.lax.stop_gradient(x.max(axis, keepdims=True)))
    unnormalized = unnormalized * weights
    return unnormalized / unnormalized.sum(axis, keepdims=True)


def normalize_prob(
    a: ArrayLike,
    axis: int | tuple[int, ...] | None = None,
    *,
    include_norm_factor: bool = False,
    slice_index: Sequence[int] | None = None,
    squeeze: bool = False,
    use_jnp: bool = False,
) -> Any:
    """Normalize ``a`` so that it sums to one along ``axis``.

    Slices that are entirely zero are replaced by a uniform distribution. NaNs are
    ignored when computing the normalizing constant. The input is never modified.

    Args:
        a: Non-normalized, non-negative input.
        axis: Axis or axes along which to normalize. ``None`` normalizes the
            whole array.
        include_norm_factor: If true, also return the normalizing constant.
        slice_index: Boundaries ``[b0, b1, ..., bm]``. ``a`` is split along ``axis``
            into the blocks ``[b0, b1), [b1, b2), ...`` and each block is normalized
            independently. Cannot be combined with ``include_norm_factor``.
        squeeze: Drop the singleton dimensions of the returned normalizing constant.
        use_jnp: Compute with ``jax.numpy`` (needed under ``jit``) instead of NumPy.

    Returns:
        The normalized array, or ``(normalized, norm_factor)`` if
        ``include_norm_factor`` is true.
    """
    xp: Any = jnp if use_jnp else np
    a = xp.asarray(a)
    if slice_index is not None:
        if include_norm_factor:
            msg = "`include_norm_factor` and `slice_index` cannot be used together."
            raise ValueError(msg)
        blocks = [
            normalize_prob(
                xp.take(a, xp.arange(lo, hi), axis=axis), axis=axis, use_jnp=use_jnp
            )
            for lo, hi in zip(slice_index[:-1], slice_index[1:], strict=True)
        ]
        return xp.concatenate(blocks, axis=axis)

    all_zero = xp.sum(xp.abs(a) > _ZERO_ATOL, axis=axis, keepdims=True) == 0
    a = a + all_zero
    total = xp.nansum(a, axis=axis, keepdims=True)
    if include_norm_factor:
        return a / total, total.squeeze() if squeeze else total
    return a / total


@partial(
    jax.jit,
    static_argnames=("axis", "include_norm_factor", "slice_index", "squeeze"),
)
def normalize_prob_jnp(
    a: ArrayLike,
    axis: int | tuple[int, ...] | None = None,
    *,
    include_norm_factor: bool = False,
    slice_index: tuple[int, ...] | None = None,
    squeeze: bool = False,
) -> Any:
    """Jitted `normalize_prob` using ``jax.numpy``."""
    return normalize_prob(
        a,
        axis,
        include_norm_factor=include_norm_factor,
        slice_index=slice_index,
        squeeze=squeeze,
        use_jnp=True,
    )


def _check_kron_shapes(A: NDArray[Any], v: NDArray[Any]) -> None:
    if A.ndim != 4 or A.shape[2] != A.shape[3]:
        msg = f"`A` must have shape (n, C, K, K), got {A.shape}."
        raise ValueError(msg)
    n, n_chain, n_state = A.shape[:3]
    if v.shape != (n,) + (n_state,) * n_chain:
        msg = (
            f"`v` must have shape (n, K, ..., K) with C={n_chain} axes of size "
            f"K={n_state}, got {v.shape}."
        )
        raise ValueError(msg)


def kron_matvec(A: ArrayLike, v: ArrayLike) -> NDArray[Any]:
    """Multiply, for every ``i``, ``kron(A[i, 0], ..., A[i, C-1])`` with ``v[i]``.

    The Kronecker product is never formed: ``A[:, c]`` is contracted with the ``c``-th
    state axis of ``v`` instead, which costs ``O(C K^(C+1))`` rather than ``O(K^(2C))``.

    Args:
        A: Per-chain matrices, shape ``(n, C, K, K)``.
        v: Vector over the joint state space, shape ``(n, K, ..., K)`` (``C`` axes).

    Returns:
        Array with the same shape as ``v``.
    """
    A = np.asarray(A)
    out = np.asarray(v)
    _check_kron_shapes(A, out)
    for c in range(A.shape[1]):
        moved = np.moveaxis(out, c + 1, 1)
        out = np.moveaxis(np.einsum("nij,nj...->ni...", A[:, c], moved), 1, c + 1)
    return out


def kron_vecmat(A: ArrayLike, v: ArrayLike) -> NDArray[Any]:
    """Multiply, for every ``i``, ``v[i]^T`` with ``kron(A[i, 0], ..., A[i, C-1])``.

    Same conventions as `kron_matvec`; the result has the shape of ``v``.
    """
    return kron_matvec(np.swapaxes(np.asarray(A), -1, -2), v)


@jax.jit
def kron_probs(p: Array) -> Array:
    """Joint distribution of independent chains, from their marginals.

    Args:
        p: Marginals, shape ``(n, C, K)``.

    Returns:
        Array of shape ``(n, K, ..., K)`` (``C`` state axes) equal to the outer product
        of ``p[i, 0], ..., p[i, C-1]``.
    """
    n, _, n_state = p.shape
    out = p[:, 0]
    for c in range(1, p.shape[1]):
        out = out[..., None] * p[:, c].reshape((n,) + (1,) * c + (n_state,))
    return out


def hvp(
    grad_func: Callable[..., Any], x: Any, tangents: Any, *args: Any, **kwargs: Any
) -> Any:
    """Hessian-vector product by forward-over-reverse differentiation.

    Args:
        grad_func: Function returning the gradient of a scalar function at ``x``.
        x: Point at which the Hessian is evaluated.
        tangents: The vector multiplied by the Hessian, same structure as ``x``.
        *args: Extra positional arguments forwarded to ``grad_func``.
        **kwargs: Extra keyword arguments forwarded to ``grad_func``.
    """
    return jax.jvp(lambda y: grad_func(y, *args, **kwargs), (x,), (tangents,))[1]


def is_pos_def(A: NDArray[Any]) -> bool:
    """Return whether ``A`` is exactly symmetric and positive definite."""
    if not np.array_equal(A, A.T):
        return False
    try:
        np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        return False
    return True


def flatten_params(params: ArrayLike | Sequence[ArrayLike]) -> NDArray[Any]:
    """Concatenate the flattened blocks of a parameter tuple into one 1-D array.

    A single array is simply flattened.
    """
    if isinstance(params, np.ndarray | jax.Array):
        return np.asarray(params).ravel()
    return np.concatenate([np.asarray(p).ravel() for p in params])  # type: ignore[union-attr]


def float64[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    """Run ``func`` with JAX in double precision, without changing the global setting.

    Single precision is too coarse for the line searches of the M-steps, which compare
    values of the objective that differ by less than its rounding error near the
    optimum.
    """

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        with jax.enable_x64(True):
            return func(*args, **kwargs)

    return wrapper


def flag_mask(
    blocks: Sequence[ArrayLike], flags: Sequence[bool | ArrayLike]
) -> NDArray[np.bool_]:
    """Boolean mask over the flat vector of ``blocks`` from one flag per block.

    Args:
        blocks: Parameter arrays; they define the shape of each block.
        flags: One entry per block: a bool for the whole block, or a boolean array
            broadcastable to the block.
    """
    if len(flags) != len(blocks):
        msg = (
            f"Expected one flag per parameter block ({len(blocks)}), got {len(flags)}."
        )
        raise ValueError(msg)
    return np.concatenate(
        [
            np.broadcast_to(np.asarray(flag, dtype=bool), np.shape(block)).ravel()
            for flag, block in zip(flags, blocks, strict=True)
        ]
    )


def sample_categorical(rng: np.random.Generator, probs: ArrayLike) -> NDArray[np.int64]:
    """Draw from categorical distributions along the last axis of ``probs``.

    Rows need not be normalized exactly; the draw is made against their cumulative sum.
    """
    p = np.asarray(probs, dtype=np.float64)
    cum = p.cumsum(axis=-1)
    u = rng.random((*p.shape[:-1], 1)) * cum[..., -1:]
    drawn: NDArray[np.int64] = np.minimum((u > cum).sum(axis=-1), p.shape[-1] - 1)
    return drawn.astype(np.int64)
