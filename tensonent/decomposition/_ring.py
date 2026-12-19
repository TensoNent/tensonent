"""Tensor rings via recursive SVD or alternating least squares."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from tensonent.tensor_algebra import tensor_norm, unfold

from ._common import as_tensor, iterations, ranks
from ._train import _check_cores, _contract, _split


def _cyclic_ranks(rank, order):
    sizes = ranks(rank, order)
    if len(sizes) == order:
        return sizes + sizes[:1]
    if len(sizes) != order + 1 or sizes[0] != sizes[-1]:
        raise ValueError("provide a rank per mode, optionally repeating the first")
    return sizes


def tr_to_tensor(cores: Sequence[ArrayLike]) -> np.ndarray:
    """Close the outer bond with a trace after contracting neighboring cores."""
    arrays = _check_cores(cores)
    if arrays[0].shape[0] != arrays[-1].shape[-1]:
        raise ValueError("the first and last ring ranks must agree")
    return np.trace(_contract(arrays), axis1=0, axis2=-1)


def tensor_ring(tensor: ArrayLike, rank: int | Sequence[int]) -> tuple[np.ndarray, ...]:
    """Compute TR-SVD. The first two ranks must fit the first unfolding jointly.

    Ranks specify the left bond of each core. Further ranks cap each split.
    """
    array = as_tensor(tensor)
    sizes = _cyclic_ranks(rank, array.ndim)
    matrix = unfold(array, 0)
    width = sizes[0] * sizes[1]
    if width > min(matrix.shape):
        raise ValueError("product of the first two ranks exceeds unfolding dimensions")
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    first = u[:, :width].reshape(len(array), *sizes[:2]).swapaxes(0, 1).copy()
    tail = (s[:width, None] * vh[:width]).reshape(*sizes[:2], -1)
    # Carry the closing index as the last column index of every subsequent SVD.
    rest = _split(
        np.moveaxis(tail, 0, -1), array.shape[1:], sizes[2:-1], sizes[1], sizes[0]
    )
    return (first, *rest)


def _update(array, cores, mode):
    chain = _contract(cores[mode + 1 :] + cores[:mode])
    left, size, right = cores[mode].shape
    design = np.moveaxis(chain, 0, -1).reshape(-1, left * right)
    # Use the same cyclic order for the physical axes and the open chain.
    axes = tuple(range(array.ndim))
    target = array.transpose(axes[mode:] + axes[:mode]).reshape(size, -1)
    solution = np.linalg.lstsq(design, target.T, rcond=None)[0]
    return solution.reshape(left, right, size).swapaxes(1, 2)


def tensor_ring_als(
    tensor: ArrayLike,
    rank: int | Sequence[int],
    *,
    max_iter: int = 100,
    tol: float = 1e-8,
    random_state: int | None = 0,
) -> tuple[np.ndarray, ...]:
    """Fit prescribed cyclic ranks by alternating least squares with a seeded start."""
    array = as_tensor(tensor)
    sizes = _cyclic_ranks(rank, array.ndim)
    rng = np.random.default_rng(random_state)
    cores = [
        rng.normal(size=(sizes[i], n, sizes[i + 1])) for i, n in enumerate(array.shape)
    ]
    previous = np.inf
    threshold = tol * tensor_norm(array)
    for _ in iterations(max_iter, tol):
        for mode in range(array.ndim):
            cores[mode] = _update(array, cores, mode)
        error = tensor_norm(tr_to_tensor(cores) - array)
        if error <= threshold or abs(previous - error) <= threshold:
            break
        previous = error
    return tuple(cores)
