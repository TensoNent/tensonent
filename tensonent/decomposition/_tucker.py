"""Orthogonal Tucker decompositions and reconstruction."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from tensonent.tensor_algebra import (
    mode_n_product,
    multi_mode_product,
    tensor_norm,
    unfold,
)
from tensonent.tensor_algebra._products import _modes

from ._common import as_tensor, iterations, ranks


def _basis(matrix: np.ndarray, size: int) -> np.ndarray:
    # Pad a tall unfolding to get enough orthonormal columns without forming
    # a full rows-by-rows basis for a small requested rank.
    if matrix.shape[1] < size < matrix.shape[0]:
        matrix = np.pad(matrix, ((0, 0), (0, size - matrix.shape[1])))
    left, _, _ = np.linalg.svd(matrix, full_matrices=size > matrix.shape[1])
    return left[:, :size].copy()


def _project(
    tensor: np.ndarray, factors: dict[int, np.ndarray], skip: int | None = None
) -> np.ndarray:
    for mode, factor in factors.items():
        if mode != skip:
            tensor = mode_n_product(tensor, factor.conj().T, mode)
    return tensor


def _sizes(shape: tuple[int, ...], rank: int | Sequence[int] | None) -> tuple[int, ...]:
    sizes = shape if rank is None else ranks(rank, len(shape))
    if len(sizes) != len(shape) or any(
        r > n for r, n in zip(sizes, shape, strict=True)
    ):
        raise ValueError(
            "provide one rank per mode, at most the corresponding axis size"
        )
    return sizes


def st_hosvd(
    tensor: ArrayLike, rank: int | Sequence[int] | None = None
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Compute sequentially truncated HOSVD in increasing axis order."""
    core = as_tensor(tensor)
    factors = []
    for mode, size in enumerate(_sizes(core.shape, rank)):
        basis = _basis(unfold(core, mode), size)
        core = mode_n_product(core, basis.conj().T, mode)
        factors.append(basis)
    return core, tuple(factors)


def hosvd(
    tensor: ArrayLike, rank: int | Sequence[int] | None = None
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Compute a higher-order SVD and return the core and orthonormal factors.

    Supply a rank per mode, one uniform rank, or omit rank for full bases.
    Factor n has shape (tensor.shape[n], core.shape[n]).
    """
    array = as_tensor(tensor)
    sizes = _sizes(array.shape, rank)
    factors = {i: _basis(unfold(array, i), r) for i, r in enumerate(sizes)}
    return _project(array, factors), tuple(factors.values())


def hooi(
    tensor: ArrayLike,
    rank: int | Sequence[int],
    *,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Refine a Tucker decomposition by higher-order orthogonal iteration.

    Start with HOSVD. Stop when the core norm changes by at most
    tol times the input norm or after max_iter sweeps. Also available as tucker.
    """
    return partial_tucker(
        tensor, rank, range(np.ndim(tensor)), max_iter=max_iter, tol=tol
    )


def partial_tucker(
    tensor: ArrayLike,
    rank: int | Sequence[int],
    modes: Sequence[int],
    *,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Run HOOI on selected modes. Ranks and returned factors follow modes order."""
    steps = iterations(max_iter, tol)
    array = as_tensor(tensor)
    axes = _modes(modes, array.ndim)
    sizes = _sizes(tuple(array.shape[i] for i in axes), rank)
    factors = {i: _basis(unfold(array, i), r) for i, r in zip(axes, sizes, strict=True)}
    core = _project(array, factors)
    threshold = tol * tensor_norm(array)
    for _ in steps:
        previous = tensor_norm(core)
        for mode in axes:
            projected = _project(array, factors, skip=mode)
            factors[mode] = _basis(unfold(projected, mode), core.shape[mode])
        core = _project(array, factors)
        if abs(tensor_norm(core) - previous) <= threshold:
            break
    return core, tuple(factors.values())


def partial_tucker_to_tensor(
    core: ArrayLike, factors: Sequence[ArrayLike], modes: Sequence[int]
) -> np.ndarray:
    """Expand selected core axes using matrices in the original fitting order."""
    if any(np.ndim(f) != 2 for f in factors):
        raise ValueError("expected factor matrices")
    return multi_mode_product(core, factors, modes)


def tucker_to_tensor(core: ArrayLike, factors: Sequence[ArrayLike]) -> np.ndarray:
    """Expand a Tucker core using one matrix per mode."""
    result = np.asarray(core)
    if len(factors) != result.ndim or any(np.ndim(f) != 2 for f in factors):
        raise ValueError("expected one factor matrix per core axis")
    for mode, factor in enumerate(factors):
        result = mode_n_product(result, factor, mode)
    return result
