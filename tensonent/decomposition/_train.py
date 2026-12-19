"""Tensor train SVD and sequential contraction."""

from collections.abc import Sequence
from math import prod

import numpy as np
from numpy.typing import ArrayLike

from ._common import as_tensor, positive, ranks


def _bonds(rank: int | Sequence[int] | None, order: int) -> tuple[int | None, ...]:
    if rank is None:
        return (None,) * (order - 1)
    sizes = ranks(rank, order - 1)
    if len(sizes) == order + 1 and sizes[0] == sizes[-1] == 1:
        return sizes[1:-1]
    if len(sizes) != order - 1:
        raise ValueError("provide one rank per bond, optionally with unit end ranks")
    return sizes


def tensor_train(
    tensor: ArrayLike, rank: int | Sequence[int] | None = None
) -> tuple[np.ndarray, ...]:
    """Factor a tensor by TT-SVD into cores of shape (left rank, size, right rank).

    A single rank caps every internal bond. A sequence gives individual caps,
    optionally including unit end ranks. Without caps, keep all singular values.
    """
    remainder = as_tensor(tensor)
    limits = _bonds(rank, remainder.ndim)
    return _split(remainder, remainder.shape, limits, 1, 1)


def _split(remainder, shape, limits, left_rank, end_rank):
    cores = []
    for size, limit in zip(shape[:-1], limits, strict=True):
        matrix = remainder.reshape(left_rank * size, -1)
        left, singular, right = np.linalg.svd(matrix, full_matrices=False)
        singular = singular[:limit]
        right_rank = len(singular)
        cores.append(left[:, :right_rank].reshape(left_rank, size, right_rank).copy())
        remainder = singular[:, None] * right[:right_rank]
        left_rank = right_rank
    cores.append(remainder.reshape(left_rank, shape[-1], end_rank))
    return tuple(cores)


def _check_cores(cores, order=3):
    arrays = tuple(np.asarray(core) for core in cores)
    if not arrays or any(core.ndim != order or not core.size for core in arrays):
        raise ValueError(f"expected nonempty cores of order {order}")
    for i in range(1, len(arrays)):
        if arrays[i - 1].shape[-1] != arrays[i].shape[0]:
            raise ValueError("adjacent train ranks must match")
    return arrays


def _train_cores(cores, order=3):
    arrays = _check_cores(cores, order)
    if arrays[0].shape[0] != 1 or arrays[-1].shape[-1] != 1:
        raise ValueError("tensor train boundary ranks must equal one")
    return arrays


def _contract(cores):
    result = cores[0]
    for core in cores[1:]:
        result = np.tensordot(result, core, axes=1)
    return result


def tt_to_tensor(cores: Sequence[ArrayLike]) -> np.ndarray:
    """Contract adjacent train bonds and remove only the two boundary axes."""
    return _contract(_train_cores(cores))[0, ..., 0]


def tt_round(
    cores: Sequence[ArrayLike], rank: int | Sequence[int]
) -> tuple[np.ndarray, ...]:
    """Reduce TT ranks by QR and reverse SVD without expanding the train."""
    arrays = [as_tensor(c) for c in _train_cores(cores)]
    limits = _bonds(rank, len(arrays))
    for i in range(len(arrays) - 1):
        left, size, right = arrays[i].shape
        basis, transfer = np.linalg.qr(arrays[i].reshape(left * size, right))
        arrays[i] = basis.reshape(left, size, -1)
        arrays[i + 1] = np.tensordot(transfer, arrays[i + 1], axes=1)
    for i in range(len(arrays) - 1, 0, -1):
        left, size, right = arrays[i].shape
        u, s, vh = np.linalg.svd(arrays[i].reshape(left, -1), full_matrices=False)
        s = s[: limits[i - 1]]
        arrays[i] = vh[: len(s)].reshape(len(s), size, right).copy()
        arrays[i - 1] = arrays[i - 1] @ (u[:, : len(s)] * s)
    return tuple(arrays)


def tensor_train_matrix(
    matrix: ArrayLike,
    row_shape: Sequence[int],
    col_shape: Sequence[int],
    rank: int | Sequence[int] | None = None,
) -> tuple[np.ndarray, ...]:
    """Decompose a matrix into TT cores shaped (left, row, column, right)."""
    data = as_tensor(matrix)
    rows = tuple(positive(n, "row size") for n in row_shape)
    cols = tuple(positive(n, "column size") for n in col_shape)
    order = len(rows)
    if order < 2 or order != len(cols) or data.shape != (prod(rows), prod(cols)):
        raise ValueError("provide matching factorizations of both matrix dimensions")
    interleaved = np.arange(2 * order).reshape(2, order).T.ravel()
    tensor = data.reshape(rows + cols).transpose(interleaved)
    sizes = tuple(r * c for r, c in zip(rows, cols, strict=True))
    cores = tensor_train(tensor.reshape(sizes), rank)
    return tuple(
        core.reshape(core.shape[0], r, c, core.shape[-1])
        for core, r, c in zip(cores, rows, cols, strict=True)
    )


def tt_matrix_to_matrix(cores: Sequence[ArrayLike]) -> np.ndarray:
    """Contract TT matrix cores and collect row and column axes in C order."""
    arrays = _train_cores(cores, 4)
    tensor = _contract(arrays)[0, ..., 0]
    order = tuple(range(0, tensor.ndim, 2)) + tuple(range(1, tensor.ndim, 2))
    return tensor.transpose(order).reshape(prod(tensor.shape[::2]), -1)
