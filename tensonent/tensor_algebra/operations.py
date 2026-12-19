"""Dense tensor products and mode-wise reshaping in NumPy axis order."""

from collections.abc import Sequence
from math import prod
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike

from tensonent._validation import as_integer


def _axis(mode: int, ndim: int) -> int:
    mode = as_integer(mode, "mode")
    if not -ndim <= mode < ndim:
        raise ValueError(f"mode {mode} is out of range for a tensor of order {ndim}")
    return mode % ndim


def khatri_rao(first: ArrayLike, second: ArrayLike, *others: ArrayLike) -> np.ndarray:
    """Compute column-wise Kronecker products of matrices with equal column counts.

    With shapes (I, R) and (J, R), row i * J + j of the result is the
    elementwise product of row i of the first factor and row j of the second.
    """
    result = np.asarray(first)
    for operand in (second, *others):
        matrix = np.asarray(operand)
        if result.ndim != 2 or matrix.ndim != 2:
            raise ValueError("Khatri-Rao factors must be matrices")
        rows, columns = result.shape
        if matrix.shape[1] != columns:
            raise ValueError("Khatri-Rao factors must have the same number of columns")
        result = (result[:, None, :] * matrix).reshape(rows * matrix.shape[0], columns)
    return result


def hadamard(first: ArrayLike, second: ArrayLike, *others: ArrayLike) -> np.ndarray:
    """Multiply equally shaped operands element by element without broadcasting."""
    result = np.asarray(first)
    for operand in (second, *others):
        array = np.asarray(operand)
        if result.shape != array.shape:
            raise ValueError("Hadamard factors must have identical shapes")
        result = np.multiply(result, array)
    return np.asarray(result)


def unfold(tensor: ArrayLike, mode: int) -> np.ndarray:
    """Place the chosen axis first and flatten the remaining axes in C order."""
    array = np.asarray(tensor)
    front = np.moveaxis(array, _axis(mode, array.ndim), 0)
    return front.reshape(front.shape[0], prod(front.shape[1:]))


def fold(matrix: ArrayLike, mode: int, shape: Sequence[int]) -> np.ndarray:
    """Invert an unfolding using the original tensor shape and mode."""
    array = np.asarray(matrix)
    sizes = tuple(as_integer(size, "dimension") for size in shape)
    axis = _axis(mode, len(sizes))
    remaining = sizes[:axis] + sizes[axis + 1 :]
    expected = (sizes[axis], prod(remaining))
    if min(sizes) < 0 or array.shape != expected:
        raise ValueError(f"cannot fold matrix of shape {array.shape} into {sizes}")
    return np.moveaxis(array.reshape((sizes[axis], *remaining)), 0, axis)


def mode_n_product(tensor: ArrayLike, matrix: ArrayLike, mode: int) -> np.ndarray:
    """Apply a matrix or vector along one axis without complex conjugation.

    A (J, I) matrix replaces an axis of length I with one of length J.
    A vector of length I contracts that axis away.
    """
    array, factor = np.asarray(tensor), np.asarray(matrix)
    axis = _axis(mode, array.ndim)
    if factor.ndim not in (1, 2) or factor.shape[-1] != array.shape[axis]:
        raise ValueError(
            f"expected a vector or matrix with last size {array.shape[axis]}"
        )
    product = np.tensordot(factor, array, axes=([-1], [axis]))
    if factor.ndim == 1:
        return product
    return np.moveaxis(product, 0, axis)


def contract(
    left: ArrayLike,
    right: ArrayLike,
    axes: int | tuple[int, int] | tuple[Sequence[int], Sequence[int]] = 1,
) -> np.ndarray:
    """Sum products over matching axes using NumPy tensordot conventions.

    An integer pairs trailing left axes with leading right axes.
    A pair specifies the axes explicitly. Zero gives an outer product.
    """
    first, second = np.asarray(left), np.asarray(right)
    if isinstance(axes, Integral):
        count = as_integer(axes, "axes")
        if not 0 <= count <= min(first.ndim, second.ndim):
            raise ValueError("contraction count exceeds the available axes")
        return np.tensordot(first, second, axes=count)
    return np.tensordot(first, second, axes=axes)


def tensor_norm(tensor: ArrayLike) -> float:
    """Return the Frobenius norm across all axes, including complex magnitudes."""
    array = np.asarray(tensor)
    dtype = np.complex128 if np.iscomplexobj(array) else np.float64
    magnitudes = np.abs(array.astype(dtype, copy=False)).ravel()
    scale = magnitudes.max(initial=0.0)
    if not scale or not np.isfinite(scale):
        return float(scale)
    return float(scale * np.linalg.norm(magnitudes / scale))
