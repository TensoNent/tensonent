"""Shared numeric input and rank checks for tensor decompositions."""

from collections.abc import Sequence
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike

from tensonent._validation import as_integer


def as_tensor(tensor: ArrayLike) -> np.ndarray:
    """Convert to floating-point or complex double precision for NumPy linalg."""
    array = np.asarray(tensor)
    if array.ndim < 2 or not array.size:
        raise ValueError("expected a nonempty tensor with at least two axes")
    if array.dtype.kind not in "biufc":
        raise TypeError("expected numeric tensor elements")
    array = array.astype(
        np.complex128 if np.iscomplexobj(array) else np.float64, copy=False
    )
    if not np.isfinite(array).all():
        raise ValueError("tensor elements must be finite")
    return array


def observed(tensor: ArrayLike, mask: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Zero-fill missing entries before validating the observed data."""
    known = np.asarray(mask)
    if known.dtype.kind != "b" or known.shape != np.shape(tensor) or not known.any():
        raise ValueError("use a matching boolean mask with at least one observation")
    return as_tensor(np.where(known, tensor, 0)), known


def positive(value: int, name: str) -> int:
    """Read a strictly positive integer."""
    value = as_integer(value, name)
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def ranks(rank: int | Sequence[int], count: int) -> tuple[int, ...]:
    """Expand a uniform rank or validate each supplied rank."""
    if isinstance(rank, Integral):
        return (positive(rank, "rank"),) * count
    return tuple(positive(size, "rank") for size in rank)


def iterations(max_iter: int, tol: float) -> range:
    """Check the stopping criteria and return the iteration range."""
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and nonnegative")
    return range(positive(max_iter, "max_iter"))
