"""Multilinear products, sampled designs and tube arithmetic."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from tensonent._validation import as_integer

from .operations import _axis, khatri_rao, mode_n_product, unfold


def _modes(modes: Sequence[int], ndim: int) -> tuple[int, ...]:
    axes = tuple(_axis(mode, ndim) for mode in modes)
    if not axes or len(set(axes)) != len(axes):
        raise ValueError("specify one or more distinct modes")
    return axes


def multi_mode_product(
    tensor: ArrayLike, factors: Sequence[ArrayLike], modes: Sequence[int] | None = None
) -> np.ndarray:
    """Apply matrices or vectors to distinct original modes, defaulting to all."""
    result = np.asarray(tensor)
    axes = _modes(range(result.ndim) if modes is None else modes, result.ndim)
    # Descending order keeps the remaining axis numbers valid after contractions.
    for mode, factor in sorted(zip(axes, factors, strict=True), reverse=True):
        result = mode_n_product(result, factor, mode)
    return result


def outer(first: ArrayLike, second: ArrayLike, *others: ArrayLike) -> np.ndarray:
    """Form an outer product with one axis per vector, without conjugation."""
    vectors = tuple(np.asarray(v) for v in (first, second, *others))
    if any(v.ndim != 1 for v in vectors):
        raise ValueError("expected vectors")
    result = vectors[0]
    for vector in vectors[1:]:
        result = np.multiply.outer(result, vector)
    return result


def inner(left: ArrayLike, right: ArrayLike) -> np.number:
    """Return the Frobenius inner product, conjugating the first tensor."""
    if np.shape(left) != np.shape(right):
        raise ValueError("inner product needs identical shapes")
    return np.vdot(left, right)


def _matrices(factors: Sequence[ArrayLike]) -> list[np.ndarray]:
    arrays = [np.asarray(f) for f in factors]
    if not arrays or any(
        f.ndim != 2 or not f.size or f.shape[1] != arrays[0].shape[1] for f in arrays
    ):
        raise ValueError("expected nonempty matrices with equal column counts")
    return arrays


def mttkrp(tensor: ArrayLike, factors: Sequence[ArrayLike], mode: int) -> np.ndarray:
    """Multiply a mode unfolding by the conjugate Khatri-Rao of the other modes."""
    x = np.asarray(tensor)
    axis = _axis(mode, x.ndim)
    matrices = _matrices(factors)
    if x.ndim < 2 or tuple(f.shape[0] for f in matrices) != x.shape:
        raise ValueError("expected a matching factor for every tensor mode")
    matrices.pop(axis)
    design = matrices[0] if len(matrices) == 1 else khatri_rao(*matrices)
    return unfold(x, axis) @ design.conj()


def sample_khatri_rao(
    factors: Sequence[ArrayLike],
    n_samples: int,
    *,
    random_state: int | np.random.Generator | None = 0,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Draw uniform rows with replacement and return their per-factor indices."""
    count = as_integer(n_samples, "n_samples")
    if count < 1:
        raise ValueError("n_samples must be positive")
    matrices = _matrices(factors)
    rng = np.random.default_rng(random_state)
    indices = tuple(rng.integers(len(f), size=count) for f in matrices)
    rows = matrices[0][indices[0]]
    for matrix, index in zip(matrices[1:], indices[1:], strict=True):
        rows = rows * matrix[index]
    return rows, indices


def _tubes(tensor: ArrayLike) -> np.ndarray:
    x = np.asarray(tensor)
    if x.ndim != 3 or not x.size:
        raise ValueError("expected a nonempty three-dimensional tensor")
    return x


def t_transpose(tensor: ArrayLike) -> np.ndarray:
    """Conjugate transpose each matrix slice and reverse all but the first."""
    x = _tubes(tensor)
    return np.roll(x.swapaxes(0, 1).conj()[:, :, ::-1], 1, axis=2)


def t_product(left: ArrayLike, right: ArrayLike) -> np.ndarray:
    """Multiply third-order tensors by circular convolution along the last axis."""
    a, b = _tubes(left), _tubes(right)
    if a.shape[1] != b.shape[0] or a.shape[2] != b.shape[2]:
        raise ValueError("incompatible matrix dimensions or tube lengths")
    real = np.isrealobj(a) and np.isrealobj(b)
    transform = np.fft.rfft if real else np.fft.fft
    inverse = np.fft.irfft if real else np.fft.ifft
    product = np.einsum("ijk,jlk->ilk", transform(a), transform(b))
    return inverse(product, n=a.shape[2])
