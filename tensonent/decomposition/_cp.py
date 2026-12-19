"""Canonical polyadic decomposition with optional nonnegative factors."""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from tensonent.tensor_algebra import khatri_rao, tensor_norm, unfold

from ._common import as_tensor, iterations, positive

CPResult = tuple[np.ndarray, tuple[np.ndarray, ...]]


class _FitOptions(NamedTuple):
    """Iteration controls for both CP solvers."""

    max_iter: int
    tol: float
    random_state: int | None


def _design(factors: Sequence[np.ndarray]) -> np.ndarray:
    """Match C-order unfolding by leaving the other modes in their original order."""
    if len(factors) == 1:
        return factors[0]
    return khatri_rao(*factors)


def cp_to_tensor(weights: ArrayLike, factors: Sequence[ArrayLike]) -> np.ndarray:
    """Sum the weighted outer products of matching columns across all modes."""
    scales = np.asarray(weights)
    arrays = tuple(np.asarray(factor) for factor in factors)
    if scales.ndim != 1 or not scales.size or len(arrays) < 2:
        raise ValueError("expected a weight vector and at least two factor matrices")
    if any(f.ndim != 2 or f.shape[1] != scales.size for f in arrays):
        raise ValueError("each factor must have one column per weight")
    matrix = (arrays[0] * scales) @ _design(arrays[1:]).T
    return matrix.reshape(tuple(f.shape[0] for f in arrays))


def _normalize(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Separate component weights, keeping zero components safe to update."""
    scale = np.max(np.abs(matrix), axis=0)
    scaled = matrix / np.where(scale > 0, scale, 1)
    weights = np.linalg.norm(scaled, axis=0)
    normalized = np.divide(
        scaled, weights, where=weights > 0, out=np.zeros_like(matrix)
    )
    normalized[0, weights == 0] = 1
    return weights * scale, normalized


def _initialize(
    array: np.ndarray, ranks: Sequence[int], rng: np.random.Generator, nonnegative: bool
) -> list[np.ndarray]:
    """Seed each mode with leading singular vectors and break exact symmetries."""
    factors = []
    for mode, size in enumerate(array.shape):
        rank = ranks[mode]
        left, _, _ = np.linalg.svd(unfold(array, mode), full_matrices=False)
        basis = left[:, :rank]
        # A small perturbation prevents orthogonal starts from trapping ALS.
        # Ranks beyond the available singular vectors use random columns.
        noise = _normalize(rng.standard_normal((size, rank)))[1]
        factor = (0.01 * noise).astype(array.dtype, copy=False)
        factor[:, : basis.shape[1]] += basis
        factors.append(_normalize(np.abs(factor) if nonnegative else factor)[1])
    return factors


def _nonnegative_update(
    target: np.ndarray, design: np.ndarray, current: np.ndarray
) -> np.ndarray:
    """Perform a HALS sweep of exact nonnegative one-column subproblems."""
    gram = design.T @ design
    cross = target @ design
    for column in range(current.shape[1]):
        if gram[column, column] == 0:
            continue
        gradient = current @ gram[:, column] - cross[:, column]
        current[:, column] = np.maximum(
            current[:, column] - gradient / gram[column, column], 0
        )
    return current


def _ratio(numerator, denominator):
    return np.divide(
        numerator, denominator, where=denominator > 0, out=np.zeros_like(numerator)
    )


def _sweep(
    array: np.ndarray, weights: np.ndarray, factors: list[np.ndarray], method: str
) -> tuple[np.ndarray, float]:
    """Update every mode and reuse the final design to measure the residual."""
    for mode, factor in enumerate(factors):
        design = _design(factors[:mode] + factors[mode + 1 :])
        target = unfold(array, mode)
        if method == "hals":
            update = _nonnegative_update(target, design, factor * weights)
        elif method == "mu":
            current = factor * weights
            update = current * _ratio(target @ design, current @ (design.T @ design))
        else:
            # Solve all rows together without forming the normal equations.
            update = np.linalg.lstsq(design, target.T, rcond=None)[0].T
        weights, factors[mode] = _normalize(update)
    # The input has at least two axes, and all other factors are unchanged
    # since building the final design. Work in that unfolding directly.
    difference = update @ design.T
    difference -= target
    return weights, float(np.linalg.norm(difference))


def _fit(
    array: np.ndarray,
    rank: int,
    options: _FitOptions,
    *,
    method: str,
) -> CPResult:
    rank = positive(rank, "rank")
    steps = iterations(options.max_iter, options.tol)
    if method != "als" and (np.iscomplexobj(array) or np.any(array < 0)):
        raise ValueError("nonnegative CP requires a real nonnegative tensor")
    scale = np.abs(array).max()
    if scale == 0:
        return np.zeros(rank), tuple(
            np.full((n, rank), 1 / np.sqrt(n)) for n in array.shape
        )
    array = array / scale
    rng = np.random.default_rng(options.random_state)
    factors = _initialize(array, (rank,) * array.ndim, rng, method != "als")
    weights = np.ones(rank)
    threshold = options.tol * tensor_norm(array)
    previous = np.inf
    for _ in steps:
        weights, residual = _sweep(array, weights, factors, method)
        if residual <= threshold or abs(previous - residual) <= threshold:
            break
        previous = residual
    return weights * scale, tuple(factors)


def cp_als(
    tensor: ArrayLike,
    rank: int,
    *,
    max_iter: int = 1000,
    tol: float = 1e-8,
    random_state: int | None = 0,
) -> CPResult:
    """Fit a real or complex CP model with alternating least squares.

    Return nonnegative weights and one column-normalized matrix per axis.
    Stop when the relative reconstruction error or its change is at most
    tol, or after max_iter sweeps. Use random_state to seed initialization.
    """
    return _fit(
        as_tensor(tensor),
        rank,
        _FitOptions(max_iter, tol, random_state),
        method="als",
    )


def nonnegative_cp(
    tensor: ArrayLike,
    rank: int,
    *,
    max_iter: int = 1000,
    tol: float = 1e-8,
    random_state: int | None = 0,
) -> CPResult:
    """Fit nonnegative CP factors by hierarchical alternating least squares.

    Inputs must be real and nonnegative. Return weights and nonnegative
    factors using the same stopping rule and output format as cp_als.
    """
    return _fit(
        as_tensor(tensor),
        rank,
        _FitOptions(max_iter, tol, random_state),
        method="hals",
    )


def nonnegative_cp_mu(
    tensor: ArrayLike,
    rank: int,
    *,
    max_iter: int = 1000,
    tol: float = 1e-8,
    random_state: int | None = 0,
) -> CPResult:
    """Fit real nonnegative CP factors using multiplicative updates."""
    return _fit(
        as_tensor(tensor), rank, _FitOptions(max_iter, tol, random_state), method="mu"
    )
